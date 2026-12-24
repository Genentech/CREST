"""LLM cell-line summaries and open-weight text embeddings (GPU; needs ``transformers`` + ``accelerate``).

Open-weight stand-ins for PertOmni's OpenAI calls (pertomni/preprocessing/text_embeddings.py), run with
plain Hugging Face transformers (91 prompts and ~130 texts):
  summarize  GPT-4o            -> Qwen/Qwen3-8B (chat template, thinking disabled, greedy decoding).
                                  One user message = PertOmni's CELL_LINE_PROMPT, verbatim
                                  (cell_lines.tsv `prompt`, written by ``features inputs``).
  embed      text-embedding-3-small -> Qwen/Qwen3-Embedding-8B (last-token pooling on the appended
                                  <|endoftext|>, L2-normalised, 4096-d). Texts are embedded as
                                  documents: no instruction prefix (model card: instructions are for
                                  queries only), as PertOmni embeds its descriptions without one.
                                  Newlines are replaced by spaces, as PertOmni's embed_texts does.

  python -m crest.baselines.pertomni.llm_text summarize --cells cell_lines.tsv --out cell_summaries.tsv
  python -m crest.baselines.pertomni.llm_text embed --table cell_summaries.tsv --id-col model_id \
      --text-col summary --out cell_text_emb.npz
  python -m crest.baselines.pertomni.llm_text embed --table pathways.tsv --id-col pathway \
      --text-col description --out pathway_emb.npz

Weights are read offline from $HF_HOME (HF_HUB_OFFLINE=1 required). Each output gets a .meta.json (model
repo + snapshot, settings, library versions, sha256 of the input table).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

GEN_REPO = "Qwen/Qwen3-8B"
EMB_REPO = "Qwen/Qwen3-Embedding-8B"
SEED = 42


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def snapshot(repo: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, local_files_only=True))


def _versions() -> dict:
    import torch
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}


def _setup():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: run on a GPU node (featurize.sh)")
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch


def summarize(cells: Path, out: Path, max_new_tokens: int, batch_size: int) -> None:
    torch = _setup()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    table = pd.read_csv(cells, sep="\t", keep_default_na=False)
    snap = snapshot(GEN_REPO)
    tok = AutoTokenizer.from_pretrained(snap, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(snap, dtype=torch.bfloat16, device_map="cuda").eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
             for p in table["prompt"]]
    summaries, n_tokens, finish = [], [], []
    for s in range(0, len(texts), batch_size):
        enc = tok(texts[s: s + batch_size], return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1]:]:
            ids = row.tolist()
            stop = [i for i, t in enumerate(ids) if t in (tok.eos_token_id, tok.pad_token_id)]
            end = stop[0] if stop else len(ids)
            summaries.append(tok.decode(ids[:end], skip_special_tokens=True).strip())
            n_tokens.append(end)
            finish.append("stop" if stop else "length")
        print(f"summarized {min(s + batch_size, len(texts))}/{len(texts)}", flush=True)
    table["summary"], table["n_tokens"], table["finish_reason"] = summaries, n_tokens, finish
    empty = table["summary"].str.len().eq(0)
    if empty.any():
        raise RuntimeError(f"empty summaries for {table.loc[empty, 'lincs_name'].tolist()}")
    if table["summary"].str.contains("<think>").any():
        raise RuntimeError("a summary contains <think>: thinking was not disabled")
    table.to_csv(out, sep="\t", index=False)
    meta = {"model": GEN_REPO, "snapshot": snap.name, "decoding": "greedy (do_sample=False)",
            "max_new_tokens": max_new_tokens, "enable_thinking": False, "seed": SEED, **_versions(),
            "input": str(cells), "input_sha256": sha256(cells), "n": len(table),
            "finish_reason": table["finish_reason"].value_counts().to_dict(),
            "n_tokens_mean": float(table["n_tokens"].mean()), "n_tokens_max": int(table["n_tokens"].max())}
    Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def embed(table_path: Path, id_col: str, text_col: str, out: Path, max_len: int, batch_size: int) -> None:
    torch = _setup()
    from transformers import AutoModel, AutoTokenizer

    table = pd.read_csv(table_path, sep="\t", keep_default_na=False)
    texts = [str(t).replace("\n", " ") for t in table[text_col]]
    if any(not t.strip() for t in texts):
        raise ValueError(f"{table_path}: empty {text_col} rows")
    snap = snapshot(EMB_REPO)
    tok = AutoTokenizer.from_pretrained(snap)
    eos = tok.convert_tokens_to_ids("<|endoftext|>")
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos
    ids, truncated = [], 0
    for t in texts:
        x = tok(t, add_special_tokens=False)["input_ids"]
        truncated += len(x) > max_len - 1
        ids.append(x[: max_len - 1] + [eos])
    model = AutoModel.from_pretrained(snap, dtype=torch.bfloat16, device_map="cuda").eval()
    E = []
    for s in range(0, len(ids), batch_size):
        batch = ids[s: s + batch_size]
        L = max(map(len, batch))
        # Left padding: the last position of every row is its appended <|endoftext|>.
        input_ids = torch.tensor([[pad] * (L - len(x)) + x for x in batch], device="cuda")
        mask = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in batch], device="cuda")
        with torch.inference_mode():
            h = model(input_ids=input_ids, attention_mask=mask).last_hidden_state[:, -1]
        E.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy())
    E = np.concatenate(E).astype(np.float32)
    # Fixed-width unicode, not object dtype: readers load with allow_pickle=False.
    np.savez(out, ids=table[id_col].astype(str).to_numpy(dtype=str), embedding=E)
    meta = {"model": EMB_REPO, "snapshot": snap.name, "pooling": "last token (<|endoftext|>), left padding",
            "normalized": True, "instruction": None, "max_len": max_len, "n_truncated": int(truncated),
            "dim": int(E.shape[1]), **_versions(), "input": str(table_path), "input_sha256": sha256(table_path),
            "id_col": id_col, "text_col": text_col, "n": len(table)}
    Path(f"{out}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--cells", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--max-new-tokens", type=int, default=1024)
    s.add_argument("--batch-size", type=int, default=16)
    e = sub.add_parser("embed")
    e.add_argument("--table", type=Path, required=True)
    e.add_argument("--id-col", required=True)
    e.add_argument("--text-col", required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--max-len", type=int, default=2048)
    e.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise SystemExit("set HF_HUB_OFFLINE=1 (weights must come from the local $HF_HOME cache)")
    if args.cmd == "summarize":
        summarize(args.cells, args.out, args.max_new_tokens, args.batch_size)
    else:
        embed(args.table, args.id_col, args.text_col, args.out, args.max_len, args.batch_size)


if __name__ == "__main__":
    main()
