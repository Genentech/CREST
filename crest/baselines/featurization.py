"""The gene-KO featurization of the classical and TabICL baselines.

Both baselines describe a gene-KO perturbation by its ``lincs_pca`` embedding (mean response over
the train cell lines, then PCA of the 10,174-gene responses; compound perturbations always use
their Morgan fingerprint). It is the only featurization, and its tag ``_lincspca`` is part of
every baseline artifact's path, method and readout name (``classical_rf_s0_lincspca``,
``tabicl_gradedv2_direct_s42_lincspca``, ``direct_lincspca``), and ``pert_repr: lincs_pca`` is
stamped into every artifact's params.
"""
from __future__ import annotations

import argparse

PERT_REPR = "lincs_pca"
REPR_TAG = "_lincspca"


def add_pert_repr_arg(ap: argparse.ArgumentParser) -> None:
    """Add ``--pert-repr`` (alias ``--pert_repr``), which accepts only ``lincs_pca``.

    Kept so documented commands that pass ``--pert_repr lincs_pca`` keep working; it changes
    nothing.
    """
    ap.add_argument("--pert-repr", "--pert_repr", dest="pert_repr", choices=(PERT_REPR,),
                    default=PERT_REPR,
                    help=f"gene-KO featurization; {PERT_REPR} is the only one (accepted for "
                         "compatibility, changes nothing)")
