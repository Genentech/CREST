"""PerturBench's Latent Additive (upstream code, pinned commit) as a CREST-matched regression baseline.

``upstream``  imports PerturBench's own ``LatentAdditive`` from ``$PERTURBENCH_SRC`` at the pinned commit
``configs``   the grid: PerturBench's published Latent Additive configs, read from its yaml files
``cache``     CREST's exact cv5 rows / KO vocab / Morgan fingerprints / CCLE PCA context as arrays
``train``     fit with upstream's training code, export ``eval/logfc_predictions.pq`` for CREST's scorers
"""
