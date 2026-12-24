"""Retrieval baselines through CREST's softmax-kNN readout (kNN readouts of the trained backbones; PCA-kNN).

Every method is a (query map, atlas-key map) pair; readout, atlas and (k, tau) protocol are shared:

* ``code_resp``  query z(x), keys S_train W^T   (CREST's headline readout; matched control for MSE/WMSE)
* ``expr_resp``  query W^T z (decoded profile), keys S_train (expression space)
* ``input_knn``  query/keys = [perturbation features ; CCLE context], same-modality atlas rows only (PCA-kNN)
"""
