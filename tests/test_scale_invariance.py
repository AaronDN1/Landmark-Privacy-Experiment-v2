import numpy as np

from landmark_privacy.experiment.matching import CompareMethod, dissimilarity


def test_gallery_scale_does_not_change_procrustes_ranking():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(8, 2))
    idx = list(range(8))
    query = base + 0.1
    gal_small = base + np.array([0, 0.2])
    gal_large = (base + np.array([0, 0.2])) * 5.0 + 100.0
    d_small = dissimilarity(query, gal_small, np.ones(8, bool), CompareMethod.PROCRUSTES_ALIGNED, idx)
    d_large = dissimilarity(query, gal_large, np.ones(8, bool), CompareMethod.PROCRUSTES_ALIGNED, idx)
    assert abs(d_small - d_large) < 1e-6