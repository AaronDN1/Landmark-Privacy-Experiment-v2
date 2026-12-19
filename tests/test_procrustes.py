import numpy as np

from landmark_privacy.experiment.matching import procrustes_aligned_distance


def test_procrustes_invariant_to_similarity_transform():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(12, 2))
    theta = 0.4
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    scale = 2.7
    t = np.array([15.0, -7.0])
    transformed = scale * (base @ rot.T) + t
    d = procrustes_aligned_distance(base, transformed, list(range(len(base))))
    assert d < 1e-6


def test_procrustes_identical_zero():
    pts = np.array([[0, 0], [1, 0], [0, 1], [2, 2]], dtype=float)
    assert procrustes_aligned_distance(pts, pts.copy()) < 1e-9