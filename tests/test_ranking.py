import numpy as np

from landmark_privacy.experiment.matching import CompareMethod
from landmark_privacy.experiment.ranking import rank_gallery


def test_ranking_prefers_closer_landmarks():
    idx = [31, 36, 67, 48, 54]
    mask = np.ones(len(idx), dtype=bool)
    query = np.random.default_rng(1).normal(0, 1, (len(idx), 2))
    noise = np.random.default_rng(2).normal(0, 3, query.shape)
    gallery = {
        "alice": query + noise + 8,
        "bob": query + noise * 0.01,
        "carol": query + noise + 12,
    }
    res = rank_gallery(query, gallery, mask, CompareMethod.INTEROCULAR_NORMALIZED, idx, "bob")
    assert res.rank1_correct
    assert res.true_rank == 1