"""Thresholded 'confident match' decisions tuned on development persons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landmark_privacy.experiment.matching import CompareMethod, dissimilarity


@dataclass
class ConfidentDecision:
    claimed_person: str | None
    score: float
    threshold: float


def best_gallery_match(
    query: np.ndarray,
    gallery_pts: dict[str, np.ndarray],
    mask: np.ndarray,
    method: CompareMethod,
    global_indices: list[int],
) -> tuple[str, float]:
    best_p, best_s = None, float("inf")
    for p, g in gallery_pts.items():
        s = dissimilarity(query, g, mask, method, global_indices)
        if s < best_s:
            best_s, best_p = s, p
    assert best_p is not None
    return best_p, best_s


def tune_threshold(
    dev_scores_when_correct: list[float],
    dev_scores_when_wrong: list[float],
    privacy_max_fpr: float,
) -> float:
    """Pick threshold minimizing wrong claims subject to optional FPR cap on dev."""
    if not dev_scores_when_correct:
        return 0.0
    candidates = sorted(set(dev_scores_when_correct + dev_scores_when_wrong))
    if not candidates:
        return float(np.median(dev_scores_when_correct))

    best_t = candidates[-1]
    best_acc = -1.0
    for t in candidates:
        if dev_scores_when_wrong:
            fpr = np.mean([s <= t for s in dev_scores_when_wrong])
            if fpr > privacy_max_fpr:
                continue
        tp = np.mean([s <= t for s in dev_scores_when_correct])
        if tp >= best_acc:
            best_acc = tp
            best_t = t
    return float(best_t)


def decide_confident(score: float, threshold: float, person: str) -> ConfidentDecision:
    if score <= threshold:
        return ConfidentDecision(claimed_person=person, score=score, threshold=threshold)
    return ConfidentDecision(claimed_person=None, score=score, threshold=threshold)