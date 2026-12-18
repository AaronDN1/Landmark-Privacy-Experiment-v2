"""Thresholded match decisions tuned on development persons."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landmark_privacy.experiment.matching import CompareMethod, dissimilarity


@dataclass
class ConfidentDecision:
    claimed_person: str | None
    score: float
    threshold: float | None
    claims_enabled: bool


@dataclass
class ThresholdTuneResult:
    threshold: float | None
    feasible: bool
    dev_fpr: float | None
    dev_tpr: float | None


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
    if best_p is None:
        raise ValueError("empty gallery")
    return best_p, best_s


def tune_threshold(
    dev_scores_when_correct: list[float],
    dev_scores_when_wrong: list[float],
    privacy_max_fpr: float,
) -> ThresholdTuneResult:
    """Pick threshold maximizing TPR on dev subject to dev FPR ≤ privacy_max_fpr."""
    if not dev_scores_when_correct:
        return ThresholdTuneResult(None, False, None, None)

    candidates = sorted(set(dev_scores_when_correct + dev_scores_when_wrong))
    if not candidates:
        return ThresholdTuneResult(None, False, None, None)

    best: ThresholdTuneResult | None = None
    for t in candidates:
        if dev_scores_when_wrong:
            fpr = float(np.mean([s <= t for s in dev_scores_when_wrong]))
            if fpr > privacy_max_fpr + 1e-12:
                continue
        else:
            fpr = 0.0
        tpr = float(np.mean([s <= t for s in dev_scores_when_correct]))
        cand = ThresholdTuneResult(threshold=float(t), feasible=True, dev_fpr=fpr, dev_tpr=tpr)
        if best is None or (cand.dev_tpr or 0) >= (best.dev_tpr or 0):
            best = cand

    if best is None:
        return ThresholdTuneResult(None, False, None, None)
    return best


def tune_threshold_absent(
    dev_scores_when_absent: list[float],
    privacy_max_fpr: float,
) -> ThresholdTuneResult:
    """When the target is absent, any claim (score ≤ threshold) is a false claim."""
    if not dev_scores_when_absent:
        return ThresholdTuneResult(None, False, None, None)
    candidates = sorted(set(dev_scores_when_absent))
    best: ThresholdTuneResult | None = None
    for t in candidates:
        fpr = float(np.mean([s <= t for s in dev_scores_when_absent]))
        if fpr > privacy_max_fpr + 1e-12:
            continue
        cand = ThresholdTuneResult(threshold=float(t), feasible=True, dev_fpr=fpr, dev_tpr=None)
        if best is None or (cand.threshold or 0) > (best.threshold or 0):
            best = cand
    if best is None:
        return ThresholdTuneResult(None, False, None, None)
    return best


def decide_confident(score: float, tune: ThresholdTuneResult, person: str) -> ConfidentDecision:
    if not tune.feasible or tune.threshold is None:
        return ConfidentDecision(
            claimed_person=None,
            score=score,
            threshold=None,
            claims_enabled=False,
        )
    if score <= tune.threshold:
        return ConfidentDecision(
            claimed_person=person,
            score=score,
            threshold=tune.threshold,
            claims_enabled=True,
        )
    return ConfidentDecision(
        claimed_person=None,
        score=score,
        threshold=tune.threshold,
        claims_enabled=True,
    )