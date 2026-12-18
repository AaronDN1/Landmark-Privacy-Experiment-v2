"""Rank gallery identities by landmark dissimilarity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landmark_privacy.experiment.matching import CompareMethod, dissimilarity, dissimilarity_batch


@dataclass
class RankResult:
    true_person: str
    gallery_persons: list[str]
    scores: np.ndarray
    ranking: list[str]
    true_rank: int
    rank1_correct: bool
    top5_correct: bool
    tied_at_true_rank: int
    gallery_image_by_person: dict[str, str]

    def ranking_with_scores(self) -> list[tuple[str, float]]:
        return [(p, float(self.scores[i])) for i, p in enumerate(self.ranking)]

    def top_k(self, k: int = 10) -> list[tuple[str, float, str]]:
        out: list[tuple[str, float, str]] = []
        for p in self.ranking[:k]:
            idx = self.gallery_persons.index(p)
            out.append((p, float(self.scores[idx]), self.gallery_image_by_person.get(p, "")))
        return out


def rank_gallery(
    query_pts: np.ndarray,
    gallery_pts: dict[str, np.ndarray],
    mask: np.ndarray,
    method: CompareMethod,
    global_indices: list[int],
    true_person: str,
    gallery_image_by_person: dict[str, str] | None = None,
) -> RankResult:
    persons = sorted(gallery_pts.keys())
    stack = np.stack([gallery_pts[p] for p in persons], axis=0)
    scores = dissimilarity_batch(query_pts, stack, mask, method, global_indices)
    order = np.argsort(scores, kind="stable")
    ranking = [persons[i] for i in order]
    true_score = dissimilarity(
        query_pts, gallery_pts[true_person], mask, method, global_indices
    )
    tied_at_true_rank = int(np.sum(scores < true_score - 1e-12))
    better = int(np.sum(scores < true_score - 1e-12))
    tied_same = int(np.sum(np.abs(scores - true_score) <= 1e-12))
    true_rank = better + 1
    rank1 = ranking[0] == true_person
    top5 = true_person in ranking[:5]
    imgs = gallery_image_by_person or {p: "" for p in persons}
    return RankResult(
        true_person=true_person,
        gallery_persons=persons,
        scores=scores,
        ranking=ranking,
        true_rank=true_rank,
        rank1_correct=rank1,
        top5_correct=top5,
        tied_at_true_rank=tied_same,
        gallery_image_by_person=imgs,
    )