"""Landmark-only similarity scores for identification attacks."""

from __future__ import annotations

from enum import Enum

import numpy as np


class CompareMethod(str, Enum):
    CENTROID_EUCLIDEAN = "centroid_euclidean"
    INTEROCULAR_NORMALIZED = "interocular_normalized"
    PROCRUSTES_ALIGNED = "procrustes_aligned"


def _valid_points(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = mask.astype(bool)
    return a[m], b[m]


def _interocular_scale(pts: np.ndarray, indices_in_full: list[int], eye_left: int = 31, eye_right: int = 36) -> float:
    idx_map = {gid: i for i, gid in enumerate(indices_in_full)}
    if eye_left in idx_map and eye_right in idx_map:
        i, j = idx_map[eye_left], idx_map[eye_right]
        d = np.linalg.norm(pts[i] - pts[j])
        if d > 1e-6:
            return float(d)
    c = pts.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum((pts - c) ** 2, axis=1)))) or 1.0


def procrustes_aligned_distance(src: np.ndarray, dst: np.ndarray) -> float:
    """
    Mean landmark error after optimal similarity transform (src → dst).
    Identical shapes up to translation, rotation, and uniform scale → ~0.
    """
    if src.shape != dst.shape or len(src) < 2:
        return float("inf")
    src_c = src - src.mean(axis=0)
    dst_c = dst - dst.mean(axis=0)
    cov = src_c.T @ dst_c
    u, _, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    rotated = src_c @ r
    denom = float(np.sum(rotated**2))
    if denom < 1e-12:
        return float(np.mean(np.linalg.norm(dst_c - src_c, axis=1)))
    scale = float(np.sum(rotated * dst_c) / denom)
    aligned = scale * rotated
    return float(np.mean(np.linalg.norm(aligned - dst_c, axis=1)))


def dissimilarity(
    query: np.ndarray,
    gallery: np.ndarray,
    mask: np.ndarray,
    method: CompareMethod,
    global_indices: list[int],
) -> float:
    q, g = _valid_points(query, gallery, mask)
    if len(q) == 0:
        return float("inf")

    if method == CompareMethod.CENTROID_EUCLIDEAN:
        qc = q - q.mean(axis=0)
        gc = g - g.mean(axis=0)
        return float(np.mean(np.linalg.norm(qc - gc, axis=1)))

    if method == CompareMethod.INTEROCULAR_NORMALIZED:
        qs = q / _interocular_scale(q, global_indices)
        gs = g / _interocular_scale(g, global_indices)
        qc = qs - qs.mean(axis=0)
        gc = gs - gs.mean(axis=0)
        return float(np.mean(np.linalg.norm(qc - gc, axis=1)))

    if method == CompareMethod.PROCRUSTES_ALIGNED:
        return procrustes_aligned_distance(q, g)

    raise ValueError(f"Unknown method: {method}")


def dissimilarity_batch(
    query: np.ndarray,
    gallery_stack: np.ndarray,
    mask: np.ndarray,
    method: CompareMethod,
    global_indices: list[int],
) -> np.ndarray:
    return np.array(
        [dissimilarity(query, gallery_stack[i], mask, method, global_indices) for i in range(len(gallery_stack))],
        dtype=np.float64,
    )