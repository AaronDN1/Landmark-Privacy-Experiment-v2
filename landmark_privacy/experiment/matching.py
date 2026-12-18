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


def _procrustes_distance(src: np.ndarray, dst: np.ndarray) -> float:
    if src.shape != dst.shape or len(src) < 2:
        return float("inf")
    src_c = src - src.mean(axis=0)
    dst_c = dst - dst.mean(axis=0)
    n = src.shape[0]
    cov = dst_c.T @ src_c / n
    u, _, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    src_var = np.sum(src_c**2) / n
    if src_var < 1e-12:
        return float(np.linalg.norm(dst_c - src_c))
    scale = np.trace(r @ cov) / src_var
    aligned = scale * (src_c @ r.T) + dst.mean(axis=0)
    return float(np.mean(np.linalg.norm(aligned - dst, axis=1)))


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
        return _procrustes_distance(q, g)

    raise ValueError(f"Unknown method: {method}")


def dissimilarity_batch(
    query: np.ndarray,
    gallery_stack: np.ndarray,
    mask: np.ndarray,
    method: CompareMethod,
    global_indices: list[int],
) -> np.ndarray:
    """Vectorized dissimilarity from one query to N gallery shapes (N, P, 2)."""
    return np.array(
        [dissimilarity(query, gallery_stack[i], mask, method, global_indices) for i in range(len(gallery_stack))],
        dtype=np.float64,
    )