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
    q, g = a[m], b[m]
    if len(q) == 0:
        return q, g
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(g)):
        return np.empty((0, 2)), np.empty((0, 2))
    return q, g


def _interocular_scale(pts: np.ndarray, indices_in_full: list[int], eye_left: int = 31, eye_right: int = 36) -> float:
    """Face scale from disclosed attack landmarks only (subset may omit eyes → RMS fallback)."""
    idx_map = {gid: i for i, gid in enumerate(indices_in_full)}
    if eye_left in idx_map and eye_right in idx_map:
        i, j = idx_map[eye_left], idx_map[eye_right]
        d = np.linalg.norm(pts[i] - pts[j])
        if np.isfinite(d) and d > 1e-6:
            return float(d)
    c = pts.mean(axis=0)
    spread = float(np.sqrt(np.mean(np.sum((pts - c) ** 2, axis=1))))
    return spread if np.isfinite(spread) and spread > 1e-6 else float("nan")


def _shape_normalize(pts: np.ndarray, global_indices: list[int]) -> np.ndarray | None:
    s = _interocular_scale(pts, global_indices)
    if not np.isfinite(s):
        return None
    return (pts - pts.mean(axis=0)) / s


def procrustes_rotation_distance(src_n: np.ndarray, dst_n: np.ndarray) -> float:
    """Rotation alignment after per-shape scale normalization (scale not used for ranking)."""
    if src_n.shape != dst_n.shape or len(src_n) < 2:
        return float("inf")
    src_c = src_n - src_n.mean(axis=0)
    dst_c = dst_n - dst_n.mean(axis=0)
    cov = src_c.T @ dst_c
    u, _, vt = np.linalg.svd(cov)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    aligned = src_c @ r
    return float(np.mean(np.linalg.norm(aligned - dst_c, axis=1)))


def procrustes_aligned_distance(
    src: np.ndarray,
    dst: np.ndarray,
    global_indices: list[int] | None = None,
) -> float:
    if global_indices is None:
        global_indices = list(range(len(src)))
    src_n = _shape_normalize(src, global_indices)
    dst_n = _shape_normalize(dst, global_indices)
    if src_n is None or dst_n is None:
        return float("inf")
    return procrustes_rotation_distance(src_n, dst_n)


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

    qn = _shape_normalize(q, global_indices)
    gn = _shape_normalize(g, global_indices)
    if qn is None or gn is None:
        return float("inf")

    if method == CompareMethod.CENTROID_EUCLIDEAN:
        return float(np.mean(np.linalg.norm(qn - gn, axis=1)))

    if method == CompareMethod.INTEROCULAR_NORMALIZED:
        return float(np.mean(np.linalg.norm(qn - gn, axis=1)))

    if method == CompareMethod.PROCRUSTES_ALIGNED:
        return procrustes_rotation_distance(qn, gn)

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