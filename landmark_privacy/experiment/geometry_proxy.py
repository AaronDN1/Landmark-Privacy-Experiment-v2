"""Linear landmark completion proxy (not a face-image generator)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landmark_privacy.experiment.matching import _interocular_scale
from landmark_privacy.muct.landmark_names import XM2VTS_LANDMARK_NAMES

REGION_BY_INDEX: dict[str, list[int]] = {
    "jaw_outline": list(range(0, 15)) + [7],
    "brows": list(range(15, 20)) + list(range(21, 26)),
    "eyes": list(range(27, 36)),
    "nose": list(range(37, 48)) + [67],
    "mouth": list(range(48, 68)),
}


@dataclass
class GeometryProxyModel:
    selected_indices: list[int]
    target_indices: list[int]
    coef: np.ndarray
    random_seed: int

    def predict(self, selected_xy: np.ndarray) -> np.ndarray:
        x = selected_xy.reshape(-1)
        x = np.concatenate([x, [1.0]])
        flat = self.coef @ x
        return flat.reshape(-1, 2)


def _interocular_full(face68: np.ndarray) -> float:
    if face68.shape[0] < 37:
        return float("nan")
    d = np.linalg.norm(face68[31] - face68[36])
    return float(d) if d > 1e-6 else float("nan")


def fit_geometry_proxy(
    train_records_xy: list[np.ndarray],
    selected_indices: list[int],
    *,
    random_seed: int,
) -> GeometryProxyModel | None:
    if len(selected_indices) >= 68:
        return None
    target = [i for i in range(68) if i not in selected_indices]
    if not target:
        return None

    xs, ys = [], []
    for full76 in train_records_xy:
        full = full76[:68]
        if not np.all(np.isfinite(full[selected_indices])):
            continue
        xs.append(full[selected_indices].reshape(-1))
        ys.append(full[target].reshape(-1))

    if len(xs) < 5:
        return None

    X = np.stack(xs)
    Y = np.stack(ys)
    Xb = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    lam = 1e-3
    coef = np.linalg.solve(Xb.T @ Xb + lam * np.eye(Xb.shape[1]), Xb.T @ Y).T

    return GeometryProxyModel(
        selected_indices=list(selected_indices),
        target_indices=target,
        coef=coef,
        random_seed=random_seed,
    )


def evaluate_geometry_proxy(
    model: GeometryProxyModel,
    eval_records_xy: list[np.ndarray],
) -> dict[str, float]:
    sel, tgt = model.selected_indices, model.target_indices
    per_point: list[float] = []
    regional: dict[str, list[float]] = {k: [] for k in REGION_BY_INDEX}
    n_valid = 0
    for full76 in eval_records_xy:
        full = full76[:68]
        if not np.all(np.isfinite(full[sel])) or not np.all(np.isfinite(full[tgt])):
            continue
        scale = _interocular_full(full)
        if not np.isfinite(scale):
            continue
        pred = model.predict(full[sel])
        truth = full[tgt]
        err_px = np.linalg.norm(pred - truth, axis=1)
        err_norm = err_px / scale
        per_point.extend(err_norm.tolist())
        n_valid += 1
        idx_to_err = dict(zip(tgt, err_norm, strict=False))
        for region, inds in REGION_BY_INDEX.items():
            vals = [idx_to_err[i] for i in inds if i in idx_to_err]
            if vals:
                regional[region].append(float(np.mean(vals)))

    out: dict[str, float] = {
        "mean_error_interocular_units": float(np.mean(per_point)) if per_point else float("nan"),
        "n_eval_faces": float(n_valid),
        "n_target_points": float(len(tgt)),
    }
    for region, vals in regional.items():
        out[f"region_{region}_mean_norm"] = float(np.mean(vals)) if vals else float("nan")
        out[f"region_{region}_n_faces"] = float(len(vals))
    return out