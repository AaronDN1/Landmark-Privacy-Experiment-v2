"""Linear landmark completion proxy (not a face-image generator)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from landmark_privacy.muct.landmark_order import NESTED_LANDMARK_ORDER


@dataclass
class GeometryProxyModel:
    selected_indices: list[int]
    target_indices: list[int]
    coef: np.ndarray  # (n_targets * 2, n_selected * 2 + 1)
    random_seed: int

    def predict(self, selected_xy: np.ndarray) -> np.ndarray:
        x = selected_xy.reshape(-1)
        x = np.concatenate([x, [1.0]])
        flat = self.coef @ x
        return flat.reshape(-1, 2)


def fit_geometry_proxy(
    train_records_xy: list[np.ndarray],
    selected_indices: list[int],
    *,
    random_seed: int,
) -> GeometryProxyModel | None:
    """Fit ridge regression from selected XM2VTS points to the remaining 0..67 points."""
    if len(selected_indices) >= 68:
        return None
    all_idx = list(range(68))
    target = [i for i in all_idx if i not in selected_indices]
    if not target:
        return None

    xs, ys = [], []
    for full76 in train_records_xy:
        full = full76[:68]
        xs.append(full[selected_indices].reshape(-1))
        ys.append(full[target].reshape(-1))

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


def mean_prediction_error(
    model: GeometryProxyModel,
    eval_records_xy: list[np.ndarray],
) -> float:
    errors = []
    sel = model.selected_indices
    tgt = model.target_indices
    for full76 in eval_records_xy:
        full = full76[:68]
        pred = model.predict(full[sel])
        truth = full[tgt]
        errors.append(np.linalg.norm(pred - truth, axis=1).mean())
    return float(np.mean(errors)) if errors else float("nan")