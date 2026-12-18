"""Person-level train/dev/eval splits."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PersonSplit:
    random_seed: int
    dev_persons: frozenset[str]
    eval_persons: frozenset[str]
    dev_fraction: float

    def group_for(self, person_id: str) -> str:
        return "dev" if person_id in self.dev_persons else "eval"


def split_persons(
    person_ids: list[str],
    *,
    dev_fraction: float = 0.3,
    random_seed: int = 42,
) -> PersonSplit:
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1")

    def sort_key(pid: str) -> tuple:
        h = hashlib.md5(f"{random_seed}:{pid}".encode()).hexdigest()
        return (h, pid)

    ordered = sorted(person_ids, key=sort_key)
    n_dev = max(1, int(round(len(ordered) * dev_fraction)))
    n_dev = min(n_dev, len(ordered) - 1) if len(ordered) > 1 else n_dev
    dev = frozenset(ordered[:n_dev])
    ev = frozenset(ordered[n_dev:])
    return PersonSplit(
        random_seed=random_seed,
        dev_persons=dev,
        eval_persons=ev,
        dev_fraction=dev_fraction,
    )


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval; never collapses to 0–0 when n > 0 and successes == 0."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = successes / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    margin = z * np.sqrt((phat * (1 - phat) + z**2 / (4 * n)) / n) / denom
    lo = float(max(0.0, centre - margin))
    hi = float(min(1.0, centre + margin))
    if successes == 0 and hi <= lo:
        hi = min(1.0, 3.0 / n)
    return (lo, hi)


def random_baseline_rates(gallery_size: int) -> tuple[float, float]:
    if gallery_size <= 0:
        return (float("nan"), float("nan"))
    rank1 = 1.0 / gallery_size
    top5 = min(5, gallery_size) / gallery_size
    return (rank1, top5)