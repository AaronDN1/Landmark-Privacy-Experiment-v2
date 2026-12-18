"""Deterministic per-person image roles (gallery vs probe)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

from landmark_privacy.muct.loader import FaceRecord


def _hash_pick(seed: int, key: str, items: list[str]) -> str:
    if not items:
        raise ValueError("empty item list")
    scored = []
    for it in items:
        h = hashlib.md5(f"{seed}:{key}:{it}".encode()).hexdigest()
        scored.append((h, it))
    scored.sort()
    return scored[0][1]


@dataclass
class PersonMediaPlan:
    person_id: str
    gallery_name: str
    probe_names: list[str]


def build_media_plans(
    records_by_person: dict[str, list[FaceRecord]],
    *,
    random_seed: int,
    min_probe_images: int = 1,
) -> dict[str, PersonMediaPlan]:
    plans: dict[str, PersonMediaPlan] = {}
    for pid, recs in records_by_person.items():
        names = sorted(r.name for r in recs)
        if len(names) < 1 + min_probe_images:
            continue
        gallery = _hash_pick(random_seed, f"gallery:{pid}", names)
        others = [n for n in names if n != gallery]
        plans[pid] = PersonMediaPlan(
            person_id=pid,
            gallery_name=gallery,
            probe_names=others,
        )
    return plans


def gallery_landmarks_by_person(
    plans: dict[str, PersonMediaPlan],
    records: dict[str, FaceRecord],
    indices: list[int],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for pid, plan in plans.items():
        rec = records[plan.gallery_name]
        pts, mask = rec.selected_landmarks(indices)
        if not np.all(mask):
            continue
        out[pid] = pts
    return out


def gallery_image_names_by_person(plans: dict[str, PersonMediaPlan]) -> dict[str, str]:
    return {pid: plan.gallery_name for pid, plan in plans.items()}