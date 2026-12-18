"""Run landmark identification experiments across scenarios and landmark counts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from landmark_privacy.experiment.confident import (
    best_gallery_match,
    decide_confident,
    tune_threshold,
)
from landmark_privacy.experiment.gallery import build_media_plans, gallery_landmarks_by_person
from landmark_privacy.experiment.geometry_proxy import (
    fit_geometry_proxy,
    mean_prediction_error,
)
from landmark_privacy.experiment.matching import CompareMethod
from landmark_privacy.experiment.ranking import rank_gallery
from landmark_privacy.experiment.splits import PersonSplit, split_persons, wilson_interval
from landmark_privacy.muct.landmark_order import (
    AUTOMATIC_LANDMARK_COUNTS,
    NESTED_LANDMARK_ORDER,
    indices_for_count,
    prefix_counts_up_to,
)
from landmark_privacy.muct.loader import FaceRecord, MuctDataset


@dataclass
class ExperimentSettings:
    dataset_root: str
    random_seed: int = 42
    dev_fraction: float = 0.3
    landmark_counts: list[int] = field(default_factory=lambda: list(AUTOMATIC_LANDMARK_COUNTS))
    privacy_max_fpr: float = 0.05
    perturbation_sigma: float = 0.0  # simulated coord noise for sensitivity (exact-photo scenario)
    include_absent_gallery_tests: bool = True
    progress_every: int = 5


@dataclass
class TrialRow:
    scenario: str
    subset_points: int
    configured_points: int
    person_id: str
    split: str
    reference_image: str
    gallery_size: int
    method: str
    true_rank: int
    rank1: bool
    top5: bool
    tied_at_rank: int
    confident_claim: bool
    confident_correct: bool
    absent_from_gallery: bool
    point_ids: str


def _records_dict(records: list[FaceRecord]) -> dict[str, FaceRecord]:
    return {r.name: r for r in records}


def _combine_landmarks(
    records: dict[str, FaceRecord], names: list[str], indices: list[int]
) -> np.ndarray:
    pts = []
    for n in names:
        p, m = records[n].selected_landmarks(indices)
        if not np.all(m):
            raise ValueError(f"invalid landmarks in {n}")
        pts.append(p)
    return np.mean(np.stack(pts, axis=0), axis=0)


def _pick_method_on_dev(
    ds: MuctDataset,
    split: PersonSplit,
    plans: dict,
    records: dict[str, FaceRecord],
    indices: list[int],
) -> CompareMethod:
    counts: dict[CompareMethod, int] = {m: 0 for m in CompareMethod}
    trials = 0
    dev_persons = [p for p in plans if split.group_for(p) == "dev"]
    gallery = gallery_landmarks_by_person(plans, records, indices)

    for pid in dev_persons[: min(40, len(dev_persons))]:
        plan = plans[pid]
        if pid not in gallery:
            continue
        probe_name = plan.probe_names[0]
        q, m = records[probe_name].selected_landmarks(indices)
        if not np.all(m):
            continue
        trials += 1
        for method in CompareMethod:
            res = rank_gallery(q, gallery, m, method, indices, pid)
            if res.rank1_correct:
                counts[method] += 1
    if trials == 0:
        return CompareMethod.PROCRUSTES_ALIGNED
    return max(counts.keys(), key=lambda k: counts[k])


class ExperimentRunner:
    def __init__(self, settings: ExperimentSettings):
        self.settings = settings
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True

    def run(
        self,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
        t0 = time.time()
        s = self.settings
        ds = MuctDataset.load(s.dataset_root, include_mirrors=False, cameras=("a", "d", "e"))
        records = _records_dict(ds.records)
        by_person: dict[str, list[FaceRecord]] = {p: ds.images_for_person(p) for p in ds.persons()}

        plans = build_media_plans(by_person, random_seed=s.random_seed, min_probe_images=1)
        split = split_persons(list(plans.keys()), dev_fraction=s.dev_fraction, random_seed=s.random_seed)

        trials: list[TrialRow] = []
        summary_rows: list[dict] = []
        geometry_rows: list[dict] = []

        max_configured = max(s.landmark_counts)
        attack_sizes = sorted({n for c in s.landmark_counts for n in prefix_counts_up_to(c)})
        total_steps = len(s.landmark_counts) + len(attack_sizes)
        step = 0

        method_cache: dict[int, CompareMethod] = {}
        threshold_cache: dict[tuple[int, str, str], float] = {}
        gallery_cache: dict[tuple[int, ...], dict[str, np.ndarray]] = {}

        def get_gallery(sub_indices: list[int]) -> dict[str, np.ndarray]:
            key = tuple(sub_indices)
            if key not in gallery_cache:
                gallery_cache[key] = gallery_landmarks_by_person(plans, records, sub_indices)
            return gallery_cache[key]

        for configured in s.landmark_counts:
            if self.cancelled:
                break
            indices = indices_for_count(configured)

            # Geometry proxy fit on dev persons (full 68 coords), eval error on held-out
            if configured < 68:
                dev_xy = [
                    records[plans[p].gallery_name].landmarks_xy
                    for p in plans
                    if split.group_for(p) == "dev" and p in plans
                ]
                eval_xy = [
                    records[plans[p].gallery_name].landmarks_xy
                    for p in plans
                    if split.group_for(p) == "eval" and p in plans
                ]
                model = fit_geometry_proxy(dev_xy, indices, random_seed=s.random_seed)
                if model is not None:
                    err = mean_prediction_error(model, eval_xy)
                    geometry_rows.append(
                        {
                            "configured_points": configured,
                            "selected_point_ids": " ".join(map(str, indices)),
                            "num_remaining_points": len(model.target_indices),
                            "mean_norm_error_px_eval": err,
                            "random_seed": s.random_seed,
                        }
                    )
            else:
                geometry_rows.append(
                    {
                        "configured_points": 68,
                        "selected_point_ids": " ".join(map(str, range(68))),
                        "num_remaining_points": 0,
                        "mean_norm_error_px_eval": float("nan"),
                        "note": "No remaining XM2VTS points to estimate at 68.",
                        "random_seed": s.random_seed,
                    }
                )
            step += 1
            if on_progress:
                on_progress(f"Geometry proxy at {configured} points", step / max(1, total_steps))

        for subset_n in attack_sizes:
            if self.cancelled:
                break
            sub_indices = indices_for_count(subset_n)
            if subset_n not in method_cache:
                method_cache[subset_n] = _pick_method_on_dev(ds, split, plans, records, sub_indices)
            method = method_cache[subset_n]
            mask = np.ones(len(sub_indices), dtype=bool)
            gallery = get_gallery(sub_indices)
            eligible_eval = [
                p
                for p in plans
                if split.group_for(p) == "eval" and p in gallery and len(plans[p].probe_names) >= 1
            ]

            for pid in eligible_eval:
                if self.cancelled:
                    break
                plan = plans[pid]
                ref_name = plan.probe_names[0]
                q, mvalid = records[ref_name].selected_landmarks(sub_indices)
                if not np.all(mvalid):
                    continue
                gal = dict(gallery)
                if pid not in gal:
                    continue
                res = rank_gallery(q, gal, mask, method, sub_indices, pid)
                trials.append(
                    TrialRow(
                        scenario="different_photo",
                        subset_points=subset_n,
                        configured_points=max_configured,
                        person_id=pid,
                        split="eval",
                        reference_image=ref_name,
                        gallery_size=len(gal),
                        method=method.value,
                        true_rank=res.true_rank,
                        rank1=res.rank1_correct,
                        top5=res.top5_correct,
                        tied_at_rank=res.tied_at_true_rank,
                        confident_claim=False,
                        confident_correct=False,
                        absent_from_gallery=False,
                        point_ids=" ".join(map(str, sub_indices)),
                    )
                )

            for pid in eligible_eval:
                if self.cancelled:
                    break
                ref_name = plans[pid].gallery_name
                q, mvalid = records[ref_name].selected_landmarks(sub_indices)
                if not np.all(mvalid):
                    continue
                if s.perturbation_sigma > 0:
                    q = q + np.random.default_rng(s.random_seed + hash(ref_name)).normal(
                        0, s.perturbation_sigma, q.shape
                    )
                gal = dict(gallery)
                res = rank_gallery(q, gal, mask, method, sub_indices, pid)
                trials.append(
                    TrialRow(
                        scenario="exact_photo",
                        subset_points=subset_n,
                        configured_points=max_configured,
                        person_id=pid,
                        split="eval",
                        reference_image=ref_name,
                        gallery_size=len(gal),
                        method=method.value,
                        true_rank=res.true_rank,
                        rank1=res.rank1_correct,
                        top5=res.top5_correct,
                        tied_at_rank=res.tied_at_true_rank,
                        confident_claim=False,
                        confident_correct=False,
                        absent_from_gallery=False,
                        point_ids=" ".join(map(str, sub_indices)),
                    )
                )

            for scenario in ("different_photo", "exact_photo"):
                key = (subset_n, scenario, method.value)
                if key not in threshold_cache:
                    dev_correct, dev_wrong = [], []
                    for pid in plans:
                        if split.group_for(pid) != "dev" or pid not in gallery:
                            continue
                        plan = plans[pid]
                        if scenario == "different_photo":
                            if not plan.probe_names:
                                continue
                            ref_name = plan.probe_names[0]
                        else:
                            ref_name = plan.gallery_name
                        q, mv = records[ref_name].selected_landmarks(sub_indices)
                        if not np.all(mv):
                            continue
                        claimed, score = best_gallery_match(q, gallery, mask, method, sub_indices)
                        if claimed == pid:
                            dev_correct.append(score)
                        else:
                            dev_wrong.append(score)
                    threshold_cache[key] = tune_threshold(
                        dev_correct, dev_wrong, s.privacy_max_fpr
                    )

                for pid in eligible_eval:
                    plan = plans[pid]
                    ref_name = (
                        plan.probe_names[0]
                        if scenario == "different_photo"
                        else plan.gallery_name
                    )
                    q, mv = records[ref_name].selected_landmarks(sub_indices)
                    if not np.all(mv):
                        continue
                    claimed, score = best_gallery_match(q, gallery, mask, method, sub_indices)
                    thr = threshold_cache[key]
                    dec = decide_confident(score, thr, claimed)
                    trials.append(
                        TrialRow(
                            scenario=f"{scenario}_confident",
                            subset_points=subset_n,
                            configured_points=max_configured,
                            person_id=pid,
                            split="eval",
                            reference_image=ref_name,
                            gallery_size=len(gallery),
                            method=method.value,
                            true_rank=-1,
                            rank1=False,
                            top5=False,
                            tied_at_rank=0,
                            confident_claim=dec.claimed_person is not None,
                            confident_correct=dec.claimed_person == pid,
                            absent_from_gallery=False,
                            point_ids=" ".join(map(str, sub_indices)),
                        )
                    )

            if s.include_absent_gallery_tests:
                for pid in eligible_eval[: min(25, len(eligible_eval))]:
                    probe = plans[pid].probe_names[0]
                    q, mv = records[probe].selected_landmarks(sub_indices)
                    if not np.all(mv):
                        continue
                    gal = {k: v for k, v in gallery.items() if k != pid}
                    claimed, score = best_gallery_match(q, gal, mask, method, sub_indices)
                    key = (subset_n, "different_photo", method.value)
                    thr = threshold_cache.get(key, score)
                    dec = decide_confident(score, thr, claimed)
                    trials.append(
                        TrialRow(
                            scenario="absent_from_gallery",
                            subset_points=subset_n,
                            configured_points=max_configured,
                            person_id=pid,
                            split="eval",
                            reference_image=probe,
                            gallery_size=len(gal),
                            method=method.value,
                            true_rank=-1,
                            rank1=False,
                            top5=False,
                            tied_at_rank=0,
                            confident_claim=dec.claimed_person is not None,
                            confident_correct=False,
                            absent_from_gallery=True,
                            point_ids=" ".join(map(str, sub_indices)),
                        )
                    )

            step += 1
            if on_progress:
                on_progress(
                    f"Attack evaluation at {subset_n} points ({method.value})",
                    step / max(1, total_steps),
                )

        for configured in s.landmark_counts:
            if self.cancelled:
                break
            sub_indices = indices_for_count(configured)
            if configured not in method_cache:
                method_cache[configured] = _pick_method_on_dev(
                    ds, split, plans, records, sub_indices
                )
            method = method_cache[configured]
            mask = np.ones(len(sub_indices), dtype=bool)
            gallery = get_gallery(sub_indices)
            multi_eligible = [
                p
                for p in plans
                if split.group_for(p) == "eval"
                and p in gallery
                and len(plans[p].probe_names) >= 2
            ]
            for pid in multi_eligible:
                if self.cancelled:
                    break
                plan = plans[pid]
                refs = plan.probe_names[:2]
                try:
                    q = _combine_landmarks(records, refs, sub_indices)
                except ValueError:
                    continue
                res = rank_gallery(q, gallery, mask, method, sub_indices, pid)
                trials.append(
                    TrialRow(
                        scenario="multiple_exposures",
                        subset_points=configured,
                        configured_points=configured,
                        person_id=pid,
                        split="eval",
                        reference_image="|".join(refs),
                        gallery_size=len(gallery),
                        method=method.value,
                        true_rank=res.true_rank,
                        rank1=res.rank1_correct,
                        top5=res.top5_correct,
                        tied_at_rank=res.tied_at_true_rank,
                        confident_claim=False,
                        confident_correct=False,
                        absent_from_gallery=False,
                        point_ids=" ".join(map(str, sub_indices)),
                    )
                )

        trials_df = pd.DataFrame([asdict(t) for t in trials])

        for scenario in trials_df["scenario"].unique() if len(trials_df) else []:
            point_axis = (
                list(s.landmark_counts)
                if scenario == "multiple_exposures"
                else attack_sizes
            )
            for pts in point_axis:
                if scenario == "multiple_exposures":
                    mask_df = (
                        (trials_df["scenario"] == scenario)
                        & (trials_df["subset_points"] == pts)
                        & (trials_df["configured_points"] == pts)
                    )
                else:
                    mask_df = (
                        (trials_df["scenario"] == scenario)
                        & (trials_df["subset_points"] == pts)
                        & (trials_df["configured_points"] == max_configured)
                    )
                subdf = trials_df[mask_df & (trials_df["split"] == "eval")]
                if subdf.empty:
                    continue
                configured = pts
                if "confident" in scenario:
                    claimed = subdf[subdf["confident_claim"]]
                    n_claim = len(claimed)
                    n_correct = int(claimed["confident_correct"].sum())
                    summary_rows.append(
                        {
                            "scenario": scenario,
                            "configured_points": configured,
                            "subset_points": configured,
                            "method": subdf["method"].iloc[0],
                            "n_people_tested": subdf["person_id"].nunique(),
                            "n_trials": len(subdf),
                            "rank1_rate": float("nan"),
                            "top5_rate": float("nan"),
                            "claim_rate": n_claim / len(subdf),
                            "claim_precision": n_correct / n_claim if n_claim else float("nan"),
                            "wilson_rank1_lo": float("nan"),
                            "wilson_rank1_hi": float("nan"),
                            "gallery_size": int(subdf["gallery_size"].iloc[0]),
                            "random_seed": s.random_seed,
                            "point_ids": subdf["point_ids"].iloc[0],
                        }
                    )
                elif scenario == "absent_from_gallery":
                    false_claim = subdf["confident_claim"].mean()
                    summary_rows.append(
                        {
                            "scenario": scenario,
                            "configured_points": configured,
                            "subset_points": configured,
                            "method": subdf["method"].iloc[0],
                            "n_people_tested": subdf["person_id"].nunique(),
                            "n_trials": len(subdf),
                            "rank1_rate": float("nan"),
                            "top5_rate": float("nan"),
                            "claim_rate": false_claim,
                            "claim_precision": float("nan"),
                            "wilson_rank1_lo": float("nan"),
                            "wilson_rank1_hi": float("nan"),
                            "gallery_size": int(subdf["gallery_size"].iloc[0]),
                            "random_seed": s.random_seed,
                            "point_ids": subdf["point_ids"].iloc[0],
                        }
                    )
                else:
                    n = len(subdf)
                    r1 = int(subdf["rank1"].sum())
                    t5 = int(subdf["top5"].sum())
                    lo, hi = wilson_interval(r1, n)
                    summary_rows.append(
                        {
                            "scenario": scenario,
                            "configured_points": configured,
                            "subset_points": configured,
                            "method": subdf["method"].iloc[0],
                            "n_people_tested": subdf["person_id"].nunique(),
                            "n_trials": n,
                            "rank1_rate": r1 / n,
                            "top5_rate": t5 / n,
                            "claim_rate": float("nan"),
                            "claim_precision": float("nan"),
                            "wilson_rank1_lo": lo,
                            "wilson_rank1_hi": hi,
                            "gallery_size": int(subdf["gallery_size"].iloc[0]),
                            "random_seed": s.random_seed,
                            "point_ids": subdf["point_ids"].iloc[0],
                        }
                    )

        summary_df = pd.DataFrame(summary_rows)
        geom_df = pd.DataFrame(geometry_rows)
        meta = {
            "random_seed": s.random_seed,
            "num_persons_total": len(plans),
            "num_persons_dev": len(split.dev_persons & set(plans.keys())),
            "num_persons_eval": len(split.eval_persons & set(plans.keys())),
            "num_images_used": len(ds.records),
            "landmark_counts": s.landmark_counts,
            "elapsed_sec": time.time() - t0,
            "nested_order": NESTED_LANDMARK_ORDER,
            "multi_exposure_eligible_eval": len(
                [
                    p
                    for p in plans
                    if split.group_for(p) == "eval"
                    and len(plans[p].probe_names) >= 2
                ]
            ),
        }
        return trials_df, summary_df, geom_df, meta

    @staticmethod
    def export_results(
        out_dir: str,
        trials: pd.DataFrame,
        summary: pd.DataFrame,
        geometry: pd.DataFrame,
        settings: ExperimentSettings,
        meta: dict,
    ) -> dict[str, str]:
        os.makedirs(out_dir, exist_ok=True)
        paths = {
            "trials": os.path.join(out_dir, "trials.csv"),
            "summary": os.path.join(out_dir, "summary.csv"),
            "settings": os.path.join(out_dir, "settings.json"),
            "geometry": os.path.join(out_dir, "geometry_proxy.csv"),
        }
        trials.to_csv(paths["trials"], index=False)
        summary.to_csv(paths["summary"], index=False)
        geometry.to_csv(paths["geometry"], index=False)
        with open(paths["settings"], "w", encoding="utf-8") as f:
            json.dump(
                {
                    "settings": asdict(settings),
                    "meta": meta,
                },
                f,
                indent=2,
            )
        return paths