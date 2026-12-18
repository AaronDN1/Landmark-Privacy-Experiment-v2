"""Run landmark identification experiments across scenarios and landmark counts."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np
import pandas as pd

from landmark_privacy.experiment.confident import (
    ThresholdTuneResult,
    best_gallery_match,
    decide_confident,
    tune_threshold,
    tune_threshold_absent,
)
from landmark_privacy.experiment.export_io import write_rankings_jsonl_gz
from landmark_privacy.experiment.gallery import (
    build_media_plans,
    gallery_image_names_by_person,
    gallery_landmarks_by_person,
)
from landmark_privacy.experiment.geometry_proxy import fit_geometry_proxy, mean_prediction_error
from landmark_privacy.experiment.matching import CompareMethod
from landmark_privacy.experiment.provenance import build_info
from landmark_privacy.experiment.ranking import RankResult, rank_gallery
from landmark_privacy.experiment.splits import PersonSplit, random_baseline_rates, split_persons, wilson_interval
from landmark_privacy.muct.landmark_order import (
    AUTOMATIC_LANDMARK_COUNTS,
    NESTED_LANDMARK_ORDER,
    indices_for_count,
    prefix_counts_up_to,
)
from landmark_privacy.muct.loader import FaceRecord, MuctDataset


class ExperimentMode(str, Enum):
    SINGLE_REFERENCE = "single_reference"
    COHORT = "cohort"


@dataclass
class ExperimentSettings:
    dataset_root: str
    random_seed: int = 42
    dev_fraction: float = 0.3
    landmark_counts: list[int] = field(default_factory=lambda: list(AUTOMATIC_LANDMARK_COUNTS))
    privacy_max_fpr: float = 0.05
    perturbation_sigma: float = 0.0
    include_absent_gallery_tests: bool = True
    mode: ExperimentMode = ExperimentMode.COHORT
    single_reference_image: str | None = None
    criteria_rank1_max: float = 0.05
    criteria_top5_max: float = 0.20
    criteria_include_exact_photo: bool = False
    exact_photo_requires_same_image: bool = True
    auto_export_dir: str | None = None


@dataclass
class TrialRow:
    trial_id: str
    scenario: str
    subset_points: int
    disclosed_points: int
    person_id: str
    split: str
    reference_image: str
    gallery_size: int
    method: str
    attack_label: str
    true_rank: int
    rank1: bool
    top5: bool
    tied_at_rank: int
    confident_claim: bool
    confident_correct: bool
    claims_enabled: bool
    threshold_feasible: bool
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
    split: PersonSplit,
    plans: dict,
    records: dict[str, FaceRecord],
    indices: list[int],
    gallery: dict[str, np.ndarray],
    gallery_imgs: dict[str, str],
) -> CompareMethod:
    counts: dict[CompareMethod, int] = {m: 0 for m in CompareMethod}
    trials = 0
    dev_persons = [p for p in plans if split.group_for(p) == "dev"]
    for pid in dev_persons:
        plan = plans[pid]
        if pid not in gallery or not plan.probe_names:
            continue
        probe_name = plan.probe_names[0]
        q, m = records[probe_name].selected_landmarks(indices)
        if not np.all(m):
            continue
        trials += 1
        for method in CompareMethod:
            res = rank_gallery(
                q, gallery, m, method, indices, pid, gallery_imgs
            )
            if res.rank1_correct:
                counts[method] += 1
    if trials == 0:
        return CompareMethod.PROCRUSTES_ALIGNED
    return max(counts.keys(), key=lambda k: counts[k])


def _ranking_record(
    res: RankResult,
    meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        **meta,
        "true_person": res.true_person,
        "true_rank": res.true_rank,
        "ranking": [
            {
                "person_id": p,
                "distance": float(res.scores[res.gallery_persons.index(p)]),
                "gallery_image": res.gallery_image_by_person.get(p, ""),
            }
            for p in res.ranking
        ],
    }


def _eval_subjects(settings: ExperimentSettings, split: PersonSplit, plans: dict, records: dict) -> list[str]:
    if settings.mode == ExperimentMode.SINGLE_REFERENCE:
        if not settings.single_reference_image:
            raise ValueError("Single-reference mode requires a selected reference image.")
        rec = records[settings.single_reference_image]
        return [rec.person_id]
    return [p for p in plans if split.group_for(p) == "eval"]


def _reference_for_scenario(
    settings: ExperimentSettings,
    plan,
    scenario: str,
    records: dict[str, FaceRecord],
) -> str | None:
    if settings.mode == ExperimentMode.SINGLE_REFERENCE:
        selected = settings.single_reference_image
        assert selected is not None
        if scenario == "different_photo":
            if selected != plan.gallery_name:
                return selected
            return plan.probe_names[0] if plan.probe_names else None
        if scenario in ("exact_photo", "exact_photo_idealized"):
            return selected
        if scenario == "multiple_exposures":
            probes = [n for n in plan.probe_names if n != plan.gallery_name]
            if selected in probes:
                other = probes[0] if probes[0] != selected else (probes[1] if len(probes) > 1 else None)
            else:
                other = probes[0] if probes else None
            if other and selected:
                return f"{selected}|{other}"
            return None
        if scenario == "absent_from_gallery":
            return selected if selected != plan.gallery_name else (plan.probe_names[0] if plan.probe_names else None)
        return selected
    if scenario == "different_photo":
        return plan.probe_names[0] if plan.probe_names else None
    if scenario == "exact_photo":
        return plan.gallery_name
    if scenario == "multiple_exposures" and len(plan.probe_names) >= 2:
        return f"{plan.probe_names[0]}|{plan.probe_names[1]}"
    if scenario == "absent_from_gallery":
        return plan.probe_names[0] if plan.probe_names else None
    return None


class ExperimentRunner:
    def __init__(self, settings: ExperimentSettings):
        self.settings = settings
        self.cancelled = False
        self._rankings: list[dict[str, Any]] = []

    def cancel(self) -> None:
        self.cancelled = True

    def run(
        self,
        on_progress: Callable[[str, float], None] | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
        t0 = time.time()
        s = self.settings
        self._rankings = []
        ds = MuctDataset.load(s.dataset_root, include_mirrors=False, cameras=("a", "d", "e"))
        records = _records_dict(ds.records)
        by_person = {p: ds.images_for_person(p) for p in ds.persons()}
        plans = build_media_plans(by_person, random_seed=s.random_seed, min_probe_images=1)
        split = split_persons(list(plans.keys()), dev_fraction=s.dev_fraction, random_seed=s.random_seed)

        trials: list[TrialRow] = []
        summary_rows: list[dict] = []
        geometry_rows: list[dict] = []
        decision_rows: list[dict] = []

        gallery_cache: dict[tuple[int, ...], dict[str, np.ndarray]] = {}
        method_cache: dict[int, CompareMethod] = {}
        present_tune: dict[tuple[int, str, str], ThresholdTuneResult] = {}
        absent_tune: dict[tuple[int, str], ThresholdTuneResult] = {}
        rank_cache: dict[tuple, RankResult] = {}
        ranking_written: set[tuple] = set()

        def get_gallery(sub_indices: list[int]) -> dict[str, np.ndarray]:
            key = tuple(sub_indices)
            if key not in gallery_cache:
                gallery_cache[key] = gallery_landmarks_by_person(plans, records, sub_indices)
            return gallery_cache[key]

        gallery_imgs = gallery_image_names_by_person(plans)
        gallery_persons = set(plans.keys())
        shared_gallery_dev_eval = len(split.dev_persons & gallery_persons), len(
            split.eval_persons & gallery_persons
        )

        total_steps = sum(len(prefix_counts_up_to(c)) + 1 + c // 20 for c in s.landmark_counts)
        step = 0

        for disclosed in s.landmark_counts:
            if self.cancelled:
                break
            disclosed_indices = indices_for_count(disclosed)
            attack_sizes = sorted(set(prefix_counts_up_to(disclosed)) | {disclosed})

            if disclosed < 68:
                dev_xy = [
                    records[plans[p].gallery_name].landmarks_xy
                    for p in plans
                    if split.group_for(p) == "dev"
                ]
                eval_xy = [
                    records[plans[p].gallery_name].landmarks_xy
                    for p in plans
                    if split.group_for(p) == "eval"
                ]
                model = fit_geometry_proxy(dev_xy, disclosed_indices, random_seed=s.random_seed)
                if model is not None:
                    geometry_rows.append(
                        {
                            "disclosed_points": disclosed,
                            "selected_point_ids": " ".join(map(str, disclosed_indices)),
                            "num_remaining_points": len(model.target_indices),
                            "mean_norm_error_px_eval": mean_prediction_error(model, eval_xy),
                            "note": "Landmark completion proxy — not face-image generator performance.",
                            "random_seed": s.random_seed,
                        }
                    )
            else:
                geometry_rows.append(
                    {
                        "disclosed_points": 68,
                        "selected_point_ids": " ".join(map(str, disclosed_indices)),
                        "num_remaining_points": 0,
                        "mean_norm_error_px_eval": float("nan"),
                        "note": "No remaining XM2VTS points to estimate at 68 (MUCT has no ear landmarks).",
                        "random_seed": s.random_seed,
                    }
                )

            for subset_n in attack_sizes:
                if self.cancelled:
                    break
                sub_indices = indices_for_count(subset_n)
                if subset_n not in method_cache:
                    gallery = get_gallery(sub_indices)
                    method_cache[subset_n] = _pick_method_on_dev(
                        split, plans, records, sub_indices, gallery, gallery_imgs
                    )
                method = method_cache[subset_n]
                mask = np.ones(len(sub_indices), dtype=bool)
                gallery = get_gallery(sub_indices)

                label = (
                    f"subset_{subset_n}of{disclosed}"
                    if subset_n < disclosed
                    else f"full_disclosed_{disclosed}"
                )
                subjects = [p for p in _eval_subjects(s, split, plans, records) if p in gallery]

                key_present = (subset_n, "different_photo", method.value)
                if key_present not in present_tune:
                    dev_ok, dev_bad = [], []
                    for dpid in plans:
                        if split.group_for(dpid) != "dev" or dpid not in gallery:
                            continue
                        dplan = plans[dpid]
                        if not dplan.probe_names:
                            continue
                        refn = dplan.probe_names[0]
                        qd, md = records[refn].selected_landmarks(sub_indices)
                        if not np.all(md):
                            continue
                        claimed, score = best_gallery_match(qd, gallery, mask, method, sub_indices)
                        (dev_ok if claimed == dpid else dev_bad).append(score)
                    present_tune[key_present] = tune_threshold(dev_ok, dev_bad, s.privacy_max_fpr)

                for pid in subjects:
                    if pid not in gallery:
                        continue
                    plan = plans[pid]
                    person_split = split.group_for(pid)

                    for scenario in ("different_photo", "exact_photo"):
                        ref = _reference_for_scenario(s, plan, scenario, records)
                        if not ref:
                            continue
                        if scenario == "different_photo" and ref == plan.gallery_name:
                            continue
                        q, mv = records[ref].selected_landmarks(sub_indices)
                        if not np.all(mv):
                            continue
                        if s.perturbation_sigma > 0 and scenario == "exact_photo":
                            q = q + np.random.default_rng(s.random_seed + hash(ref)).normal(
                                0, s.perturbation_sigma, q.shape
                            )
                        gal = dict(gallery)
                        attack_scenario = scenario
                        if scenario == "exact_photo":
                            attack_scenario = "exact_photo_idealized_annotation_reuse"
                            gal[pid] = q.copy()
                        cache_key = (subset_n, attack_scenario, pid, ref, method.value)
                        res = rank_cache.get(cache_key)
                        if res is None:
                            res = rank_gallery(q, gal, mask, method, sub_indices, pid, gallery_imgs)
                            rank_cache[cache_key] = res
                        tid = str(uuid.uuid4())
                        if cache_key not in ranking_written:
                            ranking_written.add(cache_key)
                            self._rankings.append(
                                _ranking_record(
                                    res,
                                    {
                                        "trial_id": tid,
                                        "scenario": attack_scenario,
                                        "subset_points": subset_n,
                                        "disclosed_points": disclosed,
                                        "person_id": pid,
                                        "split": person_split,
                                        "reference_image": ref,
                                        "gallery_size": len(gal),
                                        "method": method.value,
                                        "attack_label": label,
                                        "point_ids": sub_indices,
                                    },
                                )
                            )
                        trials.append(
                            TrialRow(
                                trial_id=tid,
                                scenario=attack_scenario,
                                subset_points=subset_n,
                                disclosed_points=disclosed,
                                person_id=pid,
                                split=person_split,
                                reference_image=ref,
                                gallery_size=len(gal),
                                method=method.value,
                                attack_label=label,
                                true_rank=res.true_rank,
                                rank1=res.rank1_correct,
                                top5=res.top5_correct,
                                tied_at_rank=res.tied_at_true_rank,
                                confident_claim=False,
                                confident_correct=False,
                                claims_enabled=False,
                                threshold_feasible=True,
                                absent_from_gallery=False,
                                point_ids=" ".join(map(str, sub_indices)),
                            )
                        )

                    for scenario in ("different_photo", "exact_photo"):
                        tune_key = (subset_n, scenario, method.value)
                        if scenario == "exact_photo":
                            tune_key = key_present
                        tune = present_tune.get(tune_key, present_tune[key_present])
                        ref = _reference_for_scenario(s, plan, scenario, records)
                        if not ref:
                            continue
                        if "|" in ref:
                            try:
                                q = _combine_landmarks(records, ref.split("|"), sub_indices)
                            except ValueError:
                                continue
                        else:
                            q, mv = records[ref].selected_landmarks(sub_indices)
                            if not np.all(mv):
                                continue
                        gal = dict(gallery)
                        claimed, score = best_gallery_match(q, gal, mask, method, sub_indices)
                        dec = decide_confident(score, tune, claimed)
                        trials.append(
                            TrialRow(
                                trial_id=str(uuid.uuid4()),
                                scenario=f"{scenario}_confident_present",
                                subset_points=subset_n,
                                disclosed_points=disclosed,
                                person_id=pid,
                                split=person_split,
                                reference_image=ref,
                                gallery_size=len(gal),
                                method=method.value,
                                attack_label=label,
                                true_rank=-1,
                                rank1=False,
                                top5=False,
                                tied_at_rank=0,
                                confident_claim=dec.claimed_person is not None,
                                confident_correct=dec.claimed_person == pid,
                                claims_enabled=dec.claims_enabled,
                                threshold_feasible=tune.feasible,
                                absent_from_gallery=False,
                                point_ids=" ".join(map(str, sub_indices)),
                            )
                        )

                step += 1
                if on_progress:
                    on_progress(
                        f"Disclosed {disclosed}, attack {subset_n} pts ({method.value})",
                        step / max(1, total_steps),
                    )

            gallery_full = get_gallery(disclosed_indices)
            if disclosed not in method_cache:
                method_cache[disclosed] = _pick_method_on_dev(
                    split, plans, records, disclosed_indices, gallery_full, gallery_imgs
                )
            method = method_cache[disclosed]
            mask = np.ones(len(disclosed_indices), dtype=bool)
            subjects = _eval_subjects(s, split, plans, records)
            for pid in subjects:
                plan = plans[pid]
                if pid not in gallery_full or len(plan.probe_names) < 2:
                    continue
                if s.mode == ExperimentMode.SINGLE_REFERENCE:
                    sel = s.single_reference_image
                    probes = [n for n in plan.probe_names if n != plan.gallery_name]
                    if sel and len(probes) >= 1:
                        refs = [sel, probes[0]] if probes[0] != sel else probes[:2]
                    else:
                        continue
                else:
                    refs = plan.probe_names[:2]
                try:
                    q = _combine_landmarks(records, refs, disclosed_indices)
                except ValueError:
                    continue
                res = rank_gallery(
                    q, gallery_full, mask, method, disclosed_indices, pid, gallery_imgs
                )
                tid = str(uuid.uuid4())
                self._rankings.append(
                    _ranking_record(
                        res,
                        {
                            "trial_id": tid,
                            "scenario": "multiple_exposures",
                            "subset_points": disclosed,
                            "disclosed_points": disclosed,
                            "person_id": pid,
                            "split": split.group_for(pid),
                            "reference_image": "|".join(refs),
                            "gallery_size": len(gallery_full),
                            "method": method.value,
                            "attack_label": f"full_disclosed_{disclosed}",
                            "point_ids": disclosed_indices,
                        },
                    )
                )
                trials.append(
                    TrialRow(
                        trial_id=tid,
                        scenario="multiple_exposures",
                        subset_points=disclosed,
                        disclosed_points=disclosed,
                        person_id=pid,
                        split=split.group_for(pid),
                        reference_image="|".join(refs),
                        gallery_size=len(gallery_full),
                        method=method.value,
                        attack_label=f"full_disclosed_{disclosed}",
                        true_rank=res.true_rank,
                        rank1=res.rank1_correct,
                        top5=res.top5_correct,
                        tied_at_rank=res.tied_at_true_rank,
                        confident_claim=False,
                        confident_correct=False,
                        claims_enabled=False,
                        threshold_feasible=True,
                        absent_from_gallery=False,
                        point_ids=" ".join(map(str, disclosed_indices)),
                    )
                )

            if s.include_absent_gallery_tests:
                sub_indices = disclosed_indices
                method = method_cache.get(disclosed, CompareMethod.PROCRUSTES_ALIGNED)
                gallery = get_gallery(sub_indices)
                mask = np.ones(len(sub_indices), dtype=bool)
                key_a = (disclosed, method.value)
                if key_a not in absent_tune:
                    dev_absent_scores = []
                    for dpid in plans:
                        if split.group_for(dpid) != "dev" or dpid not in gallery:
                            continue
                        dplan = plans[dpid]
                        refn = dplan.probe_names[0] if dplan.probe_names else None
                        if not refn:
                            continue
                        qd, md = records[refn].selected_landmarks(sub_indices)
                        if not np.all(md):
                            continue
                        gal = {k: v for k, v in gallery.items() if k != dpid}
                        _, score = best_gallery_match(qd, gal, mask, method, sub_indices)
                        dev_absent_scores.append(score)
                    absent_tune[key_a] = (
                        tune_threshold_absent(dev_absent_scores, s.privacy_max_fpr)
                        if dev_absent_scores
                        else ThresholdTuneResult(None, False, None, None)
                    )

                absent_tune_res = absent_tune[key_a]
                eval_absent = [p for p in _eval_subjects(s, split, plans, records) if p in gallery]
                for pid in eval_absent:
                    plan = plans[pid]
                    ref = plan.probe_names[0] if plan.probe_names else None
                    if not ref:
                        continue
                    q, mv = records[ref].selected_landmarks(sub_indices)
                    if not np.all(mv):
                        continue
                    gal = {k: v for k, v in gallery.items() if k != pid}
                    claimed, score = best_gallery_match(q, gal, mask, method, sub_indices)
                    dec = decide_confident(score, absent_tune_res, claimed)
                    trials.append(
                        TrialRow(
                            trial_id=str(uuid.uuid4()),
                            scenario="absent_from_gallery_confident",
                            subset_points=disclosed,
                            disclosed_points=disclosed,
                            person_id=pid,
                            split=split.group_for(pid),
                            reference_image=ref,
                            gallery_size=len(gal),
                            method=method.value,
                            attack_label=f"full_disclosed_{disclosed}",
                            true_rank=-1,
                            rank1=False,
                            top5=False,
                            tied_at_rank=0,
                            confident_claim=dec.claimed_person is not None,
                            confident_correct=False,
                            claims_enabled=dec.claims_enabled,
                            threshold_feasible=absent_tune_res.feasible,
                            absent_from_gallery=True,
                            point_ids=" ".join(map(str, sub_indices)),
                        )
                    )

        trials_df = pd.DataFrame([asdict(t) for t in trials])
        geom_df = pd.DataFrame(geometry_rows)

        rank_scenarios = [
            "different_photo",
            "exact_photo_idealized_annotation_reuse",
            "multiple_exposures",
        ]
        for disclosed in s.landmark_counts:
            attack_sizes = sorted(set(prefix_counts_up_to(disclosed)) | {disclosed})
            for pts in attack_sizes:
                gsize = int(
                    trials_df.loc[trials_df["disclosed_points"] == disclosed, "gallery_size"].iloc[0]
                ) if len(trials_df) else 276
                r1_base, t5_base = random_baseline_rates(gsize)
                for scenario in rank_scenarios:
                    if scenario == "multiple_exposures" and pts != disclosed:
                        continue
                    subdf = trials_df[
                        (trials_df["scenario"] == scenario)
                        & (trials_df["disclosed_points"] == disclosed)
                        & (trials_df["subset_points"] == pts)
                    ]
                    if s.mode == ExperimentMode.COHORT:
                        subdf = subdf[subdf["split"] == "eval"]
                    if subdf.empty:
                        continue
                    n_people = subdf["person_id"].nunique()
                    n = len(subdf)
                    r1 = int(subdf["rank1"].sum())
                    t5 = int(subdf["top5"].sum())
                    lo, hi = wilson_interval(r1, n)
                    geom_err = geom_df.loc[geom_df["disclosed_points"] == disclosed, "mean_norm_error_px_eval"]
                    geom_val = float(geom_err.iloc[0]) if len(geom_err) else float("nan")
                    row = {
                        "scenario": scenario,
                        "disclosed_points": disclosed,
                        "subset_points": pts,
                        "method": subdf["method"].iloc[0],
                        "n_people_tested": n_people,
                        "n_trials": n,
                        "rank1_rate": r1 / n if n else float("nan"),
                        "top5_rate": t5 / n if n else float("nan"),
                        "wilson_rank1_lo": lo,
                        "wilson_rank1_hi": hi,
                        "random_baseline_rank1": r1_base,
                        "random_baseline_top5": t5_base,
                        "gallery_size": int(subdf["gallery_size"].iloc[0]),
                        "geometry_proxy_error_px": geom_val,
                        "random_seed": s.random_seed,
                        "point_ids": subdf["point_ids"].iloc[0],
                    }
                    summary_rows.append(row)

                conf_present = trials_df[
                    (trials_df["scenario"] == "different_photo_confident_present")
                    & (trials_df["disclosed_points"] == disclosed)
                    & (trials_df["subset_points"] == pts)
                    & (trials_df["split"] == "eval")
                ]
                if len(conf_present):
                    claimed = conf_present[conf_present["confident_claim"]]
                    n = len(conf_present)
                    summary_rows.append(
                        {
                            "scenario": "confident_present",
                            "disclosed_points": disclosed,
                            "subset_points": pts,
                            "method": conf_present["method"].iloc[0],
                            "n_people_tested": conf_present["person_id"].nunique(),
                            "n_trials": n,
                            "claim_rate": len(claimed) / n,
                            "correct_claim_rate": claimed["confident_correct"].mean() if len(claimed) else 0.0,
                            "claim_precision": claimed["confident_correct"].mean() if len(claimed) else float("nan"),
                            "false_claim_rate": 1.0 - claimed["confident_correct"].mean() if len(claimed) else float("nan"),
                            "threshold_feasible": bool(conf_present["threshold_feasible"].all()),
                            "gallery_size": int(conf_present["gallery_size"].iloc[0]),
                            "random_seed": s.random_seed,
                            "point_ids": conf_present["point_ids"].iloc[0],
                        }
                    )

            absent_df = trials_df[
                (trials_df["scenario"] == "absent_from_gallery_confident")
                & (trials_df["disclosed_points"] == disclosed)
                & (trials_df["split"] == "eval")
            ]
            if len(absent_df):
                summary_rows.append(
                    {
                        "scenario": "absent_from_gallery_confident",
                        "disclosed_points": disclosed,
                        "subset_points": disclosed,
                        "method": absent_df["method"].iloc[0],
                        "n_people_tested": absent_df["person_id"].nunique(),
                        "n_trials": len(absent_df),
                        "false_claim_rate": absent_df["confident_claim"].mean(),
                        "threshold_feasible": bool(absent_df["threshold_feasible"].iloc[0]),
                        "gallery_size": int(absent_df["gallery_size"].iloc[0]),
                        "random_seed": s.random_seed,
                        "point_ids": absent_df["point_ids"].iloc[0],
                    }
                )

        summary_df = pd.DataFrame(summary_rows)

        for disclosed in s.landmark_counts:
            primary = summary_df[
                (summary_df["disclosed_points"] == disclosed)
                & (summary_df["subset_points"] == disclosed)
                & (summary_df["scenario"] == "different_photo")
            ]
            if primary.empty:
                decision_rows.append(
                    {
                        "disclosed_points": disclosed,
                        "decision": "insufficient_evidence",
                        "reason": "No eval cohort trials for this count.",
                    }
                )
                continue
            row = primary.iloc[0]
            meets = (
                row.get("rank1_rate", 1) <= s.criteria_rank1_max
                and row.get("top5_rate", 1) <= s.criteria_top5_max
            )
            if s.criteria_include_exact_photo:
                ex = summary_df[
                    (summary_df["disclosed_points"] == disclosed)
                    & (summary_df["subset_points"] == disclosed)
                    & (summary_df["scenario"] == "exact_photo_idealized_annotation_reuse")
                ]
                if not ex.empty and ex.iloc[0].get("rank1_rate", 1) > 0:
                    meets = False
            if meets:
                decision = "meets_exploratory_criteria"
            else:
                decision = "fails_exploratory_criteria"
            decision_rows.append(
                {
                    "disclosed_points": disclosed,
                    "point_ids": row.get("point_ids", ""),
                    "rank1_rate": row.get("rank1_rate"),
                    "top5_rate": row.get("top5_rate"),
                    "wilson_rank1_lo": row.get("wilson_rank1_lo"),
                    "wilson_rank1_hi": row.get("wilson_rank1_hi"),
                    "geometry_proxy_error_px": row.get("geometry_proxy_error_px"),
                    "decision": decision,
                    "criteria_rank1_max": s.criteria_rank1_max,
                    "criteria_top5_max": s.criteria_top5_max,
                    "criteria_note": "Adjustable exploratory thresholds — not workplace safety standards.",
                }
            )

        decision_df = pd.DataFrame(decision_rows)
        info = build_info(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
        meta = {
            **info,
            "mode": s.mode.value,
            "single_reference_image": s.single_reference_image,
            "random_seed": s.random_seed,
            "num_persons_total": len(plans),
            "num_persons_dev": len(split.dev_persons & set(plans.keys())),
            "num_persons_eval": len(split.eval_persons & set(plans.keys())),
            "gallery_dev_identities": shared_gallery_dev_eval[0],
            "gallery_eval_identities": shared_gallery_dev_eval[1],
            "gallery_note": "One gallery image per identity; gallery includes both dev and eval people.",
            "num_images_used": len(ds.records),
            "landmark_counts": s.landmark_counts,
            "elapsed_sec": time.time() - t0,
            "nested_order": NESTED_LANDMARK_ORDER,
        }

        if s.auto_export_dir:
            self.export_results(
                s.auto_export_dir,
                trials_df,
                summary_df,
                geom_df,
                decision_df,
                s,
                meta,
            )

        return trials_df, summary_df, geom_df, decision_df, meta

    def export_results(
        self,
        out_dir: str,
        trials: pd.DataFrame,
        summary: pd.DataFrame,
        geometry: pd.DataFrame,
        decision: pd.DataFrame,
        settings: ExperimentSettings,
        meta: dict,
    ) -> dict[str, str]:
        os.makedirs(out_dir, exist_ok=True)
        paths = {
            "trials": os.path.join(out_dir, "trials_summary.csv"),
            "summary": os.path.join(out_dir, "summary.csv"),
            "decision": os.path.join(out_dir, "decision_table.csv"),
            "settings": os.path.join(out_dir, "settings.json"),
            "geometry": os.path.join(out_dir, "geometry_proxy.csv"),
            "rankings": os.path.join(out_dir, "rankings.jsonl.gz"),
        }
        trials.to_csv(paths["trials"], index=False)
        summary.to_csv(paths["summary"], index=False)
        geometry.to_csv(paths["geometry"], index=False)
        decision.to_csv(paths["decision"], index=False)
        write_rankings_jsonl_gz(paths["rankings"], self._rankings)
        with open(paths["settings"], "w", encoding="utf-8") as f:
            json.dump({"settings": asdict(settings), "meta": meta}, f, indent=2)
        return paths