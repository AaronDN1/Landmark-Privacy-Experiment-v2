"""Conservative exploratory decision rules (population cohort only)."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from landmark_privacy.muct.landmark_order import indices_for_count, prefix_counts_up_to


@dataclass
class DecisionSettings:
    criteria_rank1_max: float
    criteria_top5_max: float
    conservative_includes_exact: bool = True
    geometry_error_max_normalized: float | None = None
    min_eval_people: int = 20


def _wilson_hi(successes: int, n: int) -> float:
    if n == 0:
        return float("nan")
    from landmark_privacy.experiment.splits import wilson_interval

    return wilson_interval(successes, n)[1]


def build_decision_table(
    summary: pd.DataFrame,
    geometry: pd.DataFrame,
    disclosed_counts: list[int],
    *,
    mode: str,
    settings: DecisionSettings,
) -> pd.DataFrame:
    rows: list[dict] = []

    if mode == "single_reference":
        for disclosed in disclosed_counts:
            rows.append(
                {
                    "disclosed_points": disclosed,
                    "point_ids": " ".join(map(str, indices_for_count(disclosed))),
                    "decision": "diagnostic_only",
                    "population_pass": bool(False),
                    "reason": "Single-reference run is diagnostic only (not population-level).",
                }
            )
        return pd.DataFrame(rows)

    for disclosed in disclosed_counts:
        subsets = sorted(set(prefix_counts_up_to(disclosed)) | {disclosed})
        failures: list[str] = []
        missing: list[str] = []
        details: list[str] = []

        for subset in subsets:
            diff = summary[
                (summary["scenario"] == "different_photo")
                & (summary["disclosed_points"] == disclosed)
                & (summary["subset_points"] == subset)
            ]
            if diff.empty:
                missing.append(f"missing different_photo subset {subset}")
                continue
            row = diff.iloc[0]
            n = int(row.get("n_trials", 0))
            n_people = int(row.get("n_people_tested", 0))
            if n_people < settings.min_eval_people:
                missing.append(f"subset {subset}: {n_people} eval people < {settings.min_eval_people}")
                continue
            r1 = int(round(float(row["rank1_rate"]) * n))
            t5 = int(round(float(row["top5_rate"]) * n))
            hi_r1, hi_t5 = _wilson_hi(r1, n), _wilson_hi(t5, n)
            details.append(
                f"subset {subset}: rank1_ub={hi_r1:.3f} top5_ub={hi_t5:.3f} n={n}"
            )
            if hi_r1 > settings.criteria_rank1_max:
                failures.append(f"subset {subset} rank-1 95%% UB {hi_r1:.3f}")
            if hi_t5 > settings.criteria_top5_max:
                failures.append(f"subset {subset} top-5 95%% UB {hi_t5:.3f}")

        if settings.conservative_includes_exact:
            ex = summary[
                (summary["scenario"] == "exact_photo_idealized_annotation_reuse")
                & (summary["disclosed_points"] == disclosed)
                & (summary["subset_points"] == disclosed)
            ]
            if ex.empty:
                missing.append("missing exact_photo idealized")
            elif float(ex.iloc[0].get("rank1_rate", 0)) > settings.criteria_rank1_max:
                failures.append("idealized annotation-reuse rank-1 exceeds criterion")

        geom_row = geometry[geometry["disclosed_points"] == disclosed]
        geom_err = (
            float(geom_row.iloc[0]["geometry_proxy_error_normalized"])
            if len(geom_row) and "geometry_proxy_error_normalized" in geom_row.columns
            else float("nan")
        )

        if missing:
            decision, population_pass, reason = "insufficient_evidence", bool(False), "; ".join(missing)
        elif failures:
            decision, population_pass, reason = "fails_exploratory_criteria", bool(False), "; ".join(failures)
        elif settings.geometry_error_max_normalized is None:
            decision, population_pass, reason = (
                "privacy_only_preliminary",
                bool(False),
                "Subset attacks within 95%% bounds; no geometry tolerance set — not validated for reconstruction.",
            )
        elif not pd.notna(geom_err) or geom_err > settings.geometry_error_max_normalized:
            decision, population_pass, reason = (
                "fails_geometry_tolerance",
                bool(False),
                f"Privacy bounds OK but geometry {geom_err} > {settings.geometry_error_max_normalized}.",
            )
        else:
            decision, population_pass, reason = (
                "meets_exploratory_criteria",
                bool(True),
                "All required subset attacks within 95%% upper bounds and geometry within tolerance.",
            )

        rows.append(
            {
                "disclosed_points": disclosed,
                "point_ids": " ".join(map(str, indices_for_count(disclosed))),
                "decision": decision,
                "population_pass": population_pass,
                "reason": reason,
                "subset_attack_details": " | ".join(details),
                "geometry_proxy_error_normalized": geom_err,
                "criteria_rank1_max": settings.criteria_rank1_max,
                "criteria_top5_max": settings.criteria_top5_max,
                "conservative_includes_exact": settings.conservative_includes_exact,
                "geometry_error_max_normalized": settings.geometry_error_max_normalized,
                "passing_counts_note": "Only tested disclosed counts listed; others not inferred.",
                "criteria_note": "Exploratory — not workplace safety standards.",
            }
        )

    return pd.DataFrame(rows)