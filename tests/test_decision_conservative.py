import pandas as pd

from landmark_privacy.experiment.decision import DecisionSettings, build_decision_table
from landmark_privacy.muct.landmark_order import prefix_counts_up_to


def test_full_set_cannot_pass_if_subset_fails():
    disclosed = 20
    rows = []
    for subset in sorted(set(prefix_counts_up_to(disclosed)) | {disclosed}):
        rows.append(
            {
                "scenario": "different_photo",
                "disclosed_points": disclosed,
                "subset_points": subset,
                "rank1_rate": 0.5 if subset == 5 else 0.01,
                "top5_rate": 0.5 if subset == 5 else 0.05,
                "n_trials": 100,
                "n_people_tested": 50,
            }
        )
    summary = pd.DataFrame(
        rows
        + [
            {
                "scenario": "exact_photo_idealized_annotation_reuse",
                "disclosed_points": disclosed,
                "subset_points": disclosed,
                "rank1_rate": 1.0,
                "top5_rate": 1.0,
                "n_trials": 100,
                "n_people_tested": 50,
            },
        ]
    )
    geom = pd.DataFrame(
        [{"disclosed_points": 20, "geometry_proxy_error_normalized": 0.1}]
    )
    dec = build_decision_table(
        summary,
        geom,
        [20],
        mode="cohort",
        settings=DecisionSettings(0.05, 0.2, conservative_includes_exact=True, min_eval_people=20),
    )
    assert not bool(dec.iloc[0]["population_pass"])
    assert dec.iloc[0]["decision"] == "fails_exploratory_criteria"


def test_single_reference_never_population_pass():
    dec = build_decision_table(
        pd.DataFrame(),
        pd.DataFrame(),
        [5],
        mode="single_reference",
        settings=DecisionSettings(0.05, 0.2),
    )
    assert dec.iloc[0]["decision"] == "diagnostic_only"
    assert not bool(dec.iloc[0]["population_pass"])