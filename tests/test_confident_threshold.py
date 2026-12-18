from landmark_privacy.experiment.confident import decide_confident, tune_threshold, tune_threshold_absent
from landmark_privacy.experiment.splits import wilson_interval


def test_tune_threshold_respects_fpr_cap():
    res = tune_threshold([0.1, 0.2, 0.3], [2.0, 2.5, 3.0], privacy_max_fpr=0.05)
    assert res.feasible
    assert res.threshold is not None
    assert res.dev_fpr is not None
    assert res.dev_fpr <= 0.05 + 1e-9


def test_tune_threshold_infeasible_reports_none():
    res = tune_threshold([0.5, 0.6], [0.01, 0.02], privacy_max_fpr=0.0)
    assert not res.feasible
    assert res.threshold is None
    dec = decide_confident(0.01, res, "alice")
    assert dec.claimed_person is None
    assert not dec.claims_enabled


def test_absent_threshold_separate():
    res = tune_threshold_absent([0.2, 0.25, 0.3, 0.4], privacy_max_fpr=0.25)
    assert res.feasible
    assert res.dev_fpr is not None
    assert res.dev_fpr <= 0.25


def test_wilson_nonzero_width_at_zero_successes():
    lo, hi = wilson_interval(0, 200)
    assert lo == 0.0
    assert hi > 0.0