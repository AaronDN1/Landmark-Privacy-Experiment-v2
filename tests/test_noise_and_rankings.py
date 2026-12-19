import gzip
import json

import numpy as np

from landmark_privacy.experiment.runner import ExperimentRunner, ExperimentSettings, _stable_rng


def test_stable_noise_seed_is_reproducible():
    a = _stable_rng(42, "noise", "imgA", "5").normal(0, 0.5, (5, 2))
    b = _stable_rng(42, "noise", "imgA", "5").normal(0, 0.5, (5, 2))
    c = _stable_rng(42, "noise", "imgB", "5").normal(0, 0.5, (5, 2))
    assert np.allclose(a, b)
    assert not np.allclose(a, c)


def test_noise_scenario_does_not_copy_perturbed_query_to_gallery(synthetic_muct_root, tmp_path):
    out = tmp_path / "run"
    settings = ExperimentSettings(
        dataset_root=synthetic_muct_root,
        landmark_counts=[5],
        perturbation_sigma=2.0,
        include_absent_gallery_tests=False,
        min_eval_people=1,
        random_seed=7,
        auto_export_dir=str(out),
    )
    trials, _, _, _, _ = ExperimentRunner(settings).run()
    noise = trials[trials["scenario"] == "exact_photo_simulated_query_noise"]
    assert not noise.empty
    ideal = trials[trials["scenario"] == "exact_photo_idealized_annotation_reuse"]
    assert ideal.empty
    path = out / "rankings.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert rows
    for row in rows:
        assert row["trial_id"]
        assert row["person_id"]
        assert row["reference_image"]
        assert row["gallery_image_id"]
        assert "distance" in row["ranking"][0]