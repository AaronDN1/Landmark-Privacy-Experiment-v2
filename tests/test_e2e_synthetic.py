from landmark_privacy.experiment.runner import ExperimentRunner, ExperimentSettings


def test_end_to_end_synthetic_cohort(synthetic_muct_root, tmp_path):
    out = tmp_path / "run"
    settings = ExperimentSettings(
        dataset_root=synthetic_muct_root,
        landmark_counts=[5, 10],
        include_absent_gallery_tests=True,
        min_eval_people=1,
        auto_export_dir=str(out),
    )
    trials, summary, geometry, decision, meta = ExperimentRunner(settings).run()
    assert meta["completed"]
    assert len(trials) > 0
    assert len(summary) > 0
    assert (out / "rankings.jsonl.gz").is_file()
    assert (out / "decision_table.csv").is_file()
    assert "different_photo" in set(trials["scenario"])


def test_cancelled_run_raises(synthetic_muct_root):
    runner = ExperimentRunner(
        ExperimentSettings(
            dataset_root=synthetic_muct_root,
            landmark_counts=[5, 10, 15, 20],
            auto_export_dir=None,
        )
    )
    runner.cancel()

    try:
        runner.run()
        raised = False
    except InterruptedError:
        raised = True
    assert raised