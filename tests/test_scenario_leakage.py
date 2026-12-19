from landmark_privacy.experiment.runner import ExperimentRunner, ExperimentSettings


def test_different_photo_does_not_use_gallery_image_as_probe(synthetic_muct_root):
    settings = ExperimentSettings(
        dataset_root=synthetic_muct_root,
        landmark_counts=[5],
        include_absent_gallery_tests=False,
    )
    settings.auto_export_dir = None
    trials, _, _, _, _ = ExperimentRunner(settings).run()
    diff = trials[trials["scenario"] == "different_photo"]
    assert not diff.empty
    for _, row in diff.iterrows():
        assert row["reference_image"] != ""
        assert row["reference_image"] != row["gallery_image_id"]