import os

import pandas as pd

from landmark_privacy.experiment.runner import ExperimentMode, ExperimentRunner, ExperimentSettings


def test_single_reference_mode_uses_selected_image(synthetic_muct_root):
    ds_names = pd.read_csv(
        os.path.join(synthetic_muct_root, "landmarks", "muct76-opencv.csv")
    )["name"].tolist()
    ref = ds_names[0]
    settings = ExperimentSettings(
        dataset_root=synthetic_muct_root,
        landmark_counts=[5],
        mode=ExperimentMode.SINGLE_REFERENCE,
        single_reference_image=ref,
        include_absent_gallery_tests=False,
        auto_export_dir=None,
    )
    trials, _, _, _, meta = ExperimentRunner(settings).run()
    assert meta["mode"] == "single_reference"
    assert meta["single_reference_image"] == ref
    assert trials["reference_image"].str.contains(ref).any()