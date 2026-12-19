from landmark_privacy.experiment.gallery import build_media_plans
from landmark_privacy.experiment.runner import _reference_for_scenario, ExperimentMode, ExperimentSettings
from landmark_privacy.muct.loader import MuctDataset


def test_different_photo_probe_not_gallery_name(synthetic_muct_root):
    ds = MuctDataset.load(synthetic_muct_root)
    records = {r.name: r for r in ds.records}
    by_person = {p: ds.images_for_person(p) for p in ds.persons()}
    plans = build_media_plans(by_person, random_seed=42)
    settings = ExperimentSettings(dataset_root=synthetic_muct_root, mode=ExperimentMode.COHORT)
    for pid, plan in plans.items():
        ref = _reference_for_scenario(settings, plan, "different_photo", records)
        if ref:
            assert ref != plan.gallery_name
        if len(plan.probe_names) >= 2:
            mref = _reference_for_scenario(settings, plan, "multiple_exposures", records)
            assert mref
            for part in mref.split("|"):
                assert part != plan.gallery_name