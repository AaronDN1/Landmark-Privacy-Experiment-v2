from landmark_privacy.muct.loader import MuctDataset


def test_load_synthetic(synthetic_muct_root):
    ds = MuctDataset.load(synthetic_muct_root, cameras=("a", "d", "e"))
    assert len(ds.persons()) == 5
    assert len(ds.records) == 15