import numpy as np
import pandas as pd
import pytest

from landmark_privacy.muct.loader import MuctDataset


def test_nan_landmarks_excluded(synthetic_muct_root):
    csv_path = f"{synthetic_muct_root}/landmarks/muct76-opencv.csv"
    df = pd.read_csv(csv_path)
    df.loc[0, "x00"] = np.nan
    df.to_csv(csv_path, index=False)
    ds = MuctDataset.load(synthetic_muct_root)
    assert ds.stats.skipped_invalid_landmarks >= 1
    assert len(ds.records) == len(df) - 1


def test_empty_dataset_raises(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    (root / "landmarks").mkdir()
    (root / "a").mkdir()
    pd.DataFrame({"name": []}).to_csv(root / "landmarks" / "muct76-opencv.csv", index=False)
    with pytest.raises((ValueError, FileNotFoundError)):
        MuctDataset.load(str(root))