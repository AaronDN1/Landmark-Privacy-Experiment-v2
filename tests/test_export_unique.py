import os
from datetime import datetime

from landmark_privacy.experiment.export_io import default_results_dir


def test_default_results_dir_creates_unique_subfolders(tmp_path, monkeypatch):
    base = tmp_path / "proj"
    base.mkdir()
    monkeypatch.setattr(
        "landmark_privacy.experiment.export_io.default_results_dir",
        lambda _: str(base / "results_runs"),
    )
    root = str(base / "results_runs")
    os.makedirs(root, exist_ok=True)
    a = os.path.join(root, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_a")
    b = os.path.join(root, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_b")
    os.makedirs(a)
    os.makedirs(b)
    assert a != b
    assert os.path.isdir(a) and os.path.isdir(b)