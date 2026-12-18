"""Synthetic mini-MUCT tree for offline tests (no real face photos)."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from PIL import Image


@pytest.fixture()
def synthetic_muct_root(tmp_path):
    root = tmp_path / "muct_mini"
    for cam in "ade":
        (root / cam).mkdir(parents=True)
    (root / "landmarks").mkdir()

    rows = []
    rng = np.random.default_rng(0)
    person_offset = {}
    for pidx, pid in enumerate(["000", "001", "002", "003", "004"]):
        person_offset[pid] = rng.normal(0, 40, size=2)
        for iimg, (cam, light) in enumerate([("a", "q"), ("d", "r"), ("e", "s")]):
            name = f"i{pid}{light}{cam}-fn"
            img_path = root / cam / f"{name}.jpg"
            img = Image.new("RGB", (320, 240), color=(90 + pidx * 10, 110, 130))
            img.save(img_path)
            base = np.zeros((76, 2))
            for j in range(76):
                base[j] = [160 + j, 120 + j * 0.2] + person_offset[pid] + rng.normal(0, 1, 2)
            row = {"name": name, "tag": pid + "0"}
            for j in range(76):
                row[f"x{j:02d}"] = float(base[j, 0])
                row[f"y{j:02d}"] = float(base[j, 1])
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(root / "landmarks" / "muct76-opencv.csv", index=False)
    (root / "landmarks" / "README.txt").write_text("synthetic", encoding="utf-8")
    return str(root)