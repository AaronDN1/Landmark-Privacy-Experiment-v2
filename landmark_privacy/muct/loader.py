"""Load MUCT landmarks and bind them to on-disk images."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from landmark_privacy.muct.paths import image_path, parse_image_name

NUM_LANDMARKS = 76
UNAVAILABLE_COORD = 0.0


@dataclass
class FaceRecord:
    name: str
    person_id: str
    tag: str
    is_mirror: bool
    camera: str
    lighting: str
    image_file: str
    landmarks_xy: np.ndarray  # shape (76, 2), OpenCV pixel coords
    valid_mask: np.ndarray  # shape (76,), bool — False if unavailable (0,0)

    def selected_landmarks(self, indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
        pts = self.landmarks_xy[indices]
        mask = self.valid_mask[indices]
        return pts, mask


def _row_to_landmarks(row: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    coords = np.zeros((NUM_LANDMARKS, 2), dtype=np.float64)
    valid = np.ones(NUM_LANDMARKS, dtype=bool)
    for i in range(NUM_LANDMARKS):
        x = float(row[f"x{i:02d}"])
        y = float(row[f"y{i:02d}"])
        coords[i, 0] = x
        coords[i, 1] = y
        if x == UNAVAILABLE_COORD and y == UNAVAILABLE_COORD:
            valid[i] = False
        elif not np.isfinite(x) or not np.isfinite(y):
            valid[i] = False
    finite = np.isfinite(coords).all(axis=1)
    valid &= finite
    return coords, valid


@dataclass
class LoadStats:
    csv_rows_read: int = 0
    records_loaded: int = 0
    skipped_mirror: int = 0
    skipped_camera: int = 0
    skipped_missing_image: int = 0
    skipped_bad_name: int = 0
    skipped_invalid_landmarks: int = 0


class MuctDataset:
    def __init__(self, root: str, records: list[FaceRecord], warnings: list[str], stats: LoadStats):
        self.root = root
        self.records = records
        self.warnings = warnings
        self.stats = stats
        self._by_name = {r.name: r for r in records}
        self._by_person: dict[str, list[FaceRecord]] = {}
        for r in records:
            self._by_person.setdefault(r.person_id, []).append(r)

    @classmethod
    def load(
        cls,
        root: str,
        *,
        include_mirrors: bool = False,
        cameras: tuple[str, ...] | None = ("a", "d", "e"),
        require_all_selected_valid: bool = False,
        selected_indices: list[int] | None = None,
    ) -> "MuctDataset":
        csv_path = os.path.join(root, "landmarks", "muct76-opencv.csv")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"Missing landmarks CSV: {csv_path}")

        df = pd.read_csv(csv_path)
        records: list[FaceRecord] = []
        warnings: list[str] = []
        stats = LoadStats(csv_rows_read=len(df))

        for _, row in df.iterrows():
            name = str(row["name"])
            try:
                parsed = parse_image_name(name)
            except ValueError:
                stats.skipped_bad_name += 1
                warnings.append(f"Skipping row with unrecognized name: {name}")
                continue
            if parsed.is_mirror and not include_mirrors:
                stats.skipped_mirror += 1
                continue
            if cameras is not None and parsed.camera not in cameras:
                stats.skipped_camera += 1
                continue

            img = image_path(root, name)
            if not os.path.isfile(img):
                stats.skipped_missing_image += 1
                warnings.append(f"Missing image file for annotation: {name}")
                continue

            lm, valid = _row_to_landmarks(row)
            if not np.all(np.isfinite(lm)):
                stats.skipped_invalid_landmarks += 1
                continue
            if not np.any(valid):
                stats.skipped_invalid_landmarks += 1
                continue
            if require_all_selected_valid and selected_indices:
                if not np.all(valid[selected_indices]):
                    continue

            records.append(
                FaceRecord(
                    name=name,
                    person_id=parsed.person_id,
                    tag=str(row.get("tag", "")),
                    is_mirror=parsed.is_mirror,
                    camera=parsed.camera,
                    lighting=parsed.lighting,
                    image_file=img,
                    landmarks_xy=lm,
                    valid_mask=valid,
                )
            )

        if not records:
            raise ValueError("No usable MUCT records found (check folder layout).")

        stats.records_loaded = len(records)
        return cls(root, records, warnings, stats)

    def get(self, name: str) -> FaceRecord:
        return self._by_name[name]

    def persons(self) -> list[str]:
        return sorted(self._by_person.keys())

    def images_for_person(self, person_id: str) -> list[FaceRecord]:
        return list(self._by_person.get(person_id, []))