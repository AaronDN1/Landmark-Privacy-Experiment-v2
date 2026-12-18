"""Parse MUCT image names and resolve filesystem paths."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

_NAME_RE = re.compile(
    r"^(?P<mirror>ir|i)(?P<subject>\d{3})(?P<lighting>[a-z])(?P<camera>[a-z])-(?P<gender>[a-z]{2})$"
)


@dataclass(frozen=True)
class MuctImageName:
    raw: str
    is_mirror: bool
    subject_id: str
    lighting: str
    camera: str
    gender_code: str

    @property
    def person_id(self) -> str:
        return self.subject_id


def parse_image_name(name: str) -> MuctImageName:
    stem = name
    if stem.lower().endswith(".jpg"):
        stem = stem[:-4]
    m = _NAME_RE.match(stem)
    if not m:
        raise ValueError(f"Unrecognized MUCT image name: {name}")
    return MuctImageName(
        raw=stem,
        is_mirror=m.group("mirror") == "ir",
        subject_id=m.group("subject"),
        lighting=m.group("lighting"),
        camera=m.group("camera"),
        gender_code=m.group("gender"),
    )


def image_path(dataset_root: str, image_name: str) -> str:
    info = parse_image_name(image_name)
    return os.path.join(dataset_root, info.camera, f"{info.raw}.jpg")


def expected_dataset_layout(root: str) -> dict[str, str]:
    """Return key subpaths that should exist under an extracted MUCT folder."""
    return {
        "camera_a": os.path.join(root, "a"),
        "landmarks_csv": os.path.join(root, "landmarks", "muct76-opencv.csv"),
        "landmarks_readme": os.path.join(root, "landmarks", "README.txt"),
    }