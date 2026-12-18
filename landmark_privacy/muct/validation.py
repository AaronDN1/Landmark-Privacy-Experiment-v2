"""Validate an extracted MUCT directory for use in the experiment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from landmark_privacy.muct.loader import MuctDataset
from landmark_privacy.muct.paths import expected_dataset_layout


@dataclass
class ValidationReport:
    ok: bool
    root: str
    messages: list[str] = field(default_factory=list)
    num_csv_rows: int = 0
    num_images_found: int = 0
    num_persons: int = 0
    num_mirrors_skipped: int = 0

    def summary_text(self) -> str:
        lines = [
            f"Dataset root: {self.root}",
            f"Status: {'OK' if self.ok else 'FAILED'}",
            f"Persons (non-mirror, a/d/e cameras): {self.num_persons}",
            f"Images matched: {self.num_images_found}",
        ]
        if self.messages:
            lines.append("")
            lines.extend(self.messages[:30])
            if len(self.messages) > 30:
                lines.append(f"... and {len(self.messages) - 30} more messages")
        return "\n".join(lines)


def validate_dataset_root(root: str) -> ValidationReport:
    report = ValidationReport(ok=False, root=root)

    if not os.path.isdir(root):
        report.messages.append("Selected path is not a directory.")
        return report

    layout = expected_dataset_layout(root)
    missing = [k for k, p in layout.items() if not os.path.exists(p)]
    if missing:
        report.messages.append(
            "Expected MUCT layout not found. Under the selected folder you should have "
            "camera subfolders (a–e) and landmarks/muct76-opencv.csv "
            "(typically the contents of the extracted archives)."
        )
        report.messages.append(f"Missing: {', '.join(missing)}")
        return report

    try:
        ds = MuctDataset.load(root, include_mirrors=False, cameras=("a", "d", "e"))
    except Exception as exc:  # noqa: BLE001 — surface to UI
        report.messages.append(f"Failed to load dataset: {exc}")
        return report

    report.num_images_found = len(ds.records)
    report.num_persons = len(ds.persons())
    report.messages.extend(ds.warnings[:20])

    csv_path = layout["landmarks_csv"]
    import pandas as pd

    df = pd.read_csv(csv_path)
    report.num_csv_rows = len(df)
    report.num_mirrors_skipped = int(df["name"].astype(str).str.startswith("ir").sum())

    multi = [p for p in ds.persons() if len(ds.images_for_person(p)) >= 2]
    report.messages.append(
        f"Identifiers map to 3-digit subject codes in filenames (e.g. i000qa-fn → person 000)."
    )
    report.messages.append(
        f"People with ≥2 usable images (a/d/e): {len(multi)} — needed for cross-photo tests."
    )
    report.messages.append(
        "MUCT has 76 landmarks (XM2VTS 0–67 plus eight eye extras). No ear points."
    )
    report.messages.append(
        "Academic use terms apply; check organizational policy before workplace use."
    )

    report.ok = report.num_images_found > 0 and report.num_persons >= 10
    if not report.ok:
        report.messages.append("Too few images/persons to run a meaningful experiment.")

    return report