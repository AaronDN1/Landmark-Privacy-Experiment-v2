"""Efficient export of detailed rankings vs compact summaries."""

from __future__ import annotations

import gzip
import json
import os
from typing import Any

import pandas as pd


def write_rankings_jsonl_gz(path: str, records: list[dict[str, Any]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def default_results_dir(project_root: str) -> str:
    base = os.path.join(project_root, "results_runs")
    os.makedirs(base, exist_ok=True)
    return base