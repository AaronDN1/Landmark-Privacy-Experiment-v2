"""Record application version and git commit for reproducibility."""

from __future__ import annotations

import subprocess
from pathlib import Path

from landmark_privacy import __version__


def build_info(project_root: str | Path | None = None) -> dict[str, str]:
    root = Path(project_root or Path(__file__).resolve().parents[2])
    commit = "unknown"
    dirty = "unknown"
    try:
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
            )
            .strip()
        )
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = "yes" if status else "no"
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        pass
    return {
        "app_version": __version__,
        "git_commit": commit,
        "git_dirty": dirty,
    }