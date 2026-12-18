"""Matplotlib charts for experiment summaries."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_identification_rates(summary: pd.DataFrame, out_path: str) -> None:
    scenarios = ["different_photo", "exact_photo", "multiple_exposures"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, scen in zip(axes, scenarios):
        sub = summary[summary["scenario"] == scen].sort_values("subset_points")
        if sub.empty:
            ax.set_title(scen + " (no data)")
            continue
        ax.plot(sub["subset_points"], sub["rank1_rate"], marker="o", label="rank-1")
        ax.plot(sub["subset_points"], sub["top5_rate"], marker="s", label="top-5")
        if sub["wilson_rank1_lo"].notna().any():
            ax.fill_between(
                sub["subset_points"],
                sub["wilson_rank1_lo"],
                sub["wilson_rank1_hi"],
                alpha=0.2,
                color="C0",
            )
        ax.set_title(scen)
        ax.set_xlabel("Landmark count")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Identification rate (eval persons)")
    axes[-1].legend(loc="lower right")
    fig.suptitle("Conditional identification rates vs landmark count (MUCT, held-out people)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_geometry_error(geometry: pd.DataFrame, out_path: str) -> None:
    sub = geometry.dropna(subset=["mean_norm_error_px_eval"])
    fig, ax = plt.subplots(figsize=(6, 4))
    if sub.empty:
        ax.text(0.5, 0.5, "No geometry proxy points below 68", ha="center")
    else:
        ax.plot(
            sub["configured_points"],
            sub["mean_norm_error_px_eval"],
            marker="o",
            color="teal",
        )
        ax.set_xlabel("Selected landmark count")
        ax.set_ylabel("Mean point error (px) on held-out people")
        ax.set_title("Landmark completion proxy (not face-image identification)")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)