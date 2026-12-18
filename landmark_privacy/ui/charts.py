"""Matplotlib charts for experiment summaries."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_identification_rates(summary: pd.DataFrame, out_path: str) -> None:
    scenarios = [
        ("different_photo", "Different photo"),
        ("exact_photo_idealized_annotation_reuse", "Exact photo (idealized)"),
        ("multiple_exposures", "Multiple exposures"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (scen, title) in zip(axes, scenarios):
        sub = summary[
            (summary["scenario"] == scen) & (summary["subset_points"] == summary["disclosed_points"])
        ].sort_values("disclosed_points")
        if sub.empty:
            ax.set_title(title + " (no data)")
            continue
        ax.plot(sub["disclosed_points"], sub["rank1_rate"], marker="o", label="rank-1")
        ax.plot(sub["disclosed_points"], sub["top5_rate"], marker="s", label="top-5")
        if "random_baseline_rank1" in sub.columns:
            ax.plot(
                sub["disclosed_points"],
                sub["random_baseline_rank1"],
                linestyle="--",
                color="gray",
                label="random rank-1",
            )
        if sub["wilson_rank1_lo"].notna().any():
            ax.fill_between(
                sub["disclosed_points"],
                sub["wilson_rank1_lo"],
                sub["wilson_rank1_hi"],
                alpha=0.2,
                color="C0",
            )
        ax.set_title(title)
        ax.set_xlabel("Disclosed landmark count")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Rate (person-level Wilson on eval cohort)")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.suptitle("Conditional identification rates vs disclosed landmarks (MUCT)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_geometry_error(geometry: pd.DataFrame, out_path: str) -> None:
    col = "disclosed_points" if "disclosed_points" in geometry.columns else "configured_points"
    sub = geometry.dropna(subset=["mean_norm_error_px_eval"])
    fig, ax = plt.subplots(figsize=(6, 4))
    if sub.empty:
        ax.text(0.5, 0.5, "No geometry proxy below 68 points", ha="center")
    else:
        ax.plot(sub[col], sub["mean_norm_error_px_eval"], marker="o", color="teal")
        ax.set_xlabel("Disclosed landmark count")
        ax.set_ylabel("Mean point error (px) on held-out people")
        ax.set_title("Withheld-landmark geometry proxy (not face-image ID)")
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)