"""Run experiment without UI (for local validation on real MUCT)."""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from landmark_privacy.experiment.runner import ExperimentRunner, ExperimentSettings
from landmark_privacy.muct.landmark_order import AUTOMATIC_LANDMARK_COUNTS
from landmark_privacy.ui.charts import plot_geometry_error, plot_identification_rates


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default=os.path.join(ROOT, "results_headless"))
    p.add_argument("--counts", default="5,10,15", help="Comma list or 'auto'")
    args = p.parse_args()

    if args.counts == "auto":
        counts = list(AUTOMATIC_LANDMARK_COUNTS)
    else:
        counts = [int(x) for x in args.counts.split(",")]

    settings = ExperimentSettings(dataset_root=args.dataset, landmark_counts=counts)
    trials, summary, geometry, meta = ExperimentRunner(settings).run()
    os.makedirs(args.out, exist_ok=True)
    ExperimentRunner.export_results(args.out, trials, summary, geometry, settings, meta)
    plot_identification_rates(summary, os.path.join(args.out, "chart_identification.png"))
    plot_geometry_error(geometry, os.path.join(args.out, "chart_geometry.png"))
    print("Wrote", args.out)
    print("Eval persons:", meta["num_persons_eval"], "images:", meta["num_images_used"])
    if len(summary):
        print(summary[["scenario", "configured_points", "rank1_rate", "top5_rate"]].head(12))


if __name__ == "__main__":
    main()