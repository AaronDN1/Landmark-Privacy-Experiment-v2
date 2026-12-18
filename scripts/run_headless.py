"""Run experiment without UI (for local validation on real MUCT)."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from landmark_privacy.experiment.export_io import default_results_dir
from landmark_privacy.experiment.runner import ExperimentMode, ExperimentRunner, ExperimentSettings
from landmark_privacy.muct.landmark_order import AUTOMATIC_LANDMARK_COUNTS
from landmark_privacy.ui.charts import plot_geometry_error, plot_identification_rates


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", default="")
    p.add_argument("--counts", default="auto", help="Comma list or 'auto'")
    p.add_argument("--mode", default="cohort", choices=["cohort", "single_reference"])
    p.add_argument("--reference", default="")
    args = p.parse_args()

    if args.counts == "auto":
        counts = list(AUTOMATIC_LANDMARK_COUNTS)
    else:
        counts = [int(x) for x in args.counts.split(",")]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or os.path.join(default_results_dir(ROOT), f"run_{stamp}")

    settings = ExperimentSettings(
        dataset_root=args.dataset,
        landmark_counts=counts,
        mode=ExperimentMode(args.mode),
        single_reference_image=args.reference or None,
        auto_export_dir=out,
    )
    runner = ExperimentRunner(settings)
    trials, summary, geometry, decision, meta = runner.run()
    runner.export_results(out, trials, summary, geometry, decision, settings, meta)
    plot_identification_rates(summary, os.path.join(out, "chart_identification.png"))
    plot_geometry_error(geometry, os.path.join(out, "chart_geometry.png"))
    print("Wrote", out)
    print("Eval persons:", meta["num_persons_eval"], "mode:", meta["mode"])
    print(decision)


if __name__ == "__main__":
    main()