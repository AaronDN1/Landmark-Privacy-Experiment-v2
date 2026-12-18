"""
Landmark Privacy Experiment — desktop UI (local-only, no network uploads).
"""

from __future__ import annotations

import os
import random
import threading
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from landmark_privacy.experiment.runner import ExperimentRunner, ExperimentSettings
from landmark_privacy.muct.landmark_order import AUTOMATIC_LANDMARK_COUNTS, indices_for_count
from landmark_privacy.muct.loader import MuctDataset
from landmark_privacy.muct.validation import validate_dataset_root
from landmark_privacy.ui.charts import plot_geometry_error, plot_identification_rates
from landmark_privacy.ui.preview import render_landmarks


class LandmarkPrivacyApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Landmark Privacy Experiment (MUCT)")
        self.geometry("1100x720")
        self.dataset_root = tk.StringVar()
        self.landmark_count = tk.IntVar(value=10)
        self.auto_sequence = tk.BooleanVar(value=True)
        self.privacy_fpr = tk.DoubleVar(value=0.05)
        self.ref_name = tk.StringVar()
        self._dataset: MuctDataset | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._runner: ExperimentRunner | None = None
        self._last_summary = None
        self._last_geometry = None
        self._last_trials = None
        self._last_meta = None
        self._last_settings = None

        self._build_ui()

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=8)
        top.pack(fill=tk.X)
        ttk.Label(top, text="MUCT dataset folder:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.dataset_root, width=70).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Browse…", command=self._browse).pack(side=tk.LEFT)
        ttk.Button(top, text="Validate", command=self._validate).pack(side=tk.LEFT, padx=4)

        mid = ttk.Frame(self, padding=8)
        mid.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(mid, text="Reference & landmarks", padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Button(left, text="Pick Random", command=self._pick_random).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Choose reference photo…", command=self._choose_ref).pack(fill=tk.X, pady=2)
        ttk.Label(left, textvariable=self.ref_name, wraplength=260).pack(pady=4)
        ttk.Label(left, text="Landmark count (1–68):").pack(anchor=tk.W)
        ttk.Scale(
            left,
            from_=5,
            to=68,
            orient=tk.HORIZONTAL,
            variable=self.landmark_count,
            command=lambda _v: self._refresh_preview(),
        ).pack(fill=tk.X)
        ttk.Label(left, textvariable=self.landmark_count).pack()
        ttk.Checkbutton(
            left,
            text="Run automatic sequence (5…68)",
            variable=self.auto_sequence,
        ).pack(anchor=tk.W, pady=4)
        ttk.Label(left, text="Max dev FPR for confident threshold:").pack(anchor=tk.W)
        ttk.Entry(left, textvariable=self.privacy_fpr, width=8).pack(anchor=tk.W)

        self.preview_label = ttk.Label(left)
        self.preview_label.pack(pady=8)

        right = ttk.LabelFrame(mid, text="Experiment", padding=8)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.progress = ttk.Progressbar(right, maximum=100)
        self.progress.pack(fill=tk.X)
        self.status = tk.StringVar(value="Load and validate a dataset to begin.")
        ttk.Label(right, textvariable=self.status, wraplength=520).pack(anchor=tk.W, pady=4)
        btns = ttk.Frame(right)
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="Run experiment", command=self._run_experiment).pack(side=tk.LEFT)
        ttk.Button(btns, text="Cancel", command=self._cancel).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Export last results…", command=self._export).pack(side=tk.LEFT)

        self.log = tk.Text(right, height=22, wrap=tk.WORD)
        self.log.pack(fill=tk.BOTH, expand=True, pady=6)

        foot = ttk.Label(
            self,
            text=(
                "Local-only: images and landmarks are not uploaded. "
                "MUCT is for academic use — verify workplace policy. "
                "Do not publish dataset photos in public reports."
            ),
            wraplength=1050,
        )
        foot.pack(fill=tk.X, padx=8, pady=4)

    def _log(self, msg: str) -> None:
        self.log.insert(tk.END, msg + "\n")
        self.log.see(tk.END)

    def _browse(self) -> None:
        path = filedialog.askdirectory(title="Select extracted MUCT folder")
        if path:
            self.dataset_root.set(path)

    def _validate(self) -> None:
        root = self.dataset_root.get().strip()
        if not root:
            messagebox.showwarning("Dataset", "Select a folder first.")
            return
        report = validate_dataset_root(root)
        self._log(report.summary_text())
        if report.ok:
            try:
                self._dataset = MuctDataset.load(root)
                self._log(f"Loaded {len(self._dataset.records)} images.")
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Load error", str(exc))
                return
        else:
            messagebox.showerror("Validation failed", report.summary_text())

    def _pick_random(self) -> None:
        if not self._dataset:
            messagebox.showinfo("Dataset", "Validate dataset first.")
            return
        rec = random.choice(self._dataset.records)
        self.ref_name.set(rec.name)
        self._refresh_preview()

    def _choose_ref(self) -> None:
        if not self._dataset:
            messagebox.showinfo("Dataset", "Validate dataset first.")
            return
        names = [r.name for r in self._dataset.records]
        picker = tk.Toplevel(self)
        picker.title("Choose reference")
        lb = tk.Listbox(picker, width=40, height=20)
        lb.pack()
        for n in sorted(names):
            lb.insert(tk.END, n)

        def choose() -> None:
            sel = lb.curselection()
            if sel:
                self.ref_name.set(lb.get(sel[0]))
                picker.destroy()
                self._refresh_preview()

        ttk.Button(picker, text="Select", command=choose).pack()

    def _refresh_preview(self) -> None:
        if not self._dataset or not self.ref_name.get():
            return
        try:
            rec = self._dataset.get(self.ref_name.get())
        except KeyError:
            return
        count = int(self.landmark_count.get())
        idx = indices_for_count(count)
        img = render_landmarks(rec.image_file, rec.landmarks_xy, idx)
        self._photo = ImageTk.PhotoImage(img)
        self.preview_label.configure(image=self._photo)

    def _run_experiment(self) -> None:
        root = self.dataset_root.get().strip()
        if not root:
            messagebox.showwarning("Dataset", "Validate a dataset first.")
            return
        counts = list(AUTOMATIC_LANDMARK_COUNTS) if self.auto_sequence.get() else [int(self.landmark_count.get())]
        settings = ExperimentSettings(
            dataset_root=root,
            landmark_counts=counts,
            privacy_max_fpr=float(self.privacy_fpr.get()),
        )
        self._runner = ExperimentRunner(settings)
        self.progress["value"] = 0
        self.status.set("Running…")

        def work() -> None:
            def prog(msg: str, frac: float) -> None:
                self.after(0, lambda: self._on_progress(msg, frac))

            try:
                trials, summary, geometry, meta = self._runner.run(on_progress=prog)
                self.after(0, lambda: self._on_done(trials, summary, geometry, meta, settings))
            except Exception as exc:  # noqa: BLE001
                self.after(0, lambda: messagebox.showerror("Experiment failed", str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, msg: str, frac: float) -> None:
        self.progress["value"] = frac * 100
        self.status.set(msg)

    def _on_done(self, trials, summary, geometry, meta, settings) -> None:
        self._last_summary = summary
        self._last_geometry = geometry
        self._last_trials = trials
        self._last_meta = meta
        self._last_settings = settings
        self.progress["value"] = 100
        self.status.set("Experiment complete.")
        self._log(
            f"Done in {meta.get('elapsed_sec', 0):.1f}s — "
            f"{meta['num_persons_eval']} eval / {meta['num_persons_dev']} dev people, "
            f"{meta['num_images_used']} gallery images, "
            f"multi-exposure eligible (eval): {meta['multi_exposure_eligible_eval']}."
        )
        if len(summary):
            for scen in summary["scenario"].unique():
                sub = summary[summary["scenario"] == scen]
                if sub["rank1_rate"].notna().any():
                    best = sub.loc[sub["rank1_rate"].idxmax()]
                    self._log(
                        f"{scen}: peak rank-1 {best['rank1_rate']:.1%} at "
                        f"{int(best['configured_points'])} points (method {best['method']})."
                    )

    def _cancel(self) -> None:
        if self._runner:
            self._runner.cancel()
            self.status.set("Cancellation requested…")

    def _export(self) -> None:
        if self._last_summary is None:
            messagebox.showinfo("Export", "Run an experiment first.")
            return
        out = filedialog.askdirectory(title="Export results folder")
        if not out:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(out, f"landmark_privacy_{stamp}")
        paths = ExperimentRunner.export_results(
            out_dir,
            self._last_trials,
            self._last_summary,
            self._last_geometry,
            self._last_settings,
            self._last_meta,
        )
        plot_identification_rates(
            self._last_summary, os.path.join(out_dir, "chart_identification.png")
        )
        plot_geometry_error(self._last_geometry, os.path.join(out_dir, "chart_geometry.png"))
        self._log(f"Exported to {out_dir}")
        messagebox.showinfo("Export", f"Results saved to:\n{out_dir}")


def main() -> None:
    app = LandmarkPrivacyApp()
    app.mainloop()


if __name__ == "__main__":
    main()