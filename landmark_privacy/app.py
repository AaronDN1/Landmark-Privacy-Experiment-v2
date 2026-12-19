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

from landmark_privacy.experiment.export_io import default_results_dir
from landmark_privacy.experiment.runner import ExperimentMode, ExperimentRunner, ExperimentSettings
from landmark_privacy.muct.landmark_order import AUTOMATIC_LANDMARK_COUNTS, indices_for_count
from landmark_privacy.muct.loader import MuctDataset
from landmark_privacy.muct.validation import validate_dataset_root
from landmark_privacy.ui.charts import plot_geometry_error, plot_identification_rates
from landmark_privacy.ui.preview import render_landmarks


class LandmarkPrivacyApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Landmark Privacy Experiment (MUCT)")
        self.geometry("1200x760")
        self.dataset_root = tk.StringVar()
        self.landmark_count = tk.IntVar(value=10)
        self.auto_sequence = tk.BooleanVar(value=True)
        self.privacy_fpr = tk.DoubleVar(value=0.05)
        self.criteria_r1 = tk.DoubleVar(value=0.05)
        self.criteria_t5 = tk.DoubleVar(value=0.20)
        self.criteria_include_exact = tk.BooleanVar(value=True)
        self.geometry_tol = tk.StringVar(value="")
        self.mode_status = tk.StringVar(value="Mode: cohort")
        self.mode = tk.StringVar(value=ExperimentMode.COHORT.value)
        self.ref_name = tk.StringVar()
        self._dataset: MuctDataset | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._runner: ExperimentRunner | None = None
        self._last_summary = None
        self._last_geometry = None
        self._last_decision = None
        self._last_trials = None
        self._last_meta = None
        self._last_settings = None
        self._last_export_dir: str | None = None

        self._build_ui()

    def _build_ui(self) -> None:
        top = ttk.Frame(self, padding=8)
        top.pack(fill=tk.X)
        ttk.Label(top, text="MUCT dataset folder:").pack(side=tk.LEFT)
        ttk.Entry(top, textvariable=self.dataset_root, width=62).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Browse…", command=self._browse).pack(side=tk.LEFT)
        ttk.Button(top, text="Validate", command=self._validate).pack(side=tk.LEFT, padx=4)

        mid = ttk.Frame(self, padding=8)
        mid.pack(fill=tk.BOTH, expand=True)

        left = ttk.LabelFrame(mid, text="Reference & landmarks", padding=8)
        left.pack(side=tk.LEFT, fill=tk.Y)

        mode_fr = ttk.LabelFrame(left, text="Experiment mode", padding=4)
        mode_fr.pack(fill=tk.X, pady=4)
        ttk.Radiobutton(
            mode_fr,
            text="Cohort — many eligible people (held-out eval)",
            variable=self.mode,
            value=ExperimentMode.COHORT.value,
        ).pack(anchor=tk.W)
        ttk.Radiobutton(
            mode_fr,
            text="Single reference — use selected image below",
            variable=self.mode,
            value=ExperimentMode.SINGLE_REFERENCE.value,
        ).pack(anchor=tk.W)

        ttk.Button(left, text="Pick Random", command=self._pick_random).pack(fill=tk.X, pady=2)
        ttk.Button(left, text="Choose reference photo…", command=self._choose_ref).pack(fill=tk.X, pady=2)
        ttk.Label(left, textvariable=self.ref_name, wraplength=280).pack(pady=4)

        ttk.Label(left, text="Landmark count (1–68):").pack(anchor=tk.W)
        spin = ttk.Spinbox(left, from_=1, to=68, textvariable=self.landmark_count, width=6)
        spin.pack(anchor=tk.W)
        ttk.Checkbutton(
            left,
            text="Run automatic sequence (5…68)",
            variable=self.auto_sequence,
        ).pack(anchor=tk.W, pady=4)

        crit = ttk.LabelFrame(left, text="Exploratory criteria (adjustable examples)", padding=4)
        crit.pack(fill=tk.X, pady=4)
        ttk.Label(crit, text="Max rank-1 rate:").grid(row=0, column=0, sticky=tk.W)
        ttk.Entry(crit, textvariable=self.criteria_r1, width=8).grid(row=0, column=1)
        ttk.Label(crit, text="Max top-5 rate:").grid(row=1, column=0, sticky=tk.W)
        ttk.Entry(crit, textvariable=self.criteria_t5, width=8).grid(row=1, column=1)
        ttk.Checkbutton(
            crit,
            text="Conservative assessment includes idealized same-image attack",
            variable=self.criteria_include_exact,
        ).grid(row=2, column=0, columnspan=2, sticky=tk.W)
        ttk.Label(crit, text="Max geometry error (interocular units, optional):").grid(
            row=3, column=0, sticky=tk.W
        )
        ttk.Entry(crit, textvariable=self.geometry_tol, width=8).grid(row=3, column=1)
        ttk.Label(left, textvariable=self.mode_status, wraplength=280).pack(pady=4)

        ttk.Label(left, text="Max dev FPR for confident threshold:").pack(anchor=tk.W, pady=(6, 0))
        ttk.Entry(left, textvariable=self.privacy_fpr, width=8).pack(anchor=tk.W)

        self.preview_label = ttk.Label(left)
        self.preview_label.pack(pady=8)

        right = ttk.Frame(mid)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        run_fr = ttk.LabelFrame(right, text="Run", padding=8)
        run_fr.pack(fill=tk.X)
        self.progress = ttk.Progressbar(run_fr, maximum=100)
        self.progress.pack(fill=tk.X)
        self.status = tk.StringVar(value="Load and validate a dataset to begin.")
        ttk.Label(run_fr, textvariable=self.status, wraplength=560).pack(anchor=tk.W, pady=4)
        btns = ttk.Frame(run_fr)
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="Run experiment", command=self._run_experiment).pack(side=tk.LEFT)
        ttk.Button(btns, text="Cancel", command=self._cancel).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text="Export last results…", command=self._export).pack(side=tk.LEFT)

        res_fr = ttk.LabelFrame(right, text="Results summary", padding=4)
        res_fr.pack(fill=tk.BOTH, expand=True, pady=6)
        cols = (
            "disclosed",
            "subset",
            "scenario",
            "rank1",
            "top5",
            "geom_err",
            "decision",
        )
        self.tree = ttk.Treeview(res_fr, columns=cols, show="headings", height=10)
        for c, w in zip(cols, (55, 50, 220, 60, 60, 70, 120)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(res_fr, orient=tk.VERTICAL, command=self.tree.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.configure(yscrollcommand=sb.set)

        rank_fr = ttk.LabelFrame(right, text="Top gallery matches (select a summary row)", padding=4)
        rank_fr.pack(fill=tk.BOTH, expand=True)
        self.rank_text = tk.Text(rank_fr, height=8, wrap=tk.NONE)
        self.rank_text.pack(fill=tk.BOTH, expand=True)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        self.log = tk.Text(right, height=6, wrap=tk.WORD)
        self.log.pack(fill=tk.X, pady=4)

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
                self._dataset = MuctDataset.load(root)
                self._log(
                    f"Loaded {len(self._dataset.records)} images, "
                    f"{len(self._dataset.persons())} people."
                )
                self.mode_status.set(
                    f"Mode: {self.mode.get()} | preview ref: optional | "
                    f"cohort eval people available: see experiment log after run"
                )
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
        names = sorted(r.name for r in self._dataset.records)
        picker = tk.Toplevel(self)
        picker.title("Choose reference")
        lb = tk.Listbox(picker, width=40, height=20)
        lb.pack()
        for n in names:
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

    def _landmark_counts(self) -> list[int]:
        if self.auto_sequence.get():
            return list(AUTOMATIC_LANDMARK_COUNTS)
        return [int(self.landmark_count.get())]

    def _run_experiment(self) -> None:
        root = self.dataset_root.get().strip()
        if not root:
            messagebox.showwarning("Dataset", "Validate a dataset first.")
            return
        mode = ExperimentMode(self.mode.get())
        if mode == ExperimentMode.SINGLE_REFERENCE and not self.ref_name.get().strip():
            messagebox.showwarning("Reference", "Select a reference image for single-reference mode.")
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        project_root = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(project_root)
        out_auto = os.path.join(default_results_dir(project_root), f"run_{stamp}")

        geom_tol = self.geometry_tol.get().strip()
        settings = ExperimentSettings(
            dataset_root=root,
            landmark_counts=self._landmark_counts(),
            privacy_max_fpr=float(self.privacy_fpr.get()),
            mode=mode,
            single_reference_image=(
                self.ref_name.get().strip() if mode == ExperimentMode.SINGLE_REFERENCE else None
            ),
            criteria_rank1_max=float(self.criteria_r1.get()),
            criteria_top5_max=float(self.criteria_t5.get()),
            criteria_conservative_includes_exact=bool(self.criteria_include_exact.get()),
            geometry_error_max_normalized=float(geom_tol) if geom_tol else None,
            auto_export_dir=out_auto,
        )
        self._runner = ExperimentRunner(settings)
        self.progress["value"] = 0
        label = "Single reference" if mode == ExperimentMode.SINGLE_REFERENCE else "Cohort (eval people)"
        self.status.set(f"Running ({label})…")
        self._log(f"Mode: {label}")
        if mode == ExperimentMode.SINGLE_REFERENCE:
            self._log(f"Reference image: {settings.single_reference_image}")

        def work() -> None:
            def prog(msg: str, frac: float) -> None:
                self.after(0, lambda: self._on_progress(msg, frac))

            try:
                trials, summary, geometry, decision, meta = self._runner.run(on_progress=prog)
                if not meta.get("completed"):
                    raise RuntimeError("Run ended without marking complete.")
                self.after(
                    0,
                    lambda: self._on_done(
                        trials, summary, geometry, decision, meta, settings, out_auto
                    ),
                )
            except InterruptedError:
                self.after(0, lambda: self._on_cancelled())
            except Exception as exc:  # noqa: BLE001
                self.after(0, lambda: messagebox.showerror("Experiment failed", str(exc)))

        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, msg: str, frac: float) -> None:
        self.progress["value"] = frac * 100
        self.status.set(msg)

    def _on_cancelled(self) -> None:
        self.status.set("Cancelled — partial results not marked complete.")
        self._log("Run cancelled; no complete export written.")

    def _on_done(self, trials, summary, geometry, decision, meta, settings, out_dir) -> None:
        self._last_summary = summary
        self._last_geometry = geometry
        self._last_decision = decision
        self._last_trials = trials
        self._last_meta = meta
        self._last_settings = settings
        self._last_export_dir = out_dir
        self.progress["value"] = 100
        self.status.set(f"Complete — saved to {out_dir}")
        self._log(
            f"Done in {meta.get('elapsed_sec', 0):.1f}s — mode {meta.get('mode')} — "
            f"gallery dev/eval identities: {meta.get('gallery_dev_identities')}/"
            f"{meta.get('gallery_eval_identities')}."
        )
        self._fill_tree(summary, decision)

    def _fill_tree(self, summary, decision) -> None:
        for row in self.tree.get_children():
            self.tree.delete(row)
        if summary is None or not len(summary):
            return
        decisions = {int(r["disclosed_points"]): r for _, r in decision.iterrows()} if len(decision) else {}
        for _, row in summary.iterrows():
            if row.get("scenario") != "different_photo":
                continue
            if row.get("subset_points") != row.get("disclosed_points"):
                continue
            d = int(row["disclosed_points"])
            dec = decisions.get(d, {})
            self.tree.insert(
                "",
                tk.END,
                iid=str(d),
                values=(
                    d,
                    int(row.get("subset_points", d)),
                    row.get("scenario", ""),
                    f"{row.get('rank1_rate', 0):.1%}" if pd_notna(row.get("rank1_rate")) else "",
                    f"{row.get('top5_rate', 0):.1%}" if pd_notna(row.get("top5_rate")) else "",
                    f"{row.get('geometry_proxy_error_px', float('nan')):.2f}"
                    if pd_notna(row.get("geometry_proxy_error_px"))
                    else "",
                    dec.get("decision", ""),
                ),
            )

    def _on_tree_select(self, _evt=None) -> None:
        self.rank_text.delete("1.0", tk.END)
        if not self._runner or not self.tree.selection():
            return
        disclosed = int(self.tree.selection()[0])
        store = self._runner._ranking_records_for_ui
        if not store:
            return
        matches = [
            r
            for r in store
            if r.get("scenario") == "different_photo"
            and r.get("disclosed_points") == disclosed
            and r.get("subset_points") == disclosed
        ]
        if not matches:
            matches = [
                r
                for r in self._runner._rankings
                if r.get("disclosed_points") == disclosed and r.get("subset_points") == disclosed
            ]
        if not matches:
            return
        rec = matches[0]
        self.rank_text.insert(tk.END, f"Trial {rec.get('trial_id')}\n")
        self.rank_text.insert(tk.END, f"True person {rec.get('true_person')} rank {rec.get('true_rank')}\n\n")
        for i, ent in enumerate(rec.get("ranking", [])[:15]):
            self.rank_text.insert(
                tk.END,
                f"{i+1}. {ent['person_id']}  dist={ent['distance']:.4f}  img={ent['gallery_image']}\n",
            )

    def _cancel(self) -> None:
        if self._runner:
            self._runner.cancel()
            self.status.set("Cancellation requested…")

    def _export(self) -> None:
        if self._last_summary is None or self._runner is None:
            messagebox.showinfo("Export", "Run an experiment first.")
            return
        out = filedialog.askdirectory(title="Export results folder")
        if not out:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(out, f"landmark_privacy_{stamp}")
        self._runner.export_results(
            out_dir,
            self._last_trials,
            self._last_summary,
            self._last_geometry,
            self._last_decision,
            self._last_settings,
            self._last_meta,
        )
        plot_identification_rates(self._last_summary, os.path.join(out_dir, "chart_identification.png"))
        plot_geometry_error(self._last_geometry, os.path.join(out_dir, "chart_geometry.png"))
        self._log(f"Exported to {out_dir}")


def pd_notna(v) -> bool:
    try:
        import pandas as pd

        return bool(pd.notna(v))
    except Exception:
        return v is not None


def main() -> None:
    app = LandmarkPrivacyApp()
    app.mainloop()


if __name__ == "__main__":
    main()