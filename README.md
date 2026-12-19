# Landmark Privacy Experiment (MUCT)

Windows desktop tool for a **landmark-only** privacy study on the [MUCT](https://www.milbo.org/muct/) face dataset. Attacks compare **selected landmark coordinates** (FGnet/XM2VTS 68-point order used by MUCT — not dlib/iBUG). Images are for preview and QA only; no face detector is required for the MUCT cohort experiment.

Processing stays **on your machine** — nothing is uploaded.

## Windows setup

1. Install [Python 3.10+](https://www.python.org/downloads/) with **Add Python to PATH**.
2. Extract MUCT so one folder contains cameras `a`–`e` and `landmarks/muct76-opencv.csv` (same layout as the official release).
3. Double-click **`run.bat`** in this project folder.
   - Creates `.venv` **in this folder** (moves with the project).
   - Installs dependencies on first run (or after `requirements.txt` changes), not on every launch.
4. In the UI: **Browse** → dataset folder → **Validate** → configure counts/criteria → **Run experiment**.

Manual launch (same folder as `run.bat`):

```bat
set PYTHONPATH=%CD%
.venv\Scripts\python -m landmark_privacy.app
```

## Cohort experiment workflow

1. Leave mode **Cohort (eval people)** for population-level exploratory results.
2. Use **automatic counts** `5, 10, …, 65, 68` or uncheck for a manual count (e.g. 17).
3. Exploratory criteria (defaults **5% rank-1**, **20% top-5**) are configurable — they are examples, not safety standards.
4. **Conservative assessment** (default) requires:
   - Wilson **95% upper bounds** on rank-1 and top-5 for **every nested subset attack** at each disclosed count (smaller subsets included).
   - The **idealized same-image / annotation-reuse** scenario unless you turn it off (then results are labeled conditional).
   - Enough **eval people** (default ≥20); missing scenarios or people → **insufficient evidence**, not a pass.
5. **Single reference** mode is **diagnostic only** — one person cannot justify a population pass.
6. Optional **geometry tolerance** (interocular-normalized withheld-point error) is required for a **validated** pass combined with privacy; without it, passes are **`privacy_only_preliminary`**.

**Pick random** / preview only changes the preview image; it does **not** switch cohort mode to single-reference.

## Reading outputs

Each run writes a **new** folder `results_runs/run_<timestamp>/` (existing folders, including legacy `results_muct/`, are not overwritten).

| File | Purpose |
|------|---------|
| `decision_table.csv` | Per disclosed count: `decision`, `population_pass`, `point_ids`, reasons, subset attack details |
| `summary.csv` | Rates by scenario, subset, Wilson bounds, confidence claim rates (with denominators) |
| `geometry_proxy.csv` | Withheld-landmark prediction error (proxy — not generated-face quality) |
| `trials_summary.csv` | One row per trial (reference image, gallery image, person, ranks) |
| `rankings.jsonl.gz` | Full candidate order per trial (`trial_id`, person, gallery image, distance) |
| `settings.json` | Seed, dataset path, code version, criteria, load exclusions |

**What results can establish:** Among tested counts and **exact point IDs** on MUCT, under the stated attacks and splits, which sets meet your **exploratory** bounds (plus optional geometry tolerance).

**What they cannot establish:** Universal safety, safety in a million-person gallery, or guarantees for untested counts or different landmark sets. Landmark count alone is insufficient — point identities, precision, and other released data matter.

See `docs/MUCT_LANDMARKS.md` for index order (MUCT does not measure ear landmarks).

## Tests

```bat
set PYTHONPATH=%CD%
.venv\Scripts\python -m pytest tests -q
```

Synthetic mini-MUCT fixtures are created in pytest temp dirs; real photos are not required.

Headless cohort (optional):

```bat
.venv\Scripts\python scripts\run_headless.py --dataset "C:\path\to\muct\extracted" --counts auto
```

## Limitations

- Controlled benchmark (276 identities, manual markup, selected cameras).
- Confidence thresholds are tuned on development people per attack, then applied to held-out present/absent tests — scores are not probabilities.
- Simulated query noise (`perturbation_sigma` in settings) is distinct from real detector error.