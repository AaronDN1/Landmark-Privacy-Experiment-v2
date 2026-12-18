# Landmark Privacy Experiment (MUCT)

Windows desktop tool to study **landmark-only** re-identification risk on the [MUCT](https://www.milbo.org/muct/) face dataset. Images are for preview and QA; the attack compares **coordinates of selected landmarks**, not pixels or synthesized faces.

All processing stays **on your machine** — nothing is uploaded.

## Quick start

1. Install [Python 3.10+](https://www.python.org/downloads/) and enable **Add to PATH**.
2. Download MUCT from [GitHub](https://github.com/StephenMilborrow/muct) (image archives + `muct-landmarks-v1.tar.gz`).
3. Extract so one folder contains camera subfolders `a`–`e` and `landmarks/muct76-opencv.csv`.
4. Double-click **`run.bat`** (creates `.venv`, installs deps, opens the UI).
5. Browse to your extracted folder → **Validate** → **Run experiment** → **Export last results**.

Example layout after extraction:

```text
C:\Data\muct_extracted\
  a\   i000qa-fn.jpg  ...
  b\
  c\
  d\
  e\
  landmarks\   muct76-opencv.csv  README.txt
```

**Academic use:** MUCT terms apply; check workplace policy before non-research use. Do not publish dataset photos in public reports.

## What the experiment does

- **Nested landmark sets** (5, 10, …, 68) in a fixed order documented in `docs/MUCT_LANDMARKS.md`.
- **Scenarios**
  - *Different photo* — probe is another image of the reference person; gallery is one image per person (probe identity excluded from gallery duplicates).
  - *Exact photo* — probe reuses the gallery image’s annotations (idealized strong attack).
  - *Multiple exposures* — mean landmarks from two probe photos vs gallery (requires ≥2 probe images per person).
  - *Confident match* — threshold tuned on development people (max false-positive rate configurable).
  - *Absent from gallery* — false claim rate when the true person is removed.
- **Splits** — people (not photos) divided into development / held-out evaluation with fixed seed `42`.
- **Methods** — attack comparison method chosen on development data (centroid Euclidean, inter-ocular normalized, Procrustes-aligned). Larger sets also evaluate nested subsets.
- **Geometry proxy** — linear prediction of withheld points from selected points (utility proxy, **not** face-image identification). At 68 points there is nothing left to predict.

Results are **conditional** on MUCT’s 276 subjects, lighting, manual markup, and chosen attacks — not safety in a million-person gallery.

## Tests (synthetic data)

```bat
run.bat
call .venv\Scripts\activate.bat
set PYTHONPATH=%CD%
python -m pytest tests -q
```

Synthetic images are generated under `tmp_path`; real MUCT photos are not required for unit tests.

## Manual launch

```bat
cd "Landmark Privacy Experiment v2"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
set PYTHONPATH=%CD%
python -m landmark_privacy.app
```

## Outputs

Each run auto-saves under **`results_runs/run_<timestamp>/`** (older `results_muct/` exports are unchanged). Files:

- `summary.csv`, `decision_table.csv`, `geometry_proxy.csv` — aggregate tables  
- `trials_summary.csv` — per-trial metrics (no full rankings)  
- `rankings.jsonl.gz` — full candidate order with distances  
- `settings.json` — settings, random seed, git commit, MUCT metadata  

## Modes

- **Cohort** — evaluates held-out people (default).  
- **Single reference** — uses the image chosen with **Pick Random** / **Choose reference** for that run.

Manual landmark counts (e.g. **17**) run when automatic sequence is unchecked.

## Limitations

- Small, controlled benchmark; does not measure identification from **rendered** face images.
- Manual landmarks and OpenCV coordinates; unavailable points on cameras b/c are skipped when using a/d/e only.
- Similarity scores are **not** calibrated probabilities.

See `docs/MUCT_LANDMARKS.md` for point-index documentation.