#!/usr/bin/env python3
"""Create cleaned active-learning monitoring/selection notebooks."""

from __future__ import annotations

import json
from pathlib import Path


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.splitlines()]}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.splitlines()],
    }


def nb(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP = """from pathlib import Path
import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

REPO_ROOT = Path(os.environ.get("REPO_ROOT", Path.cwd())).resolve()
if REPO_ROOT.name == "codex_notebooks":
    REPO_ROOT = REPO_ROOT.parents[1]
elif REPO_ROOT.name == "5-NN_ForceFields":
    REPO_ROOT = REPO_ROOT.parent

NN_DIR = REPO_ROOT / "5-NN_ForceFields"
OUT_ROOT = NN_DIR / "codex_outputs"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
RUN_HEAVY = False
print(f"REPO_ROOT = {REPO_ROOT}")
print(f"NN_DIR    = {NN_DIR}")
print(f"OUT_ROOT  = {OUT_ROOT}")
"""


def write(path: Path, cells: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    out_dir = Path("5-NN_ForceFields/codex_notebooks")

    monitoring = [
        md("""# codex-active-learning-monitoring

Clean active-learning monitoring notebook.

Purpose:
- preserve the main active-learning directory structure (`sys0`, `sys1`, `sys2`, `sys3`, `*-Round`, `dyn`, `refinement`)
- monitor training curves and committee model-deviation files
- create compact CSV summaries for the clean repo

Original notebooks used for context:
- `5-NN_ForceFields/pp_training.ipynb`
- `5-NN_ForceFields/full/compare_models.ipynb`
- `5-NN_ForceFields/sys*/compare_models.ipynb`"""),
        code(SETUP),
        md("""## Active-learning structure to preserve

Each active-learning system follows the same high-level shape:

```text
5-NN_ForceFields/sysX/
  NN-Round/
    0-model/ ... 3-model/
    dyn/
      ... model_devi.out ...
    refinement/
      NNMD-confs/
      QE-dft/
      data/train/
```

For Git publication we keep templates, scripts, JSON inputs, notebooks, and README notes. Heavy `dyn`, `QE-dft`, `NNMD-confs`, and DeepMD `data/train` belong in Zenodo if they are part of the final training/provenance."""),
        code("""round_dirs = sorted(NN_DIR.glob("sys[0-9]/*-Round*"))
summary = []
for rd in round_dirs:
    summary.append({
        "round": str(rd.relative_to(NN_DIR)),
        "model_dirs": len(list(rd.glob("*-model"))),
        "has_dyn": (rd / "dyn").exists(),
        "has_refinement": (rd / "refinement").exists(),
        "model_devi_files": len(list((rd / "dyn").glob("**/model_devi.out"))) if (rd / "dyn").exists() else 0,
    })
round_summary = pd.DataFrame(summary)
round_summary.to_csv(OUT_ROOT / "active_learning_round_summary.csv", index=False)
round_summary.head(20)"""),
        md("""## Training-curve monitor

Collect `lcurve.out` files from model directories. This is a lightweight diagnostic for whether a round trained successfully. It does not copy model binaries."""),
        code("""lcurve_rows = []
for path in sorted(NN_DIR.glob("sys[0-9]/*-Round*/*-model/lcurve.out")):
    try:
        df = pd.read_csv(path, delim_whitespace=True, comment="#", header=None)
    except Exception:
        continue
    lcurve_rows.append({
        "path": str(path.relative_to(NN_DIR)),
        "rows": len(df),
        "last_step": df.iloc[-1, 0] if len(df) else np.nan,
        "last_train_loss": df.iloc[-1, 1] if len(df) and df.shape[1] > 1 else np.nan,
    })
lcurve_summary = pd.DataFrame(lcurve_rows)
lcurve_summary.to_csv(OUT_ROOT / "active_learning_lcurve_summary.csv", index=False)
lcurve_summary.head()"""),
        md("""## Model-deviation monitor

This indexes `model_devi.out` files. The configuration-selection notebook uses these files to choose frames for QE single-point refinement."""),
        code("""dev_rows = []
for path in sorted(NN_DIR.glob("sys[0-9]/*-Round*/dyn/**/model_devi.out")):
    try:
        df = pd.read_csv(path, delim_whitespace=True, comment="#", header=None)
    except Exception:
        continue
    dev_rows.append({
        "path": str(path.relative_to(NN_DIR)),
        "rows": len(df),
        "max_value": float(df.select_dtypes(include=[np.number]).max().max()) if len(df) else np.nan,
    })
dev_summary = pd.DataFrame(dev_rows)
dev_summary.to_csv(OUT_ROOT / "active_learning_model_deviation_summary.csv", index=False)
dev_summary.head()"""),
    ]

    selection = [
        md("""# codex-active-learning-conf-selection

Clean template for active-learning configuration selection and extraction.

Purpose:
- document the frame-selection logic from `conf_selection*.ipynb`
- keep one reusable template rather than publishing every round notebook
- write selected frame manifests and extracted configurations under a controlled output folder

Original notebooks used for context:
- `5-NN_ForceFields/conf_selection_v2.ipynb`
- `5-NN_ForceFields/sys0/conf_selection_v2.ipynb`
- `5-NN_ForceFields/sys1/conf_selection_int_v2.ipynb`
- `5-NN_ForceFields/sys2/conf_selection_vac.ipynb`
- `5-NN_ForceFields/sys2/conf_selection_vac_TS*.ipynb`"""),
        code(SETUP),
        md("""## Choose one representative round

Set `SYSTEM`, `ROUND`, and `FAMILY_GLOB` before running. This notebook is a template for the selection logic, not a command to publish every active-learning round in Git."""),
        code("""SYSTEM = "sys1"
ROUND = "18-Round"
FAMILY = "01-int2"
FAMILY_GLOB = "*int2*"

ROUND_DIR = NN_DIR / SYSTEM / ROUND
DYN_DIR = ROUND_DIR / "dyn"
REFINEMENT_DIR = ROUND_DIR / "refinement" / FAMILY
OUT_DIR = OUT_ROOT / "conf_selection" / SYSTEM / ROUND / FAMILY
OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"ROUND_DIR exists: {ROUND_DIR.exists()} -> {ROUND_DIR}")
print(f"DYN_DIR exists: {DYN_DIR.exists()} -> {DYN_DIR}")
print(f"OUT_DIR: {OUT_DIR}")"""),
        md("""## Read model deviation files

The original notebooks bin model-deviation values and choose configurations from selected intervals. This cell builds a tidy table from matching `model_devi.out` files."""),
        code("""paths = sorted(DYN_DIR.glob(f"**/{FAMILY_GLOB}/model_devi.out"))
if not paths:
    paths = sorted(DYN_DIR.glob("**/model_devi.out"))

frames = []
for path in paths:
    try:
        df = pd.read_csv(path, delim_whitespace=True, comment="#", header=None)
    except Exception:
        continue
    df["source"] = str(path.relative_to(NN_DIR))
    df["frame_index"] = np.arange(len(df))
    frames.append(df)

model_dev = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
model_dev.to_csv(OUT_DIR / "model_deviation_table.csv", index=False)
model_dev.head()"""),
        md("""## Select candidate frames

This is a conservative cleaned version of the original random selection cells. Adjust `VALUE_COLUMN`, thresholds, and `N_SELECT` for the specific round. The output is a manifest, not extracted structures yet."""),
        code("""VALUE_COLUMN = 1
LOW = None
HIGH = None
N_SELECT = 100
SEED = 20240408

if model_dev.empty:
    selected = pd.DataFrame()
else:
    values = model_dev.iloc[:, VALUE_COLUMN]
    mask = pd.Series(True, index=model_dev.index)
    if LOW is not None:
        mask &= values >= LOW
    if HIGH is not None:
        mask &= values <= HIGH
    pool = model_dev.loc[mask].copy()
    selected = pool.sample(n=min(N_SELECT, len(pool)), random_state=SEED) if len(pool) else pool

selected.to_csv(OUT_DIR / "selected_frames_manifest.csv", index=False)
selected.head()"""),
        md("""## Extract configurations

The original notebooks read LAMMPS trajectories, recover selected frames, and write configuration files under `NNMD-confs/` for QE SP. Keep this cell disabled until the round paths and selected frames are checked."""),
        code("""print("Extraction is intentionally not automatic in this cleaned notebook.")
print("Check selected_frames_manifest.csv first, then port the exact extraction call from the original conf_selection notebook.")
print("Expected final output folder for a round:")
print(REFINEMENT_DIR / "NNMD-confs")"""),
    ]

    write(out_dir / "codex-active-learning-monitoring.ipynb", monitoring)
    write(out_dir / "codex-active-learning-conf-selection.ipynb", selection)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
