#!/usr/bin/env python3
"""Create cleaned post-processing driver notebooks for 6-MD/pp_int workflows."""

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


def notebook(cells: list[dict]) -> dict:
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
import subprocess
import pandas as pd
import numpy as np

REPO_ROOT = Path(os.environ.get("REPO_ROOT", Path.cwd())).resolve()
if REPO_ROOT.name == "pp_int":
    REPO_ROOT = REPO_ROOT.parents[1]
elif REPO_ROOT.name == "6-MD":
    REPO_ROOT = REPO_ROOT.parent

MD_DIR = REPO_ROOT / "6-MD"
PP_INT = MD_DIR / "pp_int"
OUT_ROOT = MD_DIR / "codex_outputs" / "pp_int"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

RUN_HEAVY = False
print(f"REPO_ROOT = {REPO_ROOT}")
print(f"OUT_ROOT  = {OUT_ROOT}")
"""


def write_nb(path: Path, cells: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(notebook(cells), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    out_dir = Path("6-MD/codex_notebooks")

    li_cells = [
        md("""# codex-Li-identification

Clean driver for the Li/interstitial identification workflow.

Purpose:
- use the trained SOAP classifier in `6-MD/pp_int/model.pkl`
- run `6-MD/get_int_soap.py` on LAMMPS dump trajectories
- write one interstitial Li atom id per frame
- convert the id sequence into pair labels with `6-MD/convert_to_pairs.py`

The heavy commands are not executed unless `RUN_HEAVY = True`. Set the trajectory glob below before running on full data."""),
        code(SETUP),
        md("""## Required Inputs

- LAMMPS dump files, usually like `6-MD/1-int_1/<T>K/dump.*./dump*.lammpstrj`
- classifier model: `6-MD/pp_int/model.pkl`
- scripts:
  - `6-MD/get_int_soap.py`
  - `6-MD/convert_to_pairs.py`

Outputs go to `6-MD/codex_outputs/pp_int/li_identification/`."""),
        code("""CASE = "1-int_1"
TEMPERATURE = "450.0K"
DUMP_GLOB = MD_DIR / CASE / TEMPERATURE / "dump.*." / "dump*.lammpstrj"
MODEL = PP_INT / "model.pkl"
OUT_DIR = OUT_ROOT / "li_identification" / CASE / TEMPERATURE
OUT_DIR.mkdir(parents=True, exist_ok=True)

dump_files = sorted(DUMP_GLOB.parent.parent.glob(f"{DUMP_GLOB.parent.name}/{DUMP_GLOB.name}"))
print(f"candidate dump files: {len(dump_files)}")
for path in dump_files[:5]:
    print(path.relative_to(REPO_ROOT))
print(f"model exists: {MODEL.exists()} -> {MODEL}")"""),
        md("""## Step 1: classify interstitial Li per frame

`get_int_soap.py` reads each dump frame, computes SOAP descriptors centered on Li atoms, applies `model.pkl`, and writes `<dump>_int_soap.txt`."""),
        code("""cmd = [
    "python3", str(MD_DIR / "get_int_soap.py"),
    "-f", *map(str, dump_files),
    "-o", str(OUT_DIR),
    "-m", str(MODEL),
]
print(" ".join(cmd[:8]), "...")
if RUN_HEAVY and dump_files:
    subprocess.run(cmd, check=True)"""),
        md("""## Step 2: convert interstitial id sequence to pairs

`convert_to_pairs.py` turns a one-id-per-frame file into pair-state rows. These pair files are later used by pair-distance and dwell-time postprocessing."""),
        code("""id_files = sorted(OUT_DIR.glob("*_int_soap.txt"))
PAIR_OUT = OUT_DIR / "pairs"
PAIR_OUT.mkdir(parents=True, exist_ok=True)
cmd = ["python3", str(MD_DIR / "convert_to_pairs.py"), "-f", *map(str, id_files), "-o", str(PAIR_OUT)]
print("id files:", len(id_files))
print(" ".join(cmd[:8]), "...")
if RUN_HEAVY and id_files:
    subprocess.run(cmd, check=True)"""),
        md("""## Quick Output Index

This cell summarizes generated id/pair files. It is safe to run even before heavy processing."""),
        code("""summary = pd.DataFrame({
    "int_soap_file": [str(p.relative_to(MD_DIR)) for p in sorted(OUT_DIR.glob("*_int_soap.txt"))],
})
summary.to_csv(OUT_DIR / "li_identification_manifest.csv", index=False)
summary.head()"""),
    ]

    ring_cells = [
        md("""# codex-ring-identification

Clean driver for ring/interstitial-pair identification.

Purpose:
- use `6-MD/pp_int/model_ring.pkl`
- run `6-MD/get_ring_soap.py` for ring COM, unwrapped COM, inertia, and diameter from a dump
- optionally run `6-MD/frodo.py` for environment-similarity ring descriptors

The heavy commands are guarded by `RUN_HEAVY = False`."""),
        code(SETUP),
        md("""## Required Inputs

- ring simulation dump files, usually `6-MD/2-int_2/<T>K/dump.*./dump*.lammpstrj`
- classifier model: `6-MD/pp_int/model_ring.pkl`
- reference perfect structure for `frodo.py`: `6-MD/_init_conf/LiF_conventional_relaxed_5x5x5.cif`
- matching `in.lammps` for timestep/dump frequency when using `frodo.py`

Outputs:
- `pp_ring/ring_coms_<dump>.csv`
- `pp_ring/ring_inertia_raw_<dump>.csv`
- `pp_ring/ring_diameter_<dump>.csv`
- `frodo_ring/ring.csv`, `com.csv`, `unw_com.csv`, `I*.csv`, `momentum.csv`, `ring.xyz`"""),
        code("""CASE = "2-int_2"
TEMPERATURE = "450.0K"
DUMP_GLOB = MD_DIR / CASE / TEMPERATURE / "dump.*." / "dump*.lammpstrj"
MODEL_RING = PP_INT / "model_ring.pkl"
REFERENCE = MD_DIR / "_init_conf" / "LiF_conventional_relaxed_5x5x5.cif"
IN_LAMMPS = MD_DIR / CASE / TEMPERATURE / "in.lammps"
OUT_DIR = OUT_ROOT / "ring_identification" / CASE / TEMPERATURE
OUT_DIR.mkdir(parents=True, exist_ok=True)

dump_files = sorted(DUMP_GLOB.parent.parent.glob(f"{DUMP_GLOB.parent.name}/{DUMP_GLOB.name}"))
print(f"candidate dump files: {len(dump_files)}")
for path in dump_files[:5]:
    print(path.relative_to(REPO_ROOT))
print(f"model exists: {MODEL_RING.exists()} -> {MODEL_RING}")
print(f"reference exists: {REFERENCE.exists()} -> {REFERENCE}")"""),
        md("""## Step 1: SOAP ring COM and descriptors

`get_ring_soap.py` writes the ring center of mass and raw geometry descriptors into a `pp_ring/` folder beside each dump file."""),
        code("""cmd = [
    "python3", str(MD_DIR / "get_ring_soap.py"),
    "-f", *map(str, dump_files),
    "-m", str(MODEL_RING),
    "-k", "4",
]
print(" ".join(cmd[:8]), "...")
if RUN_HEAVY and dump_files:
    subprocess.run(cmd, check=True)"""),
        md("""## Step 2: FRODO ring descriptor workflow

`frodo.py` computes environment-similarity ring descriptors and writes COM, unwrapped COM, inertia axes, momentum, radius/MSD, and an XYZ ring trajectory. This is separate from the SOAP classifier path and is useful for ring COM and collective descriptor analysis."""),
        code("""FRODO_OUT = OUT_DIR / "frodo_ring"
FRODO_OUT.mkdir(parents=True, exist_ok=True)
cmd = [
    "python3", str(MD_DIR / "frodo.py"),
    "-i", str(IN_LAMMPS),
    "-ref", str(REFERENCE),
    "-t", *map(str, dump_files[:1]),
    "-o", str(FRODO_OUT),
    "-r", "0:10:100",
]
print(" ".join(cmd[:10]), "...")
if RUN_HEAVY and dump_files:
    subprocess.run(cmd, check=True)"""),
        md("""## Quick Output Index"""),
        code("""existing = sorted((MD_DIR / CASE / TEMPERATURE).glob("dump.*./pp_ring/ring_coms_*.csv"))
summary = pd.DataFrame({"ring_com_file": [str(p.relative_to(MD_DIR)) for p in existing]})
summary.to_csv(OUT_DIR / "ring_identification_manifest.csv", index=False)
summary.head()"""),
    ]

    dwell_cells = [
        md("""# codex-dwell-ring-com

Clean notebook for dwell-time summaries and ring COM aggregation.

Purpose:
- document how dwell CSVs are produced by `get_int_pair_pdf.py`
- summarize dwell-time CSVs used by `7.1-dwell_article.ipynb`
- collect ring COM outputs produced by `get_ring_soap.py` / `frodo.py`

The heavy pair-distance/dwell command is guarded by `RUN_HEAVY = False`."""),
        code(SETUP),
        md("""## Required Inputs

Dwell inputs:
- pair files from `convert_to_pairs.py`, named like `*_int_soap_pairs.txt`
- LAMMPS dump files used to compute pair distances
- reference structure for ghost-center distance logic
- script `6-MD/get_int_pair_pdf.py`

Ring COM inputs:
- `pp_ring/ring_coms_*.csv`
- optional FRODO `com.csv` and `unw_com.csv`

Outputs go to `6-MD/codex_outputs/pp_int/dwell_ring_com/`."""),
        code("""OUT_DIR = OUT_ROOT / "dwell_ring_com"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CASE = "1-int_1"
TEMPERATURES = [250.0, 300.0, 350.0, 400.0, 450.0]
REFERENCE = MD_DIR / "_init_conf" / "LiF_conventional_relaxed_5x5x5.cif"
print(f"reference exists: {REFERENCE.exists()}")"""),
        md("""## Step 1: produce dwell CSVs when needed

`get_int_pair_pdf.py` reads pair files and trajectory dumps, computes pair-distance collective variables, and writes `_dwell.csv` files. The exact command depends on the run folder and pair file list; inspect the printed candidates before enabling `RUN_HEAVY`."""),
        code("""pair_files = sorted((MD_DIR / CASE).glob("*/dump.*./pp_int/*_int_soap_pairs.txt"))
print("candidate pair files:", len(pair_files))
for path in pair_files[:5]:
    print(path.relative_to(MD_DIR))

cmd = [
    "python3", str(MD_DIR / "get_int_pair_pdf.py"),
    "-f", *map(str, pair_files[:1]),
    "-o", str(OUT_DIR / "dwell_generated"),
    "-r", str(REFERENCE),
]
print(" ".join(cmd[:10]), "...")
if RUN_HEAVY and pair_files:
    subprocess.run(cmd, check=True)"""),
        md("""## Step 2: aggregate existing dwell CSV files

This mirrors the paper notebook logic but writes tidy CSV summaries so the result can be checked and reused."""),
        code("""rows = []
for T in TEMPERATURES:
    pattern = MD_DIR / CASE / f"{T:.1f}K" / "dump.*." / "pp_int" / "*_dwell.csv"
    files = sorted(pattern.parent.parent.glob(f"{pattern.parent.name}/{pattern.name}"))
    for path in files:
        df = pd.read_csv(path)
        if "dwell_time" not in df:
            continue
        grouped = df.groupby("center", dropna=False)["dwell_time"].agg(["count", "mean", "std"]).reset_index()
        grouped["temperature_K"] = T
        grouped["source"] = str(path.relative_to(MD_DIR))
        rows.append(grouped)

if rows:
    dwell_summary = pd.concat(rows, ignore_index=True)
else:
    dwell_summary = pd.DataFrame(columns=["center", "count", "mean", "std", "temperature_K", "source"])

dwell_summary.to_csv(OUT_DIR / "dwell_summary.csv", index=False)
dwell_summary.head()"""),
        md("""## Step 3: collect ring COM files

This indexes ring COM outputs from `get_ring_soap.py`. It does not recompute heavy descriptors."""),
        code("""ring_rows = []
for path in sorted(MD_DIR.glob("2*-int_2/*K/dump.*./pp_ring/ring_coms_*.csv")):
    try:
        df = pd.read_csv(path)
    except Exception:
        continue
    df["source"] = str(path.relative_to(MD_DIR))
    ring_rows.append(df)

if ring_rows:
    ring_com = pd.concat(ring_rows, ignore_index=True)
else:
    ring_com = pd.DataFrame()

ring_com.to_csv(OUT_DIR / "ring_com_index.csv", index=False)
ring_com.head()"""),
    ]

    charge_cells = [
        md("""# codex-charge-ring_article

Clean driver for the charge analysis supporting the ring-diffusion interpretation.

Purpose:
- connect the article charge notebook `6-MD/8.1-charge_article.ipynb` with the reproducible charge workflow in `9-CHARGE/`
- document where QE/Bader or charge post-processing inputs are expected
- collect existing charge tables into a compact index for checking before publication

The heavy charge reconstruction steps are not run unless `RUN_HEAVY = True`."""),
        code(SETUP + """
CHARGE_DIR = REPO_ROOT / "9-CHARGE"
OUT_DIR = MD_DIR / "codex_outputs" / "charge_ring"
OUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"CHARGE_DIR = {CHARGE_DIR}")
"""),
        md("""## Required Inputs

- `9-CHARGE/0-mk_in_conf.ipynb`: prepares charge-analysis configurations
- `9-CHARGE/1-pp_charge.ipynb`: post-processes charge data
- `6-MD/8.1-charge_article.ipynb`: article-level plotting/analysis
- QE/Bader outputs used for charge evolution before and after ring formation

Heavy QE/Bader outputs should be staged in Zenodo; the Git repo keeps notebooks, scripts, templates, and small summary tables."""),
        code("""charge_notebooks = sorted(CHARGE_DIR.glob("*.ipynb"))
article_charge = MD_DIR / "8.1-charge_article.ipynb"
for path in charge_notebooks + [article_charge]:
    print(path.relative_to(REPO_ROOT), path.exists())
"""),
        md("""## Index Existing Charge Tables

This searches for lightweight charge tables already produced in the workspace. It does not copy heavy QE outputs."""),
        code("""rows = []
for root in [CHARGE_DIR, MD_DIR]:
    for path in sorted(root.glob("**/*")):
        if path.is_file() and path.suffix.lower() in {".csv", ".dat", ".txt"} and "charge" in path.name.lower():
            rows.append({
                "path": str(path.relative_to(REPO_ROOT)),
                "bytes": path.stat().st_size,
            })

charge_index = pd.DataFrame(rows)
charge_index.to_csv(OUT_DIR / "charge_table_index.csv", index=False)
charge_index.head(20)
"""),
        md("""## Publication Check

Before release, confirm that every charge table used for the ring figure can be regenerated from the Zenodo QE/Bader payload or is included as a lightweight derived table in the Git repo."""),
        code("""print("Check 1: 9-CHARGE notebooks/scripts included in Git candidates.")
print("Check 2: heavy QE/Bader charge outputs staged in Zenodo if needed.")
print("Check 3: article charge plots write to 6-MD/codex_outputs/charge_ring/.")
"""),
    ]

    write_nb(out_dir / "codex-Li-identification.ipynb", li_cells)
    write_nb(out_dir / "codex-ring-identification.ipynb", ring_cells)
    write_nb(out_dir / "codex-dwell-ring-com.ipynb", dwell_cells)
    write_nb(out_dir / "codex-charge-ring_article.ipynb", charge_cells)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
