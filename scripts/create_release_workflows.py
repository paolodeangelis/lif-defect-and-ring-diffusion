#!/usr/bin/env python3
"""Create the ordered workflows/ front door in a staged LiF_repo."""

from __future__ import annotations

import argparse
from pathlib import Path


WORKFLOW_FILES = {
    "workflows/README.md": """# Reproducibility Workflows

This directory is the ordered entry point for the clean publication repository.
The original source folder names are preserved for traceability, but the workflow
folders explain how to run the release in a logical order.

Workflow order:

1. `0-Initial_Conf/`
2. `1-AIMD-cp2k/`
3. `2-DFT-QEspresso-PreProc/`
4. `3-DFT-QEspresso-SP/`
5. `5-NN_ForceFields-active_learning/`
6. `5-NN_ForceFields-final_model/`
7. `6-MD-simulations/`
8. `6-MD-finite_size_and_reaxff/`
9. `6-MD-postprocessing/`
10. `7-NEB/`
11. `8-PHONON-and-EOS/`
12. `9-CHARGE/`
13. `_NPJ_Rebuttal-validation/`

Heavy data are not stored in Git. Download/unpack the Zenodo payload beside the
repository and set `ZENODO_ROOT` before running workflows that need QE outputs,
DeepMD datasets, final models, or heavy MD support data.
""",
    "workflows/0-Initial_Conf/README.md": """# 0 Initial Configurations

Purpose: define relaxed LiF cells and starting structures for bulk, vacancy,
single-interstitial, and two-interstitial simulations.

Git inputs:

- `0-Initial_Conf/0-cu-relax/`
- `6-MD/_init_conf/`
- lightweight setup files preserved under the `6-MD/` simulation folders

Zenodo inputs: none required for relaxed structures.
""",
    "workflows/1-AIMD-cp2k/README.md": """# 1 CP2K AIMD Initial Sampling

Purpose: preserve the lightweight CP2K AIMD inputs used to generate initial
bulk, interstitial, and vacancy sampling before QE single-point relabelling.

Git inputs:

- `1-AIMD-cp2k/sys0-bulk_conv3x3x3/*/LiF.inp`
- `1-AIMD-cp2k/sys1-interstitials_conv_unit_cell/*/LiF.inp`
- `1-AIMD-cp2k/sys2-vacancies_conv_unit_cell/*/LiF.inp`
- matching `run.sh`, `run.slurm`, and `POTENTIAL_UserDef` files where present

Zenodo inputs:

- CP2K trajectories/restarts only if you decide to publish raw AIMD provenance.
  Final training labels are traced through QE/DeepMD instead.
""",
    "workflows/2-DFT-QEspresso-PreProc/README.md": """# 2 DFT Quantum ESPRESSO Preprocessing

Purpose: document QE convergence/preprocessing inputs used before single-point labelling.

Git inputs:

- `2-DFT-QEspresso-PreProc/`

Zenodo inputs: none unless convergence outputs are intentionally archived.
""",
    "workflows/3-DFT-QEspresso-SP/README.md": """# 3 DFT Quantum ESPRESSO Single-Point Labelling

Purpose: reproduce or audit the Quantum ESPRESSO single-point labels used for
DeepMD training.

Git inputs:

- `3-DFT-QEspresso-SP/`
- `3.2-DFT-QEspresso-vac1/`
- `3.3-DFT-QEspresso-int2/`
- `scripts/validate_training_provenance.py`

Zenodo inputs:

- `final/qe_provenance/AIMD/`
- `final/qe_provenance/active_learning/`
""",
    "workflows/5-NN_ForceFields-active_learning/README.md": """# 5 NN ForceFields Active Learning

Purpose: document active-learning rounds and configuration selection while
preserving the `sys0/sys1/sys2/sys3` structure.

Git inputs:

- `5-NN_ForceFields/sys*/README.codex.md`
- `5-NN_ForceFields/sys*/*.ipynb`
- `5-NN_ForceFields/codex_notebooks/`
- `5-NN_ForceFields/codex_active_learning_template/`
- `manifests/active_learning_rounds.tsv`

Zenodo inputs:

- `final/active_learning_extracted_configs/`
- `final/qe_provenance/active_learning/`
""",
    "workflows/5-NN_ForceFields-final_model/README.md": """# 5 NN ForceFields Final Model And Dataset

Main commands:

```bash
python3 scripts/inspect_final_training_data.py --write
python3 scripts/archive_to_zenodo.py --dest /tmp/LiF_zenodo_dryrun
```

Git inputs:

- `5-NN_ForceFields/full/04-final_20240408/*-model/*.json`
- `manifests/final_training_systems.tsv`

Zenodo inputs:

- `final/mlip/04-final_20240408/`
- `final/deepmd_training_data/`
""",
    "workflows/6-MD-simulations/README.md": """# 6 MD Simulations

Purpose: preserve LAMMPS/PLUMED inputs for bulk, vacancy, interstitial, and ring
MLIP molecular dynamics while keeping heavy trajectories out of Git.

Git inputs:

- `6-MD/template*/`
- `6-MD/0-bulk*/`, `6-MD/1-int_1*/`, `6-MD/2-int_2*/`
- `6-MD/3-vac_1*/`, `6-MD/4-vac_1_bias*/`
- `6-MD/scripts/`

Model convention:

```bash
export ZENODO_ROOT=/path/to/LiF_MLIP_Zenodo
export FF_ROOTDIR=$ZENODO_ROOT/final/mlip/04-final_20240408
```
""",
    "workflows/6-MD-finite_size_and_reaxff/README.md": """# 6 MD Finite Size And ReaxFF Checks

Purpose: preserve simulation inputs used for finite-size checks and the ReaxFF
comparison reported with the article.

Git inputs:

- `6-MD/0-bulk_reaxff/`
- `6-MD/1.2-int_1_box*/`
- `6-MD/1.4-int_1_small/`
- `6-MD/2.1-int_2/`
- `6-MD/2.2-int_2*/`
- `6-MD/4-vac_1_bias_2/`
- `6-MD/4-vac_1_bias_leonardo/`

Zenodo inputs:

- heavy trajectories, restart files, COLVAR/KERNELS, and derived FES/RDF files
  if the published plots must be regenerated without rerunning MD.
""",
    "workflows/6-MD-postprocessing/README.md": """# 6 MD Article Postprocessing

Purpose: regenerate article analysis tables and figures from cleaned notebooks.

Git inputs:

- `6-MD/codex_notebooks/`
- `6-MD/pp_int/model.pkl`
- `6-MD/pp_int/model_ring.pkl`

Audit command:

```bash
python3 scripts/audit_codex_notebooks.py
```
""",
    "workflows/7-NEB/README.md": """# 7 NEB Validation

Purpose: preserve QE and LAMMPS NEB inputs for migration pathways and validation
figures.

Git inputs:

- `7-NEB/qe/`, `7-NEB/lammps/`, `7-NEB/ts/`
- `7-NEB_v2/qe/`, `7-NEB_v2/lammps/`
- `7-NEB/*.ipynb`, `7-NEB_v2/*.ipynb`, `7-NEB/neb_*.py`

Zenodo inputs:

- NEB outputs/logs if you want to reproduce figures without rerunning NEB.
""",
    "workflows/8-PHONON-and-EOS/README.md": """# 8 Phonon And EOS Validation

Purpose: preserve phonon, equation-of-state, and model-comparison inputs used
for validation/rebuttal figures.

Git inputs:

- `8-PHONON/`
- `_NPJ_Rebuttal/phonon/`
- `_NPJ_Rebuttal/eq_state/`
- `_NPJ_Rebuttal/rev3/`

Zenodo inputs:

- phonon/EOS output data if plots should be regenerated without rerunning QE,
  LAMMPS, or DeepMD calculations.
""",
    "workflows/9-CHARGE/README.md": """# 9 Charge Analysis

Purpose: reproduce charge/ring electronic analysis supporting the ring-formation
interpretation.

Git inputs:

- `9-CHARGE/`
- `6-MD/8.1-charge_article.ipynb`
- `6-MD/codex_notebooks/codex-charge-ring_article.ipynb`

Zenodo inputs:

- `charge_support_data/`
""",
    "workflows/_NPJ_Rebuttal-validation/README.md": """# NPJ Rebuttal Validation And Finite-Size Analysis

Purpose: preserve additional article/revision calculations that are used in the
manuscript or supplementary material but are not part of the final MLIP training
repo path.

Git inputs:

- `_NPJ_Rebuttal/NEB/`
- `_NPJ_Rebuttal/bader/`
- `_NPJ_Rebuttal/data/`
- `_NPJ_Rebuttal/eq_state/`
- `_NPJ_Rebuttal/multi_box/`
- `_NPJ_Rebuttal/phonon/`
- `_NPJ_Rebuttal/rev1/`
- `_NPJ_Rebuttal/rev3/`
- `_NPJ_Rebuttal/_templates/`

Zenodo inputs:

- heavy outputs for Bader charge, finite-size MD, phonon, EOS, and NEB if they
  are needed to reproduce plots without rerunning.
""",
}


def create_workflows(dest: Path) -> list[Path]:
    written = []
    for rel, text in WORKFLOW_FILES.items():
        path = dest / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    args = parser.parse_args()
    written = create_workflows(args.dest.resolve())
    print(f"wrote_workflow_files={len(written)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
