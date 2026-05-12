# 6-MD Workflow

This folder contains the LAMMPS/DeepMD/PLUMED molecular-dynamics inputs and
post-processing notebooks for the article.

Publication layout:

- keep template and case subdirectories so paths remain close to the working tree
- keep lightweight inputs, scripts, notebooks, classifier models, and README notes
- exclude heavy dumps, restarts, QE outputs, DeepMD datasets, and large derived arrays from Git
- store heavy data needed for rerunning notebooks in the Zenodo payload

Model path convention:

```bash
export ZENODO_ROOT=/path/to/LiF_MLIP_Zenodo
export FF_ROOTDIR=$ZENODO_ROOT/final/mlip/04-final_20240408
```

Publishable LAMMPS inputs should resolve committee models as:

```text
$FF_ROOTDIR/0-model/frozen_model_compressed.pb
$FF_ROOTDIR/1-model/frozen_model_compressed.pb
$FF_ROOTDIR/2-model/frozen_model_compressed.pb
$FF_ROOTDIR/3-model/frozen_model_compressed.pb
```

Before release, run:

```bash
python3 scripts/scan_lammps_model_paths.py
python3 scripts/audit_codex_notebooks.py
```

Clean notebooks live in `6-MD/codex_notebooks/` and write derived outputs under
`6-MD/codex_outputs/`.
