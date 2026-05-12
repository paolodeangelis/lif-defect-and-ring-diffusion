# 6 MD Simulations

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
