# template_bias_vac_leonardo

Publication note for this simulation template/case folder.

Scanner status: `needs review before publication`

Model versions currently referenced:

- no explicit model version found by scanner

Expected publication model root:

```bash
export ZENODO_ROOT=/path/to/LiF_MLIP_Zenodo
export FF_ROOTDIR=$ZENODO_ROOT/final/mlip/04-final_20240408
```

If this folder contains `in.multi.diffusion` or `in.lammps`, check that the
DeepMD `pair_style` line uses the four compressed committee models under
`$FF_ROOTDIR`.

Heavy files such as dumps, restarts, logs, and model-deviation outputs are not
Git material. Keep only inputs/templates/scripts here; use Zenodo for data
needed to reproduce article analyses.
