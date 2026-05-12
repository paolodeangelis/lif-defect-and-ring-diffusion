# 1 CP2K AIMD Initial Sampling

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
