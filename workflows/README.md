# Reproducibility Workflows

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
