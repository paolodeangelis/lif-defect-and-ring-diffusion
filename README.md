<div align="center">

# Exploring Lithium Diffusion in LiF with Machine Learning Potentials

### From Point Defects to Collective Ring Diffusion

</div>

[![Repository][repo-badge]][repo-url]
[![Article][article-badge]][article-url]
[![Zenodo][zenodo-badge]][zenodo-url]
[![DOI][doi-badge]][article-doi-url]
[![License][license-badge]][license-url]

This repository contains the lightweight inputs, scripts, notebooks, manifests,
and workflow documentation needed to reproduce the LiF machine-learned
interatomic potential (MLIP) study.

Heavy artifacts are distributed separately through Zenodo: Quantum ESPRESSO
outputs, DeepMD training datasets, final DeepMD model files, and selected heavy
post-processing data. This split keeps Git usable while preserving the full
DFT-to-MLIP provenance.


## Repository Contents

- `workflows/`: ordered entry points for each reproducibility stage.
- `0-Initial_Conf/`: relaxed primitive and conventional LiF structures.
- `1-AIMD-cp2k/`: lightweight CP2K AIMD inputs used for initial sampling.
- `2-DFT-QEspresso-PreProc/`: QE preprocessing and convergence helpers.
- `3-DFT-QEspresso-SP/`, `3.2-*`, `3.3-*`: QE single-point labelling scripts and inputs.
- `5-NN_ForceFields/`: active-learning notebooks/templates and final DeepMD training JSON files.
- `6-MD/`: LAMMPS/PLUMED MD inputs, post-processing scripts, and cleaned article notebooks.
- `7-NEB/`, `7-NEB_v2/`: NEB validation inputs and analysis.
- `8-PHONON/`: phonon validation inputs and notebooks.
- `9-CHARGE/`: charge/Bader/ring electronic analysis workflow.
- `_NPJ_Rebuttal/`: additional validation and finite-size calculations used in the article/revision.
- `scripts/`: staging, validation, notebook-generation, and audit scripts.
- `manifests/`: machine-readable file lists, provenance maps, and audit outputs.

## Data From Zenodo

Download and unpack the Zenodo payload beside this repository, then set:

```bash
export ZENODO_ROOT=/path/to/LiF_MLIP_Zenodo
export FF_ROOTDIR=$ZENODO_ROOT/final/mlip/04-final_20240408
```

Expected Zenodo content:

- `final/mlip/04-final_20240408/`: four final DeepMD committee models.
- `final/deepmd_training_data/`: training datasets referenced by final `input.json`.
- `final/qe_provenance/`: QE `.pwo` outputs used for dataset provenance.
- `final/active_learning_extracted_configs/`: selected active-learning configurations.
- `md_support_data/`: heavy MD or derived analysis data, if supplied.
- `charge_support_data/`: heavy charge-density/Bader data, if supplied.

## Environment

Conda:

```bash
conda env create -f environment.yml
conda activate lif-mlip-repro
```

Pip:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

External programs used by the workflows include Quantum ESPRESSO, CP2K,
LAMMPS with DeepMD support, PLUMED, DeepMD-kit, and Bader analysis tools.
See `ENVIRONMENT_NOTES.md` for details and version notes.

## Quick Checks

Run these commands from the repository root after unpacking Zenodo data:

```bash
python3 scripts/inspect_final_training_data.py --write
python3 scripts/audit_article_workflows.py
python3 scripts/audit_codex_notebooks.py
python3 scripts/audit_md_simulation_inputs.py
```

Expected key results:

- final training systems: 55
- existing DeepMD dataset paths: 55 / 55
- QE provenance roots: 55 / 55
- article workflow coverage: 12 / 12 workflow groups `ok`
- cleaned notebook static audit: 11 / 11 `ok`

## Reproduction Order

1. Inspect final training data:

   ```bash
   python3 scripts/inspect_final_training_data.py --write
   ```

2. Validate DFT-to-DeepMD provenance:

   ```bash
   python3 scripts/validate_training_provenance.py \
     --sample-size 1 \
     --mode aligned \
     --out manifests/provenance_validation_aligned_sample.tsv
   ```

3. For rows where `.pwo` order and DeepMD frame order differ, run subset matching:

   ```bash
   python3 scripts/validate_training_provenance.py \
     --sample-size 1 \
     --mode subset \
     --rows 4,5,12,14,15,21,24,29,49,50 \
     --out manifests/provenance_validation_subset_failed_aligned.tsv
   ```

4. Run or inspect workflows in order under `workflows/`.

5. Run cleaned analysis notebooks in `6-MD/codex_notebooks/`. They write derived
   outputs under `6-MD/codex_outputs/`.

## Running MD Inputs

LAMMPS inputs use the final DeepMD model through `FF_ROOTDIR` where possible.
Some historical templates may still document older model paths; the paper-final
model pack is:

```text
$ZENODO_ROOT/final/mlip/04-final_20240408
```

Each MD case folder contains a `README.codex.md` note describing expected model
paths and rerun inputs. Keep heavy trajectories, restarts, dumps, `COLVAR`, and
`KERNELS` files out of Git; use Zenodo or regenerate them.

## Symbolic Links

Some input folders intentionally use relative symbolic links, for example
`geom.xyz` and NEB `geom.end.neb` files. These links are preserved in Git.

Before publishing or archiving, inspect:

```text
manifests/repo_symlinks.tsv
```

The release should contain no broken symlinks and no absolute symlinks.

## Citation

If you use this repository or the Zenodo data, cite the article and the data
record:

```bibtex
@article{DeAngelis_LiF_MLIP_2025,
  title = {Exploring Lithium Diffusion in LiF with Machine Learning Potentials: From Point Defects to Collective Ring Diffusion},
  author = {De Angelis, Paolo and Raucci, Umberto and Mambretti, Francesco and Fasano, Matteo and Chiavazzo, Eliodoro and Asinari, Pietro and Parrinello, Michele},
  journal = {npj Computational Materials},
  year = {2026},
  doi = {10.1038/s41524-026-02132-8}
}

@dataset{DeAngelis_LiF_MLIP_Zenodo,
  title = {Exploring Lithium Diffusion in LiF with Machine Learning Potentials: From Point Defects to Collective Ring Diffusion},
  author = {De Angelis, Paolo and Raucci, Umberto and Mambretti, Francesco and Fasano, Matteo and Chiavazzo, Eliodoro and Asinari, Pietro and Parrinello, Michele},
  year = {2026},
  doi = {PLACEHOLDER_ZENODO_DOI}
}
```

See `CITATION.cff` and `ZENODO_METADATA_TODO.md` for editable metadata.

## License

Code and notebooks are released under the GNU General Public License v3 or later
as stated in `LICENSE`. Data licensing is stated in the Zenodo metadata. Update
the placeholders below before publication.

## Contribution Policy

This repository is open for reproducibility fixes, but it is not maintained as a
general contribution project. Please use issues or direct contact only for
broken paths, missing files, unclear instructions, or errors that prevent the
documented FAIR reproduction workflow from running. See `CONTRIBUTING.md`.

[repo-badge]: https://img.shields.io/badge/repo-lif--defect--and--ring--diffusion-lightgrey
[repo-url]: https://github.com/paolodeangelis/lif-defect-and-ring-diffusion
[article-badge]: https://img.shields.io/badge/article-npj%20Computational%20Materials-blue
[article-url]: https://doi.org/10.1038/s41524-026-02132-8
[zenodo-badge]: https://zenodo.org/badge/DOI/PLACEHOLDER_ZENODO_DOI.svg
[zenodo-url]: https://doi.org/PLACEHOLDER_ZENODO_DOI
[doi-badge]: https://img.shields.io/badge/DOI-10.1038%2Fs41524--026--02132--8-blue
[article-doi-url]: https://doi.org/10.1038/s41524-026-02132-8
[license-badge]: https://img.shields.io/badge/license-GPL--3.0--or--later-green
[license-url]: https://www.gnu.org/licenses/gpl-3.0.en.html
