# sys0 Active-Learning Notes

This folder is part of the active-learning workflow. The clean release preserves the main system structure and notebooks, but not every heavy round output.

- rounds present locally: 8
- rounds used by final model JSON: 4

Rounds used by final training:

- `01-Round`: families `bulk`, frames `500`
- `02-Round`: families `bulk`, frames `797`
- `04-Round`: families `bulk`, frames `1508`
- `05-Round`: families `bulk`, frames `669`

Heavy folders excluded from Git:

- `dyn/`
- `refinement/*/QE-dft/`
- `refinement/*/NNMD-confs/`
- `refinement/*/data/train/` and `valid/`

See `manifests/active_learning_rounds.tsv` for the full round map.
