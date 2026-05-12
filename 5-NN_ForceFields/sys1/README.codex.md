# sys1 Active-Learning Notes

This folder is part of the active-learning workflow. The clean release preserves the main system structure and notebooks, but not every heavy round output.

- rounds present locally: 25
- rounds used by final model JSON: 15

Rounds used by final training:

- `04-Round`: families `interstitial_2`, frames `551`
- `05-Round`: families `interstitial_2`, frames `528`
- `06-Round`: families `interstitial_2`, frames `840`
- `07-Round`: families `interstitial_2`, frames `76`
- `09-Round`: families `interstitial_2`, frames `300`
- `10-Round`: families `interstitial_1,interstitial_2`, frames `1155`
- `11-Round`: families `interstitial_1,interstitial_2`, frames `1528`
- `12-Round`: families `interstitial_1,interstitial_2`, frames `2971`
- `13-Round`: families `interstitial_1,interstitial_2`, frames `1789`
- `14-Round`: families `interstitial_1,interstitial_2`, frames `1932`
- `15-Round`: families `interstitial_1,interstitial_2`, frames `2316`
- `16-Round`: families `interstitial_1,interstitial_2`, frames `1439`
- `17-Round`: families `interstitial_2`, frames `2068`
- `18-Round`: families `interstitial_1,interstitial_2`, frames `3393`
- `TS01-Round`: families `interstitial_1`, frames `656`

Heavy folders excluded from Git:

- `dyn/`
- `refinement/*/QE-dft/`
- `refinement/*/NNMD-confs/`
- `refinement/*/data/train/` and `valid/`

See `manifests/active_learning_rounds.tsv` for the full round map.
