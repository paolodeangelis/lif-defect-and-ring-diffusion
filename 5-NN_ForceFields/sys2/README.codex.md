# sys2 Active-Learning Notes

This folder is part of the active-learning workflow. The clean release preserves the main system structure and notebooks, but not every heavy round output.

- rounds present locally: 19
- rounds used by final model JSON: 13

Rounds used by final training:

- `01-Round`: families `vacancy_2`, frames `681`
- `02-Round`: families `vacancy_2`, frames `404`
- `03-Round`: families `vacancy_1,vacancy_2`, frames `1890`
- `04-Round`: families `vacancy_1,vacancy_2`, frames `2054`
- `05-Round`: families `vacancy_1,vacancy_2`, frames `3968`
- `08-Round`: families `vacancy_1,vacancy_2`, frames `1839`
- `09-Round`: families `vacancy_1,vacancy_2`, frames `2996`
- `10-Round`: families `vacancy_1,vacancy_2`, frames `1261`
- `TS01-Round`: families `vacancy_1`, frames `212`
- `TS02-Round`: families `vacancy_1`, frames `1223`
- `TS03-Round`: families `vacancy_1`, frames `1382`
- `TS04-Round`: families `vacancy_1`, frames `1626`
- `TS05-Round`: families `vacancy_1`, frames `2114`

Heavy folders excluded from Git:

- `dyn/`
- `refinement/*/QE-dft/`
- `refinement/*/NNMD-confs/`
- `refinement/*/data/train/` and `valid/`

See `manifests/active_learning_rounds.tsv` for the full round map.
