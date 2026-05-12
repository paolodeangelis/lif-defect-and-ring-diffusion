#!/usr/bin/env python3
"""Generate publication README notes for 6-MD simulation folders."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


FINAL_MODEL = "final/mlip/04-final_20240408"
MODEL_RE = re.compile(r"(0[3-5]-final_[0-9]+)")


def read_refs(path: Path) -> dict[str, list[dict[str, str]]]:
    refs: dict[str, list[dict[str, str]]] = defaultdict(list)
    if not path.exists():
        return refs
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            refs[row["path"]].append(row)
    return refs


def model_versions(rows: list[dict[str, str]]) -> list[str]:
    versions = sorted({m.group(1) for row in rows for m in MODEL_RE.finditer(row.get("text", ""))})
    return versions


def write_top_readme(md_dir: Path) -> None:
    text = f"""# 6-MD Workflow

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
export FF_ROOTDIR=$ZENODO_ROOT/{FINAL_MODEL}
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
"""
    (md_dir / "README.md").write_text(text, encoding="utf-8")


def write_template_readme(folder: Path, refs: dict[str, list[dict[str, str]]], root: Path) -> None:
    rel_folder = folder.relative_to(root).as_posix()
    rows = []
    for path, path_rows in refs.items():
        if path.startswith(rel_folder + "/"):
            rows.extend(path_rows)
    versions = model_versions(rows)
    if versions:
        version_text = ", ".join(versions)
    else:
        version_text = "no explicit model version found by scanner"

    status = "OK for final model" if versions == ["04-final_20240408"] else "needs review before publication"
    text = f"""# {folder.name}

Publication note for this simulation template/case folder.

Scanner status: `{status}`

Model versions currently referenced:

- {version_text}

Expected publication model root:

```bash
export ZENODO_ROOT=/path/to/LiF_MLIP_Zenodo
export FF_ROOTDIR=$ZENODO_ROOT/{FINAL_MODEL}
```

If this folder contains `in.multi.diffusion` or `in.lammps`, check that the
DeepMD `pair_style` line uses the four compressed committee models under
`$FF_ROOTDIR`.

Heavy files such as dumps, restarts, logs, and model-deviation outputs are not
Git material. Keep only inputs/templates/scripts here; use Zenodo for data
needed to reproduce article analyses.
"""
    (folder / "README.codex.md").write_text(text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--refs", type=Path, default=Path("manifests/lammps_model_path_refs.tsv"))
    args = parser.parse_args()

    root = args.root.resolve()
    md_dir = root / "6-MD"
    refs = read_refs(root / args.refs)

    write_top_readme(md_dir)
    folders = sorted(
        path
        for path in md_dir.iterdir()
        if path.is_dir()
        and (
            path.name.startswith("template")
            or path.name.startswith("0-bulk")
            or path.name.startswith("1-int_1")
            or path.name.startswith("2-int_2")
            or path.name.startswith("3-vac_1")
            or path.name.startswith("4-vac_1_bias")
        )
    )
    for folder in folders:
        write_template_readme(folder, refs, root)

    print(f"wrote_top={md_dir / 'README.md'}")
    print(f"wrote_folder_readmes={len(folders)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

