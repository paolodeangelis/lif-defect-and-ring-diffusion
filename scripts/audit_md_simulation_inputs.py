#!/usr/bin/env python3
"""Audit lightweight MD rerun inputs staged for 6-MD case folders."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


CASES = [
    "0-bulk",
    "0-bulk_reaxff",
    "1-int_1",
    "1.2-int_1_box",
    "1.2-int_1_box_v2",
    "1.4-int_1_small",
    "2-int_2",
    "2.1-int_2",
    "2.2-int_2",
    "2.2-int_2_big",
    "3-vac_1",
    "4-vac_1_bias",
    "4-vac_1_bias_2",
    "4-vac_1_bias_leonardo",
]

IGNORED_ROWS = {
    ("0-bulk_reaxff", "300.0K_1"): "empty/incomplete duplicate; excluded from publication inputs",
}


@dataclass
class Row:
    case: str
    temperature: str
    has_in_lammps: bool
    has_data: bool
    has_run_script: bool
    has_plumed: bool
    data_files: str
    run_scripts: str
    status: str


def is_temperature_dir(path: Path) -> bool:
    return path.is_dir() and (
        path.name.endswith("K")
        or path.name.endswith("K_old")
        or path.name.endswith("K_1")
        or path.name.endswith("K_2")
        or path.name.endswith("K_3")
        or path.name == "test"
    )


def audit(root: Path) -> list[Row]:
    rows: list[Row] = []
    md_dir = root / "6-MD"
    for case in CASES:
        case_dir = md_dir / case
        if not case_dir.exists():
            rows.append(Row(case, "<missing-case>", False, False, False, False, "", "", "missing_case"))
            continue
        for temp_dir in sorted(path for path in case_dir.rglob("*") if is_temperature_dir(path)):
            data_files = sorted(p.name for p in temp_dir.glob("*.data"))
            run_scripts = sorted(p.name for p in temp_dir.glob("*.sh"))
            has_in = (temp_dir / "in.lammps").exists() or bool(list(temp_dir.glob("in.*")))
            has_plumed = (temp_dir / "plumed.dat").exists()
            needs_plumed = "bias" in case and "leonardo" not in case
            ok = has_in and bool(data_files) and bool(run_scripts) and (has_plumed or not needs_plumed)
            status = "ignored" if (case, temp_dir.name) in IGNORED_ROWS else ("ok" if ok else "needs_review")
            rows.append(
                Row(
                    case=case,
                    temperature=temp_dir.name,
                    has_in_lammps=has_in,
                    has_data=bool(data_files),
                    has_run_script=bool(run_scripts),
                    has_plumed=has_plumed,
                    data_files="|".join(data_files),
                    run_scripts="|".join(run_scripts),
                    status=status,
                )
            )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("manifests/md_simulation_inputs.tsv"))
    args = parser.parse_args()
    root = args.root.resolve()
    rows = audit(root)
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write(
            "case\ttemperature\thas_in_lammps\thas_data\thas_run_script\thas_plumed\t"
            "data_files\trun_scripts\tstatus\n"
        )
        for row in rows:
            handle.write(
                f"{row.case}\t{row.temperature}\t{row.has_in_lammps}\t{row.has_data}\t"
                f"{row.has_run_script}\t{row.has_plumed}\t{row.data_files}\t{row.run_scripts}\t{row.status}\n"
            )
    print(f"rows={len(rows)}")
    print(f"ok={sum(1 for row in rows if row.status == 'ok')}")
    print(f"ignored={sum(1 for row in rows if row.status == 'ignored')}")
    print(f"needs_review={sum(1 for row in rows if row.status == 'needs_review')}")
    print(f"wrote={out.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
