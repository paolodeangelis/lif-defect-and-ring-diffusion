#!/usr/bin/env python3
"""Create active-learning round manifests and README notes."""

from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path


ROUND_RE = re.compile(r"(sys[0-9])/(.*?Round)")


def read_training_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def existing_rounds(root: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for sys_dir in sorted((root / "5-NN_ForceFields").glob("sys[0-9]")):
        for rd in sorted(sys_dir.glob("*Round")):
            if rd.is_dir():
                out[sys_dir.name].append(rd.name)
    return out


def final_round_usage(rows: list[dict[str, str]]) -> dict[tuple[str, str], list[dict[str, str]]]:
    used: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row.get("source") != "active_learning":
            continue
        match = ROUND_RE.search(row.get("resolved_path", ""))
        if not match:
            continue
        used[(match.group(1), match.group(2))].append(row)
    return used


def write_manifest(root: Path, rows: list[dict[str, str]], out: Path) -> None:
    used = final_round_usage(rows)
    all_rounds = existing_rounds(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write(
            "system\tround\tused_in_final_training\tfamilies\tn_training_rows\tn_frames\t"
            "deepmd_paths\tqe_roots\tconfig_roots\n"
        )
        for system, rounds in sorted(all_rounds.items()):
            for round_name in rounds:
                used_rows = used.get((system, round_name), [])
                families = sorted({r["family"] for r in used_rows})
                n_frames = sum(int(r["n_frames"]) for r in used_rows if r.get("n_frames", "").isdigit())
                handle.write(
                    f"{system}\t{round_name}\t{bool(used_rows)}\t{','.join(families)}\t"
                    f"{len(used_rows)}\t{n_frames}\t"
                    f"{'|'.join(r['resolved_path'] for r in used_rows)}\t"
                    f"{'|'.join(r['provenance_root'] for r in used_rows)}\t"
                    f"{'|'.join(r['config_root'] for r in used_rows)}\n"
                )


def write_summary(root: Path, out: Path) -> None:
    manifest = root / "manifests/active_learning_rounds.tsv"
    rows = []
    with manifest.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    used = [row for row in rows if row["used_in_final_training"] == "True"]
    by_system = defaultdict(list)
    for row in rows:
        by_system[row["system"]].append(row)

    lines = [
        "# Active-Learning Round Summary",
        "",
        "This manifest answers which active-learning rounds exist and which are used by the final `04-final_20240408` training JSON.",
        "",
        f"- Existing rounds listed: {len(rows)}",
        f"- Rounds used in final training: {len(used)}",
        "",
        "## By System",
        "",
    ]
    for system in sorted(by_system):
        sys_rows = by_system[system]
        sys_used = [row for row in sys_rows if row["used_in_final_training"] == "True"]
        lines.append(f"- `{system}`: {len(sys_rows)} rounds present; {len(sys_used)} used in final training")
        if sys_used:
            used_names = ", ".join(row["round"] for row in sys_used)
            lines.append(f"  final-training rounds: {used_names}")
    lines.extend(
        [
            "",
            "Publication policy:",
            "- Keep this manifest and one cleaned active-learning template in Git.",
            "- Keep top-level monitoring/selection notebooks and cleaned `codex-*` notebooks in Git.",
            "- Put heavy `dyn/`, `QE-dft/`, `NNMD-confs/`, and DeepMD `train/valid` data in Zenodo only when referenced by final training/provenance.",
        ]
    )
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sys_readmes(root: Path) -> None:
    manifest = root / "manifests/active_learning_rounds.tsv"
    rows = list(csv.DictReader(manifest.open("r", encoding="utf-8"), delimiter="\t"))
    by_system = defaultdict(list)
    for row in rows:
        by_system[row["system"]].append(row)
    for system, sys_rows in sorted(by_system.items()):
        used = [row for row in sys_rows if row["used_in_final_training"] == "True"]
        lines = [
            f"# {system} Active-Learning Notes",
            "",
            "This folder is part of the active-learning workflow. The clean release preserves the main system structure and notebooks, but not every heavy round output.",
            "",
            f"- rounds present locally: {len(sys_rows)}",
            f"- rounds used by final model JSON: {len(used)}",
            "",
            "Rounds used by final training:",
            "",
        ]
        if used:
            for row in used:
                lines.append(f"- `{row['round']}`: families `{row['families']}`, frames `{row['n_frames']}`")
        else:
            lines.append("- none")
        lines.extend(
            [
                "",
                "Heavy folders excluded from Git:",
                "",
                "- `dyn/`",
                "- `refinement/*/QE-dft/`",
                "- `refinement/*/NNMD-confs/`",
                "- `refinement/*/data/train/` and `valid/`",
                "",
                "See `manifests/active_learning_rounds.tsv` for the full round map.",
            ]
        )
        (root / "5-NN_ForceFields" / system / "README.codex.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--training", type=Path, default=Path("manifests/final_training_systems.tsv"))
    args = parser.parse_args()
    root = args.root.resolve()
    rows = read_training_rows(root / args.training)
    write_manifest(root, rows, root / "manifests/active_learning_rounds.tsv")
    write_summary(root, root / "manifests/active_learning_round_summary.md")
    write_sys_readmes(root)
    print("wrote=manifests/active_learning_rounds.tsv")
    print("wrote=manifests/active_learning_round_summary.md")
    print("wrote=sys README.codex.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

