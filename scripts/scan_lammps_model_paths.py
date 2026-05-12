#!/usr/bin/env python3
"""Scan 6-MD publishable inputs for DeepMD model path references."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path


PATTERNS = {
    "pair_style_deepmd": re.compile(r"\bpair_style\s+deepmd\b"),
    "ff_rootdir": re.compile(r"\bFF_ROOTDIR\b"),
    "final_03": re.compile(r"03-final_20240314"),
    "final_04": re.compile(r"04-final_20240408"),
    "final_05": re.compile(r"05-final_20250121"),
    "abs_work": re.compile(r"/work/"),
    "abs_media": re.compile(r"/media/"),
    "abs_leonardo": re.compile(r"/leonardo/"),
    "frozen_model": re.compile(r"frozen_model(?:_compressed)?\.pb"),
}

SKIP_DIR_NAMES = {
    ".ipynb_checkpoints",
    "dump.0.",
    "dump.1.",
    "dump.2.",
    "dump.3.",
    "results.0.",
    "results.1.",
    "results.2.",
    "results.3.",
    "pp_hist",
}

SKIP_PREFIXES = ("dump", "results")
SKIP_SUFFIXES = (".lammpstrj", ".npy", ".npz", ".pwo", ".out", ".log")
TEXT_SUFFIXES = {".dat", ".in", ".lammps", ".sh", ".py", ".ipynb", ".md", ".txt"}
TEXT_NAMES = {"in.multi.diffusion", "in.lammps", "plumed.dat"}


def should_skip_dir(path: Path) -> bool:
    name = path.name
    return name in SKIP_DIR_NAMES or name.startswith(SKIP_PREFIXES)


def should_scan_file(path: Path) -> bool:
    if path.name.startswith(SKIP_PREFIXES):
        return False
    if path.suffix in SKIP_SUFFIXES:
        return False
    return path.suffix in TEXT_SUFFIXES or path.name in TEXT_NAMES


def candidate_files(root: Path, include_runs: bool) -> list[Path]:
    candidates: set[Path] = set()
    for template_dir in root.glob("template*"):
        if template_dir.is_dir():
            candidates.update(path for path in template_dir.rglob("*") if path.is_file())
    candidates.update(path for path in root.glob("*.py") if path.is_file())
    candidates.update(path for path in (root / "scripts").glob("*.py") if path.is_file())
    candidates.update(path for path in root.glob("*_article.ipynb") if path.is_file())
    candidates.update(path for path in (root / "pp_int").glob("*_article.ipynb") if path.is_file())
    candidates.update(path for path in (root / "pp_vac").glob("*_article.ipynb") if path.is_file())

    if include_runs:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [name for name in dirnames if not should_skip_dir(Path(name))]
            for filename in filenames:
                path = Path(dirpath) / filename
                if should_scan_file(path):
                    candidates.add(path)
    return sorted(candidates)


def scan(root: Path, include_runs: bool = False) -> list[tuple[str, int, str, str]]:
    rows: list[tuple[str, int, str, str]] = []
    for path in candidate_files(root, include_runs):
        if any(should_skip_dir(parent) for parent in path.relative_to(root).parents):
            continue
        if not should_scan_file(path):
            continue
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            continue
        for line_no, line in enumerate(lines, 1):
            tags = [name for name, pattern in PATTERNS.items() if pattern.search(line)]
            if tags:
                rel_path = path.relative_to(root.parent).as_posix()
                rows.append((rel_path, line_no, ",".join(tags), line.strip()))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("6-MD"))
    parser.add_argument("--out", type=Path, default=Path("manifests/lammps_model_path_refs.tsv"))
    parser.add_argument("--include-runs", action="store_true", help="also scan run folders; can be slow")
    args = parser.parse_args()

    rows = scan(args.root, include_runs=args.include_runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write("path\tline\ttags\ttext\n")
        for path, line_no, tags, text in rows:
            handle.write(f"{path}\t{line_no}\t{tags}\t{text}\n")

    print(f"refs={len(rows)}")
    print(f"wrote={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
