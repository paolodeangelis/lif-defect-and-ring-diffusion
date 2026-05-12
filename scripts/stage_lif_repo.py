#!/usr/bin/env python3
"""Stage lightweight files for the clean LiF reproducibility repo.

Default mode is dry-run: write a copy plan only. Use `--execute` after review.
Heavy output folders are pruned even if a broad candidate path is listed.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from create_release_workflows import WORKFLOW_FILES, create_workflows


DEFAULT_CANDIDATES = Path("manifests/git_candidates.txt")
SPECIAL_DESTINATIONS = {
    Path("RELEASE_README.md"): Path("README.md"),
}

SKIP_DIR_NAMES = {
    ".git",
    ".ipynb_checkpoints",
    "__pycache__",
    "results",
    "PP",
    "QE",
    "QE-dft",
    "NNMD-confs",
    "Unfinished",
    "out",
    "dump.0.",
    "dump.1.",
    "dump.2.",
    "dump.3.",
    "results.0.",
    "results.1.",
    "results.2.",
    "results.3.",
    "train",
    "valid",
    "set.000",
    "set.001",
}

SKIP_DIR_PATTERNS = {
    "dump",
    "dump.*",
    "results.*",
}

SKIP_PATTERNS = {
    "*.cube",
    "*.err",
    "*.ener",
    "*.log",
    "*.o[0-9]*",
    "*.pwo",
    "*.npy",
    "*.npz",
    "*.lammpstrj",
    "*.restart*",
    "*RESTART.wfn*",
    "AVF.dat",
    "BCF.dat",
    "COLVAR*",
    "HILLS*",
    "KERNELS*",
    "BiasState.data",
    "bck.*.BiasState.data",
    "bck.*.COLVAR*",
    "bck.*.KERNELS*",
    "log.lammps*",
    "bck.*.log.*",
    "lmp_restart.*",
    "lmp.*.restart.*",
    "out",
    "*.out",
    "OUTPUT",
    "model_devi.log",
    "model_devi.out",
    "bck.*.model_devi.log",
    "output.plumed.dat",
    "bck.*.output.plumed.dat",
    "fes-rew*.dat",
    "frozen_model*.pb",
}

KEEP_SUFFIXES = {
    "",
    ".bib",
    ".cff",
    ".cfg",
    ".cif",
    ".csv",
    ".data",
    ".dat",
    ".in",
    ".inp",
    ".ipynb",
    ".json",
    ".lammps",
    ".md",
    ".mplstyle",
    ".neb",
    ".pkl",
    ".pwi",
    ".py",
    ".raw",
    ".sh",
    ".txt",
    ".tsv",
    ".xyz",
    ".yml",
    ".yaml",
}

KEEP_PICKLE_NAMES = {"model.pkl", "model_ring.pkl"}


@dataclass(frozen=True)
class CopyItem:
    src: Path
    dst: Path


def item_size(path: Path) -> int:
    return path.lstat().st_size if path.is_symlink() else path.stat().st_size


def read_candidates(path: Path) -> list[str]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(line)
    return rows


def skip_file(path: Path) -> bool:
    if any(fnmatch.fnmatch(path.name, pattern) for pattern in SKIP_PATTERNS):
        return True
    if any(part in SKIP_DIR_NAMES for part in path.parts):
        return True
    if any(fnmatch.fnmatch(part, pattern) for part in path.parts for pattern in SKIP_DIR_PATTERNS):
        return True
    if path.suffix == ".pkl" and path.name not in KEEP_PICKLE_NAMES:
        return True
    return path.suffix not in KEEP_SUFFIXES


def expand_candidate(root: Path, candidate: str) -> list[Path]:
    matches = sorted(root.glob(candidate))
    files: list[Path] = []
    for match in matches:
        if (match.is_symlink() or match.is_file()) and not skip_file(match.relative_to(root)):
            files.append(match)
        elif match.is_dir():
            for dirpath, dirnames, filenames in os.walk(match):
                dirnames[:] = [
                    name
                    for name in dirnames
                    if name not in SKIP_DIR_NAMES
                    and not any(fnmatch.fnmatch(name, pattern) for pattern in SKIP_DIR_PATTERNS)
                ]
                for filename in filenames:
                    path = Path(dirpath) / filename
                    rel = path.relative_to(root)
                    if (path.is_symlink() or path.is_file()) and not skip_file(rel):
                        files.append(path)
    return files


def collect(root: Path, dest: Path, candidates: list[str]) -> list[CopyItem]:
    seen: set[Path] = set()
    items: list[CopyItem] = []
    for candidate in candidates:
        for src in expand_candidate(root, candidate):
            rel = src.relative_to(root)
            if rel in seen:
                continue
            seen.add(rel)
            items.append(CopyItem(src=src, dst=dest / SPECIAL_DESTINATIONS.get(rel, rel)))
    return items


def write_plan(dest: Path, root: Path, items: list[CopyItem]) -> None:
    manifest_dir = dest / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    plan = manifest_dir / "repo_staging_plan.tsv"
    item_rels = {item.src.relative_to(root).as_posix() for item in items}
    with plan.open("w", encoding="utf-8") as handle:
        handle.write("source\tdestination\tbytes\tkind\tlink_target\n")
        for item in items:
            kind = "symlink" if item.src.is_symlink() else "file"
            link_target = os.readlink(item.src) if item.src.is_symlink() else ""
            handle.write(
                f"{item.src.relative_to(root).as_posix()}\t{item.dst.relative_to(dest).as_posix()}\t"
                f"{item_size(item.src)}\t{kind}\t{link_target}\n"
            )
        for rel, text in WORKFLOW_FILES.items():
            handle.write(f"<generated>\t{rel}\t{len(text.encode('utf-8'))}\tgenerated\t\n")

    symlinks = manifest_dir / "repo_symlinks.tsv"
    with symlinks.open("w", encoding="utf-8") as handle:
        handle.write("source\tdestination\tlink_target\tis_absolute\tsource_target_exists\tstaged_target_exists\tstatus\n")
        for item in items:
            if not item.src.is_symlink():
                continue
            target_text = os.readlink(item.src)
            target = Path(target_text)
            source_target = target if target.is_absolute() else item.src.parent / target
            source_target_exists = source_target.exists()
            staged_target_exists = False
            if not target.is_absolute():
                try:
                    target_rel = source_target.resolve().relative_to(root.resolve()).as_posix()
                    staged_target_exists = target_rel in item_rels or (root / target_rel).exists()
                except ValueError:
                    staged_target_exists = False
            status = "ok" if source_target_exists and not target.is_absolute() else "needs_review"
            handle.write(
                f"{item.src.relative_to(root).as_posix()}\t{item.dst.relative_to(dest).as_posix()}\t"
                f"{target_text}\t{target.is_absolute()}\t{source_target_exists}\t{staged_target_exists}\t{status}\n"
            )


def copy_items(items: list[CopyItem]) -> None:
    for item in items:
        item.dst.parent.mkdir(parents=True, exist_ok=True)
        if item.src.is_symlink():
            if item.dst.exists() or item.dst.is_symlink():
                item.dst.unlink()
            os.symlink(os.readlink(item.src), item.dst)
        else:
            shutil.copy2(item.src, item.dst)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    dest = args.dest.resolve()
    candidates = read_candidates(root / args.candidates)
    items = collect(root, dest, candidates)
    write_plan(dest, root, items)
    if args.execute:
        copy_items(items)
        create_workflows(dest)

    print(f"candidates={len(candidates)}")
    print(f"files={len(items)}")
    print(f"bytes={sum(item_size(item.src) for item in items)}")
    print(f"dest={dest}")
    print(f"mode={'execute' if args.execute else 'dry-run'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
