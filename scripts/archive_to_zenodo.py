#!/usr/bin/env python3
"""Stage the final LiF MLIP payload for Zenodo.

Default mode is a dry run: it writes a staging plan and copies nothing. Use
`--execute` to copy data into the destination.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from inspect_final_training_data import FINAL_MODEL, TrainingSystem, inspect, rel


@dataclass(frozen=True)
class CopyItem:
    src: Path
    dst: Path
    kind: str


MODEL_KEEP = {
    "input.json",
    "input_v2_compat.json",
    "compress.json",
    "out.json",
    "frozen_model.pb",
    "frozen_model_compressed.pb",
}


def source_bucket(row: TrainingSystem) -> Path:
    source = "AIMD" if row.source == "AIMD" else "active_learning"
    return Path(source) / row.family / f"{row.index:03d}"


def collect_items(root: Path, dest: Path, rows: list[TrainingSystem], final_model: Path) -> list[CopyItem]:
    items: list[CopyItem] = []

    for name in [".zenodo.json", "ZENODO_METADATA_TODO.md"]:
        src = root / name
        if src.exists():
            items.append(CopyItem(src=src, dst=dest / name, kind="metadata"))

    for name in [
        "final_training_systems.tsv",
        "final_training_summary.md",
        "active_learning_rounds.tsv",
        "active_learning_round_summary.md",
        "provenance_validation.tsv",
        "provenance_validation_aligned_sample.tsv",
        "provenance_validation_subset_failed_aligned.tsv",
    ]:
        src = root / "manifests" / name
        if src.exists():
            items.append(CopyItem(src=src, dst=dest / "manifests" / name, kind="manifest"))

    model_root = root / final_model
    for model_dir in sorted(model_root.glob("*-model")):
        for name in sorted(MODEL_KEEP):
            src = model_dir / name
            if src.exists():
                dst = dest / "final/mlip" / final_model.name / model_dir.name / name
                items.append(CopyItem(src=src, dst=dst, kind="model"))

    for row in rows:
        dataset_dst = dest / "final/dataset/deepmd_npy" / rel(row.resolved_path, root)
        items.append(CopyItem(src=row.resolved_path, dst=dataset_dst, kind="deepmd_dataset"))

        if row.provenance_root is not None:
            pwo_dst = dest / "dft/qe_pwo" / source_bucket(row)
            items.append(CopyItem(src=row.provenance_root, dst=pwo_dst, kind="qe_pwo"))

        if row.config_root is not None:
            conf_dst = dest / "final/configurations/extracted_training_frames" / source_bucket(row)
            items.append(CopyItem(src=row.config_root, dst=conf_dst, kind="training_configs"))

    return items


def iter_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(file for file in path.rglob("*") if file.is_file())


def assert_safe_source(src: Path, root: Path, allow_external_symlinks: bool) -> None:
    if src.is_symlink():
        target = src.resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            if not allow_external_symlinks:
                raise RuntimeError(f"external symlink refused: {src} -> {target}") from exc


def copy_item(item: CopyItem, root: Path, allow_external_symlinks: bool) -> None:
    assert_safe_source(item.src, root, allow_external_symlinks)
    if item.src.is_dir():
        for src_file in iter_files(item.src):
            assert_safe_source(src_file, root, allow_external_symlinks)
            rel_file = src_file.relative_to(item.src)
            dst_file = item.dst / rel_file
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
    else:
        item.dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.src, item.dst)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_plan(dest: Path, root: Path, items: list[CopyItem], count_files: bool = False) -> None:
    manifest_dir = dest / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    plan_path = manifest_dir / "staging_plan.tsv"
    with plan_path.open("w", encoding="utf-8") as handle:
        handle.write("kind\tsource\tdestination\tfiles\n")
        for item in items:
            n_files = len(iter_files(item.src)) if count_files and item.src.exists() else ""
            handle.write(
                "\t".join(
                    [
                        item.kind,
                        rel(item.src, root),
                        rel(item.dst, dest),
                        str(n_files),
                    ]
                )
                + "\n"
            )


def write_archive_manifests(dest: Path) -> None:
    manifest_dir = dest / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(file for file in dest.rglob("*") if file.is_file() and "manifests" not in file.parts)

    filelist = manifest_dir / "filelist.txt"
    with filelist.open("w", encoding="utf-8") as handle:
        for file in files:
            handle.write(rel(file, dest) + "\n")

    checksums = manifest_dir / "sha256.txt"
    with checksums.open("w", encoding="utf-8") as handle:
        for file in files:
            handle.write(f"{sha256(file)}  {rel(file, dest)}\n")


def write_readme(dest: Path, final_model: Path) -> None:
    readme = dest / "README.md"
    payload = {
        "final_model": f"final/mlip/{final_model.name}",
        "deepmd_datasets": "final/dataset/deepmd_npy/",
        "qe_provenance": "dft/qe_pwo/",
        "extracted_configurations": "final/configurations/extracted_training_frames/",
        "manifests": "manifests/",
    }
    with readme.open("w", encoding="utf-8") as handle:
        handle.write("# LiF MLIP Zenodo Payload\n\n")
        handle.write("This archive stores heavy data for reproducing the LiF MLIP training and provenance.\n\n")
        handle.write("```json\n")
        handle.write(json.dumps(payload, indent=2))
        handle.write("\n```\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--final-model", type=Path, default=FINAL_MODEL)
    parser.add_argument("--execute", action="store_true", help="copy files; default only writes manifests/staging_plan.tsv")
    parser.add_argument("--count-plan-files", action="store_true", help="count files in dry-run plan; slower on large trees")
    parser.add_argument("--allow-external-symlinks", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    dest = args.dest.resolve()
    rows, same = inspect(root, args.final_model, count_details=False)
    if not same:
        raise RuntimeError("committee model input.json files do not share the same training-system list")

    missing = [row for row in rows if not row.exists or row.provenance_root is None]
    if missing:
        labels = ", ".join(str(row.index) for row in missing)
        raise RuntimeError(f"missing dataset/provenance for training rows: {labels}")

    items = collect_items(root, dest, rows, args.final_model)
    write_plan(dest, root, items, count_files=args.count_plan_files)
    write_readme(dest, args.final_model)

    if args.execute:
        for item in items:
            copy_item(item, root, args.allow_external_symlinks)
        write_archive_manifests(dest)

    print(f"training_systems={len(rows)}")
    print(f"copy_items={len(items)}")
    print(f"dest={dest}")
    print(f"mode={'execute' if args.execute else 'dry-run'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
