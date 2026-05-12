#!/usr/bin/env python3
"""Inspect final DeepMD training data referenced by 04-final_20240408.

The script is read-only with respect to research data. It resolves dataset paths
from final model input JSON files and writes publication-planning manifests.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


FINAL_MODEL = Path("5-NN_ForceFields/full/04-final_20240408")


@dataclass
class TrainingSystem:
    index: int
    json_path: str
    resolved_path: Path
    exists: bool
    source: str
    family: str
    provenance_root: Path | None
    config_root: Path | None
    n_sets: int
    n_frames: int | None
    n_pwo: int
    n_configs: int


def rel(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_systems(root: Path, final_model: Path) -> tuple[list[str], bool]:
    model_dirs = sorted((root / final_model).glob("*-model"))
    all_systems: list[list[str]] = []
    for model_dir in model_dirs:
        input_path = model_dir / "input.json"
        with input_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        all_systems.append(data["training"]["training_data"]["systems"])
    same = all(systems == all_systems[0] for systems in all_systems[1:])
    return all_systems[0], same


def classify(path: Path) -> tuple[str, str]:
    parts = path.parts
    as_text = path.as_posix()
    source = "AIMD" if "/data/" in as_text and "AIMD" in as_text else "active_learning"

    if "sys0" in parts or "00-sys0-AIMD" in parts or "bulk" in parts:
        family = "bulk"
    elif "sys1" in parts or "01-sys1-AIMD" in parts:
        if "int_2_close" in parts:
            family = "interstitial_2_close"
        elif any(part in {"01-int2", "00-int2", "int_2"} for part in parts):
            family = "interstitial_2"
        elif any(part in {"00-int1", "int_1"} for part in parts):
            family = "interstitial_1"
        else:
            family = "interstitial"
    elif "sys2" in parts or "02-sys2-AIMD" in parts:
        if any(part in {"00-vac1", "vac_1"} for part in parts):
            family = "vacancy_1"
        elif any(part in {"01-vac2", "00-vac2", "vac_2"} for part in parts):
            family = "vacancy_2"
        else:
            family = "vacancy"
    else:
        family = "unknown"
    return source, family


def has_files(root: Path | None, pattern: str) -> bool:
    if root is None or not root.exists():
        return False
    return next(root.rglob(pattern), None) is not None


def infer_roots(root: Path, train_path: Path, source: str, family: str) -> tuple[Path | None, Path | None]:
    if not train_path.exists():
        return None, None

    if source == "AIMD":
        dataset_root = train_path.parent
        provenance = dataset_root / "QE"
        if has_files(provenance, "*.pwo"):
            return provenance, None

        # Final DeepMD AIMD datasets are under 5-NN_ForceFields/data, but the
        # matching QE single-point outputs are stored in earlier workflow trees.
        fallbacks = {
            "bulk": root / "4-Build_Dataset/0-sys0/QE",
            "interstitial_2": root / "4-Build_Dataset/1-sys1/int_2/QE",
            "interstitial_2_close": root / "3.3-DFT-QEspresso-int2/results",
            "vacancy_1": root / "3.2-DFT-QEspresso-vac1/results",
            "vacancy_2": root / "4-Build_Dataset/2-sys2/vac_2/QE",
        }
        fallback = fallbacks.get(family)
        return (fallback if has_files(fallback, "*.pwo") else None), None

    # Active-learning paths normally end in: .../<case>/data/train
    if train_path.name == "train" and train_path.parent.name in {"data", "data_q"}:
        case_root = train_path.parent.parent
        provenance = case_root / "QE-dft"
        configs = case_root / "NNMD-confs"
        return (
            provenance if provenance.exists() else None,
            configs if configs.exists() else None,
        )
    return None, None


def count_frames(train_path: Path) -> tuple[int, int | None]:
    sets = sorted(train_path.glob("set.*"))
    if not sets:
        return 0, None
    try:
        import numpy as np
    except Exception:
        return len(sets), None

    n_frames = 0
    for set_dir in sets:
        box = set_dir / "box.npy"
        coord = set_dir / "coord.npy"
        npy_path = box if box.exists() else coord
        if not npy_path.exists():
            continue
        arr = np.load(npy_path, mmap_mode="r")
        n_frames += int(arr.shape[0])
    return len(sets), n_frames


def count_files(root: Path | None, patterns: Iterable[str]) -> int:
    if root is None or not root.exists():
        return 0
    total = 0
    for pattern in patterns:
        total += sum(1 for _ in root.rglob(pattern))
    return total


def inspect(root: Path, final_model: Path, count_details: bool = True) -> tuple[list[TrainingSystem], bool]:
    systems, same = load_systems(root, final_model)
    base_model = root / final_model / "0-model"
    rows: list[TrainingSystem] = []
    for index, json_path in enumerate(systems, 1):
        resolved = (base_model / json_path).resolve()
        exists = resolved.exists()
        source, family = classify(resolved)
        provenance, configs = infer_roots(root, resolved, source, family)
        if count_details:
            n_sets, n_frames = count_frames(resolved) if exists else (0, None)
            n_pwo = count_files(provenance, ("*.pwo",))
            n_configs = count_files(configs, ("*.cif", "*.xyz", "*.json"))
        else:
            n_sets, n_frames = (0, None)
            n_pwo = 0
            n_configs = 0
        rows.append(
            TrainingSystem(
                index=index,
                json_path=json_path,
                resolved_path=resolved,
                exists=exists,
                source=source,
                family=family,
                provenance_root=provenance,
                config_root=configs,
                n_sets=n_sets,
                n_frames=n_frames,
                n_pwo=n_pwo,
                n_configs=n_configs,
            )
        )
    return rows, same


def write_outputs(root: Path, rows: list[TrainingSystem], same: bool, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    tsv = out_dir / "final_training_systems.tsv"
    with tsv.open("w", encoding="utf-8") as handle:
        handle.write(
            "index\tjson_path\tresolved_path\texists\tsource\tfamily\t"
            "n_sets\tn_frames\tprovenance_root\tn_pwo\tconfig_root\tn_config_files\n"
        )
        for row in rows:
            handle.write(
                "\t".join(
                    [
                        str(row.index),
                        row.json_path,
                        rel(row.resolved_path, root),
                        str(row.exists),
                        row.source,
                        row.family,
                        str(row.n_sets),
                        "" if row.n_frames is None else str(row.n_frames),
                        "" if row.provenance_root is None else rel(row.provenance_root, root),
                        str(row.n_pwo),
                        "" if row.config_root is None else rel(row.config_root, root),
                        str(row.n_configs),
                    ]
                )
                + "\n"
            )

    summary = out_dir / "final_training_summary.md"
    source_counts: dict[str, int] = {}
    family_counts: dict[str, int] = {}
    for row in rows:
        source_counts[row.source] = source_counts.get(row.source, 0) + 1
        family_counts[row.family] = family_counts.get(row.family, 0) + 1
    with summary.open("w", encoding="utf-8") as handle:
        handle.write("# Final Training Data Summary\n\n")
        handle.write(f"- Final model: `{FINAL_MODEL.as_posix()}`\n")
        handle.write(f"- Training systems: {len(rows)}\n")
        handle.write(f"- All committee input lists identical: {same}\n")
        handle.write(f"- Existing dataset paths: {sum(row.exists for row in rows)} / {len(rows)}\n")
        handle.write(f"- Systems with QE provenance folder: {sum(row.provenance_root is not None for row in rows)} / {len(rows)}\n")
        handle.write(f"- Systems with extracted config folder: {sum(row.config_root is not None for row in rows)} / {len(rows)}\n\n")
        handle.write("## By Source\n\n")
        for key, value in sorted(source_counts.items()):
            handle.write(f"- {key}: {value}\n")
        handle.write("\n## By Family\n\n")
        for key, value in sorted(family_counts.items()):
            handle.write(f"- {key}: {value}\n")

    zenodo = out_dir / "zenodo_candidates.txt"
    with zenodo.open("w", encoding="utf-8") as handle:
        handle.write("# DeepMD datasets resolved from final model input.json\n")
        for row in rows:
            handle.write(rel(row.resolved_path, root) + "\n")
        handle.write("\n# QE provenance roots\n")
        for path in sorted({row.provenance_root for row in rows if row.provenance_root is not None}):
            handle.write(rel(path, root) + "\n")
        handle.write("\n# Extracted active-learning configuration roots\n")
        for path in sorted({row.config_root for row in rows if row.config_root is not None}):
            handle.write(rel(path, root) + "\n")
        handle.write("\n# Final models\n")
        handle.write((root / FINAL_MODEL).relative_to(root).as_posix() + "\n")

    git = out_dir / "git_candidates.txt"
    with git.open("w", encoding="utf-8") as handle:
        candidates = [
            ".gitignore",
            ".zenodo.json",
            "CITATION.cff",
            "CONTRIBUTING.md",
            "LICENSE",
            "requirements.txt",
            "environment.yml",
            "ENVIRONMENT_NOTES.md",
            "RELEASE_README.md",
            "PLAN.md",
            "AGENTS.md",
            "CHECKLIST.md",
            "ZENODO_METADATA_TODO.md",
            "ARTICLE_REPRODUCIBILITY_MATRIX.md",
            "EXPECTED_RELEASE_TREE.md",
            "RELEASE_READINESS_EVIDENCE.md",
            "FOLDER_STRUCTURE.md",
            "REPORT_PLAN.md",
            "WORKING_DIR_ANALYSIS.md",
            "0-Initial_Conf/0-cu-relax",
            "1-AIMD-cp2k/sys0-bulk_conv3x3x3/*/LiF.inp",
            "1-AIMD-cp2k/sys0-bulk_conv3x3x3/*/geom.xyz",
            "1-AIMD-cp2k/sys0-bulk_conv3x3x3/*/run.sh",
            "1-AIMD-cp2k/sys0-bulk_conv3x3x3/*/POTENTIAL_UserDef",
            "1-AIMD-cp2k/sys1-interstitials_conv_unit_cell/*/LiF.inp",
            "1-AIMD-cp2k/sys1-interstitials_conv_unit_cell/*/geom.xyz",
            "1-AIMD-cp2k/sys1-interstitials_conv_unit_cell/*/run.sh",
            "1-AIMD-cp2k/sys1-interstitials_conv_unit_cell/*/run.slurm",
            "1-AIMD-cp2k/sys1-interstitials_conv_unit_cell/*/POTENTIAL_UserDef",
            "1-AIMD-cp2k/sys2-vacancies_conv_unit_cell/*/LiF.inp",
            "1-AIMD-cp2k/sys2-vacancies_conv_unit_cell/*/geom.xyz",
            "1-AIMD-cp2k/sys2-vacancies_conv_unit_cell/*/run.sh",
            "1-AIMD-cp2k/sys2-vacancies_conv_unit_cell/*/run.slurm",
            "1-AIMD-cp2k/sys2-vacancies_conv_unit_cell/*/POTENTIAL_UserDef",
            "2-DFT-QEspresso-PreProc/Ecutoff.py",
            "2-DFT-QEspresso-PreProc/Scalability.py",
            "3-DFT-QEspresso-SP/mass-production.py",
            "3-DFT-QEspresso-SP/write_slurm.py",
            "3-DFT-QEspresso-SP/run-all-slurm.py",
            "3.2-DFT-QEspresso-vac1",
            "3.3-DFT-QEspresso-int2",
            "5-NN_ForceFields/templates",
            "5-NN_ForceFields/codex_notebooks/*.ipynb",
            "5-NN_ForceFields/codex_active_learning_template",
            "5-NN_ForceFields/sys0/README.codex.md",
            "5-NN_ForceFields/sys1/README.codex.md",
            "5-NN_ForceFields/sys2/README.codex.md",
            "5-NN_ForceFields/sys3/README.codex.md",
            "5-NN_ForceFields/sys0/*.ipynb",
            "5-NN_ForceFields/sys1/*.ipynb",
            "5-NN_ForceFields/sys2/*.ipynb",
            "5-NN_ForceFields/sys3/*.ipynb",
            "5-NN_ForceFields/full/04-final_20240408/*-model/input.json",
            "5-NN_ForceFields/full/04-final_20240408/*-model/input_v2_compat.json",
            "5-NN_ForceFields/full/04-final_20240408/*-model/compress.json",
            "5-NN_ForceFields/full/04-final_20240408/*-model/out.json",
            "6-MD/template*",
            "6-MD/0-bulk",
            "6-MD/0-bulk_reaxff",
            "6-MD/1-int_1",
            "6-MD/1.2-int_1_box",
            "6-MD/1.2-int_1_box_v2",
            "6-MD/1.4-int_1_small",
            "6-MD/2-int_2",
            "6-MD/2.1-int_2",
            "6-MD/2.2-int_2",
            "6-MD/2.2-int_2_big",
            "6-MD/3-vac_1",
            "6-MD/4-vac_1_bias",
            "6-MD/4-vac_1_bias_2",
            "6-MD/4-vac_1_bias_leonardo",
            "6-MD/README.md",
            "6-MD/*/README.codex.md",
            "6-MD/scripts",
            "6-MD/*.py",
            "6-MD/*_article.ipynb",
            "6-MD/pp_int/*_article.ipynb",
            "6-MD/pp_vac",
            "6-MD/pp_int/model.pkl",
            "6-MD/pp_int/model_ring.pkl",
            "6-MD/codex_notebooks/*.ipynb",
            "6-MD/plots_article",
            "7-NEB/neb_*.py",
            "7-NEB/dump.py",
            "7-NEB/*.ipynb",
            "7-NEB/qe",
            "7-NEB/lammps",
            "7-NEB/ts",
            "7-NEB/template",
            "7-NEB_v2/*.py",
            "7-NEB_v2/*.ipynb",
            "7-NEB_v2/qe",
            "7-NEB_v2/lammps",
            "7-NEB_v2/template",
            "8-PHONON",
            "_NPJ_Rebuttal/NEB",
            "_NPJ_Rebuttal/bader",
            "_NPJ_Rebuttal/data",
            "_NPJ_Rebuttal/eq_state",
            "_NPJ_Rebuttal/multi_box",
            "_NPJ_Rebuttal/phonon",
            "_NPJ_Rebuttal/rev1",
            "_NPJ_Rebuttal/rev3",
            "_NPJ_Rebuttal/_templates",
            "_NPJ_Rebuttal/lmp_multi_temp.py",
            "9-CHARGE",
            "articles_seaborn.mplstyle",
            "requiremts.txt",
            "scripts/inspect_final_training_data.py",
            "scripts/archive_to_zenodo.py",
            "scripts/validate_training_provenance.py",
            "scripts/scan_lammps_model_paths.py",
            "scripts/stage_lif_repo.py",
            "scripts/audit_codex_notebooks.py",
            "scripts/create_release_workflows.py",
            "scripts/make_simulation_readmes.py",
            "scripts/make_active_learning_manifest.py",
            "scripts/audit_md_simulation_inputs.py",
            "scripts/audit_article_workflows.py",
            "scripts/validate_release_metadata.py",
            "scripts/make_codex_article_notebooks.py",
            "scripts/make_codex_pp_notebooks.py",
            "scripts/make_codex_clean_postprocessing_notebooks.py",
            "scripts/make_codex_active_learning_notebooks.py",
            "manifests/codex_notebook_audit.tsv",
            "manifests/md_simulation_inputs.tsv",
            "manifests/active_learning_rounds.tsv",
            "manifests/active_learning_round_summary.md",
            "manifests/lammps_model_path_refs.tsv",
            "manifests/lammps_model_path_summary.md",
        ]
        handle.write("\n".join(candidates) + "\n")

    exclude = out_dir / "exclude_candidates.txt"
    with exclude.open("w", encoding="utf-8") as handle:
        excludes = [
            "venv/",
            "98-Rendering/",
            "99-Movie/",
            "seibuilder/",
            "mlcolvar/",
            "todel",
            "recovered/",
            "_temp*",
            "_test*",
            "6-MD/sim_umbe",
            "6-MD/bias_move_vacancy_110",
            "6-MD/bias_umbe",
            "6-MD/fmambretti_2-int_2",
            "full AIMD trajectory/restart histories under 1-AIMD-cp2k/",
        ]
        handle.write("\n".join(excludes) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--final-model", type=Path, default=FINAL_MODEL)
    parser.add_argument("--out-dir", type=Path, default=Path("manifests"))
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    rows, same = inspect(root, args.final_model)
    print(f"training_systems={len(rows)}")
    print(f"all_committee_inputs_identical={same}")
    print(f"existing_paths={sum(row.exists for row in rows)}/{len(rows)}")
    print(f"with_qe_provenance={sum(row.provenance_root is not None for row in rows)}/{len(rows)}")
    print(f"with_config_roots={sum(row.config_root is not None for row in rows)}/{len(rows)}")
    if args.write:
        write_outputs(root, rows, same, root / args.out_dir)
        print(f"wrote={rel(root / args.out_dir, root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
