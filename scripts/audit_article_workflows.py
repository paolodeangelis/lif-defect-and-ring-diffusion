#!/usr/bin/env python3
"""Audit article-used workflow roots for release coverage.

This is a structural audit. It checks that each calculation/analysis family
used by the manuscript has lightweight inputs/scripts/notebooks in the working
tree and marks whether the matching files are included by the current Git
staging candidates.
"""

from __future__ import annotations

import argparse
import fnmatch
from dataclasses import dataclass
from pathlib import Path

from stage_lif_repo import collect, read_candidates


@dataclass(frozen=True)
class Workflow:
    name: str
    roots: tuple[str, ...]
    evidence_patterns: tuple[str, ...]
    zenodo_need: str


WORKFLOWS = (
    Workflow(
        "initial_structures",
        ("0-Initial_Conf/0-cu-relax", "6-MD/_init_conf"),
        ("*.cif", "*.data", "*.in", "*.ipynb"),
        "none",
    ),
    Workflow(
        "cp2k_aimd_initial_sampling",
        ("1-AIMD-cp2k/sys0-bulk_conv3x3x3", "1-AIMD-cp2k/sys1-interstitials_conv_unit_cell", "1-AIMD-cp2k/sys2-vacancies_conv_unit_cell"),
        ("LiF.inp", "run.sh", "run.slurm", "POTENTIAL_UserDef"),
        "optional AIMD trajectories/restarts only if you want raw CP2K provenance",
    ),
    Workflow(
        "qe_preprocessing_and_single_points",
        ("2-DFT-QEspresso-PreProc", "3-DFT-QEspresso-SP", "3.2-DFT-QEspresso-vac1", "3.3-DFT-QEspresso-int2"),
        ("*.py", "*.pwi", "*.in", "*.ipynb"),
        "QE .pwo labels and raw output trees",
    ),
    Workflow(
        "active_learning_rounds",
        ("5-NN_ForceFields/sys0", "5-NN_ForceFields/sys1", "5-NN_ForceFields/sys2", "5-NN_ForceFields/sys3"),
        ("*.ipynb", "README.codex.md"),
        "selected NNMD-confs and QE-dft roots referenced by final training",
    ),
    Workflow(
        "final_deepmd_training",
        ("5-NN_ForceFields/full/04-final_20240408",),
        ("input.json", "input_v2_compat.json", "compress.json"),
        "final models and all training_data.systems DeepMD train directories",
    ),
    Workflow(
        "md_production_main_cases",
        ("6-MD/0-bulk", "6-MD/1-int_1", "6-MD/2-int_2", "6-MD/3-vac_1", "6-MD/4-vac_1_bias"),
        ("in.lammps", "*.data", "plumed.dat", "*.sh"),
        "heavy trajectories/COLVAR/FES only if needed to reproduce published plots without rerun",
    ),
    Workflow(
        "md_finite_size_and_reaxff",
        ("6-MD/0-bulk_reaxff", "6-MD/1.2-int_1_box", "6-MD/1.2-int_1_box_v2", "6-MD/1.4-int_1_small", "6-MD/2.1-int_2", "6-MD/2.2-int_2", "6-MD/2.2-int_2_big", "6-MD/4-vac_1_bias_2", "6-MD/4-vac_1_bias_leonardo"),
        ("in.lammps", "*.data", "plumed.dat", "*.sh", "ffield.reax.optimized.ff", "ff.forcefield"),
        "heavy trajectories/COLVAR/FES/RDF outputs only if needed to reproduce published plots without rerun",
    ),
    Workflow(
        "md_postprocessing_notebooks",
        ("6-MD/codex_notebooks", "6-MD/pp_int", "6-MD/pp_vac", "6-MD/plots_article"),
        ("*.ipynb", "*.py", "model.pkl", "model_ring.pkl", "*.csv", "*.dat"),
        "derived heavy arrays/tables if notebooks cannot recompute them from MD outputs",
    ),
    Workflow(
        "neb_validation",
        ("7-NEB", "7-NEB_v2", "_NPJ_Rebuttal/NEB"),
        ("neb.in", "pw_*.in", "in.lammps", "*.data", "*.neb", "*.ipynb", "*.py", "*.sh"),
        "NEB output paths and QE/LAMMPS logs if comparing without rerun",
    ),
    Workflow(
        "phonon_eos_validation",
        ("8-PHONON", "_NPJ_Rebuttal/phonon", "_NPJ_Rebuttal/eq_state", "_NPJ_Rebuttal/rev3"),
        ("*.ipynb", "*.in", "*.pwi", "*.data", "*.sh", "*.csv"),
        "phonon/EOS output data used by final plots if not regenerated",
    ),
    Workflow(
        "charge_and_bader",
        ("9-CHARGE", "_NPJ_Rebuttal/bader"),
        ("*.ipynb", "*.pwi", "*.ppi", "*.sh", "*.dat", "*.xyz", "*.pdb"),
        "QE charge density/cube and Bader outputs",
    ),
    Workflow(
        "rebuttal_finite_size_analysis",
        ("_NPJ_Rebuttal/multi_box", "_NPJ_Rebuttal/rev1", "_NPJ_Rebuttal/_templates", "_NPJ_Rebuttal/data"),
        ("*.ipynb", "*.py", "*.sh", "*.data", "*.csv", "model_ring.pkl"),
        "large multi-box trajectories and derived ring/fes data if not regenerated",
    ),
)


def match_any(path: Path, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatch(path.name, pattern) for pattern in patterns)


def evidence_files(root: Path, workflow: Workflow, staged_rel: set[str]) -> list[Path]:
    found: list[Path] = []
    for rel_path in staged_rel:
        path = root / rel_path
        if not match_any(path, workflow.evidence_patterns):
            continue
        if any(rel_path == rel_root or rel_path.startswith(rel_root.rstrip("/") + "/") for rel_root in workflow.roots):
            found.append(path)
    return sorted(found)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--candidates", type=Path, default=Path("manifests/git_candidates.txt"))
    parser.add_argument("--out", type=Path, default=Path("manifests/article_workflow_coverage.tsv"))
    args = parser.parse_args()

    root = args.root.resolve()
    candidate_path = root / args.candidates
    staged_rel: set[str] = set()
    if candidate_path.exists():
        staged_rel = {item.src.relative_to(root).as_posix() for item in collect(root, Path("/tmp/LiF_repo_audit"), read_candidates(candidate_path))}

    rows = []
    for workflow in WORKFLOWS:
        evidence = evidence_files(root, workflow, staged_rel)
        staged = evidence
        missing_roots = [rel for rel in workflow.roots if not (root / rel).exists()]
        status = "ok" if evidence and (not staged_rel or staged) and not missing_roots else "needs_review"
        rows.append((workflow, evidence, staged, missing_roots, status))

    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write("workflow\tstatus\troots_present\tevidence_files\tstaged_evidence_files\tmissing_roots\tzenodo_need\n")
        for workflow, evidence, staged, missing_roots, status in rows:
            roots_present = len(workflow.roots) - len(missing_roots)
            handle.write(
                f"{workflow.name}\t{status}\t{roots_present}/{len(workflow.roots)}\t"
                f"{len(evidence)}\t{len(staged)}\t{'|'.join(missing_roots)}\t{workflow.zenodo_need}\n"
            )

    md = out.with_suffix(".md")
    with md.open("w", encoding="utf-8") as handle:
        handle.write("# Article Workflow Coverage\n\n")
        for workflow, evidence, staged, missing_roots, status in rows:
            handle.write(f"## {workflow.name}\n\n")
            handle.write(f"- Status: `{status}`\n")
            handle.write(f"- Roots present: {len(workflow.roots) - len(missing_roots)} / {len(workflow.roots)}\n")
            handle.write(f"- Evidence files found: {len(evidence)}\n")
            handle.write(f"- Evidence files currently staged: {len(staged)}\n")
            handle.write(f"- Zenodo need: {workflow.zenodo_need}\n")
            if missing_roots:
                handle.write(f"- Missing roots: `{', '.join(missing_roots)}`\n")
            sample = [path.relative_to(root).as_posix() for path in staged[:8]]
            if sample:
                handle.write("- Staged evidence sample:\n")
                for item in sample:
                    handle.write(f"  - `{item}`\n")
            handle.write("\n")

    print(f"workflows={len(rows)}")
    print(f"ok={sum(1 for *_, status in rows if status == 'ok')}")
    print(f"needs_review={sum(1 for *_, status in rows if status != 'ok')}")
    print(f"wrote={out.relative_to(root)}")
    print(f"wrote={md.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
