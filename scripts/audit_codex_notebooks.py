#!/usr/bin/env python3
"""Static audit for cleaned codex notebooks.

This is not a scientific validation run. It checks whether notebooks are clean
enough for publication review: no stored outputs, no execution counts, no local
absolute paths, and expected output-root conventions.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path


LOCAL_PATH_RE = re.compile(r"(/media/paolo|/home/paolo|/work/|/leonardo/)")


@dataclass
class AuditRow:
    path: Path
    cells: int
    code_cells: int
    markdown_cells: int
    outputs: int
    executed: int
    local_paths: int
    has_repo_root: bool
    has_output_root: bool
    status: str
    notes: str


def audit_notebook(path: Path, root: Path) -> AuditRow:
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = nb.get("cells", [])
    code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
    markdown_cells = [cell for cell in cells if cell.get("cell_type") == "markdown"]
    full_text = "\n".join("".join(cell.get("source", [])) for cell in cells)

    outputs = sum(len(cell.get("outputs", [])) for cell in code_cells)
    executed = sum(1 for cell in code_cells if cell.get("execution_count") is not None)
    local_paths = len(LOCAL_PATH_RE.findall(full_text))
    has_repo_root = "REPO_ROOT" in full_text
    has_output_root = "codex_outputs" in full_text or "OUT_ROOT" in full_text or "CASE_OUT" in full_text

    notes = []
    if outputs:
        notes.append("stored_outputs")
    if executed:
        notes.append("execution_counts")
    if local_paths:
        notes.append("local_absolute_paths")
    if not has_repo_root:
        notes.append("missing_REPO_ROOT")
    if not has_output_root:
        notes.append("missing_codex_output_root")
    if not markdown_cells:
        notes.append("missing_markdown")

    status = "ok" if not notes else "needs_fix"
    return AuditRow(
        path=path.relative_to(root),
        cells=len(cells),
        code_cells=len(code_cells),
        markdown_cells=len(markdown_cells),
        outputs=outputs,
        executed=executed,
        local_paths=local_paths,
        has_repo_root=has_repo_root,
        has_output_root=has_output_root,
        status=status,
        notes=";".join(notes),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("manifests/codex_notebook_audit.tsv"))
    args = parser.parse_args()

    root = args.root.resolve()
    paths = sorted(root.glob("6-MD/codex_notebooks/codex-*.ipynb"))
    paths += sorted(root.glob("5-NN_ForceFields/codex_notebooks/codex-*.ipynb"))
    rows = [audit_notebook(path, root) for path in paths]

    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write(
            "path\tcells\tcode_cells\tmarkdown_cells\toutputs\texecuted\tlocal_paths\t"
            "has_repo_root\thas_output_root\tstatus\tnotes\n"
        )
        for row in rows:
            handle.write(
                f"{row.path.as_posix()}\t{row.cells}\t{row.code_cells}\t{row.markdown_cells}\t"
                f"{row.outputs}\t{row.executed}\t{row.local_paths}\t{row.has_repo_root}\t"
                f"{row.has_output_root}\t{row.status}\t{row.notes}\n"
            )

    n_ok = sum(1 for row in rows if row.status == "ok")
    print(f"notebooks={len(rows)}")
    print(f"ok={n_ok}")
    print(f"needs_fix={len(rows) - n_ok}")
    print(f"wrote={out.relative_to(root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

