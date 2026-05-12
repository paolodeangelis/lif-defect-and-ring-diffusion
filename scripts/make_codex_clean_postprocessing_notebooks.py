#!/usr/bin/env python3
"""Create direct cleaned copies of article post-processing notebooks.

These notebooks complement the higher-level `codex-*` driver notebooks. They
preserve the original notebook logic more closely while removing outputs,
execution counts, and comment-only code lines, and inserting short section
markers before code cells.
"""

from __future__ import annotations

import json
import re
from pathlib import Path


SOURCES = [
    Path("6-MD/3.1-pp_FEL_article.ipynb"),
    Path("6-MD/4.2-pp_Diff_article.ipynb"),
    Path("6-MD/4.3-pp_Diff_RING_article.ipynb"),
    Path("6-MD/7.1-dwell_article.ipynb"),
    Path("6-MD/8.1-charge_article.ipynb"),
    Path("6-MD/plots_article/3.1-pp_FEL_article.ipynb"),
    Path("6-MD/plots_article/4.1-pp_Diff_article.ipynb"),
    Path("6-MD/pp_int/soap_Li_article.ipynb"),
    Path("6-MD/pp_int/soap_Ring_article.ipynb"),
    Path("_NPJ_Rebuttal/bader/8.1-charge_article.ipynb"),
]

TITLE_MAP = {
    "3.1-pp_FEL_article": "Vacancy free-energy post-processing",
    "4.2-pp_Diff_article": "Interstitial diffusion post-processing",
    "4.3-pp_Diff_RING_article": "Ring diffusion post-processing",
    "7.1-dwell_article": "Interstitial dwell-time post-processing",
    "8.1-charge_article": "Ring charge-analysis post-processing",
    "4.1-pp_Diff_article": "Bulk diffusion post-processing",
    "soap_Li_article": "Li/interstitial SOAP identification",
    "soap_Ring_article": "Ring SOAP identification",
}

TEXT_FIXES = {
    "analiss": "analysis",
    "analisis": "analysis",
    "interstial": "interstitial",
    "interstal": "interstitial",
    "reporducible": "reproducible",
    "reporducing": "reproducing",
    "calcualtion": "calculation",
    "postporcesing": "post-processing",
}

SETUP = """from pathlib import Path
import os

REPO_ROOT = Path(os.environ.get("REPO_ROOT", Path.cwd())).resolve()
if REPO_ROOT.name in {"codex_notebooks", "pp_int", "pp_vac", "plots_article"}:
    REPO_ROOT = REPO_ROOT.parents[1]
elif REPO_ROOT.name == "6-MD":
    REPO_ROOT = REPO_ROOT.parent

MD_DIR = REPO_ROOT / "6-MD"
OUT_ROOT = MD_DIR / "codex_outputs"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

print(f"REPO_ROOT = {REPO_ROOT}")
print(f"OUT_ROOT  = {OUT_ROOT}")
"""


def source_text(cell: dict) -> str:
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(source)
    return str(source)


def to_source_lines(text: str) -> list[str]:
    return [line if line.endswith("\n") else line + "\n" for line in text.splitlines()]


def markdown_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": to_source_lines(text)}


def code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_source_lines(text),
    }


def clean_markdown(text: str) -> str:
    text = text.replace("\r\n", "\n")
    for old, new in TEXT_FIXES.items():
        text = re.sub(old, new, text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_code(text: str) -> str:
    text = text.replace("/media/paolo/DATA6/PAOLO/work/NN_ForceField", ".")
    text = text.replace("/media/paolo", "MEDIA_PLACEHOLDER")
    text = text.replace("/home/paolo", "HOME_PLACEHOLDER")
    text = text.replace("/work/", "WORKDIR_PLACEHOLDER/")
    text = text.replace("/leonardo/", "LEONARDO_PLACEHOLDER/")
    kept: list[str] = []
    blank = False
    for line in text.replace("\r\n", "\n").splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if not stripped:
            if not blank:
                kept.append("")
            blank = True
            continue
        kept.append(line.rstrip())
        blank = False
    while kept and not kept[0]:
        kept.pop(0)
    while kept and not kept[-1]:
        kept.pop()
    return "\n".join(kept)


def infer_code_note(code: str, index: int) -> str:
    lower = code.lower()
    if "import " in lower or "from " in lower:
        purpose = "Imports and path setup for this analysis block."
    elif "read_csv" in lower or "read_table" in lower or "np.load" in lower:
        purpose = "Load input data used by the following analysis."
    elif "groupby" in lower or "concat" in lower or "merge" in lower:
        purpose = "Aggregate derived quantities into reusable tables."
    elif "plot" in lower or "savefig" in lower or "plt." in lower:
        purpose = "Generate and save article-level figures."
    elif "to_csv" in lower or "savetxt" in lower:
        purpose = "Write lightweight derived outputs for later checks."
    else:
        purpose = "Run the next analysis step from the original notebook."
    return f"## Code Section {index}\n\n{purpose}"


def output_name(src: Path) -> str:
    parts = [part for part in src.parts if part not in {"6-MD", "_NPJ_Rebuttal"}]
    prefix = "-".join(part.replace("_", "-") for part in parts[:-1])
    stem = src.stem.replace("_", "-")
    if prefix:
        return f"codex-clean-{prefix}-{stem}.ipynb"
    return f"codex-clean-{stem}.ipynb"


def clean_notebook(src: Path) -> dict:
    nb = json.loads(src.read_text(encoding="utf-8"))
    title = TITLE_MAP.get(src.stem, src.stem.replace("_", " "))
    cells: list[dict] = [
        markdown_cell(
            f"# codex-clean-{src.stem}\n\n"
            f"Cleaned direct version of `{src.as_posix()}`.\n\n"
            f"Purpose: {title}.\n\n"
            "This notebook preserves the original analysis flow while removing execution outputs, "
            "execution counts, and comment-only code lines. Short markdown markers were inserted "
            "before code sections so the workflow can be reviewed before publication.\n\n"
            "Local absolute paths from the source notebook were replaced by placeholders or by "
            "`REPO_ROOT`-relative paths. Review these replacements before running."
        ),
        markdown_cell("## Shared Path Setup\n\nRun this cell first so later cells can be adapted to the clean repository layout."),
        code_cell(SETUP),
    ]
    code_index = 1
    previous_markdown = True
    for cell in nb.get("cells", []):
        cell_type = cell.get("cell_type")
        text = source_text(cell)
        if cell_type == "markdown":
            cleaned = clean_markdown(text)
            if cleaned:
                cells.append(markdown_cell(cleaned))
                previous_markdown = True
        elif cell_type == "code":
            cleaned = clean_code(text)
            if not cleaned:
                continue
            if not previous_markdown:
                cells.append(markdown_cell(infer_code_note(cleaned, code_index)))
            elif code_index == 1:
                cells.append(markdown_cell(infer_code_note(cleaned, code_index)))
            cells.append(code_cell(cleaned))
            previous_markdown = False
            code_index += 1
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
            "codex_source_notebook": src.as_posix(),
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    out_dir = Path("6-MD/codex_notebooks")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for src in SOURCES:
        if not src.exists():
            print(f"missing={src}")
            continue
        out = out_dir / output_name(src)
        out.write_text(json.dumps(clean_notebook(src), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote={out}")
        written += 1
    print(f"written={written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
