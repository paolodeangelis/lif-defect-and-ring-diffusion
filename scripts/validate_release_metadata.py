#!/usr/bin/env python3
"""Validate release metadata files before staging publication artifacts."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

import yaml


DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")
PLACEHOLDER_RE = re.compile(r"PLACEHOLDER|TODO|TBD|FIXME|XXX")


@dataclass
class Finding:
    file: str
    severity: str
    field: str
    message: str


def add(findings: list[Finding], file: str, severity: str, field: str, message: str) -> None:
    findings.append(Finding(file, severity, field, message))


def validate_doi(value: str, findings: list[Finding], file: str, field: str) -> None:
    if not DOI_RE.match(value):
        add(findings, file, "error", field, f"invalid DOI format: {value}")
    if "10.26434/10." in value:
        add(findings, file, "error", field, "DOI appears to concatenate ChemRxiv and article DOI")


def validate_zenodo(root: Path, findings: list[Finding]) -> None:
    path = root / ".zenodo.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        add(findings, ".zenodo.json", "error", "json", str(exc))
        return

    for field in ["title", "description", "creators", "keywords", "upload_type", "license"]:
        if not data.get(field):
            add(findings, ".zenodo.json", "error", field, "missing or empty")

    if data.get("license") == "other-open":
        add(findings, ".zenodo.json", "warning", "license", "other-open is accepted but less specific than GPL-3.0-or-later or CC-BY-4.0")

    for i, creator in enumerate(data.get("creators", []), 1):
        for field in ["name", "affiliation"]:
            if not creator.get(field):
                add(findings, ".zenodo.json", "error", f"creators[{i}].{field}", "missing")
        if "type" in creator:
            add(findings, ".zenodo.json", "error", f"creators[{i}].type", "role types belong under contributors, not creators")
        orcid = creator.get("orcid", "")
        if orcid and not re.match(r"^\d{4}-\d{4}-\d{4}-[\dX]{4}$", orcid):
            add(findings, ".zenodo.json", "error", f"creators[{i}].orcid", f"invalid ORCID: {orcid}")

    valid_contributor_types = {
        "ContactPerson",
        "DataCollector",
        "DataCurator",
        "DataManager",
        "Distributor",
        "Editor",
        "HostingInstitution",
        "Producer",
        "ProjectLeader",
        "ProjectManager",
        "ProjectMember",
        "RegistrationAgency",
        "RegistrationAuthority",
        "RelatedPerson",
        "Researcher",
        "ResearchGroup",
        "RightsHolder",
        "Sponsor",
        "Supervisor",
        "WorkPackageLeader",
        "Other",
    }
    for i, contributor in enumerate(data.get("contributors", []), 1):
        for field in ["name", "type"]:
            if not contributor.get(field):
                add(findings, ".zenodo.json", "error", f"contributors[{i}].{field}", "missing")
        role = contributor.get("type")
        if role and role not in valid_contributor_types:
            add(findings, ".zenodo.json", "error", f"contributors[{i}].type", f"unknown Zenodo contributor type: {role}")
        orcid = contributor.get("orcid", "")
        if orcid and not re.match(r"^\d{4}-\d{4}-\d{4}-[\dX]{4}$", orcid):
            add(findings, ".zenodo.json", "error", f"contributors[{i}].orcid", f"invalid ORCID: {orcid}")

    for i, related in enumerate(data.get("related_identifiers", []), 1):
        if related.get("scheme") == "doi":
            validate_doi(str(related.get("identifier", "")), findings, ".zenodo.json", f"related_identifiers[{i}].identifier")

    text = path.read_text(encoding="utf-8")
    if PLACEHOLDER_RE.search(text):
        add(findings, ".zenodo.json", "error", "placeholders", "placeholder/TODO text remains")


def validate_cff(root: Path, findings: list[Finding]) -> None:
    path = root / "CITATION.cff"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        add(findings, "CITATION.cff", "error", "yaml", str(exc))
        return

    for field in ["cff-version", "message", "title", "authors"]:
        if not data.get(field):
            add(findings, "CITATION.cff", "error", field, "missing or empty")

    doi = str(data.get("doi", ""))
    if doi:
        validate_doi(doi, findings, "CITATION.cff", "doi")
    else:
        add(findings, "CITATION.cff", "warning", "doi", "missing top-level DOI")

    repo = str(data.get("repository-code", ""))
    if repo and not repo.startswith(("https://", "http://")):
        add(findings, "CITATION.cff", "error", "repository-code", "must be a URL")

    root_type = data.get("type")
    if root_type and root_type not in {"software", "dataset"}:
        add(findings, "CITATION.cff", "warning", "type", "top-level CFF type is usually software or dataset; put article under preferred-citation")

    preferred = data.get("preferred-citation", {})
    if preferred:
        pdoi = str(preferred.get("doi", ""))
        if pdoi:
            validate_doi(pdoi, findings, "CITATION.cff", "preferred-citation.doi")

    text = path.read_text(encoding="utf-8")
    if PLACEHOLDER_RE.search(text):
        add(findings, "CITATION.cff", "error", "placeholders", "placeholder/TODO text remains")


def validate_release_readme(root: Path, findings: list[Finding]) -> None:
    path = root / "RELEASE_README.md"
    text = path.read_text(encoding="utf-8")
    placeholders = sorted(set(re.findall(r"PLACEHOLDER_[A-Z0-9_]+", text)))
    for placeholder in placeholders:
        severity = "warning" if placeholder == "PLACEHOLDER_ZENODO_DOI" else "error"
        add(findings, "RELEASE_README.md", severity, placeholder, "placeholder still present")


def write_report(root: Path, findings: list[Finding], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        handle.write("file\tseverity\tfield\tmessage\n")
        for finding in findings:
            handle.write(f"{finding.file}\t{finding.severity}\t{finding.field}\t{finding.message}\n")

    md = out.with_suffix(".md")
    with md.open("w", encoding="utf-8") as handle:
        handle.write("# Release Metadata Validation\n\n")
        if not findings:
            handle.write("No metadata findings.\n")
        else:
            for finding in findings:
                handle.write(f"- `{finding.severity}` `{finding.file}` `{finding.field}`: {finding.message}\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("manifests/release_metadata_validation.tsv"))
    args = parser.parse_args()

    root = args.root.resolve()
    findings: list[Finding] = []
    validate_zenodo(root, findings)
    validate_cff(root, findings)
    validate_release_readme(root, findings)
    write_report(root, findings, root / args.out)

    errors = sum(1 for finding in findings if finding.severity == "error")
    warnings = sum(1 for finding in findings if finding.severity == "warning")
    print(f"errors={errors}")
    print(f"warnings={warnings}")
    print(f"wrote={args.out}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
