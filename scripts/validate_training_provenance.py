#!/usr/bin/env python3
"""Validate DeepMD training rows against QE `.pwo` provenance.

Checks:
- atom count in DeepMD coord arrays matches QE `number of atoms/cell`
- DeepMD energies in eV match QE final total energies converted from Ry

Default validates a deterministic sample per row. Use `--full` for every frame.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np

from inspect_final_training_data import FINAL_MODEL, inspect, rel


RY_TO_EV = 13.605693009
NATOMS_RE = re.compile(r"number of atoms/cell\s*=\s*(\d+)")
ENERGY_RE = re.compile(r"total energy\s*=\s*([-+0-9.Ee]+)\s*Ry")


def load_deepmd_energy(train_path: Path) -> np.ndarray:
    arrays = []
    for set_dir in sorted(train_path.glob("set.*")):
        energy = set_dir / "energy.npy"
        if energy.exists():
            arrays.append(np.load(energy, mmap_mode="r").reshape(-1))
    if arrays:
        return np.concatenate(arrays)

    raw = train_path / "energy.raw"
    if raw.exists():
        return np.loadtxt(raw, ndmin=1).reshape(-1)
    raise FileNotFoundError(f"no DeepMD energy data in {train_path}")


def load_deepmd_natoms(train_path: Path) -> int:
    for set_dir in sorted(train_path.glob("set.*")):
        coord = set_dir / "coord.npy"
        if coord.exists():
            arr = np.load(coord, mmap_mode="r")
            return int(arr.shape[1] // 3)

    raw = train_path / "coord.raw"
    if raw.exists():
        first = raw.open("r", encoding="utf-8").readline().split()
        return len(first) // 3
    raise FileNotFoundError(f"no DeepMD coord data in {train_path}")


def parse_pwo(path: Path) -> tuple[int | None, float | None]:
    natoms = None
    final_energy_ry = None
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            if natoms is None:
                match = NATOMS_RE.search(line)
                if match:
                    natoms = int(match.group(1))
            if "total energy" in line and "Ry" in line:
                match = ENERGY_RE.search(line)
                if match:
                    final_energy_ry = float(match.group(1))
    energy_ev = None if final_energy_ry is None else final_energy_ry * RY_TO_EV
    return natoms, energy_ev


def sample_indices(n_items: int, sample_size: int, full: bool) -> list[int]:
    if full or n_items <= sample_size:
        return list(range(n_items))
    if sample_size <= 1:
        return [0]
    step = (n_items - 1) / (sample_size - 1)
    return sorted({int(round(i * step)) for i in range(sample_size)})


def quantize(value: float, tolerance_ev: float) -> int:
    return int(round(value / tolerance_ev))


def parse_rows(spec: str | None, n_rows: int) -> set[int]:
    if not spec:
        return set(range(1, n_rows + 1))
    rows: set[int] = set()
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start, end = token.split("-", 1)
            rows.update(range(int(start), int(end) + 1))
        else:
            rows.add(int(token))
    return rows


def aligned_pwo_indices(deepmd_indices: list[int], n_deepmd: int, n_pwo: int) -> list[int]:
    if n_deepmd == 0 or n_pwo == 0:
        return []
    if n_deepmd == 1:
        return [0]
    scale = (n_pwo - 1) / (n_deepmd - 1)
    return sorted({min(n_pwo - 1, int(round(idx * scale))) for idx in deepmd_indices})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--final-model", type=Path, default=FINAL_MODEL)
    parser.add_argument("--out", type=Path, default=Path("manifests/provenance_validation.tsv"))
    parser.add_argument("--sample-size", type=int, default=9)
    parser.add_argument("--energy-tolerance-ev", type=float, default=0.05)
    parser.add_argument("--rows", help="row list/ranges, e.g. 1,6,33-34")
    parser.add_argument(
        "--mode",
        choices=("aligned", "subset"),
        default="aligned",
        help="aligned parses sampled PWO files only; subset parses all PWO energies for selected rows",
    )
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    rows, same = inspect(root, args.final_model, count_details=False)
    if not same:
        raise RuntimeError("committee model input.json files do not share the same training-system list")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    selected_rows = parse_rows(args.rows, len(rows))
    totals = Counter()
    with args.out.open("w", encoding="utf-8") as handle:
        handle.write(
            "index\tfamily\tsource\tdeepmd_natoms\tpwo_natoms\tatom_check\t"
            "deepmd_frames\tpwo_files\tenergies_checked\tenergy_matches\tenergy_check\t"
            "max_abs_delta_ev\tdeepmd_path\tpwo_root\n"
        )
        for row in rows:
            if row.index not in selected_rows:
                continue
            deepmd_natoms = load_deepmd_natoms(row.resolved_path)
            deepmd_energy = load_deepmd_energy(row.resolved_path)
            pwo_paths = sorted(row.provenance_root.rglob("*.pwo")) if row.provenance_root else []

            sampled = sample_indices(len(deepmd_energy), args.sample_size, args.full)
            if args.mode == "subset":
                paths_to_parse = pwo_paths
            else:
                paths_to_parse = [pwo_paths[idx] for idx in aligned_pwo_indices(sampled, len(deepmd_energy), len(pwo_paths))]

            parsed_by_path = {}
            for path in paths_to_parse:
                natoms, energy_ev = parse_pwo(path)
                parsed_by_path[path] = (natoms, energy_ev)

            pwo_natoms = set()
            pwo_energies = []
            for natoms, energy_ev in parsed_by_path.values():
                if natoms is not None:
                    pwo_natoms.add(natoms)
                if energy_ev is not None and np.isfinite(energy_ev):
                    pwo_energies.append(energy_ev)

            atom_check = "ok" if pwo_natoms == {deepmd_natoms} else "fail"
            energy_matches = 0
            max_abs_delta = 0.0
            if args.mode == "subset":
                pwo_bins = Counter(quantize(value, args.energy_tolerance_ev) for value in pwo_energies)
                for idx in sampled:
                    value = float(deepmd_energy[idx])
                    q = quantize(value, args.energy_tolerance_ev)
                    if pwo_bins[q] > 0:
                        energy_matches += 1
                        candidates = [
                            energy for energy in pwo_energies if quantize(energy, args.energy_tolerance_ev) == q
                        ]
                        if candidates:
                            max_abs_delta = max(max_abs_delta, min(abs(value - energy) for energy in candidates))
            else:
                for deepmd_idx, pwo_idx in zip(sampled, aligned_pwo_indices(sampled, len(deepmd_energy), len(pwo_paths))):
                    value = float(deepmd_energy[deepmd_idx])
                    _, energy = parsed_by_path[pwo_paths[pwo_idx]]
                    if energy is not None:
                        delta = abs(value - energy)
                        max_abs_delta = max(max_abs_delta, delta)
                        if delta <= args.energy_tolerance_ev:
                            energy_matches += 1

            energy_check = "ok" if energy_matches == len(sampled) else "fail"
            totals[f"atom_{atom_check}"] += 1
            totals[f"energy_{energy_check}"] += 1
            handle.write(
                "\t".join(
                    [
                        str(row.index),
                        row.family,
                        row.source,
                        str(deepmd_natoms),
                        ",".join(str(n) for n in sorted(pwo_natoms)),
                        atom_check,
                        str(len(deepmd_energy)),
                        str(len(pwo_paths)),
                        str(len(sampled)),
                        str(energy_matches),
                        energy_check,
                        f"{max_abs_delta:.6g}",
                        rel(row.resolved_path, root),
                        "" if row.provenance_root is None else rel(row.provenance_root, root),
                    ]
                )
                + "\n"
            )

    print(f"rows_checked={sum(1 for row in rows if row.index in selected_rows)}")
    print(f"atom_ok={totals['atom_ok']}")
    print(f"atom_fail={totals['atom_fail']}")
    print(f"energy_ok={totals['energy_ok']}")
    print(f"energy_fail={totals['energy_fail']}")
    print(f"wrote={rel(root / args.out, root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
