"""Canonical parent-PDB interface trust-region model for the formal RBAPS protocol."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


@dataclass(frozen=True)
class MutationAction:
    position: int
    wildtype: str
    mutant: str
    region: str


def physicochemical_severity(wildtype: str, mutant: str) -> float:
    if wildtype == mutant:
        return 0.0
    groups = [
        set("AILMFWV"), set("STNQ"), set("DE"), set("KRH"),
        set("GP"), set("CY"),
    ]
    return 0.35 if any(wildtype in group and mutant in group for group in groups) else 1.0


def infer_chains(
    path: str | Path,
    cdr_positions: Iterable[int],
    *,
    preferred_antibody: str | None = None,
    preferred_antigen: str = "A",
) -> tuple[str, str]:
    """Infer antibody/antigen chains instead of assuming chain ``B``.

    DiffAb outputs in the project use both ``H`` and ``B`` for the antibody
    chain.  The selected antibody chain must contain every required residue
    number; the preferred antigen chain is used when present.
    """
    atoms = ParentInterfaceContext._atoms(path)
    residue_ids = {}
    for atom in atoms:
        residue_ids.setdefault(atom["chain"], set()).add(int(atom["resseq"]))
    if preferred_antigen not in residue_ids:
        raise ValueError(
            f"preferred antigen chain {preferred_antigen!r} not found in {path}; "
            f"available_chains={sorted(residue_ids)}"
        )
    antigen = preferred_antigen
    required = {int(p) + 1 for p in cdr_positions}
    candidates = []
    for chain, ids in residue_ids.items():
        if chain == antigen or not required.issubset(ids):
            continue
        priority = 0 if chain == preferred_antibody else (1 if chain == "H" else (2 if chain == "B" else 3))
        candidates.append((priority, -len(ids), chain))
    if not candidates:
        raise ValueError(
            f"cannot infer antibody chain from {path}; "
            f"preferred_antibody={preferred_antibody!r}, "
            f"preferred_antigen={preferred_antigen!r}, "
            f"chains={sorted(residue_ids)}"
        )
    antibody = sorted(candidates)[0][2]
    return antibody, antigen


@dataclass(frozen=True)
class ParentInterfaceContext:
    antibody_chain: str
    antigen_chain: str
    cutoff_angstrom: float
    cdr_positions: tuple[int, ...]
    contact_antigen_residues: dict[int, int]
    contact_atom_pairs: dict[int, int]
    min_antigen_distance: dict[int, float]
    parent_pdb: str
    position_to_residue: dict[int, tuple[int, str]]

    @staticmethod
    def _atoms(path: str | Path):
        rows = []
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                    continue
                try:
                    rows.append({
                        "chain": line[21].strip() or "_",
                        "resseq": int(line[22:26]),
                        "icode": line[26].strip(),
                        "resname": line[17:20].strip().upper(),
                        "atom": line[12:16].strip(),
                        "element": (line[76:78].strip() or line[12:16].strip()[:1]).upper(),
                        "xyz": np.asarray(
                            [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                            dtype=float,
                        ),
                    })
                except (ValueError, IndexError):
                    continue
        return rows

    @staticmethod
    def _chain_residue_records(atoms, chain):
        records = []
        seen = set()
        for atom in atoms:
            if atom["chain"] != chain:
                continue
            key = (int(atom["resseq"]), str(atom.get("icode", "")))
            if key in seen:
                continue
            aa = AA3_TO_AA1.get(str(atom.get("resname", "")).upper())
            if aa is None:
                continue
            seen.add(key)
            records.append((key, aa))
        return records

    @staticmethod
    def _align_reference_to_pdb(reference_sequence, records):
        reference = str(reference_sequence)
        pdb_sequence = "".join(aa for _, aa in records)
        n, m = len(reference), len(pdb_sequence)
        gap = -2
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        trace = [[None] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = i * gap
            trace[i][0] = "up"
        for j in range(1, m + 1):
            dp[0][j] = j * gap
            trace[0][j] = "left"
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                diag = dp[i - 1][j - 1] + (2 if reference[i - 1] == pdb_sequence[j - 1] else -1)
                up = dp[i - 1][j] + gap
                left = dp[i][j - 1] + gap
                best = max((diag, "diag"), (up, "up"), (left, "left"), key=lambda x: x[0])
                dp[i][j], trace[i][j] = best
        mapping = {}
        i, j = n, m
        while i > 0 or j > 0:
            move = trace[i][j]
            if move == "diag":
                mapping[i - 1] = records[j - 1][0]
                i -= 1
                j -= 1
            elif move == "up":
                i -= 1
            elif move == "left":
                j -= 1
            else:
                raise RuntimeError("invalid sequence-alignment traceback")
        return mapping

    @classmethod
    def from_pdb(
        cls,
        path: str | Path,
        cdr_positions: Iterable[int],
        *,
        antibody_chain: str = "B",
        antigen_chain: str = "A",
        cutoff_angstrom: float = 6.0,
        reference_sequence: str | None = None,
    ) -> "ParentInterfaceContext":
        atoms = cls._atoms(path)
        ab = [a for a in atoms if a["chain"] == antibody_chain and a["element"] != "H"]
        ag = [a for a in atoms if a["chain"] == antigen_chain and a["element"] != "H"]
        if not ab:
            raise ValueError(f"no antibody atoms for chain {antibody_chain!r}: {path}")
        if not ag:
            raise ValueError(f"no antigen atoms for chain {antigen_chain!r}: {path}")
        positions = tuple(sorted(set(int(x) for x in cdr_positions)))
        residues = {int(a["resseq"]) for a in ab}
        residue_keys = {(int(a["resseq"]), str(a.get("icode", ""))) for a in ab}
        if reference_sequence is not None:
            records = cls._chain_residue_records(ab, antibody_chain)
            position_to_residue = cls._align_reference_to_pdb(reference_sequence, records)
            missing = [p for p in positions if p not in position_to_residue]
        else:
            position_to_residue = {}
            for position in positions:
                candidates = sorted(key for key in residue_keys if key[0] == position + 1)
                if candidates:
                    blank = [key for key in candidates if not key[1]]
                    position_to_residue[position] = (blank or candidates)[0]
            missing = [p for p in positions if p not in position_to_residue]
        if missing:
            insertion_keys = sorted(key for key in residue_keys if key[1])
            raise ValueError(
                f"missing CDR positions {missing} in {path}; "
                f"antibody_chain={antibody_chain!r}; "
                f"insertion_residues={insertion_keys[:20]}"
            )
        counts = {p: 0 for p in positions}
        pair_counts = {p: 0 for p in positions}
        min_dist = {p: float("inf") for p in positions}
        cutoff2 = float(cutoff_angstrom) ** 2
        antigen_xyz = np.asarray([a["xyz"] for a in ag], dtype=float)
        antigen_resseq = np.asarray([int(a["resseq"]) for a in ag], dtype=int)
        for pos in positions:
            residue_key = position_to_residue[pos]
            residue_xyz = np.asarray(
                [
                    a["xyz"]
                    for a in ab
                    if (int(a["resseq"]), str(a.get("icode", ""))) == residue_key
                ],
                dtype=float,
            )
            if residue_xyz.size == 0:
                continue
            # Vectorized atom-pair distances avoid a Python nested loop over
            # every antibody/antigen atom pair for every CDR position.
            d2 = np.sum((residue_xyz[:, None, :] - antigen_xyz[None, :, :]) ** 2, axis=2)
            min_dist[pos] = float(np.sqrt(d2.min()))
            contact_mask = d2 <= cutoff2
            pair_counts[pos] = int(contact_mask.sum())
            counts[pos] = int(np.unique(antigen_resseq[np.any(contact_mask, axis=0)]).size)
        return cls(
            antibody_chain=antibody_chain,
            antigen_chain=antigen_chain,
            cutoff_angstrom=float(cutoff_angstrom),
            cdr_positions=positions,
            contact_antigen_residues=counts,
            contact_atom_pairs=pair_counts,
            min_antigen_distance=min_dist,
            parent_pdb=str(path),
            position_to_residue=position_to_residue,
        )

    def edge_cost(self, action: MutationAction, *, mode: str = "normalized_total") -> float:
        n_contacts = int(self.contact_antigen_residues.get(action.position, 0))
        atom_pairs = int(self.contact_atom_pairs.get(action.position, 0))
        if mode == "raw":
            contact_factor = min(1.0, 0.25 * n_contacts + 0.02 * min(atom_pairs, 20))
        elif mode == "normalized_total":
            total_contacts = max(1, sum(self.contact_antigen_residues.values()))
            total_pairs = max(1, sum(self.contact_atom_pairs.values()))
            contact_factor = min(
                1.0,
                0.5 * (n_contacts / total_contacts + atom_pairs / total_pairs),
            )
        else:
            raise ValueError(f"unknown interface cost mode: {mode}")
        severity = physicochemical_severity(action.wildtype, action.mutant)
        return float((0.04 + 0.10 * severity) * (1.0 + 2.0 * contact_factor))

