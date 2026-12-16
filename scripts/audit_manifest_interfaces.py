#!/usr/bin/env python3
"""Check all frozen parent PDBs with the canonical interface model."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from interface_model import ParentInterfaceContext, infer_chains  # noqa: E402


def main() -> None:
    manifest = json.loads((ROOT / "data/target_manifest.json").read_text(encoding="utf-8"))
    positions = list(range(25, 32)) + list(range(51, 56)) + list(range(94, 102))
    failures = []
    chain_pairs = {}
    checked = 0
    for target in manifest["targets"]:
        for parent in target["parents"]:
            checked += 1
            try:
                antibody, antigen = infer_chains(
                    parent["local_pdb"],
                    positions,
                    preferred_antibody=parent.get("antibody_chain"),
                    preferred_antigen=parent.get("antigen_chain", "A"),
                )
                context = ParentInterfaceContext.from_pdb(
                    parent["local_pdb"],
                    positions,
                    antibody_chain=antibody,
                    antigen_chain=antigen,
                    reference_sequence=parent["sequence"],
                )
                key = f"{antibody}/{antigen}"
                chain_pairs[key] = chain_pairs.get(key, 0) + 1
                if not context.contact_antigen_residues:
                    raise ValueError("empty interface profile")
            except Exception as exc:  # report all failures before stopping
                failures.append({
                    "target_id": target["target_id"],
                    "parent_id": parent["parent_id"],
                    "pdb": parent["local_pdb"],
                    "error": str(exc),
                })
    result = {"checked": checked, "chain_pairs": chain_pairs, "failures": failures}
    out = ROOT / "logs/interface_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

