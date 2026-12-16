#!/usr/bin/env python3
"""Run the frozen RBAPS search through a project-specific oracle adapter.

The adapter is intentionally explicit.  It must expose:

    build_target_adapter(target_record) -> object with ``score_fn`` and
    ``interface_cost_for_parent(parent)`` callbacks.

For backward-compatible adapters, a ``(score_fn, interface_cost_fn)`` tuple is
also accepted.

This prevents predictor details from silently changing the search algorithm.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from rbaps_core import RBAPS, RBAPSConfig  # noqa: E402


REGIONS = {
    "H_CDR1": list(range(25, 32)),
    "H_CDR2": list(range(51, 56)),
    "H_CDR3": list(range(94, 102)),
}


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location("rbaps_adapter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import adapter: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    targets = manifest["targets"] if isinstance(manifest, dict) else manifest
    target = next((x for x in targets if x["target_id"] == args.target), None)
    if target is None:
        raise KeyError(f"target not found: {args.target}")
    adapter = load_module(args.adapter)
    target_adapter = adapter.build_target_adapter(target)
    if hasattr(target_adapter, "score_fn"):
        score_fn = target_adapter.score_fn
        make_interface_cost = target_adapter.interface_cost_for_parent
    else:
        score_fn, interface_cost_fn = target_adapter
        make_interface_cost = lambda parent: interface_cost_fn

    cfg = RBAPSConfig(**manifest.get("config", {})) if isinstance(manifest, dict) else RBAPSConfig()
    parents = target["parents"]
    results = []
    for parent in parents:
        interface_cost_fn = make_interface_cost(parent)
        parent_offset = int(hashlib.sha256(parent["parent_id"].encode("utf-8")).hexdigest()[:8], 16)
        search = RBAPS(
            score_fn,
            region_positions=manifest.get("regions", REGIONS) if isinstance(manifest, dict) else REGIONS,
            interface_cost_fn=interface_cost_fn,
            config=RBAPSConfig(**{**cfg.__dict__, "random_seed": cfg.random_seed + parent_offset}),
        )
        result = search.search(parent["sequence"])
        result["target_id"] = target["target_id"]
        result["parent_id"] = parent["parent_id"]
        results.append(result)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"target_id": target["target_id"], "results": results}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

