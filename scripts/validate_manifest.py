#!/usr/bin/env python3
"""Validate the frozen 28-target manifest and enforce no duplicate targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    args = ap.parse_args()
    data = json.loads(args.manifest.read_text(encoding="utf-8"))
    targets = data["targets"]
    ids = [x["target_id"] for x in targets]
    if len(ids) != len(set(ids)):
        raise SystemExit("duplicate target_id detected")
    groups = {x.get("group") for x in targets}
    if len(targets) != 28:
        raise SystemExit(f"expected 28 targets, found {len(targets)}")
    for target in targets:
        if not target.get("parents"):
            raise SystemExit(f"no parents for {target['target_id']}")
        for parent in target["parents"]:
            seq = parent["sequence"]
            if len(seq) != 113:
                raise SystemExit(f"{target['target_id']}:{parent['parent_id']} length={len(seq)}")
    print(json.dumps({"ok": True, "n_targets": len(targets), "groups": sorted(groups)}, indent=2))


if __name__ == "__main__":
    main()

