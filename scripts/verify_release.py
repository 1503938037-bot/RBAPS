"""Verify the formal release package without running model inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "config" / "target_manifest.json"
RAW = ROOT / "results" / "raw"
RELEASE_MANIFEST = ROOT / "provenance" / "release_manifest.json"
CHECKSUMS = ROOT / "provenance" / "sha256sums.txt"
METHODS = ("greedy", "ga_b", "bo_b", "a_only", "b_only", "rbaps")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    targets = [str(item["target_id"]) for item in manifest["targets"]]
    assert len(targets) == 28, len(targets)
    assert len(set(targets)) == 28

    for method in METHODS:
        files = sorted((RAW / method).glob("*.json"))
        names = [path.stem for path in files]
        assert len(files) == 28, (method, len(files))
        assert names == sorted(targets), (method, names)

    summary = json.loads(
        (ROOT / "results" / "aggregate" / "summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert summary["target_count"] == 28
    assert summary["method_count"] == 6
    assert summary["query_budget_per_parent"] == 140
    assert summary["interface_budget"] == 0.35

    release = json.loads(RELEASE_MANIFEST.read_text(encoding="utf-8"))
    assert release["release_name"] == "RBAPS-formal"
    assert release["target_count"] == 28
    assert release["parent_count"] == 419
    assert release["methods"] == list(METHODS)
    for item in release["payload_files"]:
        path = ROOT / item["path"]
        assert path.is_file(), item["path"]
        assert path.stat().st_size == item["bytes"], item["path"]
        assert sha256(path) == item["sha256"], item["path"]

    checksum_lines = {
        line.split("  ", 1)[1]: line.split("  ", 1)[0]
        for line in CHECKSUMS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    assert len(checksum_lines) == len(release["payload_files"])
    for item in release["payload_files"]:
        assert checksum_lines[item["path"]] == item["sha256"]

    print(json.dumps({
        "status": "ok",
        "targets": len(targets),
        "methods": list(METHODS),
        "payload_files": len(release["payload_files"]),
        "sha256_checked": True,
    }, indent=2))


if __name__ == "__main__":
    main()
