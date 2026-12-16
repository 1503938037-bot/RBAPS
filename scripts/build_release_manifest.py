"""Build integrity records for the formal release package."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "provenance"
EXCLUDED = {
    Path("provenance/release_manifest.json"),
    Path("provenance/sha256sums.txt"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads(
        (ROOT / "config" / "target_manifest.json").read_text(encoding="utf-8")
    )
    files = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(ROOT).as_posix()
        if Path(relative) in EXCLUDED:
            continue
        files.append({
            "path": relative,
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        })

    checksum_text = "\n".join(
        f"{item['sha256']}  {item['path']}" for item in files
    ) + "\n"
    (PROVENANCE / "sha256sums.txt").write_text(checksum_text, encoding="utf-8")

    release_manifest = {
        "release_name": "RBAPS-formal",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target_count": len(manifest["targets"]),
        "parent_count": sum(len(item["parents"]) for item in manifest["targets"]),
        "methods": ["greedy", "ga_b", "bo_b", "a_only", "b_only", "rbaps"],
        "query_budget_per_parent": manifest["config"]["query_budget"],
        "interface_budget": manifest["config"]["interface_budget"],
        "hash_algorithm": "SHA-256",
        "payload_file_count": len(files),
        "payload_files": files,
    }
    (PROVENANCE / "release_manifest.json").write_text(
        json.dumps(release_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "release_name": release_manifest["release_name"],
        "target_count": release_manifest["target_count"],
        "parent_count": release_manifest["parent_count"],
        "payload_file_count": release_manifest["payload_file_count"],
    }, indent=2))


if __name__ == "__main__":
    main()
