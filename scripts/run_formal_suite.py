#!/usr/bin/env python3
"""Run the frozen formal RBAPS cohort and fair method comparisons.

The default invocation runs all 28 targets and all parents in the manifest.
Every method receives the same target adapter, parent sequence, mutation
regions, and query budget.  The runner is resumable at target/method granularity
and writes only under the formal experiment folder.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from comparison_methods import METHODS, run_method  # noqa: E402
from rbaps_core import RBAPSConfig  # noqa: E402


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("formal_project_adapter", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import adapter: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_head(repo: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def formal_source_sha256(root: Path) -> str:
    hasher = hashlib.sha256()
    files = []
    for rel_root in ("src", "scripts", "config", "tests"):
        directory = root / rel_root
        if directory.exists():
            files.extend(p for p in directory.rglob("*") if p.is_file())
    for rel in ("README.md", "preregistration.md", "data/target_manifest.json"):
        candidate = root / rel
        if candidate.is_file():
            files.append(candidate)
    for candidate in sorted(set(files), key=lambda p: p.relative_to(root).as_posix()):
        relative = candidate.relative_to(root).as_posix().encode("utf-8")
        hasher.update(relative)
        hasher.update(b"\0")
        hasher.update(candidate.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    """Write a complete JSON document and atomically replace the destination."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_completed_payload(path: Path, target_id: str, method: str, expected_parent_count: int):
    """Return a resumable result only when it is complete and schema-compatible."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if payload.get("completed") is not True:
        return None
    if payload.get("target_id") != target_id or payload.get("method") != method:
        return None
    if not isinstance(payload.get("summary"), dict):
        return None
    parents = payload.get("parents")
    if not isinstance(parents, list) or len(parents) != expected_parent_count:
        return None
    for parent in parents:
        if not isinstance(parent, dict):
            return None
        if not isinstance(parent.get("best"), dict):
            return None
        if not isinstance(parent.get("final_audit"), dict):
            return None
        if not isinstance(parent.get("action_counts"), dict):
            return None
    return payload


def add_audit(result: dict, q_tm: float, nat_threshold: float, tm_cp_target: float) -> dict:
    best = result["best"]
    pred_tm = float(best["pred_tm"])
    nat = float(best["nat_score"])
    result["final_audit"] = {
        "q_tm": q_tm,
        "tm_lcb": pred_tm - q_tm,
        "tm_cp_target": tm_cp_target,
        "tm_cp_pass": bool(pred_tm - q_tm >= tm_cp_target),
        "nat_threshold": nat_threshold,
        "nat_cp_pass": bool(nat >= nat_threshold),
        "cp_role": "final_audit_only; no CP quantity is used to rank search actions",
    }
    return result


def validate_search_result(result: dict, *, max_depth: int, query_budget: int, target_id: str, method: str, parent_id: str) -> None:
    """Fail closed on budget or mutation-path violations before writing results."""
    calls = int(result.get("calls_used", 0))
    if calls > int(query_budget):
        raise RuntimeError(
            f"budget violation: target={target_id} method={method} parent={parent_id} "
            f"calls={calls} max={query_budget}"
        )
    rows = [result.get("best", {})]
    rows.extend(result.get("archive", []))
    rows.extend(result.get("population", []))
    for row in rows:
        actions = list(row.get("actions", []))
        depth = int(row.get("depth", len(actions)))
        if len(actions) > int(max_depth) or depth > int(max_depth):
            raise RuntimeError(
                f"depth violation: target={target_id} method={method} parent={parent_id} "
                f"actions={len(actions)} depth={depth} max={max_depth}"
            )
        positions = [int(a["position"]) for a in actions if "position" in a]
        if len(positions) != len(set(positions)):
            raise RuntimeError(
                f"duplicate-position path: target={target_id} method={method} parent={parent_id}"
            )


def aggregate(target_id, group, method, parent_results):
    deltas = [float(x["best"]["pred_tm"]) - float(x["parent_pred_tm"]) for x in parent_results]
    return {
        "target_id": target_id,
        "group": group,
        "method": method,
        "n_parents": len(parent_results),
        "mean_parent_pred_tm": sum(float(x["parent_pred_tm"]) for x in parent_results) / len(parent_results),
        "mean_best_pred_tm": sum(float(x["best"]["pred_tm"]) for x in parent_results) / len(parent_results),
        "mean_delta_tm": sum(deltas) / len(deltas),
        "median_delta_tm": sorted(deltas)[len(deltas) // 2],
        "positive_delta_fraction": sum(d > 0 for d in deltas) / len(deltas),
        "mean_best_nat_score": sum(float(x["best"]["nat_score"]) for x in parent_results) / len(parent_results),
        "nat_cp_pass_rate": sum(bool(x["final_audit"]["nat_cp_pass"]) for x in parent_results) / len(parent_results),
        "tm_cp_pass_rate": sum(bool(x["final_audit"]["tm_cp_pass"]) for x in parent_results) / len(parent_results),
        "mean_calls_used": sum(int(x["calls_used"]) for x in parent_results) / len(parent_results),
        "total_backtracks": sum(int(x.get("backtracks", 0)) for x in parent_results),
        "rejection_totals": {
            key: sum(int(x.get("rejection_totals", {}).get(key, 0)) for x in parent_results)
            for key in ("interface", "nativity", "tm_drop")
        },
        "action_counts": {
            key: sum(int(x.get("action_counts", {}).get(key, 0)) for x in parent_results)
            for key in (
                "single_proposals",
                "double_proposals",
                "single_accepted",
                "double_accepted",
                "single_rejected",
                "double_rejected",
            )
        },
        "mutation_query_count": sum(
            int(x.get("action_counts", {}).get("single_proposals", 0))
            + int(x.get("action_counts", {}).get("double_proposals", 0))
            for x in parent_results
        ),
        "mutation_accepted_count": sum(
            int(x.get("action_counts", {}).get("single_accepted", 0))
            + int(x.get("action_counts", {}).get("double_accepted", 0))
            for x in parent_results
        ),
        "mutation_rejected_count": sum(
            int(x.get("action_counts", {}).get("single_rejected", 0))
            + int(x.get("action_counts", {}).get("double_rejected", 0))
            for x in parent_results
        ),
        "query_count_definition": (
            "calls_used is the number of unique oracle evaluations, including "
            "the root parent and candidates rejected by a search guard"
        ),
        "cp_audit_note": (
            "tm_cp_pass_rate and nat_cp_pass_rate are final audit-only "
            "descriptors; CP quantities are not search ranking objectives"
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/target_manifest.json")
    ap.add_argument("--adapter", type=Path, default=HERE / "project_adapter.py")
    ap.add_argument("--output-root", type=Path, default=ROOT / "results/raw")
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--max-parents", type=int, default=None)
    ap.add_argument("--max-targets", type=int, default=None)
    ap.add_argument("--query-budget", type=int, default=None, help="optional test override; omit for the frozen formal budget")
    ap.add_argument("--population-size", type=int, default=None, help="optional test override")
    ap.add_argument("--n-rounds", type=int, default=None, help="optional test override")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    evaluation = manifest.get("evaluation", {
        "q_tm": 8.80,
        "tm_cp_target": 65.0,
        "nat_threshold": 0.54017,
    })
    targets = list(manifest["targets"])
    if args.targets:
        wanted = set(args.targets)
        targets = [t for t in targets if t["target_id"] in wanted]
    if args.max_targets is not None:
        targets = targets[: args.max_targets]
    unknown = sorted(set(args.methods) - set(METHODS))
    if unknown:
        raise ValueError(f"unknown methods: {unknown}; allowed={METHODS}")

    config = RBAPSConfig(**manifest["config"])
    overrides = {}
    if args.query_budget is not None:
        overrides["query_budget"] = args.query_budget
    if args.population_size is not None:
        overrides["population_size"] = args.population_size
    if args.n_rounds is not None:
        overrides["n_rounds"] = args.n_rounds
    if overrides:
        config = RBAPSConfig(**{**config.__dict__, **overrides})
    elif not config.pilot_is_fully_supported(len(manifest["regions"])):
        raise ValueError(
            "frozen formal config cannot satisfy min_region_quota in every round; "
            "use an explicit smoke override for degraded pilot tests"
        )
    adapter_module = load_adapter(args.adapter)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    run_started = time.time()
    run_log = args.output_root / "run_manifest.json"
    write_json_atomic(run_log, {
        "protocol_version": "RBAPS-formal-comparison",
        "manifest": str(args.manifest),
        "manifest_sha256": sha256(args.manifest),
        "methods": args.methods,
        "target_count": len(targets),
        "max_parents": args.max_parents,
        "query_budget_per_parent": config.query_budget,
        "started_unix": run_started,
        "cp_role": "final audit only; nativeness search guard remains parent-relative",
        "evaluation": evaluation,
        "fair_budget_cap": True,
        "budget_mode": "maximum_per_parent_method; no synthetic completion",
        "greedy_definition": "budget-matched fixed-order greedy without interface cost",
        "seed_policy": "base seed plus full 32-bit SHA-256 parent-ID offset; shared across methods for each parent",
        "git_head": git_head(ROOT.parents[1]),
        "formal_source_sha256": formal_source_sha256(ROOT),
        "query_count_definition": (
            "calls_used is unique oracle evaluations, including rejected candidates"
        ),
        "cp_audit_note": (
            "CP pass rates are final audit-only descriptors and are not search objectives"
        ),
    })

    for target_index, target in enumerate(targets, 1):
        target_id = target["target_id"]
        parents = target["parents"]
        if args.max_parents is not None:
            parents = parents[: args.max_parents]
        print(f"[target {target_index}/{len(targets)}] {target_id} parents={len(parents)}", flush=True)
        target_adapter = adapter_module.build_target_adapter(target)
        for method in args.methods:
            directory_name = {
                "greedy": "greedy",
                "a_only": "a_only",
                "b_only": "b_only",
                "rbaps": "rbaps",
                "ga_b": "ga_b",
                "bo_b": "bo_b",
            }[method]
            out = args.output_root / directory_name / f"{target_id}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            if args.resume and out.exists():
                payload = load_completed_payload(
                    out,
                    target_id,
                    method,
                    len(parents),
                )
                if payload is not None:
                    summaries.append(payload["summary"])
                    print(f"  {method}: resumed", flush=True)
                    continue
                print(f"  {method}: incomplete/invalid result; rerun", flush=True)
            parent_results = []
            method_started = time.time()
            for parent_index, parent in enumerate(parents, 1):
                print(f"  {method} parent {parent_index}/{len(parents)}", flush=True)
                parent_offset = int(hashlib.sha256(parent["parent_id"].encode("utf-8")).hexdigest()[:8], 16)
                parent_seed = int(config.random_seed) + parent_offset
                parent_config = RBAPSConfig(**{**config.__dict__, "random_seed": parent_seed})
                result = run_method(
                    method,
                    parent["sequence"],
                    target_adapter.score_fn,
                    manifest["regions"],
                    target_adapter.interface_cost_for_parent(parent),
                    parent_config,
                )
                result["target_id"] = target_id
                result["group"] = target.get("group")
                result["parent_id"] = parent["parent_id"]
                result["random_seed"] = parent_seed
                validate_search_result(
                    result,
                    max_depth=config.max_depth,
                    query_budget=config.query_budget,
                    target_id=target_id,
                    method=method,
                    parent_id=parent["parent_id"],
                )
                root_row = result.get("archive", [{}])[0]
                result["parent_pred_tm"] = float(result.get("parent_pred_tm", root_row.get("pred_tm", parent.get("pred_tm", result["best"]["pred_tm"]))))
                result["parent_nat_score"] = float(result.get("parent_nat_score", root_row.get("nat_score", parent.get("nat_score", result["best"]["nat_score"]))))
                add_audit(
                    result,
                    float(evaluation["q_tm"]),
                    float(evaluation["nat_threshold"]),
                    float(evaluation["tm_cp_target"]),
                )
                if int(result["calls_used"]) > int(config.query_budget):
                    raise RuntimeError(
                        f"budget violation: target={target_id} method={method} "
                        f"parent={parent['parent_id']} calls={result['calls_used']} "
                        f"max={config.query_budget}"
                    )
                parent_results.append(result)
            summary = aggregate(target_id, target.get("group"), method, parent_results)
            payload = {
                "protocol_version": "RBAPS-formal-comparison",
                "completed": True,
                "target_id": target_id,
                "group": target.get("group"),
                "method": method,
                "config": manifest["config"],
                "summary": summary,
                "parents": parent_results,
                "elapsed_seconds": time.time() - method_started,
            }
            write_json_atomic(out, payload)
            summaries.append(summary)
            print(f"  {method}: mean_delta={summary['mean_delta_tm']:.3f} calls={summary['mean_calls_used']:.1f}", flush=True)

    write_json_atomic(args.output_root / "summary.json", {
        "protocol_version": "RBAPS-formal-comparison",
        "git_head": git_head(ROOT.parents[1]),
        "formal_source_sha256": formal_source_sha256(ROOT),
        "query_count_definition": (
            "calls_used is unique oracle evaluations, including rejected candidates"
        ),
        "cp_audit_note": (
            "CP pass rates are final audit-only descriptors and are not search objectives"
        ),
        "completed": True,
        "fair_budget_cap": True,
        "budget_mode": "maximum_per_parent_method; no synthetic completion",
        "query_budget_per_parent": config.query_budget,
        "target_count": len(targets),
        "method_count": len(args.methods),
        "summaries": summaries,
        "elapsed_seconds": time.time() - run_started,
    })
    print(f"DONE targets={len(targets)} methods={len(args.methods)}", flush=True)


if __name__ == "__main__":
    main()
