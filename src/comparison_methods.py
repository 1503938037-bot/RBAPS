"""Fair algorithm comparisons for the formal RBAPS protocol.

All methods in this module use the same score oracle, parent, mutation regions,
and maximum number of unique sequence evaluations.  The implementations are
deliberately small and explicit so that comparisons are reproducible rather
than silently reusing a historical target-specific search module.

The method names are:

* ``greedy``: budget-matched fixed-order greedy search without interface cost;
* ``ga_b``: population evolutionary search with the safety guards;
* ``bo_b``: discrete surrogate-UCB search with the safety guards;
* ``a_only``: RBAPS adaptive population search with interface cost disabled;
* ``b_only``: fixed-order greedy search with interface trust-region and guards;
* ``rbaps``: the frozen full RBAPS algorithm.

``bo_b`` is intentionally called *surrogate-UCB* in reports, not Gaussian
process BO: it is a transparent discrete action surrogate suitable for the
available oracle budget and does not pretend to estimate a calibrated GP.
"""

from __future__ import annotations

from dataclasses import asdict
import math
import random
from typing import Callable, Iterable, Mapping, Sequence

from rbaps_core import AA, RBAPS, RBAPSConfig


ScoreFn = Callable[[Sequence[str]], Sequence[Mapping[str, float]]]
InterfaceCostFn = Callable[[str, str, Sequence[Mapping[str, object]]], float]


def _apply(sequence: str, actions: Sequence[Mapping[str, object]]) -> str:
    chars = list(sequence)
    for action in actions:
        chars[int(action["position"])] = str(action["mutant"])
    return "".join(chars)


def _actions(
    sequence: str,
    regions: Mapping[str, Iterable[int]],
    *,
    max_depth: int = 2,
    pair_cap: int = 276,
):
    positions = [(int(pos), str(region)) for region, xs in regions.items() for pos in xs]
    positions.sort(key=lambda x: (x[0], x[1]))
    singles = []
    grouped: dict[str, list[dict]] = {}
    for pos, region in positions:
        wt = sequence[pos]
        for mutant in AA:
            if mutant == wt:
                continue
            action = {"position": pos, "region": region, "wildtype": wt, "mutant": mutant}
            singles.append(action)
            grouped.setdefault(region, []).append(action)
    if max_depth < 2 or pair_cap <= 0:
        return singles

    # Generate at most pair_cap items per region-pair group, then take a
    # deterministic round-robin over groups.  The old implementation built
    # every pair before applying the same cap (about 68k pairs for the formal
    # 20-position CDR mask); this bounded construction preserves the
    # region-stratified cap without the quadratic allocation.
    keys = [
        (left, right)
        for i, left in enumerate(sorted(grouped))
        for right in sorted(grouped)[i:]
    ]
    pair_groups: dict[tuple[str, str], list[tuple[dict, dict]]] = {}
    cap = int(pair_cap)
    for left, right in keys:
        group: list[tuple[dict, dict]] = []
        left_rows = grouped[left]
        right_rows = grouped[right]
        if left == right:
            for i, first in enumerate(left_rows):
                for second in left_rows[i + 1:]:
                    # Different substitutions at the same residue are not a
                    # valid two-site path.  The previous index-only check
                    # allowed (position, mutant_a) + (position, mutant_b),
                    # which produced duplicate-position action paths.
                    if int(first["position"]) == int(second["position"]):
                        continue
                    group.append((first, second))
                    if len(group) >= cap:
                        break
                if len(group) >= cap:
                    break
        else:
            for first in left_rows:
                for second in right_rows:
                    group.append((first, second))
                    if len(group) >= cap:
                        break
                if len(group) >= cap:
                    break
        pair_groups[(left, right)] = group

    cursors = {key: 0 for key in keys}
    pairs = []
    while len(pairs) < cap:
        added = False
        for key in keys:
            index = cursors[key]
            if index < len(pair_groups[key]):
                pairs.append(pair_groups[key][index])
                cursors[key] += 1
                added = True
                if len(pairs) >= cap:
                    break
        if not added:
            break
    return singles + pairs


def _extend_actions(node_actions, item):
    local = tuple(item) if isinstance(item, tuple) else (item,)
    local_positions = [int(action["position"]) for action in local]
    if len(local_positions) != len(set(local_positions)):
        return None
    used = {int(action["position"]) for action in node_actions}
    if any(position in used for position in local_positions):
        return None
    return local


def _new_action_counts():
    return {
        "single_proposals": 0,
        "double_proposals": 0,
        "single_accepted": 0,
        "double_accepted": 0,
        "single_rejected": 0,
        "double_rejected": 0,
    }


def _record_action(counts, actions, status):
    kind = "double" if len(actions) == 2 else "single"
    counts[f"{kind}_{status}"] += 1


class BudgetOracle:
    def __init__(self, score_fn: ScoreFn, budget: int):
        self.score_fn = score_fn
        self.budget = int(budget)
        self.cache: dict[str, dict[str, float]] = {}
        self.trajectory: list[dict[str, float]] = []

    def score(self, sequences: Sequence[str]) -> list[dict[str, float]]:
        seqs = list(sequences)
        unique = [s for s in dict.fromkeys(seqs) if s not in self.cache]
        if len(self.cache) + len(unique) > self.budget:
            raise RuntimeError("oracle budget exceeded")
        if unique:
            rows = list(self.score_fn(unique))
            if len(rows) != len(unique):
                raise ValueError("score_fn returned a different number of rows")
            for seq, row in zip(unique, rows):
                tm = float(row["pred_tm"])
                nat = float(row["nat_score"])
                if not math.isfinite(tm) or not math.isfinite(nat):
                    raise ValueError("non-finite oracle result")
                self.cache[seq] = {"pred_tm": tm, "nat_score": nat}
                self.trajectory.append({
                    "calls": float(len(self.cache)),
                    "best_so_far_pred_tm": max(x["pred_tm"] for x in self.cache.values()),
                })
        return [dict(self.cache[s]) for s in seqs]


def _guard(parent_score, score, cost, config, use_interface=True):
    if use_interface and cost > config.interface_budget:
        return "interface"
    if score["nat_score"] < parent_score["nat_score"] - config.nat_tolerance:
        return "nativity"
    if score["pred_tm"] < parent_score["pred_tm"] - config.tm_drop_tolerance:
        return "tm_drop"
    return None


def _result(method, parent_sequence, oracle, best, archive, trace, backtracks, rejects, parent_score, action_counts):
    return {
        "protocol_version": "RBAPS-formal-comparison",
        "method": method,
        "parent_sequence": parent_sequence,
        "parent_pred_tm": float(parent_score["pred_tm"]),
        "parent_nat_score": float(parent_score["nat_score"]),
        "best": best,
        "archive": archive,
        "archive_size": len(archive),
        "calls_used": len(oracle.cache),
        "query_budget": oracle.budget,
        "backtracks": int(backtracks),
        "rejection_totals": dict(rejects),
        "action_counts": dict(action_counts),
        "call_trajectory": oracle.trajectory,
        "trace": trace,
    }


def run_greedy_reference(parent_sequence, score_fn, regions, interface_cost_fn, config):
    """Budget-matched no-interface greedy reference.

    The parent-only score is retained as the depth-zero member of the archive,
    but the formal greedy reference spends the same oracle budget as the optimized
    methods.  This avoids comparing a one-call parent reference with
    140-call search procedures.
    """
    del interface_cost_fn
    return run_greedy(
        parent_sequence,
        score_fn,
        regions,
        lambda parent, sequence, actions: 0.0,
        config,
        use_interface=False,
        method="greedy",
    )

def run_greedy(parent_sequence, score_fn, regions, interface_cost_fn, config, *, use_interface=True, method="b_only"):
    oracle = BudgetOracle(score_fn, config.query_budget)
    root_score = oracle.score([parent_sequence])[0]
    root = {"sequence": parent_sequence, **root_score, "actions": [], "interface_cost": 0.0, "depth": 0}
    current = dict(root)
    frontier = [dict(root)]
    archive = [dict(root)]
    seen = {parent_sequence}
    rejects = {"interface": 0, "nativity": 0, "tm_drop": 0}
    trace = []
    backtracks = 0
    action_counts = _new_action_counts()
    for round_idx, quota in enumerate(config.round_budgets(), 1):
        available = []
        proposal_seen = set(seen)
        for node in sorted(frontier, key=lambda x: (-x["pred_tm"], x["sequence"])):
            for item in _actions(
                node["sequence"],
                regions,
                max_depth=config.max_depth,
                pair_cap=config.pair_candidate_cap,
            ):
                actions = _extend_actions(node.get("actions", []), item)
                if actions is None or node["depth"] + len(actions) > config.max_depth:
                    continue
                seq = _apply(node["sequence"], actions)
                if seq not in proposal_seen:
                    proposal_seen.add(seq)
                    available.append((seq, actions, node))
        available.sort(key=lambda x: (len(x[1]), x[0], tuple(int(a["position"]) for a in x[1])))
        batch = available[: min(quota, config.query_budget - len(oracle.cache))]
        if not batch:
            backtracks += 1
            trace.append({"round": round_idx, "event": "rollback", "reason": "no_candidates"})
            continue
        rows = oracle.score([seq for seq, _, _ in batch])
        seen.update(seq for seq, _, _ in batch)
        feasible = []
        for (seq, actions, node), row in zip(batch, rows):
            full_actions = list(node.get("actions", [])) + list(actions)
            _record_action(action_counts, full_actions, "proposals")
            cost = float(interface_cost_fn(parent_sequence, seq, full_actions))
            reason = _guard(root_score, row, cost, config, use_interface=use_interface)
            if reason:
                rejects[reason] += 1
                _record_action(action_counts, full_actions, "rejected")
            else:
                _record_action(action_counts, full_actions, "accepted")
                feasible.append({
                    "sequence": seq,
                    **row,
                    "actions": full_actions,
                    "interface_cost": cost,
                    "depth": node["depth"] + len(actions),
                })
        if not feasible:
            backtracks += 1
            trace.append({"round": round_idx, "event": "rollback", "reason": "all_rejected", "calls_used": len(oracle.cache)})
            continue
        best = max([current, *feasible], key=lambda x: (x["pred_tm"], x["nat_score"], -x["interface_cost"], x["sequence"]))
        if best["sequence"] == current["sequence"]:
            backtracks += 1
        else:
            current = best
        archive.extend(feasible)
        ranked = sorted(
            {x["sequence"]: x for x in [root, *frontier, *feasible]}.values(),
            key=lambda x: (-x["pred_tm"], -x["nat_score"], x["sequence"]),
        )
        frontier = [root] + [
            x for x in ranked if x["sequence"] != root["sequence"]
        ][: max(0, config.population_size - 1)]
        trace.append({
            "round": round_idx,
            "event": "expand",
            "queried": len(batch),
            "accepted": len(feasible),
            "calls_used": len(oracle.cache),
            "best_pred_tm": current["pred_tm"],
        })
        if len(oracle.cache) >= config.query_budget:
            break
    best = max(archive, key=lambda x: (x["pred_tm"], x["nat_score"], -x["interface_cost"], x["sequence"]))
    return _result(method, parent_sequence, oracle, best, archive, trace, backtracks, rejects, root_score, action_counts)


def run_ga(parent_sequence, score_fn, regions, interface_cost_fn, config):
    oracle = BudgetOracle(score_fn, config.query_budget)
    root_score = oracle.score([parent_sequence])[0]
    root = {"sequence": parent_sequence, **root_score, "actions": [], "interface_cost": 0.0, "depth": 0}
    population = [root]
    archive = [dict(root)]
    rejects = {"interface": 0, "nativity": 0, "tm_drop": 0}
    trace = []
    rng = random.Random(config.random_seed)
    seen = {parent_sequence}
    backtracks = 0
    action_counts = _new_action_counts()
    while len(oracle.cache) < config.query_budget:
        proposals = []
        for _ in range(config.population_size * 8):
            parent = rng.choice(sorted(population, key=lambda x: (-x["pred_tm"], x["sequence"])))
            if parent["depth"] >= config.max_depth:
                continue
            candidates = _actions(
                parent["sequence"],
                regions,
                max_depth=config.max_depth,
                pair_cap=config.pair_candidate_cap,
            )
            singles = [item for item in candidates if not isinstance(item, tuple)]
            pairs = [item for item in candidates if isinstance(item, tuple)]
            if parent["depth"] == 0 and singles and pairs:
                pool = pairs if rng.random() < 0.5 else singles
            else:
                pool = singles
            if not pool:
                continue
            item = rng.choice(pool)
            actions = _extend_actions(parent.get("actions", []), item)
            if actions is None or parent["depth"] + len(actions) > config.max_depth:
                continue
            seq = _apply(parent["sequence"], actions)
            if seq not in seen:
                seen.add(seq)
                proposals.append((seq, actions, parent))
            if len(proposals) >= min(config.population_size, config.query_budget - len(oracle.cache)):
                break
        if not proposals:
            backtracks += 1
            break
        rows = oracle.score([x[0] for x in proposals])
        accepted = []
        for (seq, actions, parent), row in zip(proposals, rows):
            full_actions = list(parent.get("actions", [])) + list(actions)
            _record_action(action_counts, full_actions, "proposals")
            cost = float(interface_cost_fn(parent_sequence, seq, full_actions))
            reason = _guard(root_score, row, cost, config, use_interface=True)
            if reason:
                rejects[reason] += 1
                _record_action(action_counts, full_actions, "rejected")
                continue
            _record_action(action_counts, full_actions, "accepted")
            accepted.append({
                "sequence": seq,
                **row,
                "actions": full_actions,
                "interface_cost": cost,
                "depth": parent["depth"] + len(actions),
            })
        if accepted:
            archive.extend(accepted)
            ranked = sorted(
                {x["sequence"]: x for x in [*population, *accepted]}.values(),
                key=lambda x: (-x["pred_tm"], -x["nat_score"], x["sequence"]),
            )
            population = [root] + [
                x for x in ranked if x["sequence"] != root["sequence"]
            ][: max(0, config.population_size - 1)]
        else:
            backtracks += 1
        trace.append({
            "generation": len(trace) + 1,
            "queried": len(proposals),
            "accepted": len(accepted),
            "calls_used": len(oracle.cache),
            "best_pred_tm": max(x["pred_tm"] for x in archive),
        })
    best = max(archive, key=lambda x: (x["pred_tm"], x["nat_score"], -x["interface_cost"], x["sequence"]))
    return _result("ga_b", parent_sequence, oracle, best, archive, trace, backtracks, rejects, root_score, action_counts)


def run_bo(parent_sequence, score_fn, regions, interface_cost_fn, config):
    oracle = BudgetOracle(score_fn, config.query_budget)
    root_score = oracle.score([parent_sequence])[0]
    root = {"sequence": parent_sequence, **root_score, "actions": [], "interface_cost": 0.0, "depth": 0}
    current = dict(root)
    frontier = [dict(root)]
    archive = [dict(root)]
    seen = {parent_sequence}
    action_stats: dict[tuple[int, str], list[float]] = {}
    rejects = {"interface": 0, "nativity": 0, "tm_drop": 0}
    trace = []
    backtracks = 0
    action_counts = _new_action_counts()
    for round_idx, quota in enumerate(config.round_budgets(), 1):
        proposals = []
        proposal_seen = set(seen)
        for node in sorted(frontier, key=lambda x: (-x["pred_tm"], x["sequence"])):
            for item in _actions(
                node["sequence"],
                regions,
                max_depth=config.max_depth,
                pair_cap=config.pair_candidate_cap,
            ):
                actions = _extend_actions(node.get("actions", []), item)
                if actions is None or node["depth"] + len(actions) > config.max_depth:
                    continue
                seq = _apply(node["sequence"], actions)
                if seq in proposal_seen:
                    continue
                proposal_seen.add(seq)
                value = 0.0
                for action in actions:
                    vals = action_stats.get((int(action["position"]), str(action["mutant"])), [])
                    mean = sum(vals) / len(vals) if vals else 0.0
                    value += mean + config.exploration_beta / math.sqrt(1.0 + len(vals))
                proposals.append((value, seq, actions, node))
        proposals.sort(key=lambda x: (-x[0], x[1]))
        batch = proposals[: min(quota, config.query_budget - len(oracle.cache))]
        if not batch:
            backtracks += 1
            trace.append({"round": round_idx, "event": "rollback", "reason": "no_candidates"})
            continue
        rows = oracle.score([x[1] for x in batch])
        feasible = []
        for (_, seq, actions, node), row in zip(batch, rows):
            delta = row["pred_tm"] - node["pred_tm"]
            for action in actions:
                action_stats.setdefault((int(action["position"]), str(action["mutant"])), []).append(delta / len(actions))
            full_actions = list(node.get("actions", [])) + list(actions)
            _record_action(action_counts, full_actions, "proposals")
            cost = float(interface_cost_fn(parent_sequence, seq, full_actions))
            reason = _guard(root_score, row, cost, config, use_interface=True)
            if reason:
                rejects[reason] += 1
                _record_action(action_counts, full_actions, "rejected")
            else:
                _record_action(action_counts, full_actions, "accepted")
                feasible.append({
                    "sequence": seq,
                    **row,
                    "actions": full_actions,
                    "interface_cost": cost,
                    "depth": node["depth"] + len(actions),
                })
        if not feasible:
            backtracks += 1
        else:
            archive.extend(feasible)
            current = max(
                [current, *feasible],
                key=lambda x: (x["pred_tm"], x["nat_score"], -x["interface_cost"], x["sequence"]),
            )
            ranked = sorted(
                {x["sequence"]: x for x in [root, *frontier, *feasible]}.values(),
                key=lambda x: (-x["pred_tm"], -x["nat_score"], x["sequence"]),
            )
            frontier = [root] + [
                x for x in ranked if x["sequence"] != root["sequence"]
            ][: max(0, config.population_size - 1)]
        trace.append({
            "round": round_idx,
            "event": "expand",
            "queried": len(batch),
            "accepted": len(feasible),
            "calls_used": len(oracle.cache),
            "best_pred_tm": max(x["pred_tm"] for x in archive),
        })
        if len(oracle.cache) >= config.query_budget:
            break
        seen.update(x[1] for x in batch)
    best = max(archive, key=lambda x: (x["pred_tm"], x["nat_score"], -x["interface_cost"], x["sequence"]))
    return _result("bo_b", parent_sequence, oracle, best, archive, trace, backtracks, rejects, root_score, action_counts)


def run_method(method, parent_sequence, score_fn, regions, interface_cost_fn, config):
    if method == "greedy":
        return run_greedy_reference(parent_sequence, score_fn, regions, interface_cost_fn, config)
    if method == "b_only":
        return run_greedy(parent_sequence, score_fn, regions, interface_cost_fn, config, use_interface=True, method="b_only")
    if method == "ga_b":
        return run_ga(parent_sequence, score_fn, regions, interface_cost_fn, config)
    if method == "bo_b":
        return run_bo(parent_sequence, score_fn, regions, interface_cost_fn, config)
    if method == "a_only":
        no_interface = lambda parent, sequence, actions: 0.0
        return RBAPS(score_fn, region_positions=regions, interface_cost_fn=no_interface, config=config).search(parent_sequence) | {"method": "a_only"}
    if method == "rbaps":
        return RBAPS(score_fn, region_positions=regions, interface_cost_fn=interface_cost_fn, config=config).search(parent_sequence) | {"method": "rbaps"}
    raise ValueError(f"unknown method: {method}")


METHODS = ("greedy", "ga_b", "bo_b", "rbaps", "a_only", "b_only")
