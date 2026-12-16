"""Risk-Budgeted Adaptive Population Search (RBAPS).

This module is deliberately independent of any predictor implementation.  The
search receives two callbacks:

* ``score_fn(sequences)`` returns ``pred_tm`` and ``nat_score`` for each
  sequence; and
* ``interface_cost_fn(parent, sequence, actions)`` returns a normalized
  parent-relative interface cost.

Keeping the oracle outside the search makes the algorithm auditable and allows
the same search code to be used with NBsTem/AbNatiV or deterministic replay
tables in tests.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import random
from typing import Callable, Iterable, Mapping, Sequence


AA = "ACDEFGHIKLMNPQRSTVWY"
ScoreFn = Callable[[Sequence[str]], Sequence[Mapping[str, float]]]
InterfaceCostFn = Callable[[str, str, Sequence[Mapping[str, object]]], float]


@dataclass(frozen=True)
class RBAPSConfig:
    """All search parameters frozen for the formal RBAPS protocol."""

    query_budget: int = 140
    population_size: int = 6
    n_rounds: int = 4
    max_depth: int = 2
    interface_budget: float = 0.35
    nat_tolerance: float = 0.01
    tm_drop_tolerance: float = 0.25
    exploration_beta: float = 0.50
    min_region_quota: int = 2
    random_seed: int = 20261112
    pair_top_k: int = 32
    pair_candidate_cap: int = 496
    pair_fraction: float = 0.40
    expandable_reserve: int = 4

    def pilot_is_fully_supported(self, n_regions: int) -> bool:
        required = self.n_rounds * max(0, int(n_regions)) * self.min_region_quota
        return self.query_budget - 1 >= required

    def round_budgets(self) -> tuple[int, ...]:
        """Return post-root budgets whose sum is query_budget - 1."""
        remaining = self.query_budget - 1
        if remaining < self.n_rounds:
            raise ValueError("query_budget must leave at least one query per round")
        base, extra = divmod(remaining, self.n_rounds)
        return tuple(base + (1 if i < extra else 0) for i in range(self.n_rounds))


@dataclass
class _Node:
    sequence: str
    pred_tm: float
    nat_score: float
    interface_cost: float
    depth: int
    actions: tuple[Mapping[str, object], ...] = field(default_factory=tuple)


@dataclass
class _Candidate:
    sequence: str
    parent_node: _Node
    actions: tuple[Mapping[str, object], ...]
    proposal_score: float
    region: str
    expected_gain: float = 0.0


class RBAPS:
    """Population search with adaptive budget allocation and hard risk guards.

    The five formal components are explicit in the implementation:

    1. a safe candidate population;
    2. four deterministic budget rounds;
    3. elite population update;
    4. region/substitution distribution update;
    5. single and double mutation proposals.

    Interface and parent-relative safety checks are hard guards.  The final
    choice is the highest predicted Tm among all safe archive nodes; no hidden
    post-hoc score is used.
    """

    protocol_version = "RBAPS-formal"

    def __init__(
        self,
        score_fn: ScoreFn,
        *,
        region_positions: Mapping[str, Iterable[int]],
        interface_cost_fn: InterfaceCostFn,
        config: RBAPSConfig | None = None,
        alphabet: str = AA,
    ) -> None:
        self.score_fn = score_fn
        self.interface_cost_fn = interface_cost_fn
        self.config = config or RBAPSConfig()
        self.alphabet = alphabet
        self.regions = {str(k): tuple(sorted(set(int(x) for x in v))) for k, v in region_positions.items()}
        if not self.regions or any(not values for values in self.regions.values()):
            raise ValueError("every RBAPS region must contain at least one position")
        self.position_to_region = {
            pos: region for region, positions in self.regions.items() for pos in positions
        }
        if len(self.position_to_region) != sum(len(v) for v in self.regions.values()):
            raise ValueError("regions must not overlap")
        self.rng = random.Random(self.config.random_seed)
        self.cache: dict[str, dict[str, float]] = {}
        self.calls_used = 0
        self.population: list[_Node] = []
        self.archive: list[_Node] = []
        self.visited: set[str] = set()
        self.backtracks = 0
        self.rejection_totals = {"interface": 0, "nativity": 0, "tm_drop": 0}
        self.action_counts = {
            "single_proposals": 0,
            "double_proposals": 0,
            "single_accepted": 0,
            "double_accepted": 0,
            "single_rejected": 0,
            "double_rejected": 0,
        }
        self.trace: list[dict[str, object]] = []
        self.call_trajectory: list[dict[str, object]] = []
        self.action_stats: dict[tuple[int, str, str], dict[str, float]] = {}
        self.region_stats: dict[str, dict[str, float]] = {
            region: {"n": 0.0, "sum_delta": 0.0} for region in self.regions
        }
        self.substitution_stats: dict[tuple[str, str], dict[str, float]] = {}
        self.position_stats: dict[int, dict[str, float]] = {
            int(pos): {"n": 0.0, "sum_delta": 0.0}
            for pos in self.position_to_region
        }
        self.synergy_stats: dict[tuple[tuple[int, str, str], tuple[int, str, str]], dict[str, float]] = {}

    def _score(self, sequences: Sequence[str]) -> list[dict[str, float]]:
        unique = [s for s in dict.fromkeys(sequences) if s not in self.cache]
        if self.calls_used + len(unique) > self.config.query_budget:
            raise RuntimeError("RBAPS oracle budget exceeded")
        if unique:
            values = list(self.score_fn(unique))
            if len(values) != len(unique):
                raise ValueError("score_fn returned a different number of rows")
            for seq, value in zip(unique, values):
                tm = float(value["pred_tm"])
                nat = float(value["nat_score"])
                if not math.isfinite(tm) or not math.isfinite(nat):
                    raise ValueError("score_fn returned non-finite values")
                self.cache[seq] = {"pred_tm": tm, "nat_score": nat}
                self.calls_used += 1
                self.call_trajectory.append({
                    "calls": self.calls_used,
                    "best_so_far_pred_tm": max(v["pred_tm"] for v in self.cache.values()),
                })
        return [dict(self.cache[s]) for s in sequences]

    @staticmethod
    def _apply(sequence: str, actions: Sequence[Mapping[str, object]]) -> str:
        chars = list(sequence)
        for action in actions:
            pos = int(action["position"])
            chars[pos] = str(action["mutant"])
        return "".join(chars)

    def _estimated_action_gain(self, action: Mapping[str, object]) -> float:
        region = str(action["region"])
        mutant = str(action["mutant"])
        key = (int(action["position"]), str(action["wildtype"]), mutant)
        exact = self.action_stats.get(key, {"n": 0.0, "sum_delta": 0.0})
        position_stat = self.position_stats.get(int(action["position"]), {"n": 0.0, "sum_delta": 0.0})
        region_stat = self.region_stats[region]
        sub = self.substitution_stats.get((region, mutant), {"n": 0.0, "sum_delta": 0.0})
        if exact["n"]:
            return float(exact["sum_delta"] / exact["n"])
        if sub["n"]:
            return float(sub["sum_delta"] / sub["n"])
        if position_stat["n"]:
            return float(position_stat["sum_delta"] / position_stat["n"])
        if region_stat["n"]:
            return float(region_stat["sum_delta"] / region_stat["n"])
        return 0.0

    def _proposal_score(self, action: Mapping[str, object]) -> float:
        region = str(action["region"])
        key = (int(action["position"]), str(action["wildtype"]), str(action["mutant"]))
        n = (
            self.action_stats.get(key, {"n": 0.0})["n"]
            + self.position_stats.get(int(action["position"]), {"n": 0.0})["n"]
            + self.region_stats[region]["n"]
        )
        return float(self._estimated_action_gain(action) + self.config.exploration_beta / math.sqrt(1.0 + n))

    def _mutations(self, node: _Node) -> list[Mapping[str, object]]:
        used = {int(a["position"]) for a in node.actions}
        rows: list[Mapping[str, object]] = []
        for pos, region in self.position_to_region.items():
            if pos in used or pos >= len(node.sequence):
                continue
            wt = node.sequence[pos]
            for mutant in self.alphabet:
                if mutant == wt:
                    continue
                action = {
                    "position": pos,
                    "region": region,
                    "wildtype": wt,
                    "mutant": mutant,
                }
                rows.append({
                    **action,
                    "proposal_score": self._proposal_score(action),
                    "expected_gain": self._estimated_action_gain(action),
                })
        rows.sort(key=lambda x: (-float(x["proposal_score"]), int(x["position"]), str(x["mutant"])))
        return rows

    def _generate_candidates(self) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        # Cache entries include rejected proposals as well.  Do not spend a
        # later round re-proposing a sequence that has already been queried.
        seen = set(self.visited) | set(self.cache)
        for node in self.population:
            # Do not expand nodes that already reached the configured depth.
            # Without this guard, depth-2 nodes could receive additional
            # single mutations in later rounds and silently become depth 3+.
            if node.depth >= self.config.max_depth:
                continue
            singles = self._mutations(node)
            for action in singles:
                seq = self._apply(node.sequence, [action])
                if seq not in seen:
                    seen.add(seq)
                    candidates.append(_Candidate(
                        seq,
                        node,
                        (action,),
                        float(action["proposal_score"]),
                        str(action["region"]),
                        float(action.get("expected_gain", 0.0)),
                    ))
            # The formal protocol deliberately does not form two mutations directly from the
            # root.  A double path must first be observed as a real accepted
            # single mutation, then expanded from that depth-1 node. This
            # makes the pair score context-aware and removes additive pseudo
            # pairs that were never tested as single actions.
        candidates.sort(key=lambda x: (-x.proposal_score, x.sequence))
        return candidates

    def _candidate_regions(self, candidate: _Candidate) -> tuple[str, ...]:
        return tuple(sorted({str(action["region"]) for action in candidate.actions}))

    @staticmethod
    def _candidate_is_double(candidate: _Candidate) -> bool:
        return candidate.parent_node.depth + len(candidate.actions) == 2

    @staticmethod
    def _action_key(action: Mapping[str, object]) -> tuple[int, str, str]:
        return (int(action["position"]), str(action["wildtype"]), str(action["mutant"]))

    def _synergy_bonus(self, candidate: _Candidate) -> float:
        if not self._candidate_is_double(candidate):
            return 0.0
        actions = tuple(candidate.parent_node.actions) + tuple(candidate.actions)
        if len(actions) != 2:
            return 0.0
        key = tuple(sorted((self._action_key(actions[0]), self._action_key(actions[1]))))
        stat = self.synergy_stats.get(key)
        if not stat or stat["n"] <= 0:
            return 0.0
        # Clamp historical residuals so one noisy parent cannot dominate the
        # remaining budget.
        return float(max(-2.0, min(2.0, stat["sum_residual"] / stat["n"])))

    def _candidate_priority(self, candidate: _Candidate) -> float:
        """Rank candidates with an adaptive region-UCB and pair bonus."""
        ucb_values = []
        for region in self._candidate_regions(candidate):
            stat = self.region_stats[region]
            n = float(stat["n"])
            mean = float(stat["sum_delta"]) / n if n > 0 else 0.0
            ucb_values.append(mean + self.config.exploration_beta / math.sqrt(1.0 + n))
        region_ucb = sum(ucb_values) / max(1, len(ucb_values))
        # This is an exploration preference, not an acceptance rule.  A pair
        # gets no unconditional bonus; it must earn priority from an observed
        # depth-1 path or a learned synergy residual.
        return float(candidate.proposal_score + 0.25 * region_ucb + self._synergy_bonus(candidate))

    def _select_batch(self, candidates: Sequence[_Candidate], quota: int) -> list[_Candidate]:
        if quota <= 0 or not candidates:
            return []
        quota = min(quota, len(candidates))
        ordered = sorted(candidates, key=lambda c: (-self._candidate_priority(c), c.sequence))
        selected: list[_Candidate] = []
        chosen: set[str] = set()

        def add(candidate: _Candidate) -> bool:
            if len(selected) >= quota or candidate.sequence in chosen:
                return False
            selected.append(candidate)
            chosen.add(candidate.sequence)
            return True

        # Exploration is mandatory only in the first batch. Later batches can
        # transfer budget toward regions with observed positive gains.
        first_pilot = all(float(stat["n"]) == 0.0 for stat in self.region_stats.values())
        if first_pilot:
            for region in sorted(self.regions):
                added = 0
                for candidate in ordered:
                    if region in self._candidate_regions(candidate) and add(candidate):
                        added += 1
                    if added >= self.config.min_region_quota:
                        break

        pair_target = min(
            sum(self._candidate_is_double(c) for c in candidates),
            max(0, int(round(quota * self.config.pair_fraction))),
        )
        pair_added = sum(self._candidate_is_double(c) for c in selected)
        for candidate in ordered:
            if pair_added >= pair_target:
                break
            if self._candidate_is_double(candidate) and add(candidate):
                pair_added += 1

        for candidate in ordered:
            if len(selected) >= quota:
                break
            add(candidate)
        return selected[:quota]

    def _update_distributions(self, candidate: _Candidate, score: Mapping[str, float]) -> None:
        delta = float(score["pred_tm"]) - float(candidate.parent_node.pred_tm)
        regions = {str(a["region"]) for a in candidate.actions}
        for region in regions:
            stat = self.region_stats[region]
            stat["n"] += 1.0
            stat["sum_delta"] += delta / max(1, len(regions))
        for action in candidate.actions:
            key = (int(action["position"]), str(action["wildtype"]), str(action["mutant"]))
            position_stat = self.position_stats[int(action["position"])]
            position_stat["n"] += 1.0
            position_stat["sum_delta"] += delta
            stat = self.action_stats.setdefault(key, {"n": 0.0, "sum_delta": 0.0})
            stat["n"] += 1.0
            stat["sum_delta"] += delta / max(1, len(candidate.actions))
            sub = self.substitution_stats.setdefault((str(action["region"]), str(action["mutant"])), {"n": 0.0, "sum_delta": 0.0})
            sub["n"] += 1.0
            sub["sum_delta"] += delta / max(1, len(candidate.actions))
        if self._candidate_is_double(candidate):
            actions = tuple(candidate.parent_node.actions) + tuple(candidate.actions)
            key = tuple(sorted((self._action_key(actions[0]), self._action_key(actions[1]))))
            stat = self.synergy_stats.setdefault(key, {"n": 0.0, "sum_residual": 0.0})
            stat["n"] += 1.0
            stat["sum_residual"] += delta - float(candidate.expected_gain)

    @staticmethod
    def _elite_key(node: _Node) -> tuple[float, float, float, str]:
        return (node.pred_tm, node.nat_score, -node.interface_cost, node.sequence)

    def search(self, parent_sequence: str) -> dict[str, object]:
        if not parent_sequence or any(ch not in self.alphabet for ch in parent_sequence):
            raise ValueError("invalid parent sequence")
        root_score = self._score([parent_sequence])[0]
        root = _Node(parent_sequence, root_score["pred_tm"], root_score["nat_score"], 0.0, 0)
        self.population = [root]
        self.archive = [root]
        self.visited = {parent_sequence}
        self.action_counts = {
            "single_proposals": 0,
            "double_proposals": 0,
            "single_accepted": 0,
            "double_accepted": 0,
            "single_rejected": 0,
            "double_rejected": 0,
        }

        for round_index, quota in enumerate(self.config.round_budgets(), start=1):
            if self.calls_used >= self.config.query_budget:
                break
            before = list(self.population)
            candidates = self._generate_candidates()
            batch = self._select_batch(candidates, min(quota, self.config.query_budget - self.calls_used))
            if not batch:
                self.backtracks += 1
                self.population = before
                self.trace.append({"round": round_index, "event": "rollback", "reason": "no_candidates"})
                break
            scores = self._score([c.sequence for c in batch])
            accepted: list[_Node] = []
            rejected = {"interface": 0, "nativity": 0, "tm_drop": 0}
            for candidate, score in zip(batch, scores):
                full_actions = candidate.parent_node.actions + candidate.actions
                kind = "double" if len(full_actions) == 2 else "single"
                self.action_counts[f"{kind}_proposals"] += 1
                cost = float(self.interface_cost_fn(parent_sequence, candidate.sequence, full_actions))
                reason = None
                if cost > self.config.interface_budget:
                    reason = "interface"
                elif float(score["nat_score"]) < root.nat_score - self.config.nat_tolerance:
                    reason = "nativity"
                elif float(score["pred_tm"]) < root.pred_tm - self.config.tm_drop_tolerance:
                    reason = "tm_drop"
                if reason is not None:
                    rejected[reason] += 1
                    self.rejection_totals[reason] += 1
                    self.action_counts[f"{kind}_rejected"] += 1
                    continue
                self._update_distributions(candidate, score)
                self.action_counts[f"{kind}_accepted"] += 1
                accepted.append(_Node(
                    candidate.sequence,
                    float(score["pred_tm"]),
                    float(score["nat_score"]),
                    cost,
                    candidate.parent_node.depth + len(candidate.actions),
                    full_actions,
                ))
                self.visited.add(candidate.sequence)

            if not accepted:
                self.backtracks += 1
                self.population = before
                self.trace.append({"round": round_index, "event": "rollback", "reason": "all_rejected", "rejected": rejected, "calls_used": self.calls_used})
                continue

            self.archive.extend(accepted)
            combined = {n.sequence: n for n in self.population + accepted}
            # Keep the root and a small reserve of expandable nodes. Without
            # this reserve, elite truncation can leave only depth-max nodes,
            # causing an artificial early stop before the query budget is used.
            combined[root.sequence] = root
            ranked = sorted(combined.values(), key=self._elite_key, reverse=True)
            selected: list[_Node] = [root]
            expandable = [
                node for node in ranked
                if node.sequence != root.sequence and node.depth < self.config.max_depth
            ]
            reserve = min(
                max(0, self.config.population_size - len(selected)),
                self.config.expandable_reserve,
                len(expandable),
            )
            selected.extend(expandable[:reserve])
            selected_sequences = {node.sequence for node in selected}
            selected.extend(
                node for node in ranked
                if node.sequence not in selected_sequences
            )
            self.population = selected[: self.config.population_size]
            self.trace.append({
                "round": round_index,
                "event": "expand",
                "query_quota": quota,
                "queried": len(batch),
                "accepted": len(accepted),
                "population_size": len(self.population),
                "rejected": rejected,
                "calls_used": self.calls_used,
                "best_pred_tm": max(n.pred_tm for n in self.population),
                "region_stats": {k: dict(v) for k, v in self.region_stats.items()},
            })

        best = max(self.archive, key=self._elite_key)
        return {
            "protocol_version": self.protocol_version,
            "parent_sequence": parent_sequence,
            "parent_pred_tm": root.pred_tm,
            "parent_nat_score": root.nat_score,
            "best": asdict(best),
            "population": [asdict(n) for n in self.population],
            "archive_size": len(self.archive),
            "calls_used": self.calls_used,
            "query_budget": self.config.query_budget,
            "round_budgets": list(self.config.round_budgets()),
            "backtracks": self.backtracks,
            "rejection_totals": dict(self.rejection_totals),
            "action_counts": dict(self.action_counts),
            "trace": self.trace,
            "call_trajectory": self.call_trajectory,
            "region_stats": self.region_stats,
            "position_stats": self.position_stats,
            "substitution_stats": {
                f"{key[0]}|{key[1]}": dict(value)
                for key, value in self.substitution_stats.items()
            },
            "synergy_stats": {
                "|".join(f"{item[0]}:{item[1]}>{item[2]}" for item in key): dict(value)
                for key, value in self.synergy_stats.items()
            },
            "safety_rules": {
                "interface_budget": self.config.interface_budget,
                "nat_score_min": "parent_nat_score - nat_tolerance",
                "tm_min": "parent_pred_tm - tm_drop_tolerance",
            },
            "adaptive_policy": {
                "region_priority": "observed mean gain plus UCB exploration bonus",
                "initial_region_quota": self.config.min_region_quota,
                "initial_quota_only": True,
                "pair_fraction": self.config.pair_fraction,
                "expandable_reserve": self.config.expandable_reserve,
                "pair_policy": "only expand accepted depth-1 nodes; no root additive pairs",
            },
        }

