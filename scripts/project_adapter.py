#!/usr/bin/env python3
"""Adapter from the formal RBAPS core to the existing project predictors.

This adapter is the only place where project-specific model paths and PDB
interface parsing are used.  The search algorithm itself remains in
``src/rbaps_core.py``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(os.environ.get("NANOBODY_PROJECT", "/home/zhu/nanobody_opt"))
# The server currently exposes a CUDA driver older than the CUDA runtime used
# by the installed PyTorch.  Force the formal adapter to a deterministic CPU
# device unless the caller explicitly opts in to CUDA after fixing the driver.
if os.environ.get("RBAPS_ALLOW_CUDA", "0") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(PROJECT_ROOT))

from src.predictors.abnativ_vhh2 import AbNatiV2Predictor  # noqa: E402
from src.predictors.nbstem import NBsTemPredictor  # noqa: E402
from interface_model import MutationAction, ParentInterfaceContext, infer_chains  # noqa: E402


REGIONS = {
    "H_CDR1": list(range(25, 32)),
    "H_CDR2": list(range(51, 56)),
    "H_CDR3": list(range(94, 102)),
}


class TargetAdapter:
    def __init__(self, target_record):
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tm = NBsTemPredictor(
            str(PROJECT_ROOT / "inputs/model/NBsTem_Tm"),
            str(PROJECT_ROOT / "inputs/model/NBsTem_src"),
            device=device,
        )
        self.nat = AbNatiV2Predictor(
            "/home/zhu/.abnativ/models/pretrained_models/vhh2_model.ckpt",
            device=device,
        )
        self.nat_alignment_failures = 0
        self.contexts = {}
        self.chain_metadata = {}
        positions = [p for xs in REGIONS.values() for p in xs]
        for parent in target_record["parents"]:
            pdb = parent.get("local_pdb")
            if not pdb:
                raise ValueError(f"missing local_pdb for {parent['parent_id']}")
            antibody_chain, antigen_chain = infer_chains(
                pdb,
                positions,
                preferred_antibody=parent.get("antibody_chain", parent.get("pdb_antibody_chain")),
                preferred_antigen=parent.get("antigen_chain", parent.get("pdb_antigen_chain", "A")),
            )
            self.contexts[parent["parent_id"]] = ParentInterfaceContext.from_pdb(
                pdb,
                positions,
                antibody_chain=antibody_chain,
                antigen_chain=antigen_chain,
                reference_sequence=parent["sequence"],
            )
            self.chain_metadata[parent["parent_id"]] = {
                "antibody_chain": antibody_chain,
                "antigen_chain": antigen_chain,
            }

    @staticmethod
    def _batches(sequences, size=64):
        seqs = list(sequences)
        for start in range(0, len(seqs), size):
            yield seqs[start : start + size]

    def score_fn(self, sequences):
        seqs = list(sequences)
        tm_values = []
        nat_values = []
        for batch in self._batches(seqs):
            tm_batch = list(self.tm.predict_tm(batch))
            if len(tm_batch) != len(batch):
                raise RuntimeError(
                    f"Tm predictor returned {len(tm_batch)} rows for a batch of {len(batch)}"
                )
            tm_values.extend(tm_batch)
            try:
                nat_batch = list(self.nat.score(batch))
            except RuntimeError:
                # An isolated generated mutant may fail AHo alignment. Score
                # the batch members individually and mark only the failed
                # sequence infeasible for the nativeness guard.
                nat_batch = []
                for sequence in batch:
                    try:
                        one = list(self.nat.score([sequence]))
                    except RuntimeError:
                        self.nat_alignment_failures += 1
                        nat_batch.append(-1.0)
                        continue
                    if len(one) != 1:
                        raise RuntimeError(
                            f"nativity predictor returned {len(one)} rows for one sequence"
                        )
                    nat_batch.append(one[0])
            else:
                if len(nat_batch) != len(batch):
                    raise RuntimeError(
                        f"nativity predictor returned {len(nat_batch)} rows for a batch of {len(batch)}"
                    )
            nat_values.extend(nat_batch)
        if len(tm_values) != len(seqs) or len(nat_values) != len(seqs):
            raise RuntimeError(
                f"predictor output length mismatch: sequences={len(seqs)} "
                f"tm={len(tm_values)} nat={len(nat_values)}"
            )
        return [
            {"pred_tm": float(tm_value), "nat_score": float(nat_value)}
            for tm_value, nat_value in zip(tm_values, nat_values)
        ]

    def interface_cost_for_parent(self, parent):
        """Return a parent-specific callback; parent IDs avoid duplicate-seq collisions."""
        context = self.contexts[parent["parent_id"]]

        def cost(parent_sequence, sequence, actions):
            total = 0.0
            for action in actions:
                mutation = MutationAction(
                    int(action["position"]),
                    str(action["wildtype"]),
                    str(action["mutant"]),
                    str(action["region"]),
                )
                total += float(context.edge_cost(mutation, mode="normalized_total"))
            return total

        return cost


def build_target_adapter(target_record):
    """Return a target adapter with shared predictors and parent-specific contexts."""
    return TargetAdapter(target_record)

