"""
Root tracing causal analysis (RTCA).

This module provides a paper-facing wrapper around the original trace idea. The
implementation is intentionally simple and robust: it scores only the possible
parents of the current target and greedily moves to the best-scoring upstream
candidate. This keeps the method close to the narrative used in the article
while avoiding the list-mutation issues in the older prototype.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .PAGUtils import ARROW, CIRCLE, TAIL, PAGMatrix, get_adj_nodes, get_directed_edge_visibility, parents_of
from .do_explanation import do_explanation_node

RTCAMode = Literal["strict", "bounded"]


def _classify_rtca_parent_candidates(
    G: PAGMatrix,
    target_node: str,
    *,
    evidence_nodes: Optional[Dict[str, Any]] = None,
    exclude_nodes: Optional[Set[str]] = None,
) -> Dict[str, List[Dict[str, str]]]:
    evidence_nodes = evidence_nodes or {}
    exclude_nodes = exclude_nodes or set()

    definite_parents = set(parents_of(G, target_node))
    definite: List[Dict[str, str]] = []
    ambiguous: List[Dict[str, str]] = []
    excluded: List[Dict[str, str]] = []

    for parent in get_adj_nodes(G, target_node):
        if parent == target_node or parent in evidence_nodes or parent in exclude_nodes:
            continue

        mark_at_target = G.loc[parent, target_node]
        mark_at_parent = G.loc[target_node, parent]

        if parent in definite_parents:
            definite.append({"node": parent, "relation": "directed"})
        elif mark_at_target == ARROW and mark_at_parent == CIRCLE:
            ambiguous.append({"node": parent, "relation": "circle-arrow"})
        elif mark_at_target == CIRCLE and mark_at_parent == CIRCLE:
            ambiguous.append({"node": parent, "relation": "circle-circle"})
        elif mark_at_target == ARROW and mark_at_parent == ARROW:
            excluded.append({"node": parent, "relation": "bidirected"})
        else:
            excluded.append({"node": parent, "relation": "not-upstream"})

    return {
        "definite": sorted(definite, key=lambda item: item["node"]),
        "ambiguous": sorted(ambiguous, key=lambda item: item["node"]),
        "excluded": sorted(excluded, key=lambda item: item["node"]),
    }


def score_rtca_parents(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    evidence_nodes: Optional[Dict[str, Any]] = None,
    exclude_nodes: Optional[Set[str]] = None,
    mode: RTCAMode = "bounded",
    return_details: bool = False,
) -> Dict[str, float]:
    evidence_nodes = evidence_nodes or {}
    exclude_nodes = exclude_nodes or set()

    candidate_context = _classify_rtca_parent_candidates(
        G,
        target_node,
        evidence_nodes=evidence_nodes,
        exclude_nodes=exclude_nodes,
    )
    if mode == "strict":
        candidate_nodes = [item["node"] for item in candidate_context["definite"]]
    else:
        candidate_nodes = [
            item["node"]
            for item in (candidate_context["definite"] + candidate_context["ambiguous"])
        ]

    relation_by_node = {
        item["node"]: item["relation"]
        for group in ("definite", "ambiguous", "excluded")
        for item in candidate_context[group]
    }

    scores: Dict[str, float] = {}
    details: Dict[str, Dict[str, Any]] = {}
    for parent in candidate_nodes:
        try:
            detail = do_explanation_node(
                G,
                data,
                parent,
                target_node,
                evidence_nodes,
                return_details=True,
                bounds_max_graphs=4,
                bounds_exhaustive_limit=12,
            )
            score = detail["score"]
        except Exception:
            score = np.nan
            detail = {
                "score": np.nan,
                "identifiable": False,
                "bounds": None,
                "sampled_scores": (),
                "notes": ("rtca parent scoring failed",),
            }
        detail["rtca_relation"] = relation_by_node.get(parent, "unknown")
        detail["edge_visible"] = get_directed_edge_visibility(G, parent, target_node)
        scores[parent] = float(score) if score is not None else np.nan
        details[parent] = detail
    return (scores, details, candidate_context) if return_details else scores


def get_rtca(
    G: PAGMatrix,
    data: pd.DataFrame,
    target_node: str,
    evidence_nodes: Optional[Dict[str, Any]] = None,
    max_depth: int = 4,
    min_effect_threshold: float = 1e-6,
    mode: RTCAMode = "bounded",
) -> Dict[str, Any]:
    evidence_nodes = evidence_nodes or {}
    visited: Set[str] = {target_node}
    current = target_node
    chain: List[Dict[str, Any]] = []

    for depth in range(1, max_depth + 1):
        parent_scores, parent_details, candidate_context = score_rtca_parents(
            G,
            data,
            current,
            evidence_nodes=evidence_nodes,
            exclude_nodes=visited,
            mode=mode,
            return_details=True,
        )
        valid_scores = {
            node: score
            for node, score in parent_scores.items()
            if score is not None and not math.isnan(score) and float(score) > min_effect_threshold
        }
        if valid_scores:
            best_parent, best_score = max(valid_scores.items(), key=lambda item: item[1])
            used_bounds = False
            selection_score = float(best_score)
        else:
            if mode == "strict":
                break
            fallback_scores = {}
            for node, detail in parent_details.items():
                bounds = (detail or {}).get("bounds") or {}
                upper = bounds.get("upper")
                if upper is None or (isinstance(upper, float) and math.isnan(upper)):
                    continue
                upper_value = float(upper)
                if upper_value <= min_effect_threshold:
                    continue
                fallback_scores[node] = upper_value
            if not fallback_scores:
                break
            best_parent, selection_score = max(fallback_scores.items(), key=lambda item: item[1])
            used_bounds = True

        step_detail = parent_details.get(best_parent, {})
        bounds = (step_detail or {}).get("bounds")
        if not valid_scores and not step_detail:
            break
        chain.append(
            {
                "depth": depth,
                "source": best_parent,
                "target": current,
                "score": float(step_detail.get("score")) if step_detail.get("score") is not None else np.nan,
                "selection_score": float(selection_score),
                "used_bounds": used_bounds,
                "bounds": bounds,
                "identifiable": bool(step_detail.get("identifiable", False)),
                "relation": step_detail.get("rtca_relation", "unknown"),
                "edge_visible": step_detail.get("edge_visible"),
                "mode": mode,
                "candidate_scores": valid_scores if valid_scores else fallback_scores,
                "candidate_details": parent_details,
                "candidate_context": candidate_context,
                "ambiguous_context": candidate_context.get("ambiguous", []),
            }
        )
        visited.add(best_parent)
        current = best_parent

    return {
        "target": target_node,
        "evidence": evidence_nodes,
        "mode": mode,
        "chain": chain,
    }


__all__ = ["RTCAMode", "score_rtca_parents", "get_rtca"]
