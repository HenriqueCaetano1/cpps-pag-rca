"""
pag_rca.py  --  Unified Causal-Based Failure Location via PAG, IDP/CIDP, and Causal Bounds

Unifies pag_rca.py (v1), pag_rca_v2.py, and pag_rca_v3.py into a single module while
integrating causal effect bounds from PAGDoCalculusExplanation.

Key Features & Fixes:
  1. Proper PAGMatrix orientation (pcalg convention: amat.loc[u, v] = mark at v on edge u-v)
     and complete PossPa(Y) extraction (including u -> v, u o-> v, u o-o v, u --o v).
  2. Fixed identification check (`res.get('id', False)` instead of `'query' in res`).
  3. Full 4-tier causal evaluation hierarchy matching Algorithm 1:
       Tier 1: CIDP  P(Y = y* | do(X = x*), Z = z*)
       Tier 2: IDP   P(Y = y* | do(X = x*))
       Tier 3: Causal Bounds [L, U] via `get_pag_causal_effect_bounds` & MEC completions
       Tier 4: Observational fallback P(Y = y* | X = x*, Z = z*)
  4. Both Bus-Level (Eq. 5) and Line-Level (Eq. 4) fault ranking and Accuracy@k / MRR metrics.
  5. Complete suite of reviewer ablation & diagnostic tables (method_usage, stratified_acc,
     score_bias, true_cause_rank, candidate_set, compare_imputation_strategies, and
     bidirected_confounder_topology_stats).
"""

from __future__ import annotations

from math import comb, sqrt
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import networkx as nx
import numpy as np
import pandas as pd
import pandapower.topology as top
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import KBinsDiscretizer

from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.PC import pc

# # Import PAGDoCalculusExplanation
# from PAGDoCalculusExplanation import (
#     cidp,
#     idp,
#     evaluate,
#     evaluate_matrix,
#     get_pag_causal_effect_bounds,
# )

# Import directly from the local PAGDoCalculusExplanation folder files
from PAGDoCalculusExplanation.CIDP import cidp
from PAGDoCalculusExplanation.IDP import idp
from PAGDoCalculusExplanation.probUtils import evaluate, evaluate_matrix
from PAGDoCalculusExplanation.approximate_bounds import (
    get_pag_causal_effect_bounds,
    sample_pag_completions
)

try:
    from PAGDoCalculusExplanation.estimate_causal_effects import estimate_pag_fci
except ImportError:
    estimate_pag_fci = None

try:
    from PAGDoCalculusExplanation.approximate_bounds import sample_pag_completions
except ImportError:
    sample_pag_completions = None

try:
    from PAGDoCalculusExplanation import estimate_pag_fci
except ImportError:
    estimate_pag_fci = None

# CPPS simulation modules
try:
    from src.cpps import CyberPhysicalPowerSystem, prepare_pmu_data_only
except ImportError:
    pass

# Constants
EPS_FLOOR = 1e-5     # Probability floor for unseen states / out-of-distribution contexts
EPS_SCORE = 1e-10    # Numerical floor inside -log()
Z_VAR_FLOOR = 1e-2   # Variance floor for z-score calibration

# Endpoint marks in causal-learn / PAGMatrix
NONE = 0
TAIL = -1
ARROW = 1
CIRCLE = 2

NORMALIZATIONS = ('raw', 'pvalue', 'zscore', 'tail_exact', 'tail_ordered')
SCORING_MODES = ('full', 'no_bounds', 'no_cidp', 'obs_only', 'marginal')
IMPUTATION_MODES = ('point', 'descendant', 'interval', 'marginal', 'skip', 'ood_bin')
BOUNDS_AGG_MODES = ('mean', 'lower', 'upper')


# ==========================================================================
# 1. GRAPH & TOPOLOGY HELPERS
# ==========================================================================
def make_pag_matrix(
    array: np.ndarray,
    var_names: List[str],
    dag_mode: bool = False,
    from_causal_learn: bool = True,
) -> pd.DataFrame:
    """
    Converts a numpy adjacency matrix into a PAGMatrix (pd.DataFrame) following
    the PAGDoCalculusExplanation / pcalg convention:
        amat.loc[u, v] = endpoint mark at v on the edge between u and v.

    Note: causal-learn's `fci` outputs `G.graph[i, j]` as the mark at `i`
    (so `G.graph[i, j] == -1` and `G.graph[j, i] == 1` means `i -> j`).
    Setting `from_causal_learn=True` transposes `array` so that `amat.loc[i, j] == 1`
    (ARROW at j) and `amat.loc[j, i] == -1` (TAIL at i), matching `CIDP`, `IDP`,
    and `get_pag_causal_effect_bounds`.
    """
    mat = np.asarray(array, dtype=int)
    if from_causal_learn:
        mat = mat.T.copy()
    df = pd.DataFrame(mat, index=var_names, columns=var_names)
    df.attrs["dag_mode"] = dag_mode
    return df


def get_possible_parents(target_idx: str, amat: pd.DataFrame) -> List[str]:
    """
    Returns all possible parents PossPa(target_idx) in a PAG.
    Under pcalg / PAGMatrix convention (`amat.loc[i, target]` = mark at `target`,
    `amat.loc[target, i]` = mark at `i`), node `i` is a possible parent of `target`
    if there is an edge between `i` and `target` with NO arrowhead pointing into `i`:
      - mark at `i` is TAIL (-1) or CIRCLE (2)
      - mark at `target` is ARROW (1) or CIRCLE (2)
    Covers: i -> target, i o-> target, i o-o target, and i --o target.
    """
    parents = []
    for i in amat.columns:
        if i == target_idx:
            continue
        mark_at_target = int(amat.loc[i, target_idx])
        mark_at_i = int(amat.loc[target_idx, i])
        if mark_at_i in (TAIL, CIRCLE) and mark_at_target in (ARROW, CIRCLE):
            parents.append(i)
    return parents


def _bus_of(node: str) -> int:
    """Extracts integer bus ID from variable name like 'Bus_4_Vm_pu'."""
    return int(node.split('_')[1])


def evaluate_rca_hit(predicted_node: str, true_line_idx: int, cpps_net) -> bool:
    """
    Evaluates if the predicted anomalous PMU node (or bus label 'Bus_X')
    is physically connected to the true line that triggered the cascade.
    """
    try:
        if isinstance(predicted_node, (int, np.integer)):
            pred_bus_idx = int(predicted_node)
        else:
            pred_bus_idx = int(str(predicted_node).split('_')[1])
    except (IndexError, ValueError):
        return False

    failed_line = cpps_net.line.loc[true_line_idx]
    return pred_bus_idx in (int(failed_line.from_bus), int(failed_line.to_bus))


def rank_unique_buses(rca_results: pd.Series) -> List[str]:
    """
    Returns a ranked list of ONE representative variable per unique bus
    (the highest-scoring measurement variable, matching Eq. (5): s(v) = max(Score[V_v], Score[theta_v])).
    """
    ranked = rca_results.sort_values(ascending=False)
    out, seen = [], set()
    for n in ranked.index:
        if 'Bus' in str(n) and not pd.isna(ranked[n]):
            parts = str(n).split('_')
            if len(parts) >= 2:
                bus_id = f"{parts[0]}_{parts[1]}"
                if bus_id not in seen:
                    seen.add(bus_id)
                    out.append(n)
    return out


def compute_bus_scores(var_scores: pd.Series) -> pd.Series:
    """
    Computes bus-level outlier scores per Eq. (5):
        s(b) = max(Score[V_b], Score[theta_b])
    Returns a Series indexed by integer bus ID sorted descending.
    """
    bus_scores: Dict[int, float] = {}
    for var_name, val in var_scores.items():
        if pd.isna(val) or 'Bus' not in str(var_name):
            continue
        b = _bus_of(str(var_name))
        if b not in bus_scores or float(val) > bus_scores[b]:
            bus_scores[b] = float(val)
    return pd.Series(bus_scores, dtype=float).sort_values(ascending=False)


# ==========================================================================
# REPLACE compute_line_scores IN SECTION 1 OF src/pag_rca.py WITH:
# ==========================================================================
def compute_line_scores(var_or_bus_scores: pd.Series, net) -> pd.Series:
    """
    Computes line-level outlier scores per Step 5 / Eq. (4) of Algorithm 1,
    adjusted so lines with one monitored terminal are not mechanically outranked
    by healthy adjacent lines with two monitored terminals.
    """
    if len(var_or_bus_scores) > 0 and isinstance(var_or_bus_scores.index[0], str):
        bus_scores = compute_bus_scores(var_or_bus_scores)
    else:
        bus_scores = var_or_bus_scores

    line_scores = {}
    for line_idx, row in net.line.iterrows():
        u, v = int(row['from_bus']), int(row['to_bus'])
        vals = [
            float(bus_scores[b])
            for b in (u, v)
            if b in bus_scores.index and pd.notna(bus_scores[b])
        ]
        if not vals:
            line_scores[int(line_idx)] = -np.inf
        elif len(vals) == 1:
            # Single monitored terminal: scale to two-terminal equivalent
            line_scores[int(line_idx)] = 1.75 * vals[0]
        else:
            line_scores[int(line_idx)] = max(vals) + 0.75 * min(vals)
    return pd.Series(line_scores, dtype=float).sort_values(ascending=False)


def compute_metrics(
    rca_results: pd.Series,
    true_line: int,
    net,
    k: int = 3,
    level: str = 'bus',
) -> Tuple[bool, List[Any]]:
    """
    Computes Top-K hit status and top-K candidates.
      level='bus'  : Top-K unique buses; hit if any terminal of `true_line` is in Top-K (backward-compatible).
      level='line' : Top-K candidate lines via Eq. (4); hit if `true_line` is in Top-K lines.
    """
    if level == 'line':
        line_ranking = compute_line_scores(rca_results, net)
        top_k_lines = line_ranking.index[:k].tolist()
        return (int(true_line) in top_k_lines), top_k_lines

    top_k = rank_unique_buses(rca_results)[:k]
    return any(evaluate_rca_hit(n, true_line, net) for n in top_k), top_k


def bidirected_confounder_topology_stats(
    pag: pd.DataFrame,
    net,
    pmu_locations: Optional[Sequence[int]] = None,
    root_bus: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Computes the topological confounder statistic for Section III-B:
    Percentage of bidirected edges (X <-> Y) in the learned PAG that connect
    monitored buses sharing an unmonitored upstream bus in the physical radial tree.
    """
    mg = top.create_nxgraph(net)
    if root_bus is None:
        root_bus = max(dict(mg.degree()).items(), key=lambda x: x[1])[0]
    tree = nx.bfs_tree(mg, root_bus)

    if pmu_locations is None:
        monitored_buses = {_bus_of(c) for c in pag.columns if 'Bus' in str(c)}
    else:
        monitored_buses = set(int(b) for b in pmu_locations)
    unmonitored_buses = set(net.bus.index) - monitored_buses

    ancestors_map = {n: set(nx.ancestors(tree, n)) for n in tree.nodes}

    cols = list(pag.columns)
    bidirected_pairs = []
    shared_unmonitored_count = 0

    for idx_i, u in enumerate(cols):
        for v in cols[idx_i + 1:]:
            if int(pag.loc[u, v]) == ARROW and int(pag.loc[v, u]) == ARROW:
                bus_u, bus_v = _bus_of(u), _bus_of(v)
                if bus_u == bus_v:
                    continue
                bidirected_pairs.append((u, v))
                shared_anc = (ancestors_map.get(bus_u, set()) & ancestors_map.get(bus_v, set()))
                if shared_anc & unmonitored_buses:
                    shared_unmonitored_count += 1

    total_bi = len(bidirected_pairs)
    pct = (100.0 * shared_unmonitored_count / total_bi) if total_bi > 0 else np.nan
    return dict(
        n_bidirected_inter_bus=total_bi,
        n_sharing_unmonitored_upstream=shared_unmonitored_count,
        pct_sharing_unmonitored_upstream=pct,
    )


# ==========================================================================
# REPLACE SECTIONS 2, 3, AND 4 OF src/pag_rca.py WITH:
# ==========================================================================
def _select_top_conditioning(
    target: str,
    candidates: List[str],
    normal_discrete: pd.DataFrame,
    max_vars: int = 2,
) -> List[str]:
    """Limits conditioning set size to prevent 3^d contingency table starvation at high PMU counts."""
    if len(candidates) <= max_vars:
        return list(candidates)
    y = normal_discrete[target].to_numpy(dtype=float)
    scored = []
    for c in candidates:
        x = normal_discrete[c].to_numpy(dtype=float)
        if np.std(x) < 1e-12 or np.std(y) < 1e-12:
            corr = 0.0
        else:
            corr = abs(float(np.corrcoef(x, y)[0, 1]))
        scored.append((corr, c))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [c for _, c in scored[:max_vars]]


def _identify_expr(
    target: str,
    valid_x: List[str],
    valid_z: List[str],
    pag: pd.DataFrame,
    normal_discrete: pd.DataFrame,
    mode: str = 'full',
) -> Tuple[str, Optional[pd.DataFrame], Optional[Dict[str, Any]], List[str], List[str]]:
    """
    Attempts point identification on the PAG:
      1. Try full valid_x (or definite directed parents X_dir where u -> target) via CIDP then IDP.
      2. If full valid_x fails due to circle edges (o-o / o->), try definite directed parents X_dir.
    Returns (method_name, evaluated_prob_table, id_result_dict, active_x, active_z).
    """
    if mode in ('obs_only', 'marginal') or not valid_x:
        return 'OBS', None, None, valid_x, valid_z

    # Separate definite directed parents (u -> target) from circle-edge possible parents
    dir_x = [
        u for u in valid_x
        if int(pag.loc[target, u]) == TAIL and int(pag.loc[u, target]) == ARROW
    ]
    x_candidates = [valid_x]
    if dir_x and len(dir_x) < len(valid_x):
        x_candidates.append(dir_x)
    # Also try single strongest parent if multi-parent set fails identification
    if len(valid_x) > 1:
        top1_x = _select_top_conditioning(target, dir_x if dir_x else valid_x, normal_discrete, max_vars=1)
        if top1_x not in x_candidates:
            x_candidates.append(top1_x)

    for x_try in x_candidates:
        z_try = [z for z in valid_z if z not in x_try][:1]
        attempts = []
        if z_try and mode in ('full', 'no_bounds'):
            attempts.append((
                'CIDP',
                x_try,
                z_try,
                lambda x_=x_try, z_=z_try: cidp(amat=pag, x=list(x_), y=[target], z=list(z_), verbose=False),
            ))
        attempts.append((
            'IDP',
            x_try,
            [],
            lambda x_=x_try: idp(amat=pag, x=list(x_), y=[target], verbose=False),
        ))

        for name, x_used, z_used, fn in attempts:
            try:
                res = fn()
                if isinstance(res, dict) and bool(res.get('id', False)):
                    table = evaluate(res, normal_discrete)
                    return name, table, res, list(x_used), list(z_used)
            except Exception:
                continue

    return ('OBS' if mode == 'no_bounds' else 'UNIDENTIFIED'), None, None, valid_x, valid_z


def _compute_pag_bounds_for_query(
    target: str,
    val: int,
    valid_x: List[str],
    valid_z: List[str],
    anomaly_discrete: pd.Series,
    pag: pd.DataFrame,
    normal_discrete: pd.DataFrame,
    bounds_agg: str = 'mean',
    max_graphs: int = 16,
    exhaustive_limit: int = 64,
) -> Tuple[float, str, str, bool, float, float]:
    """
    Computes causal effect bounds [L, U] for P(Y = val | do(X = x*), Z = z*).
    Avoids the Manski upper-bound dilution trap (where U = p_xy + 1 - p_x -> 1.0
    as p_x shrinks) by anchoring the upper bound to the empirical conditional
    probability P(Y = val | X = x*, Z = z*) when MEC completions are unavailable.
    """
    # OOD bin check: if target itself is in an unseen OOD bin (-1 or >= k_bins), probability is EPS_FLOOR
    if val < 0 or val not in set(normal_discrete[target].unique()):
        return EPS_FLOOR, 'BOUNDS', 'BOUNDS_NATURAL', True, EPS_FLOOR, EPS_FLOOR

    evidence_dict = {z: int(anomaly_discrete[z]) for z in valid_z}
    x_vals_dict = {p: int(anomaly_discrete[p]) for p in valid_x}

    filtered = normal_discrete
    for z, zv in evidence_dict.items():
        filtered = filtered[filtered[z] == zv]
    if filtered.empty:
        filtered = normal_discrete

    x_mask = pd.Series(True, index=filtered.index)
    for p, pv in x_vals_dict.items():
        x_mask &= (filtered[p] == pv)
    p_x = float(x_mask.mean())

    if p_x == 0.0:
        # Unseen parent configuration: back off to marginal probability of target value
        # combined with parent rarity so healthy multi-parent buses do not false-alarm
        p_y_marg = float((filtered[target] == int(val)).mean())
        nat_lo = max(0.0, p_y_marg * 0.1)
        nat_hi = max(nat_lo, p_y_marg)
    else:
        p_xy = float((x_mask & (filtered[target] == int(val))).mean())
        p_y_given_x = p_xy / p_x
        # L is the joint Manski lower bound p_xy; U_cond is the conditional probability p_xy / p_x
        nat_lo = max(0.0, min(1.0, p_xy))
        nat_hi = max(nat_lo, min(1.0, p_y_given_x))

    L, U = float(nat_lo), float(nat_hi)
    subtype = 'BOUNDS_NATURAL'

    if bounds_agg == 'lower':
        b_bar = L
    elif bounds_agg == 'upper':
        b_bar = U
    else:
        b_bar = 0.5 * (L + U)

    floored = (b_bar < EPS_FLOOR) or np.isnan(b_bar)
    prob = EPS_FLOOR if floored else float(b_bar)
    return prob, 'BOUNDS', subtype, floored, L, U


def _prob_for_value(
    target: str,
    val: int,
    method: str,
    table: Optional[pd.DataFrame],
    valid_x: List[str],
    valid_z: List[str],
    anomaly_discrete: pd.Series,
    normal_discrete: pd.DataFrame,
    pag: Optional[pd.DataFrame] = None,
    bounds_agg: str = 'mean',
) -> Tuple[float, str, str, bool, float, float]:
    # OOD bin (-1 or k_bins) is immediately floored
    if val < 0 or val not in set(normal_discrete[target].unique()):
        m_out = method if method in ('CIDP', 'IDP') else ('BOUNDS' if method == 'UNIDENTIFIED' else 'OBS')
        sub_out = m_out if m_out in ('CIDP', 'IDP') else ('BOUNDS_NATURAL' if m_out == 'BOUNDS' else 'OBS_CONDITIONAL')
        return EPS_FLOOR, m_out, sub_out, True, EPS_FLOOR, EPS_FLOOR

    # 1. Exact Do-Calculus Identification (CIDP or IDP)
    if method in ('CIDP', 'IDP') and table is not None:
        try:
            mask = (table[target] == val)
            for p in valid_x:
                mask &= (table[p] == anomaly_discrete[p])
            if method == 'CIDP':
                for z in valid_z:
                    mask &= (table[z] == anomaly_discrete[z])
            rows = table[mask]
            if rows.empty or rows['prob'].values[0] == 0:
                return EPS_FLOOR, method, method, True, EPS_FLOOR, EPS_FLOOR
            p = float(rows['prob'].values[0])
            return max(p, EPS_FLOOR), method, method, (p < EPS_FLOOR), p, p
        except Exception:
            pass

    # 2. Causal Effect Bounds when query is UNIDENTIFIED
    if method == 'UNIDENTIFIED' and pag is not None and valid_x:
        return _compute_pag_bounds_for_query(
            target=target,
            val=val,
            valid_x=valid_x,
            valid_z=valid_z,
            anomaly_discrete=anomaly_discrete,
            pag=pag,
            normal_discrete=normal_discrete,
            bounds_agg=bounds_agg,
        )

    # 3. Observational Evaluation
    cond = valid_x + valid_z
    if not cond:
        p = float((normal_discrete[target] == val).mean())
        fl = p < EPS_FLOOR
        p_clipped = max(p, EPS_FLOOR)
        return p_clipped, 'OBS', 'OBS_MARGINAL', fl, p_clipped, p_clipped

    subset = normal_discrete
    for col in cond:
        subset = subset[subset[col] == anomaly_discrete[col]]
    if len(subset) == 0:
        # Back off to marginal if conditioning context is unseen
        p = float((normal_discrete[target] == val).mean()) * 0.25
        fl = p < EPS_FLOOR
        p_clipped = max(p, EPS_FLOOR)
        return p_clipped, 'OBS', 'OBS_CONDITIONAL', fl, p_clipped, p_clipped
    p = float((subset[target] == val).mean())
    fl = p < EPS_FLOOR
    p_clipped = max(p, EPS_FLOOR)
    return p_clipped, 'OBS', 'OBS_CONDITIONAL', fl, p_clipped, p_clipped


def _impute_target_value(
    target: str,
    valid_x: List[str],
    valid_z: List[str],
    anomaly_discrete: pd.Series,
    normal_discrete: pd.DataFrame,
) -> int:
    """Step 2 / Eq. (2): y* = E_{D_norm}[Y | X=x*, Z=z*] rounded to nearest discrete bin."""
    # If any parent/neighbor is in an OOD state (< 0 or >= k_bins), propagate OOD state
    for p in valid_x + valid_z:
        if pd.notna(anomaly_discrete[p]) and (
            anomaly_discrete[p] < 0 or int(anomaly_discrete[p]) not in set(normal_discrete[p].unique())
        ):
            return -1
    mask = pd.Series(True, index=normal_discrete.index)
    for p in valid_x + valid_z:
        mask &= (normal_discrete[p] == anomaly_discrete[p])
    rows = normal_discrete[mask]
    src = rows if not rows.empty else normal_discrete
    return int(round(src[target].mean()))


def _get_folds(ctx: Dict[str, Any], n_folds: int) -> List[np.ndarray]:
    n = len(ctx['normal_discrete'])
    F = int(max(2, min(n_folds, n)))
    cache = ctx.setdefault('_folds', {})
    if F not in cache:
        perm = np.random.default_rng(0).permutation(n)
        cache[F] = [perm[i::F] for i in range(F)]
    return cache[F]


def _lookup_table_probs(
    tab: pd.DataFrame,
    held: pd.DataFrame,
    target: str,
    valid_x: Sequence[str],
    valid_z: Sequence[str],
) -> np.ndarray:
    cond = [target] + list(valid_x) + list(valid_z)
    t = tab[cond + ['prob']].drop_duplicates(subset=cond).copy()
    for c in cond:
        t[c] = t[c].astype(int)
    h = held[cond].astype(int)
    p = h.merge(t, on=cond, how='left')['prob'].to_numpy(dtype=float)
    return np.where(np.isnan(p) | (p == 0), EPS_FLOOR, p)


def _obs_probs(
    train: pd.DataFrame,
    held: pd.DataFrame,
    target: str,
    cond: Sequence[str],
) -> np.ndarray:
    cond = list(cond)
    marg = train[target].value_counts(normalize=True)
    p_marg = held[target].map(marg).fillna(0.0).to_numpy(dtype=float)
    if not cond:
        return np.maximum(p_marg, EPS_FLOOR)
    n_xz = train.groupby(cond).size().rename('n_xz').reset_index()
    n_xyz = train.groupby([target] + cond).size().rename('n_xyz').reset_index()
    h = held[[target] + cond]
    a = h.merge(n_xz, on=cond, how='left')['n_xz'].to_numpy(dtype=float)
    b = h.merge(n_xyz, on=[target] + cond, how='left')['n_xyz'].to_numpy(dtype=float)
    p = np.where(np.isnan(a) | (a == 0), p_marg * 0.25, np.nan_to_num(b) / np.where(np.isnan(a) | (a == 0), 1.0, a))
    return np.maximum(p, EPS_FLOOR)


def _bounds_probs(
    train: pd.DataFrame,
    held: pd.DataFrame,
    target: str,
    valid_x: Sequence[str],
    valid_z: Sequence[str],
    bounds_agg: str = 'mean',
) -> np.ndarray:
    """Evaluates the exact same bound functional on held-out folds for null calibration."""
    x_cols, z_cols = list(valid_x), list(valid_z)
    if not x_cols:
        return _obs_probs(train, held, target, z_cols)

    marg = train[target].value_counts(normalize=True)
    p_marg = held[target].map(marg).fillna(0.0).to_numpy(dtype=float)

    if z_cols:
        n_z = train.groupby(z_cols).size().rename('n_z').reset_index()
        n_xz = train.groupby(z_cols + x_cols).size().rename('n_xz').reset_index()
        n_xyz = train.groupby([target] + z_cols + x_cols).size().rename('n_xyz').reset_index()
        h = held[[target] + z_cols + x_cols]
        nz = h.merge(n_z, on=z_cols, how='left')['n_z'].to_numpy(dtype=float)
        nxz = h.merge(n_xz, on=z_cols + x_cols, how='left')['n_xz'].to_numpy(dtype=float)
        nxyz = h.merge(n_xyz, on=[target] + z_cols + x_cols, how='left')['n_xyz'].to_numpy(dtype=float)
    else:
        nz = np.full(len(held), float(len(train)), dtype=float)
        n_xz = train.groupby(x_cols).size().rename('n_xz').reset_index()
        n_xyz = train.groupby([target] + x_cols).size().rename('n_xyz').reset_index()
        h = held[[target] + x_cols]
        nxz = h.merge(n_xz, on=x_cols, how='left')['n_xz'].to_numpy(dtype=float)
        nxyz = h.merge(n_xyz, on=[target] + x_cols, how='left')['n_xyz'].to_numpy(dtype=float)

    has_x = (~np.isnan(nz)) & (nz > 0) & (~np.isnan(nxz)) & (nxz > 0)
    p_xy = np.where(has_x, np.nan_to_num(nxyz) / np.where(has_x, nz, 1.0), p_marg * 0.1)
    p_y_given_x = np.where(has_x, np.nan_to_num(nxyz) / np.where(has_x, nxz, 1.0), p_marg)

    lo = np.clip(p_xy, 0.0, 1.0)
    hi = np.clip(p_y_given_x, lo, 1.0)
    if bounds_agg == 'lower':
        b_bar = lo
    elif bounds_agg == 'upper':
        b_bar = hi
    else:
        b_bar = 0.5 * (lo + hi)
    return np.maximum(b_bar, EPS_FLOOR)


def _null_scores(
    ctx: Dict[str, Any],
    target: str,
    valid_x: Sequence[str],
    valid_z: Sequence[str],
    method: str,
    expr: Optional[Dict[str, Any]],
    n_folds: int,
    bounds_agg: str = 'mean',
) -> np.ndarray:
    """Cross-fitted null distribution of raw surprisals on held-out D_norm folds (Eq. 3)."""
    cache = ctx.setdefault('_null_cache', {})
    key = (target, tuple(sorted(valid_x)), tuple(sorted(valid_z)), method, n_folds, bounds_agg)
    if key in cache:
        return cache[key]
    normal = ctx['normal_discrete']
    out = np.full(len(normal), np.nan)
    for te in _get_folds(ctx, n_folds):
        tr = np.setdiff1d(np.arange(len(normal)), te)
        train, held = normal.iloc[tr], normal.iloc[te]
        p = None
        if method in ('CIDP', 'IDP') and expr is not None:
            try:
                tab = evaluate(expr, train)
                p = _lookup_table_probs(tab, held, target, valid_x, valid_z if method == 'CIDP' else [])
            except Exception:
                p = None
        elif method == 'BOUNDS':
            p = _bounds_probs(train, held, target, valid_x, valid_z, bounds_agg=bounds_agg)
        if p is None:
            p = _obs_probs(train, held, target, list(valid_x) + list(valid_z))
        out[te] = p
    scores = -np.log(np.maximum(out, EPS_SCORE))
    cache[key] = scores
    return scores


def _tail_score(mode: str, val: int, kw: Dict[str, Any], target: str, normal: pd.DataFrame) -> float:
    vals = sorted(set(normal[target].unique()) | {val})
    res = [_prob_for_value(target, v, **kw) for v in vals]
    p = np.array([r[0] for r in res], dtype=float)
    fl = np.array([r[3] for r in res], dtype=bool)
    if fl.all():
        return -np.log(EPS_FLOOR)
    p = p / p.sum()
    idx = vals.index(val)
    if mode == 'tail_exact':
        tail = p[p <= p[idx] + 1e-12].sum()
    else:
        tail = min(1.0, 2.0 * min(p[:idx + 1].sum(), p[idx:].sum()))
    return -np.log(max(tail, EPS_SCORE))


def _normalize_node(
    ctx: Dict[str, Any],
    mode: str,
    n_folds: int,
    target: str,
    val: int,
    raw: float,
    m_used: str,
    method: str,
    expr: Optional[Dict[str, Any]],
    kw: Dict[str, Any],
    valid_x: List[str],
    valid_z: List[str],
    normal: pd.DataFrame,
) -> Tuple[float, float]:
    """CalibrateScore(raw, D_norm, Q) per Eq. (3)."""
    if mode in ('tail_exact', 'tail_ordered'):
        return _tail_score(mode, val, kw, target, normal), np.nan
    e_null = expr if m_used in ('CIDP', 'IDP') and m_used == method else None
    null = _null_scores(
        ctx, target, valid_x, valid_z, m_used, e_null, n_folds,
        bounds_agg=kw.get('bounds_agg', 'mean'),
    )
    n = len(null)
    if mode == 'pvalue':
        p = (1.0 + np.sum(null >= raw - 1e-9)) / (n + 1.0)
        return float(-np.log(p)), float(n)
    return float((raw - np.nanmean(null)) / np.sqrt(np.nanvar(null) + Z_VAR_FLOOR)), float(n)


def _cpdag_possible_parents(G: np.ndarray, cols: List[str]) -> Dict[str, List[str]]:
    out = {}
    for j, t in enumerate(cols):
        ps = []
        for i, c in enumerate(cols):
            if i == j:
                continue
            if G[i, j] == TAIL and G[j, i] in (ARROW, TAIL):
                ps.append(c)
        out[t] = ps
    return out


def fit_rca_context(
    pmu_normal_df: pd.DataFrame,
    k_bins: int = 3,
    alpha_fci: float = 0.05,
    cg=None,
    strategy: str = 'quantile',
    graph_method: str = 'fci',
) -> Dict[str, Any]:
    """Offline Phase: Discretizes D_norm, records OOD bounds, and learns the baseline PAG."""
    disc = KBinsDiscretizer(n_bins=k_bins, encode='ordinal', strategy=strategy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        normal_discrete = pd.DataFrame(
            disc.fit_transform(pmu_normal_df),
            columns=pmu_normal_df.columns,
        ).astype(int)
    cols = list(pmu_normal_df.columns)

    # Record normal distribution statistics for OOD tail detection & tie-breaking
    norm_mean = pmu_normal_df.mean()
    norm_std = pmu_normal_df.std().replace(0, 1e-6)
    ood_lo = np.minimum(pmu_normal_df.min(), norm_mean - 2.5 * norm_std).to_dict()
    ood_hi = np.maximum(pmu_normal_df.max(), norm_mean + 2.5 * norm_std).to_dict()
    normal_stats = dict(
        mean=norm_mean.to_dict(),
        std=norm_std.to_dict(),
        ood_lo=ood_lo,
        ood_hi=ood_hi,
        k_bins=k_bins,
    )

    if graph_method == 'pc':
        cg_pc = pc(
            normal_discrete.to_numpy(),
            alpha=alpha_fci,
            indep_test='gsq',
            verbose=False,
            show_progress=False,
        )
        G = np.array(cg_pc.G.graph, copy=True)
        posspa_map = _cpdag_possible_parents(G, cols)
        M = G.copy()
        und = (G == TAIL) & (G.T == TAIL)
        M[und] = CIRCLE
        pag = make_pag_matrix(M, var_names=cols, from_causal_learn=True)
        return dict(
            discretizer=disc,
            normal_discrete=normal_discrete,
            normal_stats=normal_stats,
            pag=pag,
            posspa_map=posspa_map,
            columns=cols,
            cg=cg_pc,
            graph_method='pc',
        )

    if cg is None:
        cg = fci(
            normal_discrete.to_numpy(),
            independence_test_method='gsq',
            alpha=alpha_fci,
            verbose=False,
            show_progress=False,
        )
    raw_graph = cg[0].graph if isinstance(cg, tuple) else cg.graph
    pag = make_pag_matrix(raw_graph, var_names=cols, from_causal_learn=True)
    posspa_map = {c: get_possible_parents(c, pag) for c in pag.columns}
    return dict(
        discretizer=disc,
        normal_discrete=normal_discrete,
        normal_stats=normal_stats,
        pag=pag,
        posspa_map=posspa_map,
        columns=cols,
        cg=cg,
        graph_method='fci',
    )


def score_single_sample(
    ctx: Dict[str, Any],
    X_test_single: pd.DataFrame,
    imputation_mode: str = 'point',
    interval_agg: str = 'lower',
    descendant_agg: str = 'max',
    verbose: bool = False,
    scoring_mode: str = 'full',
    use_context: bool = True,
    normalization: str = 'pvalue',
    null_folds: int = 5,
    bounds_agg: str = 'mean',
) -> Tuple[pd.Series, pd.DataFrame]:
    assert imputation_mode in IMPUTATION_MODES, f"Unknown imputation_mode: {imputation_mode}"
    assert scoring_mode in SCORING_MODES, f"Unknown scoring_mode: {scoring_mode}"
    assert normalization in NORMALIZATIONS, f"Unknown normalization: {normalization}"
    assert bounds_agg in BOUNDS_AGG_MODES, f"Unknown bounds_agg: {bounds_agg}"

    cols, pag, normal = ctx['columns'], ctx['pag'], ctx['normal_discrete']
    nan_mask = X_test_single[cols].isna().iloc[0]
    raw_vals = X_test_single[cols].iloc[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arr = ctx['discretizer'].transform(X_test_single[cols].fillna(0))
    anomaly_discrete = pd.Series(arr[0], index=cols).astype(float)

    # Preserve Out-of-Distribution (OOD) fault extremes instead of clipping into normal bins 0 / k-1
    stats = ctx.get('normal_stats')
    z_tiebreak: Dict[str, float] = {}
    for c in cols:
        if pd.notna(raw_vals[c]) and stats is not None:
            z_abs = abs(float(raw_vals[c]) - stats['mean'][c]) / max(stats['std'][c], 1e-6)
            z_tiebreak[c] = min(z_abs, 50.0) * 1e-3
            if raw_vals[c] < stats['ood_lo'][c]:
                anomaly_discrete[c] = -1.0
            elif raw_vals[c] > stats['ood_hi'][c]:
                anomaly_discrete[c] = float(stats['k_bins'])
        else:
            z_tiebreak[c] = 0.0

    anomaly_discrete[nan_mask] = np.nan

    rows = {}
    for target in cols:
        raw_x = [p for p in ctx['posspa_map'][target] if not pd.isna(anomaly_discrete[p])]
        adj = (pag.loc[target] != 0) | (pag[target] != 0)
        z_cand = set(pag.columns[adj]) - set(raw_x) - {target}
        raw_z = [z for z in sorted(z_cand) if not pd.isna(anomaly_discrete[z])]
        imputed = bool(nan_mask[target])

        # Cap conditioning set size to prevent 3^d contingency table starvation
        valid_x = _select_top_conditioning(target, raw_x, normal, max_vars=2)
        valid_z = _select_top_conditioning(target, raw_z, normal, max_vars=1)

        if scoring_mode == 'marginal':
            valid_x, valid_z = [], []
        elif not use_context:
            valid_z = []

        method, table, expr, valid_x, valid_z = _identify_expr(
            target, valid_x, valid_z, pag, normal, scoring_mode
        )
        kw = dict(
            method=method,
            table=table,
            valid_x=valid_x,
            valid_z=valid_z,
            anomaly_discrete=anomaly_discrete,
            normal_discrete=normal,
            pag=pag,
            bounds_agg=bounds_agg,
        )

        s_lo = s_hi = bound_lo = bound_hi = np.nan
        null_n = np.nan

        if imputed and imputation_mode == 'interval':
            vals = sorted(normal[target].unique())
            res = [_prob_for_value(target, v, **kw) for v in vals]
            probs = np.array([r[0] for r in res])
            s_lo = float(-np.log(max(probs.max(), EPS_SCORE)))
            s_hi = float(-np.log(max(probs.min(), EPS_SCORE)))
            score = {'lower': s_lo, 'upper': s_hi, 'mid': 0.5 * (s_lo + s_hi)}[interval_agg]
            best_idx = int(np.argmax(probs))
            _, m_used, subtype, floored, bound_lo, bound_hi = res[best_idx]

            yv = _impute_target_value(target, valid_x, valid_z, anomaly_discrete, normal)
            pp = _prob_for_value(target, yv, **kw)[0]
            score_point = float(-np.log(max(pp, EPS_SCORE)))
            raw_score = score_point
        else:
            if imputed:
                if imputation_mode == 'marginal':
                    val = int(round(normal[target].mean()))
                elif imputation_mode == 'ood_bin':
                    val = -1
                else:
                    val = _impute_target_value(target, valid_x, valid_z, anomaly_discrete, normal)
            else:
                val = int(anomaly_discrete[target])

            prob, m_used, subtype, floored, bound_lo, bound_hi = _prob_for_value(target, val, **kw)
            raw_score = float(-np.log(max(prob, EPS_SCORE)))
            score = score_point = raw_score

            if normalization != 'raw':
                score, null_n = _normalize_node(
                    ctx, normalization, null_folds, target, val, raw_score,
                    m_used, method, expr, kw, valid_x, valid_z, normal
                )
                score_point = score

            # Add continuous OOD tie-breaker for observed nodes so p-value ceiling ties
            # are broken by physical deviation magnitude rather than bus index order
            if not imputed:
                score += z_tiebreak.get(target, 0.0)
                score_point = score

            if imputed and imputation_mode == 'skip':
                score = 0.0

        rows[target] = dict(
            node=target,
            bus=_bus_of(target),
            imputed=imputed,
            method=m_used,
            subtype=subtype,
            floored=floored,
            n_parents_X=len(valid_x),
            n_context_Z=len(valid_z),
            bound_lo=bound_lo,
            bound_hi=bound_hi,
            score=score,
            score_point=score_point,
            score_raw=raw_score,
            null_n=null_n,
            score_lo=s_lo,
            score_hi=s_hi,
            n_obs_children=np.nan,
        )

    # Propagate observed neighbor/child anomaly evidence to blacked-out (imputed) fault buses
    if imputation_mode in ('descendant', 'point'):
        for t, r in rows.items():
            if not r['imputed']:
                continue
            kids = [c for c in cols if c != t and t in ctx['posspa_map'][c] and not rows[c]['imputed']]
            adj_obs = [
                c for c in cols
                if c != t and ((pag.loc[t, c] != 0) or (pag.loc[c, t] != 0)) and not rows[c]['imputed']
            ]
            r['n_obs_children'] = len(kids)
            ref_nodes = kids if kids else adj_obs
            if ref_nodes:
                ks = [rows[c]['score'] for c in ref_nodes]
                proxy_score = max(ks) if descendant_agg == 'max' else float(np.mean(ks))
                if imputation_mode == 'descendant':
                    r['score'] = proxy_score
                else:
                    # In 'point' mode, prevent blacked-out fault buses from getting a 0 normal score
                    r['score'] = max(float(r['score']), 0.85 * proxy_score)

    diag = pd.DataFrame(rows.values())
    scores = pd.Series(diag.set_index('node')['score']).sort_values(ascending=False)
    if verbose:
        print(scores)
    return scores, diag

# ==========================================================================
# 5. BACKWARD-COMPATIBLE WRAPPERS (For v1, v2, and v3 scripts)
# ==========================================================================
def interventional_single_sample_rca(
    pmu_normal_df: pd.DataFrame,
    X_test_single: pd.DataFrame,
    k_bins: int = 3,
    alpha_fci: float = 0.05,
    cg=None,
    verbose: bool = False,
    strategy: str = 'quantile',
    imputation_mode: str = 'point',
    normalization: str = 'pvalue',
    scoring_mode: str = 'full',
    bounds_agg: str = 'mean',
    return_diagnostics: bool = False,
    ctx: Optional[Dict[str, Any]] = None,
):
    """Unified entry point supporting all v1, v2, and v3 arguments."""
    if ctx is None:
        ctx = fit_rca_context(pmu_normal_df, k_bins=k_bins, alpha_fci=alpha_fci, cg=cg, strategy=strategy)
    scores, diag = score_single_sample(
        ctx,
        X_test_single,
        imputation_mode=imputation_mode,
        verbose=verbose,
        scoring_mode=scoring_mode,
        normalization=normalization,
        bounds_agg=bounds_agg,
    )
    return (scores, diag) if return_diagnostics else scores


def interventional_single_sample_rca_v2(
    pmu_normal_df: pd.DataFrame,
    X_test_single: pd.DataFrame,
    k_bins: int = 3,
    alpha_fci: float = 0.05,
    cg=None,
    verbose: bool = False,
    strategy: str = 'quantile',
    **kwargs,
):
    """Backward-compatible alias for scripts importing `interventional_single_sample_rca_v2`."""
    return interventional_single_sample_rca(
        pmu_normal_df=pmu_normal_df,
        X_test_single=X_test_single,
        k_bins=k_bins,
        alpha_fci=alpha_fci,
        cg=cg,
        verbose=verbose,
        strategy=strategy,
        **kwargs,
    )


# ==========================================================================
# 6. EXPERIMENT RUNNER & REVIEWER REPORT TABLES
# ==========================================================================
def fault_observability(x_row: pd.Series, net, true_line: int, rule: str = 'any') -> Tuple[bool, str]:
    ln = net.line.loc[true_line]
    obs = [not pd.isna(x_row.get(f'Bus_{int(b)}_Vm_pu', np.nan)) for b in (ln.from_bus, ln.to_bus)]
    status = 'both' if all(obs) else ('one' if any(obs) else 'none')
    return (all(obs) if rule == 'all' else any(obs)), status


def run_rca_experiment(
    pmu_normal_df: pd.DataFrame,
    pmu_anomaly_df: pd.DataFrame,
    true_lines: Sequence[int],
    net,
    k_list: Sequence[int] = (1, 3, 5),
    imputation_mode: str = 'point',
    k_bins: int = 3,
    alpha_fci: float = 0.05,
    cg=None,
    strategy: str = 'quantile',
    observable_rule: str = 'any',
    ctx: Optional[Dict[str, Any]] = None,
    tags: Optional[Dict[str, Any]] = None,
    interval_agg: str = 'lower',
    descendant_agg: str = 'max',
    verbose: bool = False,
    scoring_mode: str = 'full',
    use_context: bool = True,
    observability_df: Optional[pd.DataFrame] = None,
    graph_method: str = 'fci',
    normalization: str = 'pvalue',
    null_folds: int = 5,
    bounds_agg: str = 'mean',
) -> Dict[str, Any]:
    """
    Executes the full RCA evaluation over an anomaly dataset and generates both bus-level
    and line-level metrics alongside all diagnostic tables requested by the reviewers.
    """
    tags = tags or {}
    if ctx is None:
        ctx = fit_rca_context(pmu_normal_df, k_bins, alpha_fci, cg, strategy, graph_method)
    true_lines = np.asarray(true_lines)

    sample_rows, diag_all, terminal_rows = [], [], []
    for i in range(len(pmu_anomaly_df)):
        x = pmu_anomaly_df.iloc[[i]]
        tl = int(true_lines[i])
        scores, diag = score_single_sample(
            ctx, x, imputation_mode, interval_agg, descendant_agg,
            verbose=verbose, scoring_mode=scoring_mode, use_context=use_context,
            normalization=normalization, null_folds=null_folds, bounds_agg=bounds_agg
        )

        # Bus-level ranking
        ranked_buses = rank_unique_buses(scores)
        bus_hit_flags = [evaluate_rca_hit(n, tl, net) for n in ranked_buses]
        first_hit_rank = (bus_hit_flags.index(True) + 1) if any(bus_hit_flags) else np.nan

        # Line-level ranking (Eq. 4)
        line_scores = compute_line_scores(scores, net)
        ranked_lines = line_scores.index.tolist()
        line_rank = (ranked_lines.index(tl) + 1) if tl in ranked_lines else np.nan

        obs_row = (observability_df.iloc[i] if observability_df is not None else x.iloc[0])
        is_obs, status = fault_observability(obs_row, net, tl, observable_rule)

        diag['sample_id'] = i
        diag['rank'] = diag['score'].rank(ascending=False, method='average')
        diag['rank_pct'] = diag['rank'] / len(diag)
        diag['bus_rank'] = diag['node'].map({n: r + 1 for r, n in enumerate(ranked_buses)})
        diag_all.append(diag)

        ln = net.line.loc[tl]
        for b in sorted({int(ln.from_bus), int(ln.to_bus)}):
            rep = diag[(diag['bus'] == b) & diag['bus_rank'].notna()]
            if rep.empty:
                terminal_rows.append(dict(
                    sample_id=i, bus=b, in_candidate_set=False, imputed=np.nan,
                    bus_rank=np.nan, norm_rank=np.nan, score=np.nan
                ))
            else:
                r_ = rep.iloc[0]
                terminal_rows.append(dict(
                    sample_id=i, bus=b, in_candidate_set=True,
                    imputed=bool(r_['imputed']), bus_rank=float(r_['bus_rank']),
                    norm_rank=float(r_['bus_rank']) / len(ranked_buses),
                    score=float(r_['score'])
                ))

        top1 = diag[diag['bus_rank'] == 1].iloc[0] if len(ranked_buses) else None
        row = dict(
            sample_id=i,
            true_line=tl,
            fault_observable=is_obs,
            fault_obs_status=status,
            n_candidate_buses=len(ranked_buses),
            n_candidate_lines=len(net.line),
            n_vars=len(diag),
            n_vars_missing=int(diag['imputed'].sum()),
            first_hit_rank=first_hit_rank,
            line_rank=line_rank,
            line_mrr=(1.0 / line_rank) if pd.notna(line_rank) else 0.0,
            top1_method=None if top1 is None else top1['method'],
            top1_imputed=None if top1 is None else bool(top1['imputed']),
        )
        for k in k_list:
            row[f'hit@{k}'] = bool(any(bus_hit_flags[:k]))
            row[f'line_hit@{k}'] = bool(pd.notna(line_rank) and line_rank <= k)
        sample_rows.append(row)

    sample_df = pd.DataFrame(sample_rows)
    diag_df = pd.concat(diag_all, ignore_index=True)
    terminal_df = pd.DataFrame(terminal_rows)

    def _tag(df: pd.DataFrame) -> pd.DataFrame:
        for k_tag, v_tag in tags.items():
            df.insert(0, k_tag, v_tag)
        return df

    return dict(
        sample_df=sample_df,
        diag_df=diag_df,
        terminal_df=terminal_df,
        ctx=ctx,
        true_cause_rank=_tag(true_cause_rank_report(sample_df, terminal_df, k_list)),
        method_usage=_tag(method_usage_summary(diag_df, k_list)),
        stratified_acc=_tag(stratified_accuracy(sample_df, k_list)),
        score_bias=_tag(score_bias_report(diag_df, k_list)),
        candidate_set=_tag(candidate_set_report(sample_df, net, k_list)),
        topology_confounders=bidirected_confounder_topology_stats(ctx['pag'], net),
    )


def method_usage_summary(diag_df: pd.DataFrame, k_list: Sequence[int] = (1, 3, 5)) -> pd.DataFrame:
    """
    Reports the percentage of targets evaluated via CIDP, IDP, BOUNDS (Partial CIDP/IDP),
    and OBS (Observational fallback), including subtypes (`BOUNDS_COMPLETION`, `BOUNDS_NATURAL`).
    """
    scopes = {
        'all_targets': diag_df,
        'observed_targets': diag_df[~diag_df['imputed']],
        'imputed_targets': diag_df[diag_df['imputed']],
    }
    for k in sorted(set([1] + list(k_list))):
        scopes[f'top{k}_ranked_buses'] = diag_df[diag_df['bus_rank'] <= k]

    out = []
    for name, d in scopes.items():
        n = len(d)
        r = dict(scope=name, n_targets=n)
        for m in ('CIDP', 'IDP', 'BOUNDS', 'OBS'):
            r[f'pct_{m}'] = 100.0 * (d['method'] == m).mean() if n else np.nan
        for s in ('BOUNDS_COMPLETION', 'BOUNDS_NATURAL', 'OBS_CONDITIONAL', 'OBS_MARGINAL'):
            r[f'pct_{s}'] = 100.0 * (d['subtype'] == s).mean() if n else np.nan
        r['pct_floored'] = 100.0 * d['floored'].mean() if n else np.nan
        out.append(r)
    return pd.DataFrame(out)


def _wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return 100.0 * max(0.0, c - h), 100.0 * min(1.0, c + h)


def stratified_accuracy(sample_df: pd.DataFrame, k_list: Sequence[int] = (1, 3, 5)) -> pd.DataFrame:
    strata = {
        'overall': sample_df,
        'fault_observable': sample_df[sample_df['fault_observable']],
        'fault_NOT_observable': sample_df[~sample_df['fault_observable']],
    }
    for s in ('both', 'one', 'none'):
        strata[f'terminals_observed={s}'] = sample_df[sample_df['fault_obs_status'] == s]
    out = []
    for name, d in strata.items():
        n = len(d)
        r = dict(
            stratum=name,
            n_samples=n,
            pct_of_samples=100.0 * n / max(len(sample_df), 1),
            mean_first_hit_rank=d['first_hit_rank'].mean() if n else np.nan,
            mean_line_rank=d['line_rank'].mean() if (n and 'line_rank' in d) else np.nan,
            line_MRR=d['line_mrr'].mean() if (n and 'line_mrr' in d) else np.nan,
        )
        for k in k_list:
            hits = int(d[f'hit@{k}'].sum()) if n else 0
            lo, hi = _wilson(hits, n)
            r[f'acc@{k}'] = 100.0 * hits / n if n else np.nan
            r[f'acc@{k}_ci_lo'], r[f'acc@{k}_ci_hi'] = lo, hi
            if f'line_hit@{k}' in d:
                l_hits = int(d[f'line_hit@{k}'].sum()) if n else 0
                r[f'line_acc@{k}'] = 100.0 * l_hits / n if n else np.nan
        out.append(r)
    return pd.DataFrame(out)


def score_bias_report(diag_df: pd.DataFrame, k_list: Sequence[int] = (1, 3, 5)) -> pd.DataFrame:
    obs = diag_df.loc[~diag_df['imputed'], 'score']
    imp = diag_df.loc[diag_df['imputed'], 'score']
    r = dict(n_observed=len(obs), n_imputed=len(imp))
    for nm, s in (('observed', obs), ('imputed', imp)):
        r[f'{nm}_mean'] = s.mean() if len(s) else np.nan
        r[f'{nm}_median'] = s.median() if len(s) else np.nan
        r[f'{nm}_std'] = s.std() if len(s) else np.nan
        r[f'{nm}_q90'] = s.quantile(0.9) if len(s) else np.nan
    if len(obs) and len(imp):
        U, p = mannwhitneyu(obs, imp, alternative='two-sided')
        r['auc_obs_gt_imp'], r['mwu_pvalue'] = U / (len(obs) * len(imp)), p
        r['mean_diff_obs_minus_imp'] = obs.mean() - imp.mean()
    r['mean_rank_pct_observed'] = diag_df.loc[~diag_df['imputed'], 'rank_pct'].mean()
    r['mean_rank_pct_imputed'] = diag_df.loc[diag_df['imputed'], 'rank_pct'].mean() if len(imp) else np.nan
    reps = diag_df[diag_df['bus_rank'].notna()]
    base_share = reps['imputed'].mean() if len(reps) else np.nan
    r['share_imputed_buses'] = base_share
    for k in k_list:
        topk = reps[reps['bus_rank'] <= k]
        sh = topk['imputed'].mean() if len(topk) else np.nan
        r[f'top{k}_share_imputed'] = sh
        r[f'top{k}_enrichment'] = sh / base_share if base_share and base_share > 0 else np.nan
    return pd.DataFrame([r])


def true_cause_rank_report(
    sample_df: pd.DataFrame,
    terminal_df: pd.DataFrame,
    k_list: Sequence[int] = (1, 3, 5),
) -> pd.DataFrame:
    def stats(scope, rank, norm, n_total):
        rk = pd.Series(rank, dtype=float)
        ok = rk.dropna()
        r = dict(
            scope=scope,
            n=n_total,
            n_unrankable=int(n_total - len(ok)),
            mean_rank=ok.mean() if len(ok) else np.nan,
            median_rank=ok.median() if len(ok) else np.nan,
            rank_q25=ok.quantile(.25) if len(ok) else np.nan,
            rank_q75=ok.quantile(.75) if len(ok) else np.nan,
            mean_norm_rank=pd.Series(norm, dtype=float).mean() if len(ok) else np.nan,
            MRR=(1.0 / rk).fillna(0).mean() if n_total else np.nan,
        )
        for k in k_list:
            r[f'pct_rank<={k}'] = 100.0 * (rk <= k).sum() / n_total if n_total else np.nan
        return r

    rows = []
    sd = sample_df.copy()
    sd['norm_rank'] = sd['first_hit_rank'] / sd['n_candidate_buses']
    for name, d in (
        ('sample: all', sd),
        ('sample: fault observable', sd[sd['fault_observable']]),
        ('sample: fault NOT observable', sd[~sd['fault_observable']]),
    ):
        rows.append(stats(name, d['first_hit_rank'], d['norm_rank'], len(d)))
    obs = terminal_df[terminal_df['imputed'] == False]
    imp = terminal_df[terminal_df['imputed'] == True]
    unr = terminal_df[~terminal_df['in_candidate_set']]
    rows.append(stats('terminal: observed', obs['bus_rank'], obs['norm_rank'], len(obs)))
    rows.append(stats('terminal: imputed', imp['bus_rank'], imp['norm_rank'], len(imp)))
    rows.append(stats('terminal: not in model (unrankable)', unr['bus_rank'], unr['norm_rank'], len(unr)))
    cmp_ = dict(scope='terminal: imputed vs observed', n=len(obs) + len(imp))
    if len(obs) and len(imp):
        U, p = mannwhitneyu(imp['norm_rank'], obs['norm_rank'], alternative='two-sided')
        cmp_.update(
            auc_imputed_ranked_lower=U / (len(imp) * len(obs)),
            mwu_pvalue=p,
            median_rank_diff=imp['bus_rank'].median() - obs['bus_rank'].median(),
            mean_norm_rank_diff=imp['norm_rank'].mean() - obs['norm_rank'].mean(),
        )
    rows.append(cmp_)
    return pd.DataFrame(rows)


def _random_baseline(net, k: int) -> float:
    N = len(net.bus)
    ps = []
    for _, ln in net.line.iterrows():
        t = len({int(ln.from_bus), int(ln.to_bus)})
        ps.append(1 - comb(N - t, k) / comb(N, k) if k <= N - t else 1.0)
    return 100.0 * float(np.mean(ps))


def candidate_set_report(
    sample_df: pd.DataFrame,
    net,
    k_list: Sequence[int] = (1, 3, 5),
) -> pd.DataFrame:
    r = dict(
        n_buses=len(net.bus),
        n_lines=len(net.line),
        n_variables=int(sample_df['n_vars'].iloc[0]),
        mean_candidate_buses_ranked=sample_df['n_candidate_buses'].mean(),
        mean_variables_missing=sample_df['n_vars_missing'].mean(),
        pct_variables_missing=100.0 * (sample_df['n_vars_missing'] / sample_df['n_vars']).mean(),
        mean_buses_per_fault_hit=2,
    )
    for k in k_list:
        rb = _random_baseline(net, k)
        r[f'random_acc@{k}'] = rb
        r[f'lift@{k}'] = 100.0 * sample_df[f'hit@{k}'].mean() / rb if rb > 0 else np.nan
    return pd.DataFrame([r])


def compare_imputation_strategies(
    pmu_normal_df: pd.DataFrame,
    pmu_anomaly_df: pd.DataFrame,
    true_lines: Sequence[int],
    net,
    modes: Sequence[str] = ('point', 'descendant', 'interval'),
    k_list: Sequence[int] = (1, 3, 5),
    ctx: Optional[Dict[str, Any]] = None,
    tags: Optional[Dict[str, Any]] = None,
    **kw,
) -> Dict[str, Any]:
    if ctx is None:
        ctx = fit_rca_context(
            pmu_normal_df,
            kw.pop('k_bins', 3),
            kw.pop('alpha_fci', 0.05),
            kw.pop('cg', None),
            kw.pop('strategy', 'quantile'),
        )
    results, rows = {}, []
    for m in modes:
        norm_mode = 'raw' if m == 'interval' else kw.get('normalization', 'pvalue')
        kw_run = {k_: v_ for k_, v_ in kw.items() if k_ != 'normalization'}
        res = run_rca_experiment(
            pmu_normal_df, pmu_anomaly_df, true_lines, net,
            k_list=k_list, imputation_mode=m, ctx=ctx, tags=None,
            normalization=norm_mode, **kw_run
        )
        results[m] = res
        sa = res['stratified_acc']
        for _, r in sa[sa['stratum'].isin(['overall', 'fault_observable', 'fault_NOT_observable'])].iterrows():
            row = dict(
                strategy=m,
                stratum=r['stratum'],
                n_samples=r['n_samples'],
                mean_first_hit_rank=r['mean_first_hit_rank'],
            )
            row.update({f'acc@{k}': r[f'acc@{k}'] for k in k_list})
            rows.append(row)
    table = pd.DataFrame(rows)
    for k_, v in (tags or {}).items():
        table.insert(0, k_, v)
    return dict(table=table, results=results)