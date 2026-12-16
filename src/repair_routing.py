"""Unified Stage 3 & 4 Repair Crew Routing, Zone Partitioning, and ENS Evaluation.

Combines repair_problem.py and repair_routing.py:
  - Preserves exact GeoJSON parsing (`parse_geo`) and `haversine` distance (km)
    from repair_problem.py, with automatic line-length fallback for benchmarks
    without `net.bus['geo']` (e.g., IEEE-33, IEEE-14).
  - Implements Section II-D BFS zonal hierarchy, Eq. (5) zonal score zeta(Psi_k),
    adaptive percentile threshold tau_th = Q_p, and Eq. (6) Nearest-Neighbor + 2-opt
    open-loop crew routing.
  - Supports tau_th sensitivity sweeps (p in {70, 80, 85, 90, 95}), zone-vs-greedy
    routing ablation, and Table II summary generation with Mean, SD, IQR, Delta(%),
    and paired Wilcoxon signed-rank tests.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import pandapower as pp
import pandapower.topology as top
from scipy.stats import wilcoxon

from src.baselines import fit_conditional_gaussian_baseline, score_conditional_gaussian
from src.cpps import CyberPhysicalPowerSystem, prepare_pmu_data_only
from src.pag_rca import (
    compute_bus_scores,
    compute_line_scores,
    fit_rca_context,
    score_single_sample,
)

try:
    from src.smooth import evaluate_dowhy_single_sample, fit_dowhy_scm
    HAS_DOWHY = True
except Exception:
    HAS_DOWHY = False

warnings.filterwarnings('ignore', message='.*bottleneck.*')


# =============================================================================
# 1. GEOGRAPHIC, HAVERSINE, & NOISE HELPERS (from repair_problem.py + fallback)
# =============================================================================
def parse_geo(geo_str: Any) -> Optional[Tuple[float, float]]:
    """Parses (lon, lat) tuple from pandapower net.bus['geo'] GeoJSON string."""
    if geo_str is None or (isinstance(geo_str, float) and np.isnan(geo_str)):
        return None
    if isinstance(geo_str, (tuple, list)) and len(geo_str) >= 2:
        return (float(geo_str[0]), float(geo_str[1]))
    if isinstance(geo_str, str):
        try:
            geo_str_clean = geo_str.replace("'", '"')
            data = json.loads(geo_str_clean)
            if isinstance(data, dict) and 'coordinates' in data:
                coords = data['coordinates']
                return (float(coords[0]), float(coords[1]))
        except Exception:
            pass
    return None


def haversine(coord1: Optional[Tuple[float, float]], coord2: Optional[Tuple[float, float]]) -> float:
    """Great-circle distance in km between two (lon, lat) coordinates (Eq. 6)."""
    if not coord1 or not coord2:
        return 0.0
    lon1, lat1 = coord1
    lon2, lat2 = coord2
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return float(R * c)


def extract_or_synthesize_bus_coords(
    net: Any,
    tree: nx.DiGraph,
    root_bus: int,
) -> Dict[int, Tuple[float, float]]:
    """Returns (lon, lat) coordinates for every bus.

    1. Uses `net.bus['geo']` via `parse_geo` when present (e.g., São Paulo grid).
    2. Uses `net.bus_geodata` if available.
    3. Otherwise embeds the BFS tree using physical `net.line['length_km']` converted
       to pseudo-(lon, lat) degrees around (-46.63, -23.55) so `haversine` yields
       exact physical line-length distances in km on IEEE-33 / IEEE-14.
    """
    bus_coords: Dict[int, Tuple[float, float]] = {}

    if 'geo' in net.bus.columns:
        for bus, geo in net.bus['geo'].items():
            parsed = parse_geo(geo)
            if parsed is not None:
                bus_coords[int(bus)] = parsed
        if len(bus_coords) == len(net.bus):
            return bus_coords

    if hasattr(net, 'bus_geodata') and not net.bus_geodata.empty and {'x', 'y'}.issubset(net.bus_geodata.columns):
        xs = net.bus_geodata['x'].astype(float)
        ys = net.bus_geodata['y'].astype(float)
        is_deg = bool(xs.abs().max() <= 180.0 and ys.abs().max() <= 90.0 and xs.std() < 5.0)
        for b in net.bus.index:
            if b in net.bus_geodata.index:
                x_val, y_val = float(xs.loc[b]), float(ys.loc[b])
                if is_deg:
                    bus_coords[int(b)] = (x_val, y_val)
                else:
                    # Convert planar km offset to degrees for haversine compatibility
                    bus_coords[int(b)] = (-46.63 + x_val / 111.32, -23.55 + y_val / 110.57)
        if len(bus_coords) == len(net.bus):
            return bus_coords

    # Fallback: embed BFS tree using physical line lengths (km -> degrees)
    lon0, lat0 = -46.6333, -23.5505
    km_per_deg_lat = 110.574
    km_per_deg_lon = 111.320 * math.cos(math.radians(lat0))

    xy_km: Dict[int, Tuple[float, float]] = {int(root_bus): (0.0, 0.0)}
    line_len: Dict[Tuple[int, int], float] = {}
    for _, row in net.line.iterrows():
        u, v = int(row['from_bus']), int(row['to_bus'])
        d = float(row['length_km']) if pd.notna(row.get('length_km', np.nan)) and float(row['length_km']) > 0 else 0.8
        line_len[(u, v)] = line_len[(v, u)] = d

    children_map = {int(n): [int(c) for c in tree.successors(n)] for n in tree.nodes}
    queue: List[Tuple[int, float, float]] = [(int(root_bus), 0.0, math.pi)]
    while queue:
        u, ang_lo, ang_hi = queue.pop(0)
        kids = children_map.get(u, [])
        if not kids:
            continue
        span = (ang_hi - ang_lo) / max(len(kids), 1)
        for idx, v in enumerate(kids):
            theta = ang_lo + (idx + 0.5) * span
            step_km = line_len.get((u, v), 0.8)
            ux, uy = xy_km[u]
            xy_km[v] = (ux + step_km * math.cos(theta), uy + step_km * math.sin(theta))
            queue.append((v, ang_lo + idx * span, ang_lo + (idx + 1) * span))

    for b in net.bus.index:
        bx, by = xy_km.get(int(b), (0.0, 0.0))
        if int(b) not in bus_coords:
            bus_coords[int(b)] = (lon0 + bx / km_per_deg_lon, lat0 + by / km_per_deg_lat)
    return bus_coords


def add_sensor_noise(df: pd.DataFrame, noise_std: float, rng: Optional[np.random.Generator] = None) -> pd.DataFrame:
    """Injects zero-mean Gaussian noise into PMU columns, excluding ground-truth labels."""
    if noise_std <= 0.0:
        return df.copy()
    rng = rng or np.random.default_rng()
    noisy_df = df.copy()
    for col in noisy_df.columns:
        if col == 'Root_Cause_Line':
            continue
        if col.endswith('Vm_pu') or col.endswith('Va_deg'):
            sigma = float(np.degrees(noise_std)) if col.endswith('Va_deg') else float(noise_std)
            vals = noisy_df[col].to_numpy(dtype=float, copy=True)
            mask = np.isfinite(vals)
            vals[mask] += rng.normal(0.0, sigma, size=int(mask.sum()))
            noisy_df[col] = vals
    return noisy_df


# =============================================================================
# 2. BFS ZONAL HIERARCHY & ROUTING SOLVER (Section II-D)
# =============================================================================
def build_zonal_hierarchy(
    net: Any,
    pmu_locations: Sequence[int],
    root_bus: Optional[int] = None,
) -> Tuple[Dict[int, int], Dict[int, int], Dict[int, List[int]], Dict[int, int], nx.DiGraph]:
    """Builds the BFS zonal hierarchy (compatible with repair_problem.py signature)."""
    mg = top.create_nxgraph(net, respect_switches=False)
    if root_bus is None:
        if len(net.ext_grid):
            root_bus = int(net.ext_grid['bus'].iloc[0])
        else:
            root_bus = int(max(dict(mg.degree()).items(), key=lambda x: x[1])[0])
    root_bus = int(root_bus)

    tree = nx.bfs_tree(mg, root_bus)
    for b in net.bus.index:
        if int(b) not in tree.nodes:
            tree.add_node(int(b))
            tree.add_edge(root_bus, int(b))

    zone_heads = {int(b) for b in pmu_locations if int(b) in tree.nodes}
    zone_heads.add(root_bus)

    bus_to_zone: Dict[int, int] = {}
    zone_order: Dict[int, int] = {}
    topo_nodes = [int(n) for n in nx.topological_sort(tree)]
    depths = nx.single_source_shortest_path_length(tree, root_bus)
    topo_index = {node: (depths.get(node, 0), i) for i, node in enumerate(topo_nodes)}

    # Rank zone heads by (BFS depth, BFS discovery order) as specified in Section II-D
    sorted_heads = sorted(zone_heads, key=lambda h: topo_index.get(h, (9999, 9999)))
    zone_order = {h: rank_idx for rank_idx, h in enumerate(sorted_heads)}

    for node in topo_nodes:
        if node in zone_heads:
            bus_to_zone[node] = node
        else:
            parents = [int(p) for p in tree.predecessors(node)]
            bus_to_zone[node] = bus_to_zone[parents[0]] if parents else root_bus

    line_to_zone: Dict[int, int] = {}
    zone_to_lines: Dict[int, List[int]] = {z: [] for z in zone_heads}

    for idx, line in net.line.iterrows():
        l_idx = int(idx)
        f_bus, t_bus = int(line['from_bus']), int(line['to_bus'])
        if tree.has_edge(f_bus, t_bus):
            z = bus_to_zone[f_bus]
        elif tree.has_edge(t_bus, f_bus):
            z = bus_to_zone[t_bus]
        else:
            z = bus_to_zone[f_bus]
        line_to_zone[l_idx] = z
        zone_to_lines[z].append(l_idx)

    return line_to_zone, bus_to_zone, zone_to_lines, zone_order, tree


def build_bfs_zones(
    net: Any,
    pmu_locations: Sequence[int],
    root_bus: Optional[int] = None,
) -> Dict[str, Any]:
    """Builds complete zone context dictionary for fast repeated evaluation."""
    mg = top.create_nxgraph(net, respect_switches=False)
    if root_bus is None:
        if len(net.ext_grid):
            root_bus = int(net.ext_grid['bus'].iloc[0])
        else:
            root_bus = int(max(dict(mg.degree()).items(), key=lambda x: x[1])[0])
    root_bus = int(root_bus)

    line_to_zone, bus_to_zone, zone_to_lines, zone_order, tree = build_zonal_hierarchy(
        net, pmu_locations, root_bus
    )
    bus_coords = extract_or_synthesize_bus_coords(net, tree, root_bus)

    # Construct V(Psi_k): all buses mapped to zone z PLUS boundary terminal buses of E(Psi_k)
    # (Matches Section II-D.1 Fig. 2 example where Zone 1 is bounded by nodes 1, 3, and 5)
    zone_to_buses: Dict[int, set[int]] = {z: set() for z in zone_to_lines}
    for b, z in bus_to_zone.items():
        zone_to_buses.setdefault(z, set()).add(int(b))
    for z, lines in zone_to_lines.items():
        for l_idx in lines:
            row = net.line.loc[l_idx]
            zone_to_buses[z].add(int(row['from_bus']))
            zone_to_buses[z].add(int(row['to_bus']))

    # Precompute downstream lost load (MW) for every line
    line_plost: Dict[int, float] = {
        int(l_idx): get_downstream_load(net, tree, int(l_idx))
        for l_idx in net.line.index
    }

    return dict(
        root_bus=root_bus,
        line_to_zone=line_to_zone,
        bus_to_zone=bus_to_zone,
        zone_to_lines=zone_to_lines,
        zone_to_buses=zone_to_buses,
        zone_order=zone_order,
        tree=tree,
        bus_coords=bus_coords,
        line_plost=line_plost,
    )


def _tour_length(order: Sequence[int], depot: Tuple[float, float], bus_coords: Dict[int, Tuple[float, float]]) -> float:
    if not order:
        return 0.0
    total = haversine(depot, bus_coords[order[0]])
    for i in range(len(order) - 1):
        total += haversine(bus_coords[order[i]], bus_coords[order[i + 1]])
    return float(total)


def _two_opt(
    order: List[int],
    depot: Tuple[float, float],
    bus_coords: Dict[int, Tuple[float, float]],
    max_iters: int = 200,
) -> Tuple[List[int], float]:
    if len(order) < 3:
        return order, _tour_length(order, depot, bus_coords)
    best = order[:]
    best_len = _tour_length(best, depot, bus_coords)
    improved = True
    iters = 0
    while improved and iters < max_iters:
        improved = False
        iters += 1
        for i in range(len(best) - 1):
            for j in range(i + 1, len(best)):
                candidate = best[:i] + best[i:j + 1][::-1] + best[j + 1:]
                cand_len = _tour_length(candidate, depot, bus_coords)
                if cand_len < best_len - 1e-9:
                    best = candidate
                    best_len = cand_len
                    improved = True
    return best, float(best_len)


def solve_repair_routing(
    net: Any,
    candidate_lines: Sequence[int],
    root_bus: int,
    bus_coords: Dict[int, Tuple[float, float]],
) -> Tuple[float, List[int]]:
    """Nearest-Neighbor + 2-opt open-loop routing from depot v_0 (Eq. 6)."""
    buses_to_visit = set()
    for idx in candidate_lines:
        buses_to_visit.add(int(net.line.loc[idx, 'from_bus']))
        buses_to_visit.add(int(net.line.loc[idx, 'to_bus']))

    buses_to_visit = {b for b in buses_to_visit if b in bus_coords and bus_coords[b] is not None}
    if not buses_to_visit:
        return 0.0, []

    depot = bus_coords.get(int(root_bus), next(iter(bus_coords.values())))

    unvisited = list(buses_to_visit)
    current_loc = depot
    nn_order: List[int] = []
    while unvisited:
        best_bus, best_dist = None, float('inf')
        for b in unvisited:
            d = haversine(current_loc, bus_coords[b])
            if d < best_dist:
                best_dist = d
                best_bus = b
        nn_order.append(best_bus)
        current_loc = bus_coords[best_bus]
        unvisited.remove(best_bus)

    refined_order, refined_len = _two_opt(nn_order, depot, bus_coords)
    return float(refined_len), refined_order


def get_downstream_load(net: Any, tree: nx.DiGraph, faulted_line_idx: int) -> float:
    """Computes total active power load P_lost (MW) downstream of faulted_line_idx in the BFS tree."""
    line = net.line.loc[faulted_line_idx]
    f_bus, t_bus = int(line['from_bus']), int(line['to_bus'])
    downstream_node = t_bus if tree.has_edge(f_bus, t_bus) else f_bus
    descendants = list(nx.descendants(tree, downstream_node))
    descendants.append(downstream_node)
    load_mw = float(net.load[net.load.bus.isin(descendants)]['p_mw'].sum()) if len(net.load) else 0.0
    if load_mw <= 1e-6 and len(net.load):
        # Fallback minimal load for zero-load tie/leaf branches so ENS is well-defined
        load_mw = float(net.load['p_mw'].mean()) * 0.25
    return float(max(load_mw, 0.01))


# =============================================================================
# 3. ZONAL SCORE AGGREGATION & TARGET-ZONE SELECTION (Eq. 5 & Section II-D)
# =============================================================================
def normalize_ranking_to_scores(ranking: Any) -> Dict[Any, float]:
    if isinstance(ranking, dict):
        return {k: float(v) for k, v in ranking.items() if pd.notna(v)}
    if hasattr(ranking, 'to_dict'):
        return {k: float(v) for k, v in ranking.to_dict().items() if pd.notna(v)}
    if isinstance(ranking, (list, tuple, np.ndarray)):
        n = len(ranking)
        return {cand: float(n - i) for i, cand in enumerate(ranking)}
    raise TypeError(f"Unsupported ranking type: {type(ranking)}")


def _coerce_candidate_id(cand: Any) -> Tuple[List[Any], Optional[bool]]:
    forms: List[Any] = []
    prefers_bus: Optional[bool] = None
    if isinstance(cand, (int, np.integer)):
        forms.append(int(cand))
    elif isinstance(cand, str):
        parts = cand.split('_')
        if len(parts) >= 2 and parts[1].lstrip('-').isdigit():
            if parts[0] == 'Bus':
                forms.append(int(parts[1]))
                prefers_bus = True
            elif parts[0] == 'Line':
                forms.append(int(parts[1]))
                prefers_bus = False
        digits = ''.join(ch for ch in cand if ch.isdigit())
        if digits:
            digit_val = int(digits)
            if digit_val not in forms:
                forms.append(digit_val)
    else:
        forms.append(cand)
    if not forms:
        forms.append(cand)
    return forms, prefers_bus


def compute_zonal_scores(
    scores_dict: Dict[Any, float],
    line_to_zone: Dict[int, int],
    bus_to_zone: Dict[int, int],
    zone_heads: Sequence[int],
    zone_to_buses: Optional[Dict[int, set[int]]] = None,
) -> Dict[int, float]:
    """Computes Eq. (5): zeta(Psi_k) = max_{v in V(Psi_k)} s(v)."""
    zonal_scores = {int(z): -np.inf for z in zone_heads}
    bus_max_scores: Dict[int, float] = {}

    for cand, score in scores_dict.items():
        if not np.isfinite(score):
            continue
        forms, prefers_bus = _coerce_candidate_id(cand)
        matched = False
        for form in forms:
            if prefers_bus is False and form in line_to_zone:
                z = int(line_to_zone[form])
                zonal_scores[z] = max(zonal_scores[z], float(score))
                matched = True
                break
            if form in bus_to_zone:
                b = int(form)
                bus_max_scores[b] = max(bus_max_scores.get(b, -np.inf), float(score))
                z = int(bus_to_zone[b])
                zonal_scores[z] = max(zonal_scores[z], float(score))
                matched = True
                break
            if form in line_to_zone:
                z = int(line_to_zone[form])
                zonal_scores[z] = max(zonal_scores[z], float(score))
                matched = True
                break
        if not matched:
            continue

    # Also update zones via V(Psi_k) (which includes boundary nodes of E(Psi_k))
    if zone_to_buses is not None and bus_max_scores:
        for z, bset in zone_to_buses.items():
            for b in bset:
                if b in bus_max_scores:
                    zonal_scores[int(z)] = max(zonal_scores[int(z)], bus_max_scores[b])

    return zonal_scores


def compute_adaptive_threshold(scores_dict: Dict[Any, float], percentile: float = 90.0) -> float:
    """Computes tau_th = Q_p({Score[Y]}_Y)."""
    vals = np.array(list(scores_dict.values()), dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return 0.0
    return float(np.percentile(vals, percentile))


def select_target_zone(
    zonal_scores: Dict[int, float],
    zone_order: Dict[int, int],
    tau_th: float,
    zone_to_lines: Optional[Dict[int, List[int]]] = None,
) -> Tuple[int, int]:
    """Selects flagged zone with lowest topological order omega (Section II-D)."""
    valid_zones = [
        z for z in zonal_scores
        if z in zone_order and (zone_to_lines is None or len(zone_to_lines.get(z, [])) > 0)
    ]
    if not valid_zones:
        valid_zones = list(zonal_scores.keys())

    flagged = [z for z in valid_zones if np.isfinite(zonal_scores[z]) and zonal_scores[z] > tau_th]
    if not flagged:
        target_zone = max(valid_zones, key=lambda z: (zonal_scores.get(z, -np.inf), -zone_order.get(z, 9999)))
        return int(target_zone), 0
    target_zone = min(flagged, key=lambda z: zone_order[z])
    return int(target_zone), len(flagged)


def extract_candidate_branches(
    target_zone: int,
    zone_to_lines: Dict[int, List[int]],
    zone_order: Dict[int, int],
) -> List[int]:
    """Returns E_cand = E(Psi_a) excluding any upstream zones."""
    target_order = zone_order.get(target_zone, -1)
    upstream_lines = set()
    for z, lines in zone_to_lines.items():
        if zone_order.get(z, np.inf) < target_order:
            upstream_lines.update(lines)
    candidate_lines = [int(l) for l in zone_to_lines.get(target_zone, []) if l not in upstream_lines]
    return candidate_lines


def evaluate_routing_for_method(
    ranking: Any,
    true_line: int,
    net: Any,
    line_to_zone: Dict[int, int],
    bus_to_zone: Dict[int, int],
    zone_order: Dict[int, int],
    zone_to_lines: Dict[int, List[int]],
    root_bus: int,
    bus_coords: Dict[int, Tuple[float, float]],
    tree: nx.DiGraph,
    crew_speed_kmh: float = 60.0,
    base_repair_time_hr: float = 1.0,
    miss_penalty_hr: float = 3.0,
    method_name: str = 'PROPOSED',
    tau_percentile: float = 90.0,
    verbose: bool = False,
    zone_to_buses: Optional[Dict[int, set[int]]] = None,
    routing_mode: str = 'zone_bfs',
    greedy_top_k_lines: int = 3,
) -> Dict[str, Any]:
    """Evaluates repair routing, total repair time (h), and ENS (MWh) for one method on one event."""
    scores_dict = normalize_ranking_to_scores(ranking)
    tau_th = compute_adaptive_threshold(scores_dict, percentile=tau_percentile)

    if routing_mode == 'greedy_no_zones':
        # Ablation (Reviewer 3 Comment 12): inspect top-k scored lines directly without BFS zones
        s_series = pd.Series(scores_dict, dtype=float)
        line_scores = compute_line_scores(s_series, net)
        candidate_lines = [int(l) for l in line_scores[np.isfinite(line_scores)].index[:greedy_top_k_lines]]
        target_zone = -1
        num_flagged = len(candidate_lines)
    else:
        zonal_scores = compute_zonal_scores(
            scores_dict, line_to_zone, bus_to_zone, list(zone_to_lines.keys()), zone_to_buses=zone_to_buses
        )
        target_zone, num_flagged = select_target_zone(zonal_scores, zone_order, tau_th, zone_to_lines=zone_to_lines)
        candidate_lines = extract_candidate_branches(target_zone, zone_to_lines, zone_order)

    routing_dist_km, visiting_order = solve_repair_routing(net, candidate_lines, root_bus, bus_coords)
    travel_time_hr = routing_dist_km / max(crew_speed_kmh, 1e-6)
    true_found = bool(int(true_line) in candidate_lines)
    total_repair_time_hr = travel_time_hr + base_repair_time_hr + (0.0 if true_found else miss_penalty_hr)

    lost_load_mw = get_downstream_load(net, tree, int(true_line))
    ens_mwh = lost_load_mw * total_repair_time_hr

    if verbose:
        status_msg = 'SUCCESS' if true_found else f'FAILED (Added {miss_penalty_hr}hr Penalty)'
        print(
            f"        [{method_name}] -> Target Zone: {target_zone} | Candidates: {len(candidate_lines)} | "
            f"Distance: {routing_dist_km:.1f}km | Fault Found: {status_msg}"
        )

    return {
        'target_zone': int(target_zone),
        'num_candidates': int(len(candidate_lines)),
        'num_flagged_zones': int(num_flagged),
        'tau_th': float(tau_th),
        'tau_percentile': float(tau_percentile),
        'routing_mode': routing_mode,
        'routing_dist_km': float(routing_dist_km),
        'travel_time_hr': float(travel_time_hr),
        'total_repair_time_hr': float(total_repair_time_hr),
        'lost_load_mw': float(lost_load_mw),
        'ens_mwh': float(ens_mwh),
        'true_found': bool(true_found),
    }


def evaluate_repair_single_event(
    var_scores: pd.Series,
    true_line: int,
    net: Any,
    zone_ctx: Dict[str, Any],
    tau_percentile: float = 90.0,
    crew_speed_kmh: float = 60.0,
    t_rep_h: float = 1.0,
    t_miss_h: float = 3.0,
    routing_mode: str = 'zone_bfs',
    method_name: str = 'PAG-RCA',
    verbose: bool = False,
) -> Dict[str, Any]:
    """Wrapper matching the clean `zone_ctx` API for `run_experiments.py`."""
    return evaluate_routing_for_method(
        ranking=var_scores,
        true_line=int(true_line),
        net=net,
        line_to_zone=zone_ctx['line_to_zone'],
        bus_to_zone=zone_ctx['bus_to_zone'],
        zone_order=zone_ctx['zone_order'],
        zone_to_lines=zone_ctx['zone_to_lines'],
        root_bus=zone_ctx['root_bus'],
        bus_coords=zone_ctx['bus_coords'],
        tree=zone_ctx['tree'],
        crew_speed_kmh=crew_speed_kmh,
        base_repair_time_hr=t_rep_h,
        miss_penalty_hr=t_miss_h,
        method_name=method_name,
        tau_percentile=tau_percentile,
        verbose=verbose,
        zone_to_buses=zone_ctx.get('zone_to_buses'),
        routing_mode=routing_mode,
    )


# =============================================================================
# 4. TABLE II SUMMARY & PAIRED WILCOXON HELPERS (Reviewer 2 Comments 23, 24, 27-31)
# =============================================================================
def summarize_repair_table2(
    rep_df: pd.DataFrame,
    proposed_method: str = 'PAG-RCA',
    comparator_method: str = 'Conditional-Gaussian',
) -> pd.DataFrame:
    """Builds Table II with Mean, SD, Median, IQR, exact Delta(%), and paired Wilcoxon p-values."""
    if rep_df.empty:
        return pd.DataFrame()

    group_cols = [c for c in ('System', 'Study', 'Setting_Value', 'Tau_Percentile', 'Routing_Mode') if c in rep_df.columns]
    rows = []
    for keys, grp in rep_df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        key_dict = dict(zip(group_cols, keys))

        prop = grp[grp['Method'] == proposed_method]
        comp = grp[grp['Method'] == comparator_method]
        if prop.empty or comp.empty:
            continue

        merged = prop.merge(
            comp, on=['Replication', 'Seed'], suffixes=('_prop', '_comp'), how='inner'
        )
        if merged.empty:
            continue

        row: Dict[str, Any] = dict(
            **key_dict,
            Proposed_Method=proposed_method,
            Comparator_Method=comparator_method,
            N_Replications=len(merged),
        )

        for metric, label in (
            ('Mean_Repair_Time_hr', 'Repair_Time_h'),
            ('Mean_ENS_MWh', 'ENS_MWh'),
            ('Zone_Hit_Rate_Pct', 'Zone_Hit_Pct'),
        ):
            a = merged[f'{metric}_prop'].to_numpy(dtype=float)
            b = merged[f'{metric}_comp'].to_numpy(dtype=float)
            a_mean, a_sd = float(np.nanmean(a)), float(np.nanstd(a, ddof=1)) if len(a) > 1 else 0.0
            b_mean, b_sd = float(np.nanmean(b)), float(np.nanstd(b, ddof=1)) if len(b) > 1 else 0.0
            a_iqr = float(np.nanpercentile(a, 75) - np.nanpercentile(a, 25))
            b_iqr = float(np.nanpercentile(b, 75) - np.nanpercentile(b, 25))

            # Reviewer 2 Comment 27-28: exact baseline-normalized Delta(%) = (Baseline - Proposed) / Baseline * 100
            delta_pct = 100.0 * (b_mean - a_mean) / b_mean if abs(b_mean) > 1e-9 else np.nan

            d = b - a  # positive difference = baseline took longer / had higher ENS than proposed
            nz = d[np.isfinite(d) & (np.abs(d) > 1e-12)]
            pval = np.nan
            r_rb = np.nan
            if len(nz) >= 1:
                try:
                    pval = float(wilcoxon(nz, zero_method='wilcox', method='auto').pvalue)
                except Exception:
                    pass
                ranks = pd.Series(np.abs(nz)).rank(method='average').to_numpy(dtype=float)
                denom = float(len(nz) * (len(nz) + 1) / 2.0)
                r_rb = float((ranks[nz > 0].sum() - ranks[nz < 0].sum()) / denom)

            row.update({
                f'Prop_{label}_Mean': a_mean,
                f'Prop_{label}_SD': a_sd,
                f'Prop_{label}_IQR': a_iqr,
                f'Comp_{label}_Mean': b_mean,
                f'Comp_{label}_SD': b_sd,
                f'Comp_{label}_IQR': b_iqr,
                f'{label}_Delta_Pct': delta_pct,
                f'{label}_Wilcoxon_p': pval,
                f'{label}_Effect_Size_r': r_rb,
            })
        rows.append(row)

    return pd.DataFrame(rows)