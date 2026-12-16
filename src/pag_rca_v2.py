"""
pag_rca.py  --  Causal-based failure location via PAG / CIDP  (REVISION VERSION)

New in this revision (maps to reviewer requests):
  [R2-4, R1+ C2]  Per-target tracking of the scoring path actually used
                  (CIDP / IDP / observational fallback, + sub-types)  ->  method_usage_summary()
  [R2-7, R1+]     Accuracy@k stratified by whether the true fault node is observable in O_fail
                  ->  stratified_accuracy()
  [R1+]           Score distribution of observed vs imputed nodes + bias quantification
                  ->  score_bias_report()
  [R1+]           Alternatives to Eq.(2) point imputation (descendant scoring, interval scoring)
                  ->  imputation_mode in {'point','descendant','interval'}, compare_imputation_strategies()
  [R2-9, R1+ C6]  Candidate-set cardinality + random-guess baseline for Accuracy@k
                  ->  candidate_set_report()

Typical usage
-------------
    ctx = fit_rca_context(pmu_normal_df, k_bins=4, alpha_fci=0.05)       # learn PAG once
    res = run_rca_experiment(pmu_normal_df, pmu_fail_df, true_lines, net,
                             k_list=(1, 3, 5), ctx=ctx,
                             tags={'system': 'SP', 'n_pmu': 10})
    res['method_usage']      # table: % CIDP / IDP / OBS   (concatenate across systems / PMU allocations)
    res['stratified_acc']    # Acc@k: fault observable vs fault lost observability
    res['score_bias']        # observed vs imputed score distribution + bias metrics (all nodes)
    res['true_cause_rank']   # rank of the TRUE root cause, observed vs imputed + bias (AUC, MWU)
    res['terminal_df']       # raw: rank/score of each true terminal bus per sample
    res['candidate_set']     # cardinality + random baseline
    cmp = compare_imputation_strategies(pmu_normal_df, pmu_fail_df, true_lines, net, ctx=ctx)
"""

from typing import List, Dict, Optional, Sequence
from math import comb, sqrt

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.preprocessing import KBinsDiscretizer

from causallearn.search.ConstraintBased.FCI import fci

# PAGDoCalculus from Arone
from PAGDoCalculusExplanation import cidp, evaluate, idp

# CPPS simulation modules
from src.cpps import CyberPhysicalPowerSystem, prepare_pmu_data_only

EPS_FLOOR = 1e-5     # floor assigned to unseen states / contexts
EPS_SCORE = 1e-10    # numerical floor inside -log


# ==========================================================================
# 1. HELPERS (unchanged semantics)
# ==========================================================================
def make_pag_matrix(array: np.ndarray, var_names: List[str], dag_mode: bool = False):
    df = pd.DataFrame(array, index=var_names, columns=var_names)
    df.attrs["dag_mode"] = dag_mode
    return df


def get_possible_parents(target_idx, amat):
    # 0 = nothing, -1 = start of arrow, 1 = end of arrow, 2 = circle
    parents = []
    for i in amat.columns:
        if i == target_idx:
            continue
        if amat.loc[i, target_idx] == -1 and amat.loc[target_idx, i] in [1, 2]:
            parents.append(i)
    return parents


def evaluate_rca_hit(predicted_node, true_line_idx, cpps_net):
    """Hit if the predicted bus is a terminal of the truly failed line."""
    try:
        pred_bus_idx = int(predicted_node.split('_')[1])
    except (IndexError, ValueError):
        print(f"Error parsing predicted node: {predicted_node}")
        return False
    failed_line = cpps_net.line.loc[true_line_idx]
    return pred_bus_idx in [int(failed_line.from_bus), int(failed_line.to_bus)]


def rank_unique_buses(rca_results: pd.Series) -> List[str]:
    """Ranked list of ONE representative variable per bus (highest-scoring one)."""
    ranked = rca_results.sort_values(ascending=False)
    out, seen = [], set()
    for n in ranked.index:
        if 'Bus' in n and not pd.isna(ranked[n]):
            parts = n.split('_')
            if len(parts) >= 2:
                bus_id = f"{parts[0]}_{parts[1]}"
                if bus_id not in seen:
                    seen.add(bus_id)
                    out.append(n)
    return out


def compute_metrics(rca_results, true_line, net, k=3):
    top_k = rank_unique_buses(rca_results)[:k]
    return any(evaluate_rca_hit(n, true_line, net) for n in top_k), top_k


def _bus_of(node: str) -> int:
    return int(node.split('_')[1])


# ==========================================================================
# 2. CORE: IDENTIFICATION + PROBABILITY (tracks WHICH path was used)
# ==========================================================================
def _identify(target, valid_x, valid_z, pag, normal_discrete):
    """
    Try CIDP (if context Z available) -> IDP -> give up ('OBS').
    Returns (method, prob_table). The do-free expression is evaluated ONCE per target.
    NOTE: if CIDP is identifiable but evaluate() fails, we now still try IDP before
    falling to observational (the original code went straight to observational).
    """
    attempts = []
    if valid_z:
        attempts.append(('CIDP', lambda: cidp(amat=pag, x=set(valid_x), y={target},
                                              z=set(valid_z), verbose=False)))
    attempts.append(('IDP', lambda: idp(amat=pag, x=set(valid_x), y={target})))
    for name, fn in attempts:
        try:
            res = fn()
            if isinstance(res, dict) and (res.get('identifiable', False) or 'query' in res):
                return name, evaluate(res, normal_discrete)
        except Exception:
            continue
    return 'OBS', None


def _prob_for_value(target, val, method, table, valid_x, valid_z, anomaly_discrete, normal_discrete):
    """
    Returns (prob, method_used, subtype, floored).
      method_used in {'CIDP','IDP','OBS'}
      subtype     in {'CIDP','IDP','OBS_CONDITIONAL','OBS_MARGINAL'}
      floored     True if the probability was clipped to EPS_FLOOR (state/context unseen)
    """
    if method in ('CIDP', 'IDP'):
        try:
            mask = (table[target] == val)
            for p in valid_x:
                mask &= (table[p] == anomaly_discrete[p])
            if method == 'CIDP':
                for z in valid_z:
                    mask &= (table[z] == anomaly_discrete[z])
            rows = table[mask]
            if rows.empty or rows['prob'].values[0] == 0:
                return EPS_FLOOR, method, method, True
            return float(rows['prob'].values[0]), method, method, False
        except Exception:
            pass  # fall through to observational

    cond = valid_x + valid_z
    if not cond:
        p = (normal_discrete[target] == val).mean()
        return max(p, EPS_FLOOR), 'OBS', 'OBS_MARGINAL', p < EPS_FLOOR
    subset = normal_discrete
    for col in cond:
        subset = subset[subset[col] == anomaly_discrete[col]]
    if len(subset) == 0:
        return EPS_FLOOR, 'OBS', 'OBS_CONDITIONAL', True
    p = (subset[target] == val).mean()
    return max(p, EPS_FLOOR), 'OBS', 'OBS_CONDITIONAL', p < EPS_FLOOR


def _impute_target_value(target, valid_x, valid_z, anomaly_discrete, normal_discrete):
    """Eq. (2): y* = E_Dnorm[Y | X=x*, Z=z*]  (rounded to a bin)."""
    mask = pd.Series(True, index=normal_discrete.index)
    for p in valid_x + valid_z:
        mask &= (normal_discrete[p] == anomaly_discrete[p])
    rows = normal_discrete[mask]
    src = rows if not rows.empty else normal_discrete
    return int(round(src[target].mean()))


# ==========================================================================
# 3. CONTEXT (fit once) + SINGLE-SAMPLE SCORING
# ==========================================================================
def fit_rca_context(pmu_normal_df, k_bins=4, alpha_fci=0.2, cg=None, strategy='quantile'):
    """Discretize normal data and learn the PAG ONCE (reuse across all test samples)."""
    disc = KBinsDiscretizer(n_bins=k_bins, encode='ordinal', strategy=strategy)
    normal_discrete = pd.DataFrame(disc.fit_transform(pmu_normal_df),
                                   columns=pmu_normal_df.columns).astype(int)
    if cg is None:
        cg = fci(normal_discrete.to_numpy(), independence_test_method='gsq',
                 alpha=alpha_fci, verbose=False, show_progress=False)
    pag = make_pag_matrix(cg[0].graph, var_names=normal_discrete.columns.tolist())
    posspa_map = {c: get_possible_parents(c, pag) for c in pag.columns}
    return dict(discretizer=disc, normal_discrete=normal_discrete, pag=pag,
                posspa_map=posspa_map, columns=list(pmu_normal_df.columns), cg=cg)


def score_single_sample(ctx, X_test_single, imputation_mode='point',
                        interval_agg='lower', descendant_agg='max', verbose=False):
    """
    imputation_mode (how a MISSING target is scored):
      'point'      : Eq. (2) -- impute y* as conditional mean bin, score -log P(y*|...)   [paper]
      'descendant' : score of a missing node = agg (max/mean) of the scores of its OBSERVED
                     children in the PAG (falls back to 'point' if it has none)
      'interval'   : evaluate P(Y=y|...) for EVERY bin y; score interval
                     [-log max_y P, -log min_y P]; interval_agg in {'lower','mid','upper'}
                     (no single value is imputed -- the missing value is propagated as a set)
    Returns (scores: pd.Series, diag: pd.DataFrame) -- diag has one row per target with the
    path used (method / subtype / floored), imputed flag, number of parents/context, etc.
    """
    assert imputation_mode in ('point', 'descendant', 'interval')
    cols, pag, normal = ctx['columns'], ctx['pag'], ctx['normal_discrete']
    nan_mask = X_test_single[cols].isna().iloc[0]

    arr = ctx['discretizer'].transform(X_test_single[cols].fillna(0))
    anomaly_discrete = pd.Series(arr[0], index=cols).astype(float)
    anomaly_discrete[nan_mask] = np.nan

    rows = {}
    for target in cols:
        valid_x = [p for p in ctx['posspa_map'][target] if not pd.isna(anomaly_discrete[p])]
        adj = (pag.loc[target] != 0) | (pag[target] != 0)
        z_cand = set(pag.columns[adj]) - set(valid_x) - {target}
        valid_z = [z for z in z_cand if not pd.isna(anomaly_discrete[z])]
        imputed = bool(nan_mask[target])

        method, table = _identify(target, valid_x, valid_z, pag, normal)
        args = (target,)
        kw = dict(method=method, table=table, valid_x=valid_x, valid_z=valid_z,
                  anomaly_discrete=anomaly_discrete, normal_discrete=normal)

        s_lo = s_hi = np.nan
        if imputed and imputation_mode == 'interval':
            vals = sorted(normal[target].unique())
            res = [_prob_for_value(target, v, **kw) for v in vals]
            probs = np.array([r[0] for r in res])
            s_lo = -np.log(max(probs.max(), EPS_SCORE))
            s_hi = -np.log(max(probs.min(), EPS_SCORE))
            score = {'lower': s_lo, 'upper': s_hi, 'mid': 0.5 * (s_lo + s_hi)}[interval_agg]
            _, m_used, subtype, floored = res[int(np.argmax(probs))]
            # point score (Eq.2) kept for comparison
            yv = _impute_target_value(target, valid_x, valid_z, anomaly_discrete, normal)
            pp = _prob_for_value(target, yv, **kw)[0]
            score_point = -np.log(max(pp, EPS_SCORE))
        else:
            if imputed:
                val = _impute_target_value(target, valid_x, valid_z, anomaly_discrete, normal)
            else:
                val = int(anomaly_discrete[target])
            prob, m_used, subtype, floored = _prob_for_value(target, val, **kw)
            score = score_point = -np.log(max(prob, EPS_SCORE))

        rows[target] = dict(node=target, bus=_bus_of(target), imputed=imputed,
                            method=m_used, subtype=subtype, floored=floored,
                            n_parents_X=len(valid_x), n_context_Z=len(valid_z),
                            score=score, score_point=score_point,
                            score_lo=s_lo, score_hi=s_hi, n_obs_children=np.nan)

    # ---- alternative: score missing nodes through their observed children ----
    if imputation_mode == 'descendant':
        for t, r in rows.items():
            if not r['imputed']:
                continue
            kids = [c for c in cols if c != t and t in ctx['posspa_map'][c] and not rows[c]['imputed']]
            r['n_obs_children'] = len(kids)
            if kids:
                ks = [rows[c]['score'] for c in kids]
                r['score'] = max(ks) if descendant_agg == 'max' else float(np.mean(ks))

    diag = pd.DataFrame(rows.values())
    scores = pd.Series(diag.set_index('node')['score']).sort_values(ascending=False)
    if verbose:
        print(scores)
    return scores, diag


def interventional_single_sample_rca(pmu_normal_df, X_test_single, k_bins=4, alpha_fci=0.2,
                                     cg=None, verbose=False, strategy='quantile',
                                     imputation_mode='point', return_diagnostics=False, ctx=None):
    """Backward-compatible wrapper (same name/signature as before + optional extras)."""
    if ctx is None:
        ctx = fit_rca_context(pmu_normal_df, k_bins, alpha_fci, cg, strategy)
    scores, diag = score_single_sample(ctx, X_test_single, imputation_mode, verbose=verbose)
    return (scores, diag) if return_diagnostics else scores


# ==========================================================================
# 4. FAULT OBSERVABILITY (for stratification)
# ==========================================================================
def fault_observability(x_row: pd.Series, net, true_line: int, rule: str = 'any'):
    """
    Is the true fault location observable in O_fail?
      'any': at least one terminal bus of the failed line has a valid measurement
      'all': both terminals have valid measurements
    Returns (is_observable: bool, status: 'both'|'one'|'none')
    """
    ln = net.line.loc[true_line]
    obs = [not pd.isna(x_row.get(f'Bus_{int(b)}_Vm_pu', np.nan)) for b in (ln.from_bus, ln.to_bus)]
    status = 'both' if all(obs) else ('one' if any(obs) else 'none')
    return (all(obs) if rule == 'all' else any(obs)), status


# ==========================================================================
# 5. EXPERIMENT RUNNER
# ==========================================================================
def run_rca_experiment(pmu_normal_df, pmu_anomaly_df, true_lines, net, k_list=(1, 3, 5),
                       imputation_mode='point', k_bins=4, alpha_fci=0.2, cg=None,
                       strategy='quantile', observable_rule='any', ctx=None, tags=None,
                       interval_agg='lower', descendant_agg='max', verbose=False):
    """
    Scores every failure sample and returns a dict with raw per-sample / per-node tables and
    all report tables requested by the reviewers. `tags` (e.g. {'system':'SP','n_pmu':10}) is
    added as columns to every table so tables from different runs can be pd.concat-ed.
    """
    tags = tags or {}
    if ctx is None:
        ctx = fit_rca_context(pmu_normal_df, k_bins, alpha_fci, cg, strategy)
    k_max = max(k_list)
    true_lines = np.asarray(true_lines)

    sample_rows, diag_all, terminal_rows = [], [], []
    for i in range(len(pmu_anomaly_df)):
        x = pmu_anomaly_df.iloc[[i]]
        tl = int(true_lines[i])
        scores, diag = score_single_sample(ctx, x, imputation_mode, interval_agg, descendant_agg)

        ranked = rank_unique_buses(scores)
        hit_flags = [evaluate_rca_hit(n, tl, net) for n in ranked]
        first_hit = (hit_flags.index(True) + 1) if any(hit_flags) else np.nan
        is_obs, status = fault_observability(x.iloc[0], net, tl, observable_rule)

        diag['sample_id'] = i
        diag['rank'] = diag['score'].rank(ascending=False, method='average')
        diag['rank_pct'] = diag['rank'] / len(diag)
        diag['bus_rank'] = diag['node'].map({n: r + 1 for r, n in enumerate(ranked)})
        diag_all.append(diag)

        # rank of the TRUE fault terminals (bus-level), and whether they were imputed
        ln = net.line.loc[tl]
        for b in sorted({int(ln.from_bus), int(ln.to_bus)}):
            rep = diag[(diag['bus'] == b) & diag['bus_rank'].notna()]
            if rep.empty:   # bus has no variable in the model -> cannot be ranked at all
                terminal_rows.append(dict(sample_id=i, bus=b, in_candidate_set=False, imputed=np.nan,
                                          bus_rank=np.nan, norm_rank=np.nan, score=np.nan))
            else:
                r_ = rep.iloc[0]
                terminal_rows.append(dict(sample_id=i, bus=b, in_candidate_set=True,
                                          imputed=bool(r_['imputed']), bus_rank=float(r_['bus_rank']),
                                          norm_rank=float(r_['bus_rank']) / len(ranked),
                                          score=float(r_['score'])))

        top1 = diag[diag['bus_rank'] == 1].iloc[0] if len(ranked) else None
        row = dict(sample_id=i, true_line=tl, fault_observable=is_obs, fault_obs_status=status,
                   n_candidate_buses=len(ranked), n_candidate_lines=len(net.line),
                   n_vars=len(diag), n_vars_missing=int(diag['imputed'].sum()),
                   first_hit_rank=first_hit,
                   top1_method=None if top1 is None else top1['method'],
                   top1_imputed=None if top1 is None else bool(top1['imputed']))
        for k in k_list:
            row[f'hit@{k}'] = bool(any(hit_flags[:k]))
        sample_rows.append(row)

    sample_df = pd.DataFrame(sample_rows)
    diag_df = pd.concat(diag_all, ignore_index=True)
    terminal_df = pd.DataFrame(terminal_rows)

    def _tag(df):
        for k, v in tags.items():
            df.insert(0, k, v)
        return df

    return dict(
        sample_df=sample_df, diag_df=diag_df, terminal_df=terminal_df, ctx=ctx,
        true_cause_rank=_tag(true_cause_rank_report(sample_df, terminal_df, k_list)),
        method_usage=_tag(method_usage_summary(diag_df, k_list)),
        stratified_acc=_tag(stratified_accuracy(sample_df, k_list)),
        score_bias=_tag(score_bias_report(diag_df, k_list)),
        candidate_set=_tag(candidate_set_report(sample_df, net, k_list)),
    )


# ==========================================================================
# 6. REPORT TABLES
# ==========================================================================
def method_usage_summary(diag_df, k_list=(1, 3, 5)) -> pd.DataFrame:
    """
    % of targets scored by CIDP / IDP / observational fallback (+ OBS sub-types, + % floored).
    Scopes: all targets, observed targets, imputed targets, and the nodes that actually end up
    in the top-1 / top-k bus ranking (what drives Accuracy@k).
    """
    scopes = {'all_targets': diag_df,
              'observed_targets': diag_df[~diag_df['imputed']],
              'imputed_targets': diag_df[diag_df['imputed']]}
    for k in sorted(set([1] + list(k_list))):
        scopes[f'top{k}_ranked_buses'] = diag_df[diag_df['bus_rank'] <= k]
    out = []
    for name, d in scopes.items():
        n = len(d)
        r = dict(scope=name, n_targets=n)
        for m in ('CIDP', 'IDP', 'OBS'):
            r[f'pct_{m}'] = 100 * (d['method'] == m).mean() if n else np.nan
        for s in ('OBS_CONDITIONAL', 'OBS_MARGINAL'):
            r[f'pct_{s}'] = 100 * (d['subtype'] == s).mean() if n else np.nan
        r['pct_floored'] = 100 * d['floored'].mean() if n else np.nan
        out.append(r)
    return pd.DataFrame(out)


def _wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return 100 * max(0, c - h), 100 * min(1, c + h)


def stratified_accuracy(sample_df, k_list=(1, 3, 5)) -> pd.DataFrame:
    """Accuracy@k overall and split by fault-node observability (+ Wilson 95% CI, mean first-hit rank)."""
    strata = {'overall': sample_df,
              'fault_observable': sample_df[sample_df['fault_observable']],
              'fault_NOT_observable': sample_df[~sample_df['fault_observable']]}
    for s in ('both', 'one', 'none'):
        strata[f'terminals_observed={s}'] = sample_df[sample_df['fault_obs_status'] == s]
    out = []
    for name, d in strata.items():
        n = len(d)
        r = dict(stratum=name, n_samples=n,
                 pct_of_samples=100 * n / max(len(sample_df), 1),
                 mean_first_hit_rank=d['first_hit_rank'].mean() if n else np.nan)
        for k in k_list:
            hits = int(d[f'hit@{k}'].sum()) if n else 0
            lo, hi = _wilson(hits, n)
            r[f'acc@{k}'] = 100 * hits / n if n else np.nan
            r[f'acc@{k}_ci_lo'], r[f'acc@{k}_ci_hi'] = lo, hi
        out.append(r)
    return pd.DataFrame(out)


def score_bias_report(diag_df, k_list=(1, 3, 5)) -> pd.DataFrame:
    """
    Observed vs imputed score distribution + bias quantification.
      auc_obs_gt_imp   : P(score_obs > score_imp)  (0.5 = no bias; >0.5 imputed ranked lower)
      mwu_pvalue       : Mann-Whitney U test
      mean_rank_pct    : mean normalised rank (0=top, 1=bottom) of each group
      topk_enrichment  : (share of top-k buses that are imputed) / (share of buses that are imputed)
                         <1 => imputed nodes are under-represented in the top-k (systematic bias)
    """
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


def true_cause_rank_report(sample_df, terminal_df, k_list=(1, 3, 5)) -> pd.DataFrame:
    """
    Rank at which the TRUE root cause was placed, split by whether it was observed or imputed.
      scope 'sample:*'   : per failure sample, rank = first_hit_rank (best-ranked terminal bus of the
                           failed line) -- split by fault observable / NOT observable in O_fail.
      scope 'terminal:*' : per true terminal bus, its own bus-level rank, split by observed / imputed.
      norm_rank = rank / n_candidate_buses  (0 = top, ~0.5 = random).
      Last row 'terminal: imputed vs observed' quantifies the bias:
        auc_imputed_ranked_lower = P(norm_rank_imputed > norm_rank_observed), 0.5 = no bias,
        >0.5 => true causes that were imputed are systematically ranked lower; + Mann-Whitney p.
    Unrankable = true terminal bus has no variable in the model (never observed) -> counted separately.
    """
    def stats(scope, rank, norm, n_total):
        rk = pd.Series(rank, dtype=float)
        ok = rk.dropna()
        r = dict(scope=scope, n=n_total, n_unrankable=int(n_total - len(ok)),
                 mean_rank=ok.mean() if len(ok) else np.nan, median_rank=ok.median() if len(ok) else np.nan,
                 rank_q25=ok.quantile(.25) if len(ok) else np.nan, rank_q75=ok.quantile(.75) if len(ok) else np.nan,
                 mean_norm_rank=pd.Series(norm, dtype=float).mean() if len(ok) else np.nan,
                 MRR=(1.0 / rk).fillna(0).mean() if n_total else np.nan)
        for k in k_list:
            r[f'pct_rank<={k}'] = 100 * (rk <= k).sum() / n_total if n_total else np.nan
        return r

    rows = []
    sd = sample_df.copy()
    sd['norm_rank'] = sd['first_hit_rank'] / sd['n_candidate_buses']
    for name, d in (('sample: all', sd), ('sample: fault observable', sd[sd['fault_observable']]),
                    ('sample: fault NOT observable', sd[~sd['fault_observable']])):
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
        cmp_.update(auc_imputed_ranked_lower=U / (len(imp) * len(obs)), mwu_pvalue=p,
                    median_rank_diff=imp['bus_rank'].median() - obs['bus_rank'].median(),
                    mean_norm_rank_diff=imp['norm_rank'].mean() - obs['norm_rank'].mean())
    rows.append(cmp_)
    return pd.DataFrame(rows)


def _random_baseline(net, k):
    """Expected Accuracy@k (%) of a uniformly random ranking of the N buses, averaged over lines."""
    N = len(net.bus)
    ps = []
    for _, ln in net.line.iterrows():
        t = len({int(ln.from_bus), int(ln.to_bus)})
        ps.append(1 - comb(N - t, k) / comb(N, k) if k <= N - t else 1.0)
    return 100 * float(np.mean(ps))


def candidate_set_report(sample_df, net, k_list=(1, 3, 5)) -> pd.DataFrame:
    """
    Candidate-set cardinality: root causes = lines (n_candidate_lines); ranking is over buses
    (n_candidate_buses). Also random-guess Accuracy@k so the headline numbers can be read in context.
    """
    r = dict(n_buses=len(net.bus), n_lines=len(net.line),
             n_variables=int(sample_df['n_vars'].iloc[0]),
             mean_candidate_buses_ranked=sample_df['n_candidate_buses'].mean(),
             mean_variables_missing=sample_df['n_vars_missing'].mean(),
             pct_variables_missing=100 * (sample_df['n_vars_missing'] / sample_df['n_vars']).mean(),
             mean_buses_per_fault_hit=2)
    for k in k_list:
        rb = _random_baseline(net, k)
        r[f'random_acc@{k}'] = rb
        r[f'lift@{k}'] = 100 * sample_df[f'hit@{k}'].mean() / rb if rb > 0 else np.nan
    return pd.DataFrame([r])


# ==========================================================================
# 7. ALTERNATIVE-TO-EQ.(2) EXPERIMENT
# ==========================================================================
def compare_imputation_strategies(pmu_normal_df, pmu_anomaly_df, true_lines, net,
                                  modes=('point', 'descendant', 'interval'),
                                  k_list=(1, 3, 5), ctx=None, tags=None, **kw):
    """
    Runs the same failure samples under each missing-target strategy (same PAG, same data)
    and returns a table: Acc@k overall / fault observable / fault NOT observable per strategy.
    'point' = Eq.(2) (paper); 'descendant' = score via observed children; 'interval' = score
    bounds over all bins (missing value propagated as a set, not a point).
    """
    if ctx is None:
        ctx = fit_rca_context(pmu_normal_df, kw.pop('k_bins', 4), kw.pop('alpha_fci', 0.2),
                              kw.pop('cg', None), kw.pop('strategy', 'quantile'))
    results, rows = {}, []
    for m in modes:
        res = run_rca_experiment(pmu_normal_df, pmu_anomaly_df, true_lines, net, k_list=k_list,
                                 imputation_mode=m, ctx=ctx, tags=None, **kw)
        results[m] = res
        sa = res['stratified_acc']
        for _, r in sa[sa['stratum'].isin(['overall', 'fault_observable', 'fault_NOT_observable'])].iterrows():
            row = dict(strategy=m, stratum=r['stratum'], n_samples=r['n_samples'],
                       mean_first_hit_rank=r['mean_first_hit_rank'])
            row.update({f'acc@{k}': r[f'acc@{k}'] for k in k_list})
            rows.append(row)
    table = pd.DataFrame(rows)
    for k_, v in (tags or {}).items():
        table.insert(0, k_, v)
    return dict(table=table, results=results)