"""Reproducible normal-operation baselines for the PAG-RCA experiments.

Includes two strictly normal-operation correlational comparators (no causal
graph, no failure labels, no topology leakage during training/scoring):

1. Conditional-Gaussian: closed-form Ledoit-Wolf shrinkage Gaussian conditional
   tail surprise detector.
2. GAN-Anomaly: unsupervised GAN anomaly detector adapted from Yuan et al.
   (IEEE TSG, 2020) [7], combining masked latent residual inversion (Eq. 5),
   discriminator error attribution (Eq. 6), weighted scoring (Eq. 7, lambda=0.1),
   and normal-operation z-score calibration (Stage II).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.covariance import LedoitWolf

from src.pag_rca import (
    compute_line_scores,
    evaluate_rca_hit,
    fault_observability,
    rank_unique_buses,
    stratified_accuracy,
)


# ============================================================================
# Baseline 1: Conditional-Gaussian (correlation-only closed-form comparator)
# ============================================================================
@dataclass(frozen=True)
class ConditionalGaussianContext:
    """Fitted correlation-only normal-operation model."""

    columns: Tuple[str, ...]
    mean: np.ndarray
    covariance: np.ndarray
    variance_floor: float


def fit_conditional_gaussian_baseline(
    normal_data: pd.DataFrame,
    variance_floor: float = 1e-8,
) -> ConditionalGaussianContext:
    """Fit a shrinkage Gaussian joint model using normal data only.

    Ledoit-Wolf shrinkage keeps the conditional covariance invertible when the
    number of PMU variables is comparable to the normal-data sample size.
    """
    if normal_data.empty:
        raise ValueError("normal_data must contain at least one row")
    if normal_data.isna().any().any():
        raise ValueError("normal_data must be complete; do not leak event imputation into fitting")
    values = normal_data.to_numpy(dtype=float)
    estimator = LedoitWolf().fit(values)
    covariance = np.asarray(estimator.covariance_, dtype=float)
    covariance.flat[:: covariance.shape[0] + 1] += variance_floor
    return ConditionalGaussianContext(
        columns=tuple(normal_data.columns),
        mean=np.asarray(estimator.location_, dtype=float),
        covariance=covariance,
        variance_floor=float(variance_floor),
    )


def score_conditional_gaussian(
    ctx: ConditionalGaussianContext,
    event: pd.DataFrame,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Score each observed variable by its Gaussian conditional tail surprise.

    For feature j, the residual is conditioned on every other currently
    observed feature. Missing features receive no fabricated score and are
    omitted from line aggregation.
    """
    if len(event) != 1:
        raise ValueError("event must contain exactly one anomalous sample")
    if list(event.columns) != list(ctx.columns):
        event = event.reindex(columns=ctx.columns)
    x = event.iloc[0].to_numpy(dtype=float)
    observed = np.isfinite(x)
    rows = []
    for j, name in enumerate(ctx.columns):
        if not observed[j]:
            rows.append(dict(node=name, imputed=True, score=np.nan, z_score=np.nan,
                             conditional_mean=np.nan, conditional_std=np.nan,
                             evidence_source='missing_not_scored'))
            continue
        cond = np.flatnonzero(observed & (np.arange(len(ctx.columns)) != j))
        if len(cond) == 0:
            mu = float(ctx.mean[j])
            var = float(ctx.covariance[j, j])
        else:
            sigma_oo = ctx.covariance[np.ix_(cond, cond)]
            sigma_jo = ctx.covariance[j, cond]
            delta = x[cond] - ctx.mean[cond]
            inv = np.linalg.pinv(sigma_oo, hermitian=True)
            mu = float(ctx.mean[j] + sigma_jo @ inv @ delta)
            var = float(ctx.covariance[j, j] - sigma_jo @ inv @ sigma_jo.T)
        std = float(np.sqrt(max(var, ctx.variance_floor)))
        z = float((x[j] - mu) / std)
        p_two_sided = max(float(2.0 * norm.sf(abs(z))), np.finfo(float).tiny)
        rows.append(dict(node=name, imputed=False, score=float(-np.log(p_two_sided)), z_score=z,
                         conditional_mean=mu, conditional_std=std,
                         evidence_source='observed'))
    diag = pd.DataFrame(rows)
    return pd.Series(diag.set_index('node')['score']).sort_values(ascending=False), diag


def run_conditional_gaussian_experiment(
    normal_data: pd.DataFrame,
    anomaly_data: pd.DataFrame,
    true_lines: Sequence[int],
    net: Any,
    k_list: Sequence[int] = (1, 3, 5),
    observable_rule: str = 'any',
    ctx: ConditionalGaussianContext | None = None,
) -> Dict[str, Any]:
    """Evaluate the correlation-only comparator on exactly the PAG-RCA trials."""
    ctx = ctx or fit_conditional_gaussian_baseline(normal_data)
    sample_rows, diagnostics = [], []
    for i in range(len(anomaly_data)):
        scores, diag = score_conditional_gaussian(ctx, anomaly_data.iloc[[i]])
        true_line = int(true_lines[i])
        buses = rank_unique_buses(scores)
        flags = [evaluate_rca_hit(n, true_line, net) for n in buses]
        line_scores, line_details = compute_line_scores(scores, net, return_details=True)
        ranked_lines = line_scores[np.isfinite(line_scores)].index.tolist()
        line_rank = ranked_lines.index(true_line) + 1 if true_line in ranked_lines else np.nan
        observable, status = fault_observability(anomaly_data.iloc[i], net, true_line, observable_rule)
        row = dict(
            sample_id=i,
            true_line=true_line,
            fault_observable=observable,
            fault_obs_status=status,
            n_candidate_buses=len(buses),
            n_candidate_lines=len(ranked_lines),
            line_rank=line_rank,
            line_mrr=0.0 if pd.isna(line_rank) else 1.0 / line_rank,
            n_vars=len(diag),
            n_vars_missing=int(diag['imputed'].sum()),
            mean_line_terminal_evidence=float(line_details['n_terminal_evidence'].mean()),
            true_line_terminal_evidence=int(line_details.loc[true_line, 'n_terminal_evidence']),
            first_hit_rank=(flags.index(True) + 1) if any(flags) else np.nan,
        )
        for k in k_list:
            row[f'hit@{k}'] = bool(any(flags[:k]))
            row[f'line_hit@{k}'] = bool(pd.notna(line_rank) and line_rank <= k)
        diag['sample_id'] = i
        diagnostics.append(diag)
        sample_rows.append(row)
    sample_df = pd.DataFrame(sample_rows)
    return dict(
        ctx=ctx,
        sample_df=sample_df,
        diag_df=pd.concat(diagnostics, ignore_index=True),
        stratified_acc=stratified_accuracy(sample_df, k_list),
    )


# ============================================================================
# Baseline 2: Unsupervised GAN Anomaly Detector (adapted from Yuan et al. 2020)
# ============================================================================
class _MLP3:
    """Lightweight 2-hidden-layer MLP in pure NumPy with analytic backprop."""

    def __init__(
        self,
        d_in: int,
        h1: int,
        h2: int,
        d_out: int,
        rng: np.random.Generator,
        leaky_alpha: float = 0.2,
    ) -> None:
        self.leaky_alpha = float(leaky_alpha)
        self.params = [
            rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, h1)),
            np.zeros(h1, dtype=float),
            rng.normal(0.0, np.sqrt(2.0 / h1), size=(h1, h2)),
            np.zeros(h2, dtype=float),
            rng.normal(0.0, np.sqrt(1.0 / h2), size=(h2, d_out)),
            np.zeros(d_out, dtype=float),
        ]
        self._m = [np.zeros_like(p) for p in self.params]
        self._v = [np.zeros_like(p) for p in self.params]
        self._t = 0

    def forward(self, x: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
        W1, b1, W2, b2, W3, b3 = self.params
        z1 = x @ W1 + b1
        a1 = np.where(z1 > 0.0, z1, self.leaky_alpha * z1)
        z2 = a1 @ W2 + b2
        a2 = np.where(z2 > 0.0, z2, self.leaky_alpha * z2)
        out = a2 @ W3 + b3
        return out, (x, z1, a1, z2, a2)

    def backward(
        self,
        d_out: np.ndarray,
        cache: Tuple[np.ndarray, ...],
    ) -> Tuple[np.ndarray, list[np.ndarray]]:
        W1, _, W2, _, W3, _ = self.params
        x, z1, a1, z2, a2 = cache
        dW3 = a2.T @ d_out
        db3 = d_out.sum(axis=0)
        da2 = d_out @ W3.T
        dz2 = da2 * np.where(z2 > 0.0, 1.0, self.leaky_alpha)
        dW2 = a1.T @ dz2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ W2.T
        dz1 = da1 * np.where(z1 > 0.0, 1.0, self.leaky_alpha)
        dW1 = x.T @ dz1
        db1 = dz1.sum(axis=0)
        dx = dz1 @ W1.T
        return dx, [dW1, db1, dW2, db2, dW3, db3]

    def adam_step(
        self,
        grads: list[np.ndarray],
        lr: float = 2e-3,
        beta1: float = 0.5,
        beta2: float = 0.999,
        weight_decay: float = 1e-4,
        clip_norm: float = 5.0,
    ) -> None:
        self._t += 1
        total_sq = sum(float(np.sum(g * g)) for g in grads)
        scale = clip_norm / np.sqrt(total_sq) if total_sq > clip_norm * clip_norm else 1.0
        bc1 = 1.0 - beta1 ** self._t
        bc2 = 1.0 - beta2 ** self._t
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g_adj = g * scale
            if p.ndim == 2 and weight_decay > 0.0:
                g_adj = g_adj + weight_decay * p
            self._m[i] = beta1 * self._m[i] + (1.0 - beta1) * g_adj
            self._v[i] = beta2 * self._v[i] + (1.0 - beta2) * (g_adj * g_adj)
            m_hat = self._m[i] / bc1
            v_hat = self._v[i] / bc2
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


@dataclass(frozen=True)
class GANAnomalyContext:
    """Fitted unsupervised GAN normal-operation model (adapted from Yuan et al., 2020)."""

    columns: Tuple[str, ...]
    mean: np.ndarray
    std: np.ndarray
    generator: _MLP3
    discriminator: _MLP3
    latent_dim: int
    lambda_disc: float
    inv_steps: int
    inv_lr: float
    score_mean: np.ndarray
    score_std: np.ndarray
    init_latents: np.ndarray
    init_samples: np.ndarray


def _invert_latent_batch(
    generator: _MLP3,
    x_std: np.ndarray,
    obs_mask: np.ndarray,
    init_latents: np.ndarray,
    init_samples: np.ndarray,
    n_steps: int = 35,
    lr: float = 0.08,
    huber_delta: float = 0.05,
    z_reg: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve z* = argmin_z ||(x_std - G(z))_obs||_1 via multi-start + smooth-L1 Adam.

    Operates strictly over observed coordinates (obs_mask == 1.0) so missing
    measurements in O_fail are never imputed with arbitrary constants.
    """
    n_batch = x_std.shape[0]
    mask_f = obs_mask.astype(float)
    denom = np.maximum(mask_f.sum(axis=1, keepdims=True), 1.0)

    # Multi-start latent selection from cached normal-prior pool
    # diff shape: (n_batch, n_pool, p)
    diff_init = np.abs(x_std[:, None, :] - init_samples[None, :, :]) * mask_f[:, None, :]
    l1_init = diff_init.sum(axis=2) / denom
    best_idx = np.argmin(l1_init, axis=1)
    z = init_latents[best_idx].copy()

    z_best = z.copy()
    x_hat_best = init_samples[best_idx].copy()
    loss_best = l1_init[np.arange(n_batch), best_idx].copy()

    m_z = np.zeros_like(z)
    v_z = np.zeros_like(z)
    beta1, beta2 = 0.9, 0.999

    for t in range(1, n_steps + 1):
        x_hat, cache = generator.forward(z)
        diff = (x_hat - x_std) * mask_f
        l1_curr = np.abs(diff).sum(axis=1) / denom[:, 0]
        improved = l1_curr < loss_best
        if np.any(improved):
            loss_best[improved] = l1_curr[improved]
            z_best[improved] = z[improved]
            x_hat_best[improved] = x_hat[improved]

        # Smooth-L1 (Pseudo-Huber) gradient w.r.t. x_hat
        d_xhat = (mask_f / denom) * (diff / np.sqrt(diff * diff + huber_delta * huber_delta))
        d_z, _ = generator.backward(d_xhat, cache)
        d_z = d_z + z_reg * z

        m_z = beta1 * m_z + (1.0 - beta1) * d_z
        v_z = beta2 * v_z + (1.0 - beta2) * (d_z * d_z)
        m_hat = m_z / (1.0 - beta1 ** t)
        v_hat = v_z / (1.0 - beta2 ** t)
        z = np.clip(z - lr * m_hat / (np.sqrt(v_hat) + 1e-8), -1.5, 1.5)

    return z_best, x_hat_best


def _raw_gan_variable_scores(
    discriminator: _MLP3,
    x_std: np.ndarray,
    x_hat: np.ndarray,
    obs_mask: np.ndarray,
    lambda_disc: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-variable residual, discriminator, and combined scores (Eqs. 5-7 of [7])."""
    eps = 1e-7
    mask_f = obs_mask.astype(float)

    # Coordinate-wise residual error (Eq. 5)
    diff = (x_std - x_hat) * mask_f
    delta_r = np.abs(diff)

    # Complete missing entries on the learned normal manifold G(z*) for D(x)
    x_comp = np.where(obs_mask, x_std, x_hat)
    d_logit_x, d_cache_x = discriminator.forward(x_comp)
    d_prob_x = _sigmoid(d_logit_x)
    d_logit_g, _ = discriminator.forward(x_hat)
    d_prob_g = _sigmoid(d_logit_g)

    # Exact Eq. (6) discriminator error: -log D(x) - log(1 - D(G(z*)))
    disc_total = (
        -np.log(np.clip(d_prob_x, eps, 1.0))
        - np.log(np.clip(1.0 - d_prob_g, eps, 1.0))
    )  # shape: (B, 1)

    # Gradient-times-residual attribution of -log D(x) across observed variables
    d_x, _ = discriminator.backward(d_prob_x - 1.0, d_cache_x)
    attr = np.abs(d_x * diff) * mask_f
    attr_sum = attr.sum(axis=1, keepdims=True)
    n_obs = np.maximum(mask_f.sum(axis=1, keepdims=True), 1.0)
    weights = np.where(attr_sum > 1e-12, attr / np.maximum(attr_sum, 1e-12), mask_f / n_obs)
    delta_d = weights * disc_total

    # Exact Eq. (7) weighted anomaly score
    zeta = (1.0 - lambda_disc) * delta_r + lambda_disc * delta_d
    return delta_r, delta_d, zeta


def fit_gan_anomaly_baseline(
    normal_data: pd.DataFrame,
    lambda_disc: float = 0.1,
    n_steps: int = 250,
    batch_size: int = 64,
    lr: float = 2e-3,
    inv_steps: int = 35,
    inv_lr: float = 0.08,
    seed: int = 42,
) -> GANAnomalyContext:
    """Train an unsupervised GAN on normal operational data only (adapted from Yuan et al., 2020).

    Uses two hidden layers in both G and D, uniform latent prior U(-1, 1)^d,
    n_D = 1 discriminator update per generator update, and normal-set score
    calibration (mean/std) matching Section III of Yuan et al. (IEEE TSG, 2020).
    """
    if normal_data.empty:
        raise ValueError("normal_data must contain at least one row")
    if normal_data.isna().any().any():
        raise ValueError("normal_data must be complete; do not leak event imputation into fitting")

    rng = np.random.default_rng(int(seed))
    values = normal_data.to_numpy(dtype=float)
    n_samples, p = values.shape
    mean = values.mean(axis=0)
    raw_std = values.std(axis=0)
    std = np.where(raw_std < 1e-6, 1.0, raw_std)
    x_norm = (values - mean) / std

    latent_dim = max(4, min(16, p // 2))
    hidden_dim = max(16, min(64, 2 * p))
    generator = _MLP3(latent_dim, hidden_dim, hidden_dim, p, rng=rng)
    discriminator = _MLP3(p, hidden_dim, hidden_dim, 1, rng=rng)

    eff_batch = max(1, min(int(batch_size), n_samples))
    real_target = 0.95

    for _ in range(int(n_steps)):
        idx = rng.integers(0, n_samples, size=eff_batch)
        x_real = x_norm[idx]
        z = rng.uniform(-1.0, 1.0, size=(eff_batch, latent_dim))

        # 1) Discriminator update (n_D = 1, Algorithm 1 of [7])
        x_fake, _ = generator.forward(z)
        d_real_logit, cache_real = discriminator.forward(x_real)
        d_fake_logit, cache_fake = discriminator.forward(x_fake)
        _, grads_real = discriminator.backward((_sigmoid(d_real_logit) - real_target) / eff_batch, cache_real)
        _, grads_fake = discriminator.backward(_sigmoid(d_fake_logit) / eff_batch, cache_fake)
        grads_d = [gr + gf for gr, gf in zip(grads_real, grads_fake)]
        discriminator.adam_step(grads_d, lr=lr)

        # 2) Generator update (non-saturating -log D(G(z)), Algorithm 1 of [7])
        z_g = rng.uniform(-1.0, 1.0, size=(eff_batch, latent_dim))
        x_gen, cache_g = generator.forward(z_g)
        d_gen_logit, cache_dg = discriminator.forward(x_gen)
        d_xgen, _ = discriminator.backward((_sigmoid(d_gen_logit) - 1.0) / eff_batch, cache_dg)
        _, grads_g = generator.backward(d_xgen, cache_g)
        generator.adam_step(grads_g, lr=lr)

    # Precompute a fixed latent pool for fast deterministic multi-start inversion
    init_latents = rng.uniform(-1.0, 1.0, size=(48, latent_dim))
    init_samples, _ = generator.forward(init_latents)

    # Stage II of [7]: calibrate per-variable mean and std of normal-operation scores
    n_cal = min(200, n_samples)
    cal_idx = rng.choice(n_samples, size=n_cal, replace=False) if n_samples > n_cal else np.arange(n_samples)
    x_cal = x_norm[cal_idx]
    mask_cal = np.ones_like(x_cal, dtype=bool)
    _, x_hat_cal = _invert_latent_batch(
        generator, x_cal, mask_cal, init_latents, init_samples,
        n_steps=inv_steps, lr=inv_lr,
    )
    _, _, zeta_cal = _raw_gan_variable_scores(
        discriminator, x_cal, x_hat_cal, mask_cal, lambda_disc=lambda_disc,
    )
    score_mean = zeta_cal.mean(axis=0)
    raw_score_std = zeta_cal.std(axis=0)
    med_std = float(np.median(raw_score_std)) if np.any(raw_score_std > 0) else 1.0
    score_std = np.maximum(raw_score_std, max(0.05 * med_std, 1e-4))

    return GANAnomalyContext(
        columns=tuple(normal_data.columns),
        mean=mean,
        std=std,
        generator=generator,
        discriminator=discriminator,
        latent_dim=latent_dim,
        lambda_disc=float(lambda_disc),
        inv_steps=int(inv_steps),
        inv_lr=float(inv_lr),
        score_mean=score_mean,
        score_std=score_std,
        init_latents=init_latents,
        init_samples=init_samples,
    )


def score_gan_anomaly(
    ctx: GANAnomalyContext,
    event: pd.DataFrame,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Score each observed variable via masked GAN residual + discriminator error."""
    if len(event) != 1:
        raise ValueError("event must contain exactly one anomalous sample")
    if list(event.columns) != list(ctx.columns):
        event = event.reindex(columns=ctx.columns)
    x = event.iloc[0].to_numpy(dtype=float)
    observed = np.isfinite(x)

    if not np.any(observed):
        diag = pd.DataFrame([
            dict(node=name, imputed=True, score=np.nan, residual_error=np.nan,
                 discriminator_error=np.nan, raw_gan_score=np.nan,
                 evidence_source='missing_not_scored')
            for name in ctx.columns
        ])
        return pd.Series(diag.set_index('node')['score']), diag

    x_std = np.where(observed, (x - ctx.mean) / ctx.std, 0.0)[None, :]
    obs_mask = observed[None, :]
    _, x_hat = _invert_latent_batch(
        ctx.generator,
        x_std,
        obs_mask,
        ctx.init_latents,
        ctx.init_samples,
        n_steps=ctx.inv_steps,
        lr=ctx.inv_lr,
    )
    delta_r, delta_d, zeta = _raw_gan_variable_scores(
        ctx.discriminator, x_std, x_hat, obs_mask, lambda_disc=ctx.lambda_disc,
    )
    z_scores = (zeta[0] - ctx.score_mean) / ctx.score_std

    rows = []
    for j, name in enumerate(ctx.columns):
        if not observed[j]:
            rows.append(dict(
                node=name, imputed=True, score=np.nan,
                residual_error=np.nan, discriminator_error=np.nan,
                raw_gan_score=np.nan, evidence_source='missing_not_scored',
            ))
        else:
            rows.append(dict(
                node=name, imputed=False, score=float(z_scores[j]),
                residual_error=float(delta_r[0, j]),
                discriminator_error=float(delta_d[0, j]),
                raw_gan_score=float(zeta[0, j]),
                evidence_source='observed',
            ))
    diag = pd.DataFrame(rows)
    return pd.Series(diag.set_index('node')['score']).sort_values(ascending=False), diag


def run_gan_anomaly_experiment(
    normal_data: pd.DataFrame,
    anomaly_data: pd.DataFrame,
    true_lines: Sequence[int],
    net: Any,
    k_list: Sequence[int] = (1, 3, 5),
    observable_rule: str = 'any',
    ctx: GANAnomalyContext | None = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate the Yuan et al. (2020) GAN comparator on exactly the PAG-RCA trials."""
    ctx = ctx or fit_gan_anomaly_baseline(normal_data, seed=seed)
    sample_rows, diagnostics = [], []
    for i in range(len(anomaly_data)):
        scores, diag = score_gan_anomaly(ctx, anomaly_data.iloc[[i]])
        true_line = int(true_lines[i])
        buses = rank_unique_buses(scores)
        flags = [evaluate_rca_hit(n, true_line, net) for n in buses]
        line_scores, line_details = compute_line_scores(scores, net, return_details=True)
        ranked_lines = line_scores[np.isfinite(line_scores)].index.tolist()
        line_rank = ranked_lines.index(true_line) + 1 if true_line in ranked_lines else np.nan
        observable, status = fault_observability(anomaly_data.iloc[i], net, true_line, observable_rule)
        row = dict(
            sample_id=i,
            true_line=true_line,
            fault_observable=observable,
            fault_obs_status=status,
            n_candidate_buses=len(buses),
            n_candidate_lines=len(ranked_lines),
            line_rank=line_rank,
            line_mrr=0.0 if pd.isna(line_rank) else 1.0 / line_rank,
            n_vars=len(diag),
            n_vars_missing=int(diag['imputed'].sum()),
            mean_line_terminal_evidence=float(line_details['n_terminal_evidence'].mean()),
            true_line_terminal_evidence=int(line_details.loc[true_line, 'n_terminal_evidence']),
            first_hit_rank=(flags.index(True) + 1) if any(flags) else np.nan,
        )
        for k in k_list:
            row[f'hit@{k}'] = bool(any(flags[:k]))
            row[f'line_hit@{k}'] = bool(pd.notna(line_rank) and line_rank <= k)
        diag['sample_id'] = i
        diagnostics.append(diag)
        sample_rows.append(row)
    sample_df = pd.DataFrame(sample_rows)
    return dict(
        ctx=ctx,
        sample_df=sample_df,
        diag_df=pd.concat(diagnostics, ignore_index=True),
        stratified_acc=stratified_accuracy(sample_df, k_list),
    )