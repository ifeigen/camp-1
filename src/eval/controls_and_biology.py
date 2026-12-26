"""Stage 5 Slice S5.7: Negative controls, UQ/conformal bounds, MetMap 500, DepMap Chronos, and 3-tier verdicts.

Implements:
1. Venet (2011) size-matched random signature null (strictly N=1 singscore) & meta-PCNA
   training-fold-fit gene-level OLS residualization + multivariable Cox check (E1.3, W-V1-3).
2. Shortcut & leakage tripwire probes: Modality-Mask-Only and GENE_PANEL OOF AUROC (plan.md §6.3).
3. 5-member Deep Ensemble UQ (mean, Bernoulli JS divergence, logit SD, total variance,
   optional latent Mahalanobis), split-conformal binary intervals (Head 3), Candès et al. (2023)
   IPCW-weighted conformalized survival lower bounds, and Graf IPCW AUROC_error + Risk-Coverage AURC.
4. Counterfactual biological program attribution & dual proliferation ablation audit (Q3b / E3.2).
5. Zero-shot human -> in-vivo MetMap 500 4-view CCLE evaluator with lineage, 3-way proliferation,
   and origin partial Spearman adjustment + pre-registered Kidney divergence control (Q3a / E3.1).
6. DepMap 24Q4 Chronos causal vulnerability evaluator with symmetric universe filter (W-V1-5),
   direction-split driver/suppressor reference sets, blocked contaminated MSigDB sets,
   primary Head 3 p_met + joint 4*n_genes BH-FDR secondary organ family, and 1,000 4D-matched nulls.
7. Pre-registered 3-tier verdict classifier (CONFIRMED / PARTIAL-INCONCLUSIVE / FALSIFIED) across
   all 9 experiments E1.1-E3.3 with zero unassigned numerical gray zones (HB-V1-7).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

from src.contracts import (
    CORE_ORGANS,
    EXPLORATORY_ORGANS,
    IPCW_MIN_G_TAU,
    IPCW_MIN_N_AT_RISK,
    SHORTCUT_PROBE_MAX_AUROC,
    Verdict,
)

# ---------------------------------------------------------------------------
# Canonical biological reference constants (plan.md §2, §4; deep-research-result.md §4.2)
# ---------------------------------------------------------------------------
CANONICAL_MSG_SUPPRESSORS: frozenset[str] = frozenset(
    {
        "NME1",
        "CD82",
        "KISS1",
        "BRMS1",
        "MAP2K4",
        "ARHGDIB",
        "PEBP1",
        "CDH1",
        "TIMP1",
        "TIMP2",
        "TIMP3",
        "GATA3",
        "MTSS1",
    }
)

BANNED_CONTAMINATED_MSIGDB_SETS: frozenset[str] = frozenset(
    {
        "BIDUS_METASTASIS_UP",
        "WINNEPENNINCKX_MELANOMA_METASTASIS_UP",
        "VANTVEER_BREAST_CANCER_METASTASIS_DN",
    }
)

PROLIFERATION_PATHWAY_NAMES: tuple[str, ...] = (
    "HALLMARK_E2F_TARGETS",
    "HALLMARK_G2M_CHECKPOINT",
    "HALLMARK_MITOTIC_SPINDLE",
    "HALLMARK_MYC_TARGETS_V1",
    "HALLMARK_MYC_TARGETS_V2",
    "E2F_TARGETS",
    "G2M_CHECKPOINT",
    "MITOTIC_SPINDLE",
    "MYC_TARGETS_V1",
    "MYC_TARGETS_V2",
)

DEFAULT_METMAP_VIEWS: tuple[str, ...] = (
    "DNA_IMPACT468",
    "RNA_only",
    "RNA_DNA",
    "RNA_DNA_Prot",
)

METMAP_4D_MATCH_COLS: tuple[str, ...] = (
    "mean_chronos",
    "sd_chronos",
    "r_chronos_growth",
    "mean_ccle_expr",
)

_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# Internal statistical & single-sample utilities (strictly self-contained)
# ---------------------------------------------------------------------------
def benjamini_hochberg_fdr(
    p_values: Sequence[float] | np.ndarray,
    n_total_tests: Optional[int] = None,
) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR q-values, supporting joint M = n_total_tests.

    NaN p-values are preserved as NaN. When ``n_total_tests`` is supplied (e.g.,
    ``4 * n_genes`` for the 4-organ secondary family), denominators use that exact
    family size rather than only the length of ``p_values``.
    """
    p = np.asarray(p_values, dtype=np.float64)
    q = np.full_like(p, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        return q

    m = int(n_total_tests) if n_total_tests is not None else n_valid
    if m < n_valid:
        raise ValueError(f"n_total_tests ({m}) cannot be smaller than valid p-values ({n_valid}).")

    p_valid = np.clip(p[valid], 0.0, 1.0)
    order = np.argsort(p_valid, kind="mergesort")
    ranked_p = p_valid[order]
    ranks = np.arange(1, n_valid + 1, dtype=np.float64)
    raw_q = ranked_p * (float(m) / ranks)
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    monotone_q = np.clip(monotone_q, 0.0, 1.0)

    q_valid = np.empty(n_valid, dtype=np.float64)
    q_valid[order] = monotone_q
    q[valid] = q_valid
    return q


def _precompute_sample_ranks_n1(expr_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly per-sample (N=1) ascending average ranks (1..N_i).

    Parameters
    ----------
    expr_values : np.ndarray of shape (n_samples, n_genes)
        Expression matrix with samples on rows and genes on columns.

    Returns
    -------
    ranks : np.ndarray of shape (n_samples, n_genes)
        Ascending 1-indexed average ranks per sample (NaN where input is NaN).
    n_valid : np.ndarray of shape (n_samples,)
        Number of finite genes per sample.
    """
    arr = np.asarray(expr_values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expr_values must be 2D (n_samples, n_genes); got shape {arr.shape}.")
    n_samples, n_genes = arr.shape
    ranks = np.full((n_samples, n_genes), np.nan, dtype=np.float64)
    n_valid = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        row = arr[i]
        finite = np.isfinite(row)
        cnt = int(np.sum(finite))
        n_valid[i] = cnt
        if cnt > 0:
            ranks[i, finite] = stats.rankdata(row[finite], method="average")
    return ranks, n_valid


def _singscore_from_ranks(
    ranks: np.ndarray,
    n_valid: np.ndarray,
    up_indices: np.ndarray,
    down_indices: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute strictly N=1 Foroutan et al. (2018) singscore from precomputed sample ranks."""
    n_samples = ranks.shape[0]
    scores = np.zeros(n_samples, dtype=np.float64)

    def _directional_score(col_idx: np.ndarray, invert: bool) -> np.ndarray:
        if len(col_idx) == 0:
            return np.full(n_samples, np.nan, dtype=np.float64)
        sub = ranks[:, col_idx]
        if invert:
            # Descending rank = (N_i + 1) - ascending_rank
            sub = (n_valid[:, None] + 1.0) - sub
        valid_mask = np.isfinite(sub)
        n_g = np.sum(valid_mask, axis=1).astype(np.float64)
        denom = n_valid.astype(np.float64) - n_g
        out = np.full(n_samples, np.nan, dtype=np.float64)
        ok = (n_g > 0.0) & (denom > 0.0)
        if np.any(ok):
            sum_r = np.nansum(sub[ok], axis=1)
            mean_r = sum_r / n_g[ok]
            s_min = (n_g[ok] + 1.0) / 2.0
            out[ok] = ((mean_r - s_min) / denom[ok]) - 0.5
        return out

    up_scores = _directional_score(np.asarray(up_indices, dtype=np.int64), invert=False)
    if down_indices is None or len(down_indices) == 0:
        return up_scores
    down_scores = _directional_score(np.asarray(down_indices, dtype=np.int64), invert=True)
    scores = up_scores + down_scores
    return scores


def compute_singscore_n1(
    expr_df: pd.DataFrame,
    up_genes: Sequence[str],
    down_genes: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Strictly single-sample (N=1) singscore (Foroutan et al., BMC Bioinformatics 2018).

    Ranks genes independently within each sample (rows = samples, columns = genes).
    Zero cross-sample statistics are used.
    """
    if not isinstance(expr_df, pd.DataFrame):
        raise TypeError("expr_df must be a pandas DataFrame with gene symbols as columns.")
    col_to_idx = {str(c): idx for idx, c in enumerate(expr_df.columns)}
    up_idx = [col_to_idx[g] for g in dict.fromkeys(up_genes) if g in col_to_idx]
    down_idx = (
        [col_to_idx[g] for g in dict.fromkeys(down_genes) if g in col_to_idx]
        if down_genes is not None
        else None
    )
    ranks, n_valid = _precompute_sample_ranks_n1(expr_df.to_numpy(dtype=np.float64))
    return _singscore_from_ranks(
        ranks,
        n_valid,
        np.asarray(up_idx, dtype=np.int64),
        np.asarray(down_idx, dtype=np.int64) if down_idx is not None else None,
    )


def _kaplan_meier_censoring_survival(
    times: np.ndarray,
    events: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Kaplan-Meier survival function G(t) = P(C > t) for censoring (event == 0).

    Returns sorted unique censoring jump times ``t_unique`` and right-continuous
    survival probabilities ``g_vals = G(t_unique)``.
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int64)
    c_event = (e == 0).astype(np.int64)

    order = np.argsort(t, kind="mergesort")
    t_sorted = t[order]
    c_sorted = c_event[order]

    uniq_t, idx_first, counts = np.unique(t_sorted, return_index=True, return_counts=True)
    n_total = len(t_sorted)
    n_at_risk = n_total - idx_first
    c_at_t = np.add.reduceat(c_sorted, idx_first)

    # Product-limit estimator for G(t)
    hazard = np.divide(c_at_t, n_at_risk, out=np.zeros_like(c_at_t, dtype=np.float64), where=n_at_risk > 0)
    surv = np.cumprod(1.0 - hazard)
    return uniq_t, surv


def _eval_km_left_limit(
    uniq_t: np.ndarray,
    surv: np.ndarray,
    query_t: np.ndarray,
) -> np.ndarray:
    """Evaluate left-continuous limit G(t-) = lim_{u -> t^-} G(u) at query times."""
    q = np.asarray(query_t, dtype=np.float64)
    if len(uniq_t) == 0:
        return np.ones_like(q, dtype=np.float64)
    # Index of last jump strictly before query_t
    idx = np.searchsorted(uniq_t, q, side="left") - 1
    out = np.ones_like(q, dtype=np.float64)
    valid = idx >= 0
    out[valid] = surv[idx[valid]]
    return out


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Compute weighted quantile for non-negative weights (right-continuous inverse CDF)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(w) & (w > 0.0)
    v = v[mask]
    w = w[mask]
    if len(v) == 0:
        return float("nan")
    order = np.argsort(v, kind="mergesort")
    v_sorted = v[order]
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted) / np.sum(w_sorted)
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(idx, len(v_sorted) - 1)
    return float(v_sorted[idx])


def _normalize_folds(
    folds: Any,
    n_samples: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Accept either 1D fold-ID array (length N) or iterable of (train_idx, val_idx) pairs."""
    if isinstance(folds, (np.ndarray, pd.Series, list, tuple)):
        if len(folds) == n_samples and not (
            isinstance(folds[0], (tuple, list, np.ndarray)) and len(folds[0]) == 2
        ):
            fold_arr = np.asarray(folds)
            unique_folds = np.unique(fold_arr)
            splits: list[tuple[np.ndarray, np.ndarray]] = []
            for f in unique_folds:
                val_idx = np.flatnonzero(fold_arr == f)
                train_idx = np.flatnonzero(fold_arr != f)
                splits.append((train_idx, val_idx))
            return splits
    splits = [(np.asarray(tr, dtype=np.int64), np.asarray(va, dtype=np.int64)) for tr, va in folds]
    if not splits:
        raise ValueError("folds must contain at least one train/val split.")
    return splits


# ===========================================================================
# 1. Venet (2011) Random Signatures & meta-PCNA Controls (E1.3, W-V1-3)
# ===========================================================================
@dataclass(frozen=True)
class VenetNullResult:
    """Result of Venet (2011) size-matched random signature null evaluation."""

    null_metrics: np.ndarray
    obs_metric: Optional[float]
    p_emp: float
    n_ge_obs: int
    n_random: int
    n_genes_sig: int
    seed: int
    null_mean: float
    null_sd: float
    null_q95: float
    passed: Optional[bool]

    def compute_p_emp(self, obs_metric: float) -> float:
        """Compute exact empirical p-value (1 + sum(null >= obs)) / (n_random + 1)."""
        n_ge = int(np.sum(self.null_metrics >= float(obs_metric)))
        return float((1 + n_ge) / (self.n_random + 1))


@dataclass(frozen=True)
class MetaPCNAResidualizer:
    """Training-fold-fit gene-level OLS residualizer against meta-PCNA (zero test leakage)."""

    gene_names: tuple[str, ...]
    intercepts: np.ndarray
    slopes: np.ndarray
    gene_means: np.ndarray
    meta_pcna_mean: float
    n_train: int

    def transform(
        self,
        expr: pd.DataFrame | np.ndarray,
        meta_pcna_scores: pd.Series | np.ndarray,
        preserve_gene_mean: bool = True,
    ) -> pd.DataFrame | np.ndarray:
        """Apply frozen training-fold OLS slopes to remove meta-PCNA linear component."""
        return apply_meta_pcna_residualizer(
            expr,
            meta_pcna_scores,
            self,
            preserve_gene_mean=preserve_gene_mean,
        )


@dataclass(frozen=True)
class MetaPCNACoxResult:
    """Multivariable Cox proportional hazards audit adjusting for meta-PCNA + clinical covariates."""

    hr: float
    log_hr: float
    ci_lower: float
    ci_upper: float
    p_value: float
    z_score: float
    meta_pcna_hr: float
    meta_pcna_p_value: float
    n_samples: int
    n_events: int
    passed: bool


def load_meta_pcna_genes(
    path: Union[str, Path] = "data/venet_meta_pcna_131.json",
) -> tuple[str, ...]:
    """Load the exact 129 verified Venet (2011) meta-PCNA gene symbols."""
    p = Path(path)
    if not p.exists():
        candidate = Path(__file__).resolve().parents[2] / path
        if candidate.exists():
            p = candidate
        else:
            raise FileNotFoundError(f"meta-PCNA JSON not found at {path} or {candidate}")

    payload = json.loads(p.read_text(encoding="utf-8"))
    symbols = payload.get("symbols")
    if not isinstance(symbols, list) or len(symbols) == 0:
        raise ValueError(f"Invalid meta-PCNA JSON format in {p}: missing non-empty 'symbols' list.")

    unique_symbols = tuple(dict.fromkeys(str(s).strip() for s in symbols if str(s).strip()))
    expected_n = payload.get("n_symbols", 129)
    if len(unique_symbols) != int(expected_n):
        raise ValueError(
            f"meta-PCNA symbol count mismatch in {p}: got {len(unique_symbols)}, expected {expected_n}."
        )
    return unique_symbols


def run_venet_random_signature_null(
    expr_df: pd.DataFrame,
    n_genes_sig: int,
    score_fn: Callable[[np.ndarray], float],
    n_random: int = 100,
    seed: int = 42,
    obs_metric: Optional[float] = None,
    obs_genes: Optional[Sequence[str]] = None,
) -> VenetNullResult:
    """Evaluate 100 size-matched random signatures via strictly N=1 singscore.

    Computes exact empirical p-value ``p_emp = (1 + sum(null >= obs)) / (n_random + 1)``
    (equals ``(1 + sum) / 101`` for ``n_random = 100``).
    """
    if not isinstance(expr_df, pd.DataFrame):
        raise TypeError("expr_df must be a pandas DataFrame (samples x genes).")
    n_genes_total = expr_df.shape[1]
    if n_genes_sig < 1 or n_genes_sig >= n_genes_total:
        raise ValueError(
            f"n_genes_sig ({n_genes_sig}) must satisfy 1 <= n_genes_sig < n_genes_total ({n_genes_total})."
        )
    if n_random < 1:
        raise ValueError("n_random must be >= 1.")

    ranks, n_valid = _precompute_sample_ranks_n1(expr_df.to_numpy(dtype=np.float64))

    resolved_obs: Optional[float] = None if obs_metric is None else float(obs_metric)
    if resolved_obs is None and obs_genes is not None:
        col_to_idx = {str(c): idx for idx, c in enumerate(expr_df.columns)}
        obs_idx = np.asarray(
            [col_to_idx[g] for g in dict.fromkeys(obs_genes) if g in col_to_idx],
            dtype=np.int64,
        )
        if len(obs_idx) == 0:
            raise ValueError("None of obs_genes were found in expr_df columns.")
        obs_sig_scores = _singscore_from_ranks(ranks, n_valid, obs_idx)
        resolved_obs = float(score_fn(obs_sig_scores))

    rng = np.random.default_rng(seed)
    null_metrics = np.empty(n_random, dtype=np.float64)
    for r in range(n_random):
        sampled_idx = rng.choice(n_genes_total, size=n_genes_sig, replace=False)
        sig_scores = _singscore_from_ranks(ranks, n_valid, sampled_idx)
        null_metrics[r] = float(score_fn(sig_scores))

    if resolved_obs is not None:
        n_ge_obs = int(np.sum(null_metrics >= resolved_obs))
        p_emp = float((1 + n_ge_obs) / (n_random + 1))
        passed: Optional[bool] = bool(p_emp < 0.05)
    else:
        n_ge_obs = 0
        p_emp = float("nan")
        passed = None

    return VenetNullResult(
        null_metrics=null_metrics,
        obs_metric=resolved_obs,
        p_emp=p_emp,
        n_ge_obs=n_ge_obs,
        n_random=n_random,
        n_genes_sig=n_genes_sig,
        seed=seed,
        null_mean=float(np.mean(null_metrics)),
        null_sd=float(np.std(null_metrics, ddof=0)),
        null_q95=float(np.quantile(null_metrics, 0.95)),
        passed=passed,
    )


def fit_meta_pcna_residualizer(
    train_expr: pd.DataFrame | np.ndarray,
    meta_pcna_scores: pd.Series | np.ndarray,
) -> MetaPCNAResidualizer:
    """Fit gene-level OLS residualizer against meta-PCNA strictly on training samples."""
    if isinstance(train_expr, pd.DataFrame):
        gene_names = tuple(str(c) for c in train_expr.columns)
        x = train_expr.to_numpy(dtype=np.float64)
    else:
        x = np.asarray(train_expr, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError(f"train_expr must be 2D; got shape {x.shape}.")
        gene_names = tuple(f"G{i}" for i in range(x.shape[1]))

    m = np.asarray(meta_pcna_scores, dtype=np.float64).reshape(-1)
    if x.shape[0] != len(m):
        raise ValueError(
            f"Row count mismatch: train_expr has {x.shape[0]} rows, meta_pcna_scores has {len(m)}."
        )
    valid_m = np.isfinite(m)
    if int(np.sum(valid_m)) < 3:
        raise ValueError("Need at least 3 finite meta_pcna_scores to fit OLS residualizer.")

    x_sub = x[valid_m]
    m_sub = m[valid_m]
    n_train, n_genes = x_sub.shape
    m_mean = float(np.mean(m_sub))

    slopes = np.zeros(n_genes, dtype=np.float64)
    intercepts = np.zeros(n_genes, dtype=np.float64)
    gene_means = np.zeros(n_genes, dtype=np.float64)

    if np.all(np.isfinite(x_sub)):
        dm = m_sub - m_mean
        var_m = float(np.dot(dm, dm))
        gene_means = np.mean(x_sub, axis=0)
        if var_m > _EPS:
            dx = x_sub - gene_means[None, :]
            slopes = (dm @ dx) / var_m
        intercepts = gene_means - slopes * m_mean
    else:
        for j in range(n_genes):
            col = x_sub[:, j]
            ok = np.isfinite(col)
            if int(np.sum(ok)) < 2:
                gene_means[j] = float(np.nanmean(col)) if np.any(ok) else 0.0
                intercepts[j] = gene_means[j]
                slopes[j] = 0.0
                continue
            mj = m_sub[ok]
            xj = col[ok]
            mj_mean = float(np.mean(mj))
            xj_mean = float(np.mean(xj))
            dmj = mj - mj_mean
            var_mj = float(np.dot(dmj, dmj))
            slope_j = float(np.dot(dmj, xj - xj_mean) / var_mj) if var_mj > _EPS else 0.0
            gene_means[j] = xj_mean
            slopes[j] = slope_j
            intercepts[j] = xj_mean - slope_j * mj_mean

    return MetaPCNAResidualizer(
        gene_names=gene_names,
        intercepts=intercepts,
        slopes=slopes,
        gene_means=gene_means,
        meta_pcna_mean=m_mean,
        n_train=n_train,
    )


def apply_meta_pcna_residualizer(
    expr: pd.DataFrame | np.ndarray,
    meta_pcna_scores: pd.Series | np.ndarray,
    residualizer: MetaPCNAResidualizer,
    preserve_gene_mean: bool = True,
) -> pd.DataFrame | np.ndarray:
    """Apply a training-fit MetaPCNAResidualizer to train or unseen test expression data.

    Never refits parameters on ``expr`` (zero target/test leakage).
    When ``preserve_gene_mean=True`` (default), subtracts ``slope_g * (m_i - m_train_mean)``
    which removes the linear meta-PCNA correlation (r == 0 on train) while preserving each
    gene's baseline scale for downstream N=1 singscore ranking.
    """
    is_df = isinstance(expr, pd.DataFrame)
    if is_df:
        x = expr.loc[:, list(residualizer.gene_names)].to_numpy(dtype=np.float64, copy=True)
    else:
        x = np.asarray(expr, dtype=np.float64).copy()
        if x.ndim != 2 or x.shape[1] != len(residualizer.gene_names):
            raise ValueError(
                f"expr shape {x.shape} does not match residualizer width {len(residualizer.gene_names)}."
            )

    m = np.asarray(meta_pcna_scores, dtype=np.float64).reshape(-1)
    if x.shape[0] != len(m):
        raise ValueError(
            f"Row count mismatch: expr has {x.shape[0]} rows, meta_pcna_scores has {len(m)}."
        )

    if preserve_gene_mean:
        adjustment = (m - residualizer.meta_pcna_mean)[:, None] * residualizer.slopes[None, :]
        resid = x - adjustment
    else:
        pred = residualizer.intercepts[None, :] + m[:, None] * residualizer.slopes[None, :]
        resid = x - pred

    if is_df:
        return pd.DataFrame(resid, index=expr.index, columns=list(residualizer.gene_names))
    return resid


def multivariable_meta_pcna_cox_check(
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    pred_score: Sequence[float] | np.ndarray,
    meta_pcna_score: Sequence[float] | np.ndarray,
    clinical_covariates: Optional[pd.DataFrame | np.ndarray] = None,
    cause_of_interest: int = 1,
    standardize: bool = True,
) -> MetaPCNACoxResult:
    """Fit multivariable Cox PH model testing pred_score independence from meta-PCNA + clinicals."""
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e_raw = np.asarray(events, dtype=np.int64).reshape(-1)
    e = (e_raw == int(cause_of_interest)).astype(np.int64)
    s = np.asarray(pred_score, dtype=np.float64).reshape(-1)
    m = np.asarray(meta_pcna_score, dtype=np.float64).reshape(-1)

    n = len(t)
    if not (len(e) == n and len(s) == n and len(m) == n):
        raise ValueError("times, events, pred_score, and meta_pcna_score must have equal length.")

    df = pd.DataFrame(
        {
            "duration": t,
            "event": e,
            "pred_score": s,
            "meta_pcna": m,
        }
    )

    cov_cols = ["pred_score", "meta_pcna"]
    if clinical_covariates is not None:
        if isinstance(clinical_covariates, pd.DataFrame):
            clin_df = pd.get_dummies(clinical_covariates.reset_index(drop=True), drop_first=True, dtype=float)
        else:
            arr = np.asarray(clinical_covariates, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            clin_df = pd.DataFrame(arr, columns=[f"clin_{i}" for i in range(arr.shape[1])])
        if len(clin_df) != n:
            raise ValueError("clinical_covariates row count does not match times.")
        for col in clin_df.columns:
            safe_col = f"cov_{col}" if col in df.columns else str(col)
            df[safe_col] = clin_df[col].to_numpy(dtype=np.float64)
            cov_cols.append(safe_col)

    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[df["duration"] >= 0.0]
    if len(df) < 10 or int(df["event"].sum()) < 2:
        raise ValueError(
            f"Insufficient complete-case data for Cox PH: n={len(df)}, events={int(df['event'].sum())}."
        )

    # Drop zero-variance clinical covariates (never drop pred_score/meta_pcna unless degenerate)
    keep_cols = ["duration", "event", "pred_score", "meta_pcna"]
    for col in cov_cols[2:]:
        if float(df[col].std(ddof=0)) > _EPS:
            keep_cols.append(col)
    df = df[keep_cols].copy()

    if standardize:
        for col in keep_cols[2:]:
            sd = float(df[col].std(ddof=0))
            if sd > _EPS:
                df[col] = (df[col] - float(df[col].mean())) / sd

    cph = CoxPHFitter(penalizer=0.0)
    try:
        cph.fit(df, duration_col="duration", event_col="event")
    except Exception:
        cph = CoxPHFitter(penalizer=1e-3)
        cph.fit(df, duration_col="duration", event_col="event")

    summary = cph.summary
    log_hr = float(summary.loc["pred_score", "coef"])
    hr = float(summary.loc["pred_score", "exp(coef)"])
    ci_lower = float(summary.loc["pred_score", "exp(coef) lower 95%"])
    ci_upper = float(summary.loc["pred_score", "exp(coef) upper 95%"])
    p_val = float(summary.loc["pred_score", "p"])
    z_val = float(summary.loc["pred_score", "z"])

    meta_hr = float(summary.loc["meta_pcna", "exp(coef)"])
    meta_p = float(summary.loc["meta_pcna", "p"])

    return MetaPCNACoxResult(
        hr=hr,
        log_hr=log_hr,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        p_value=p_val,
        z_score=z_val,
        meta_pcna_hr=meta_hr,
        meta_pcna_p_value=meta_p,
        n_samples=len(df),
        n_events=int(df["event"].sum()),
        passed=bool(p_val < 0.05 and hr > 1.0),
    )


# ===========================================================================
# 2. Shortcut & Leakage Probes (plan.md §6.3)
# ===========================================================================
@dataclass(frozen=True)
class ShortcutProbeResult:
    """Result of an OOF shortcut / leakage tripwire probe (threshold <= 0.60)."""

    probe_name: str
    oof_auroc: float
    fold_aurocs: tuple[float, ...]
    max_auroc: float
    passed: bool
    tripwire_triggered: bool
    oof_probs: np.ndarray
    n_samples: int
    n_positive: int


def _run_linear_oof_probe(
    X_features: np.ndarray,
    y_binary: np.ndarray,
    folds: Any,
    probe_name: str,
    max_auroc: float = SHORTCUT_PROBE_MAX_AUROC,
    seed: int = 42,
    categorical_encoder: bool = False,
) -> ShortcutProbeResult:
    y = np.asarray(y_binary, dtype=np.int64).reshape(-1)
    n = len(y)
    splits = _normalize_folds(folds, n)

    oof_probs = np.full(n, np.nan, dtype=np.float64)
    fold_aurocs: list[float] = []

    for tr_idx, va_idx in splits:
        y_tr = y[tr_idx]
        y_va = y[va_idx]

        if categorical_encoder:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            x_tr = enc.fit_transform(X_features[tr_idx].reshape(-1, 1))
            x_va = enc.transform(X_features[va_idx].reshape(-1, 1))
        else:
            x_tr = np.asarray(X_features[tr_idx], dtype=np.float64)
            x_va = np.asarray(X_features[va_idx], dtype=np.float64)

        if len(np.unique(y_tr)) < 2 or x_tr.shape[1] == 0 or np.all(np.std(x_tr, axis=0) <= _EPS):
            p_va = np.full(len(va_idx), float(np.mean(y_tr)), dtype=np.float64)
        else:
            clf = LogisticRegression(max_iter=1000, random_state=seed)
            clf.fit(x_tr, y_tr)
            p_va = clf.predict_proba(x_va)[:, 1]

        oof_probs[va_idx] = p_va
        if len(np.unique(y_va)) == 2:
            fold_aurocs.append(float(roc_auc_score(y_va, p_va)))
        else:
            fold_aurocs.append(float("nan"))

    valid = np.isfinite(oof_probs)
    if int(np.sum(valid)) == 0 or len(np.unique(y[valid])) < 2:
        oof_auroc = 0.5
    else:
        oof_auroc = float(roc_auc_score(y[valid], oof_probs[valid]))

    passed = bool(oof_auroc <= float(max_auroc))
    return ShortcutProbeResult(
        probe_name=probe_name,
        oof_auroc=oof_auroc,
        fold_aurocs=tuple(fold_aurocs),
        max_auroc=float(max_auroc),
        passed=passed,
        tripwire_triggered=not passed,
        oof_probs=oof_probs,
        n_samples=n,
        n_positive=int(np.sum(y == 1)),
    )


def run_modality_mask_shortcut_probe(
    observed_modality_flags: np.ndarray | pd.DataFrame,
    y_binary: Sequence[int] | np.ndarray,
    folds: Any,
    max_auroc: float = SHORTCUT_PROBE_MAX_AUROC,
    seed: int = 42,
) -> ShortcutProbeResult:
    """Modality-Mask-Only Null Classifier shortcut probe (tripwire: OOF AUROC <= 0.60)."""
    x = np.asarray(observed_modality_flags, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    y = np.asarray(y_binary, dtype=np.int64).reshape(-1)
    if x.shape[0] != len(y):
        raise ValueError("observed_modality_flags and y_binary must have equal length.")
    return _run_linear_oof_probe(
        X_features=x,
        y_binary=y,
        folds=folds,
        probe_name="modality_mask_shortcut_probe",
        max_auroc=max_auroc,
        seed=seed,
        categorical_encoder=False,
    )


def run_gene_panel_shortcut_probe(
    gene_panels: Sequence[str] | np.ndarray | pd.Series,
    y_binary: Sequence[int] | np.ndarray,
    folds: Any,
    max_auroc: float = SHORTCUT_PROBE_MAX_AUROC,
    seed: int = 42,
) -> ShortcutProbeResult:
    """GENE_PANEL leakage probe (IMPACT341/410/468; tripwire: OOF AUROC <= 0.60)."""
    panels = np.asarray([str(g) for g in gene_panels], dtype=object)
    y = np.asarray(y_binary, dtype=np.int64).reshape(-1)
    if len(panels) != len(y):
        raise ValueError("gene_panels and y_binary must have equal length.")
    return _run_linear_oof_probe(
        X_features=panels,
        y_binary=y,
        folds=folds,
        probe_name="gene_panel_shortcut_probe",
        max_auroc=max_auroc,
        seed=seed,
        categorical_encoder=True,
    )


# ===========================================================================
# 3. Deep Ensemble UQ, Split-Conformal & IPCW Conformalized Survival
# ===========================================================================
@dataclass(frozen=True)
class EnsembleUQResult:
    """Aggregated predictions and uncertainty metrics for a Deep Ensemble."""

    mean_prob: np.ndarray
    js_divergence: np.ndarray
    logit_sd: np.ndarray
    epistemic_var: np.ndarray
    aleatoric_var: np.ndarray
    total_var: np.ndarray
    mahalanobis_distance: Optional[np.ndarray] = None


@dataclass(frozen=True)
class SplitConformalBinaryResult:
    """Split-conformal prediction intervals & sets for binary outcomes (Head 3)."""

    lower: np.ndarray
    upper: np.ndarray
    include_zero: np.ndarray
    include_one: np.ndarray
    set_size: np.ndarray
    q_hat: float
    alpha: float
    n_cal: int


@dataclass(frozen=True)
class IPCWConformalSurvivalResult:
    """Candès et al. (2023) IPCW-weighted conformalized survival lower predictive bounds."""

    lower_bounds: np.ndarray
    q_hat: float
    tau: float
    alpha: float
    n_cal_total: int
    n_cal_observed: int
    g_tau: float
    n_at_risk_tau: int
    ipcw_stable: bool


@dataclass(frozen=True)
class IPCWErrorUQResult:
    """Graf IPCW-weighted top-quartile error AUROC and Risk-Coverage AURC (E1.3)."""

    auroc_error: float
    aurc: float
    aurc_random: float
    aurc_gain: float
    brier_full: float
    q75_residual: float
    g_tau: float
    n_at_risk_tau: int
    ipcw_stable: bool


def _bernoulli_entropy(p: np.ndarray) -> np.ndarray:
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def aggregate_deep_ensemble(
    member_probs: np.ndarray | Sequence[np.ndarray],
    member_latents: Optional[np.ndarray] = None,
    train_latents: Optional[np.ndarray] = None,
    eps: float = 1e-7,
    cov_ridge: float = 1e-4,
) -> EnsembleUQResult:
    """Aggregate M-member Deep Ensemble probabilities into epistemic & total UQ metrics.

    Parameters
    ----------
    member_probs : array-like of shape (M, N) or (M, N, K)
        Predicted probabilities from M ensemble members.
    member_latents : optional array-like of shape (N, D) or (M, N, D)
        Pooled latent representations for OOD Mahalanobis distance.
    train_latents : optional array-like of shape (N_train, D)
        In-distribution training latents used to fit mean and regularized covariance.
    """
    probs = np.asarray(member_probs, dtype=np.float64)
    if probs.ndim < 2:
        raise ValueError(f"member_probs must have shape (M, N[, K]); got {probs.shape}.")

    probs_clipped = np.clip(probs, eps, 1.0 - eps)
    mean_prob = np.mean(probs_clipped, axis=0)

    # Bernoulli Jensen-Shannon divergence: H(mean_p) - mean(H(p_m)) >= 0
    h_mean = _bernoulli_entropy(mean_prob)
    mean_h = np.mean(_bernoulli_entropy(probs_clipped), axis=0)
    js_div = np.maximum(0.0, h_mean - mean_h)

    logits = np.log(probs_clipped / (1.0 - probs_clipped))
    logit_sd = np.std(logits, axis=0, ddof=0)

    epistemic_var = np.var(probs_clipped, axis=0, ddof=0)
    aleatoric_var = np.mean(probs_clipped * (1.0 - probs_clipped), axis=0)
    total_var = mean_prob * (1.0 - mean_prob)

    mahal: Optional[np.ndarray] = None
    if member_latents is not None and train_latents is not None:
        z_test = np.asarray(member_latents, dtype=np.float64)
        if z_test.ndim == 3:
            z_test = np.mean(z_test, axis=0)
        z_tr = np.asarray(train_latents, dtype=np.float64)
        if z_tr.ndim == 3:
            z_tr = np.mean(z_tr, axis=0)
        if z_test.ndim != 2 or z_tr.ndim != 2 or z_test.shape[1] != z_tr.shape[1]:
            raise ValueError("member_latents and train_latents must share latent dimension D.")

        mu = np.mean(z_tr, axis=0)
        d = z_tr.shape[1]
        cov = np.cov(z_tr, rowvar=False) if z_tr.shape[0] > 1 else np.eye(d, dtype=np.float64)
        cov = np.atleast_2d(cov)
        trace_scale = float(np.trace(cov)) / float(max(d, 1))
        reg = max(cov_ridge * max(trace_scale, 1.0), 1e-6)
        cov_reg = cov + reg * np.eye(d, dtype=np.float64)
        cov_inv = np.linalg.pinv(cov_reg)
        diff = z_test - mu[None, :]
        sq_dist = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)
        mahal = np.sqrt(np.maximum(0.0, sq_dist))

    return EnsembleUQResult(
        mean_prob=mean_prob,
        js_divergence=js_div,
        logit_sd=logit_sd,
        epistemic_var=epistemic_var,
        aleatoric_var=aleatoric_var,
        total_var=total_var,
        mahalanobis_distance=mahal,
    )


def split_conformal_binary_intervals(
    cal_probs: Sequence[float] | np.ndarray,
    cal_y: Sequence[int] | np.ndarray,
    test_probs: Sequence[float] | np.ndarray,
    alpha: float = 0.10,
) -> SplitConformalBinaryResult:
    """Finite-sample split-conformal intervals & prediction sets for binary Head 3 probabilities."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1); got {alpha}.")
    p_cal = np.clip(np.asarray(cal_probs, dtype=np.float64).reshape(-1), 0.0, 1.0)
    y_cal = np.asarray(cal_y, dtype=np.float64).reshape(-1)
    p_test = np.clip(np.asarray(test_probs, dtype=np.float64).reshape(-1), 0.0, 1.0)

    if len(p_cal) != len(y_cal) or len(p_cal) == 0:
        raise ValueError("cal_probs and cal_y must be non-empty arrays of equal length.")

    n_cal = len(p_cal)
    # LAC / probability residual nonconformity score: |y_i - p_i|
    scores = np.abs(y_cal - p_cal)
    sorted_scores = np.sort(scores)
    k = int(math.ceil((n_cal + 1) * (1.0 - alpha)))
    q_hat = 1.0 if k > n_cal else float(sorted_scores[max(k - 1, 0)])

    lower = np.clip(p_test - q_hat, 0.0, 1.0)
    upper = np.clip(p_test + q_hat, 0.0, 1.0)
    include_zero = p_test <= q_hat + 1e-12
    include_one = (1.0 - p_test) <= q_hat + 1e-12
    set_size = include_zero.astype(np.int64) + include_one.astype(np.int64)

    return SplitConformalBinaryResult(
        lower=lower,
        upper=upper,
        include_zero=include_zero,
        include_one=include_one,
        set_size=set_size,
        q_hat=q_hat,
        alpha=float(alpha),
        n_cal=n_cal,
    )


def ipcw_conformal_survival_lower_bounds(
    cal_times: Sequence[float] | np.ndarray,
    cal_events: Sequence[int] | np.ndarray,
    cal_scores: Sequence[float] | np.ndarray,
    test_scores: Sequence[float] | np.ndarray,
    tau: float,
    alpha: float = 0.10,
    score_mode: str = "time",
    min_g: float = IPCW_MIN_G_TAU,
) -> IPCWConformalSurvivalResult:
    """Candès et al. (JRSS-B 2023) IPCW-weighted conformalized survival lower bounds.

    Constructs lower predictive bounds ``L(X_test) in [0, tau]`` for the truncated
    survival time ``min(T_test, tau)`` using Kaplan-Meier IPCW weights for right-censored
    calibration data.

    Parameters
    ----------
    cal_times : observed times on calibration set.
    cal_events : event indicators (0 = censored, 1 = event of interest, 2 = competing event).
    cal_scores : model predictions on calibration set. When ``score_mode == "time"``
        (default), higher values indicate longer predicted survival time. When
        ``score_mode == "risk"``, scores are risk probabilities in [0, 1] mapped to
        ``tau * (1 - score)``.
    test_scores : model predictions on test set (same scale as ``cal_scores``).
    tau : evaluation truncation horizon (> 0).
    alpha : miscoverage level in (0, 1), default 0.10 (90% lower bound).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1); got {alpha}.")
    if tau <= 0.0:
        raise ValueError(f"tau must be > 0; got {tau}.")

    t_cal = np.asarray(cal_times, dtype=np.float64).reshape(-1)
    e_cal = np.asarray(cal_events, dtype=np.int64).reshape(-1)
    s_cal = np.asarray(cal_scores, dtype=np.float64).reshape(-1)
    s_test = np.asarray(test_scores, dtype=np.float64).reshape(-1)

    n_cal = len(t_cal)
    if not (len(e_cal) == n_cal and len(s_cal) == n_cal and n_cal > 0):
        raise ValueError("cal_times, cal_events, and cal_scores must be non-empty and equal length.")

    if score_mode == "risk":
        f_cal = tau * (1.0 - np.clip(s_cal, 0.0, 1.0))
        f_test = tau * (1.0 - np.clip(s_test, 0.0, 1.0))
    elif score_mode == "time":
        f_cal = s_cal
        f_test = s_test
    else:
        raise ValueError(f"score_mode must be 'time' or 'risk'; got {score_mode!r}.")

    uniq_t, surv_g = _kaplan_meier_censoring_survival(t_cal, e_cal)
    g_tau = float(_eval_km_left_limit(uniq_t, surv_g, np.array([tau]))[0])
    n_at_risk_tau = int(np.sum(t_cal >= tau))
    ipcw_stable = bool(g_tau >= min_g and n_at_risk_tau >= IPCW_MIN_N_AT_RISK)

    # Identify calibration units whose truncated survival time T_i^tau = min(T_i, tau) is known:
    # 1) Event of interest by tau: T_i^tau = t_i, weight = 1 / G(t_i-)
    # 2) Survived past tau (t_i >= tau): T_i^tau = tau, weight = 1 / G(tau-)
    # 3) Competing event (e == 2) by tau: cause-1 did not occur by tau => T_{1,i}^tau = tau, weight = 1 / G(t_i-)
    # 4) Censored before tau (e == 0 & t_i < tau): unobserved => weight = 0
    is_event_by_tau = (e_cal == 1) & (t_cal <= tau)
    is_competing_by_tau = (e_cal == 2) & (t_cal <= tau)
    is_beyond_tau = t_cal >= tau

    observed_mask = is_event_by_tau | is_competing_by_tau | is_beyond_tau
    n_obs = int(np.sum(observed_mask))
    if n_obs == 0:
        return IPCWConformalSurvivalResult(
            lower_bounds=np.zeros_like(f_test, dtype=np.float64),
            q_hat=float("inf"),
            tau=float(tau),
            alpha=float(alpha),
            n_cal_total=n_cal,
            n_cal_observed=0,
            g_tau=g_tau,
            n_at_risk_tau=n_at_risk_tau,
            ipcw_stable=ipcw_stable,
        )

    y_trunc = np.full(n_cal, tau, dtype=np.float64)
    y_trunc[is_event_by_tau] = t_cal[is_event_by_tau]

    g_eval_t = np.where(is_beyond_tau & ~is_event_by_tau & ~is_competing_by_tau, tau, t_cal)
    g_at_obs = np.maximum(_eval_km_left_limit(uniq_t, surv_g, g_eval_t[observed_mask]), min_g)
    weights = 1.0 / g_at_obs

    nonconf = f_cal[observed_mask] - y_trunc[observed_mask]

    # Finite-sample conservative point mass at +inf (Candès et al. 2023 weighted conformal)
    w_inf = float(np.max(weights))
    aug_scores = np.concatenate([nonconf, np.array([np.inf], dtype=np.float64)])
    aug_weights = np.concatenate([weights, np.array([w_inf], dtype=np.float64)])
    q_hat = _weighted_quantile(aug_scores, aug_weights, 1.0 - alpha)

    if np.isinf(q_hat):
        lower_bounds = np.zeros_like(f_test, dtype=np.float64)
    else:
        lower_bounds = np.clip(f_test - q_hat, 0.0, float(tau))

    return IPCWConformalSurvivalResult(
        lower_bounds=lower_bounds,
        q_hat=float(q_hat),
        tau=float(tau),
        alpha=float(alpha),
        n_cal_total=n_cal,
        n_cal_observed=n_obs,
        g_tau=g_tau,
        n_at_risk_tau=n_at_risk_tau,
        ipcw_stable=ipcw_stable,
    )


def compute_ipcw_auroc_error_and_aurc(
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    pred_cif: Sequence[float] | np.ndarray,
    uncertainty: Sequence[float] | np.ndarray,
    tau: float,
    max_abstention: float = 0.50,
    min_g: float = IPCW_MIN_G_TAU,
) -> IPCWErrorUQResult:
    """Compute Graf IPCW-weighted AUROC_error (top-quartile residual) and Risk-Coverage AURC."""
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=np.int64).reshape(-1)
    p = np.clip(np.asarray(pred_cif, dtype=np.float64).reshape(-1), 0.0, 1.0)
    u = np.asarray(uncertainty, dtype=np.float64).reshape(-1)

    uniq_t, surv_g = _kaplan_meier_censoring_survival(t, e)
    g_tau = float(_eval_km_left_limit(uniq_t, surv_g, np.array([tau]))[0])
    n_at_risk_tau = int(np.sum(t >= tau))
    ipcw_stable = bool(g_tau >= min_g and n_at_risk_tau >= IPCW_MIN_N_AT_RISK)

    obs_event_or_comp = (t <= tau) & (e > 0)
    obs_beyond = t > tau
    valid = obs_event_or_comp | obs_beyond

    y_ind = ((t <= tau) & (e == 1)).astype(np.float64)
    eval_t = np.where(obs_event_or_comp, t, tau)
    g_vals = np.maximum(_eval_km_left_limit(uniq_t, surv_g, eval_t), min_g)
    w = np.where(valid, 1.0 / g_vals, 0.0)

    v_mask = w > 0.0
    if int(np.sum(v_mask)) < 4:
        return IPCWErrorUQResult(
            auroc_error=float("nan"),
            aurc=float("nan"),
            aurc_random=float("nan"),
            aurc_gain=float("nan"),
            brier_full=float("nan"),
            q75_residual=float("nan"),
            g_tau=g_tau,
            n_at_risk_tau=n_at_risk_tau,
            ipcw_stable=ipcw_stable,
        )

    w_v = w[v_mask]
    res_v = np.abs(y_ind[v_mask] - p[v_mask])
    sq_v = res_v ** 2
    u_v = u[v_mask]

    q75 = _weighted_quantile(res_v, w_v, 0.75)
    y_err = (res_v > q75).astype(np.int64)
    if len(np.unique(y_err)) < 2:
        y_err = (res_v >= q75).astype(np.int64)
    auroc_err = (
        float(roc_auc_score(y_err, u_v, sample_weight=w_v))
        if len(np.unique(y_err)) == 2
        else 0.5
    )

    # Risk-coverage curve over abstention rates [0, max_abstention]
    order = np.argsort(u_v, kind="mergesort")  # ascending uncertainty (retain lowest uncertainty)
    sq_ord = sq_v[order]
    w_ord = w_v[order]
    n_v = len(u_v)

    brier_full = float(np.sum(w_ord * sq_ord) / np.sum(w_ord))
    grid = np.linspace(0.0, float(max_abstention), 51)
    risks = np.empty_like(grid)
    for idx_g, ab in enumerate(grid):
        k_keep = max(1, int(round((1.0 - ab) * n_v)))
        risks[idx_g] = float(np.sum(w_ord[:k_keep] * sq_ord[:k_keep]) / np.sum(w_ord[:k_keep]))

    aurc = float(np.trapezoid(risks, grid))
    aurc_random = float(brier_full * float(max_abstention))
    return IPCWErrorUQResult(
        auroc_error=auroc_err,
        aurc=aurc,
        aurc_random=aurc_random,
        aurc_gain=float(aurc_random - aurc),
        brier_full=brier_full,
        q75_residual=float(q75),
        g_tau=g_tau,
        n_at_risk_tau=n_at_risk_tau,
        ipcw_stable=ipcw_stable,
    )


# ===========================================================================
# 4. Counterfactual Biological Program Attribution (Q3b / E3.2)
# ===========================================================================
@dataclass(frozen=True)
class PathwayAttributionResult:
    """Counterfactual zero-masking attribution summary for biological pathways."""

    pathway_names: tuple[str, ...]
    mean_attributions: pd.Series
    mean_abs_attributions: pd.Series
    sd_attributions: pd.Series
    per_sample_attributions: pd.DataFrame
    base_predictions: np.ndarray


@dataclass(frozen=True)
class DualProliferationAuditResult:
    """Dual proliferation block audit (pathway zero-masking + meta-PCNA residualization)."""

    program_table: pd.DataFrame
    n_non_prolif_programs_surviving: int
    surviving_programs: tuple[str, ...]
    stability_rho_base: float
    stability_rho_pathway_masked: float
    stability_rho_meta_pcna_resid: float
    cross_cohort_stability_rho: float
    signal_retention_ratio: float
    meta_pcna_signal_collapsed: bool
    cptac3_protein_concordance: Optional[float]
    cptac3_protein_rho: Optional[float]
    cptac3_phospho_concordance: Optional[float]
    cptac3_phospho_rho: Optional[float]
    cptac3_concordant: bool
    biphasic_diagnostics: dict[str, dict[str, Any]]
    biphasic_polarity_resolved: bool


def _mask_pathway_in_inputs(
    base_inputs: Any,
    col_spec: int | str | Sequence[int | str],
    baseline_value: float = 0.0,
) -> Any:
    """Create a counterfactual copy of base_inputs with specified pathway feature(s) masked."""
    if isinstance(base_inputs, pd.DataFrame):
        masked = base_inputs.copy()
        cols = [col_spec] if isinstance(col_spec, (int, str, np.integer)) else list(col_spec)
        if all(isinstance(c, (int, np.integer)) for c in cols):
            masked.iloc[:, cols] = baseline_value
        else:
            masked.loc[:, cols] = baseline_value
        return masked

    if isinstance(base_inputs, np.ndarray):
        masked = base_inputs.copy()
        cols = [col_spec] if isinstance(col_spec, (int, np.integer)) else list(col_spec)
        if masked.ndim == 2:
            masked[:, cols] = baseline_value
        elif masked.ndim >= 3:
            masked[:, cols, ...] = baseline_value
        else:
            raise ValueError(f"Unsupported ndarray ndim={masked.ndim} for pathway ablation.")
        return masked

    if isinstance(base_inputs, dict):
        masked = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base_inputs.items()}
        if isinstance(col_spec, str) and col_spec in masked:
            val = masked[col_spec]
            masked[col_spec] = np.full_like(val, baseline_value) if isinstance(val, np.ndarray) else baseline_value
        elif "pathway_values" in masked:
            masked["pathway_values"] = _mask_pathway_in_inputs(
                masked["pathway_values"], col_spec, baseline_value
            )
        else:
            raise KeyError(f"Cannot locate pathway target {col_spec!r} in input dict.")
        return masked

    raise TypeError(f"Unsupported base_inputs type: {type(base_inputs).__name__}")


def compute_pathway_ablation_attributions(
    predict_fn: Callable[[Any], np.ndarray],
    base_inputs: pd.DataFrame | np.ndarray | dict[str, Any],
    pathway_indices: Mapping[str, int | str | Sequence[int | str]] | Sequence[int],
    baseline_value: float = 0.0,
) -> PathwayAttributionResult:
    """Compute counterfactual zero-masking pathway attributions Delta_p = f(x) - f(x_{-p}).

    Positive attribution indicates that ablating the pathway lowers predicted risk
    (pro-metastatic contribution); negative indicates protective/anti-metastatic contribution.
    """
    base_pred = np.asarray(predict_fn(base_inputs), dtype=np.float64).reshape(-1)
    n_samples = len(base_pred)

    if isinstance(pathway_indices, Mapping):
        items = list(pathway_indices.items())
    else:
        items = [(f"pathway_{idx}", idx) for idx in pathway_indices]

    if not items:
        raise ValueError("pathway_indices must be non-empty.")

    names: list[str] = []
    deltas = np.empty((n_samples, len(items)), dtype=np.float64)
    for j, (name, idx_spec) in enumerate(items):
        names.append(str(name))
        cf_inputs = _mask_pathway_in_inputs(base_inputs, idx_spec, baseline_value=baseline_value)
        cf_pred = np.asarray(predict_fn(cf_inputs), dtype=np.float64).reshape(-1)
        if len(cf_pred) != n_samples:
            raise ValueError("predict_fn returned mismatched sample length on counterfactual input.")
        deltas[:, j] = base_pred - cf_pred

    index = base_inputs.index if isinstance(base_inputs, pd.DataFrame) else pd.RangeIndex(n_samples)
    per_sample_df = pd.DataFrame(deltas, index=index, columns=names)

    return PathwayAttributionResult(
        pathway_names=tuple(names),
        mean_attributions=per_sample_df.mean(axis=0),
        mean_abs_attributions=per_sample_df.abs().mean(axis=0),
        sd_attributions=per_sample_df.std(axis=0, ddof=0),
        per_sample_attributions=per_sample_df,
        base_predictions=base_pred,
    )


def _mean_pairwise_spearman(df: pd.DataFrame) -> float:
    """Mean pairwise Spearman rho across columns (cohorts) of a pathway x cohort table."""
    n_cols = df.shape[1]
    if n_cols < 2 or df.shape[0] < 3:
        return float("nan")
    rhos: list[float] = []
    cols = list(df.columns)
    for i in range(n_cols):
        for j in range(i + 1, n_cols):
            pair = df[[cols[i], cols[j]]].dropna()
            if len(pair) >= 3:
                r, _ = stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])
                if np.isfinite(r):
                    rhos.append(float(r))
    return float(np.mean(rhos)) if rhos else float("nan")


def dual_proliferation_ablation_audit(
    cohort_attributions_base: Mapping[str, pd.Series | Mapping[str, float]],
    cohort_attributions_pathway_masked: Mapping[str, pd.Series | Mapping[str, float]],
    cohort_attributions_meta_pcna_resid: Mapping[str, pd.Series | Mapping[str, float]],
    proliferation_pathways: Collection[str] = PROLIFERATION_PATHWAY_NAMES,
    cptac3_protein_attributions: Optional[Mapping[str, float] | pd.Series] = None,
    cptac3_phospho_attributions: Optional[Mapping[str, float] | pd.Series] = None,
    biphasic_diagnostics_data: Optional[Mapping[str, Mapping[str, Sequence[float]]]] = None,
    min_sign_consistency: float = 0.75,
    collapse_retention_threshold: float = 0.25,
) -> DualProliferationAuditResult:
    """Audit biological programs under dual proliferation blocking (W-V1-3 / E3.2).

    Pairs counterfactual proliferation pathway zero-masking (E2F/G2M/Mitotic/MYC)
    with meta-PCNA-residualized gene-level input ablation, computing cross-cohort
    Spearman rank stability, sign consistency, CPTAC-3 protein/phospho concordance,
    and biphasic polarity diagnostics (cGAS-STING high-CIN vs low-CIN; TGF-beta
    breast vs CRC/PDAC).
    """
    prolif_upper = {str(p).upper() for p in proliferation_pathways}

    def _to_df(mapping: Mapping[str, pd.Series | Mapping[str, float]]) -> pd.DataFrame:
        return pd.DataFrame({str(c): pd.Series(vals, dtype=np.float64) for c, vals in mapping.items()})

    df_base = _to_df(cohort_attributions_base)
    df_mask = _to_df(cohort_attributions_pathway_masked)
    df_resid = _to_df(cohort_attributions_meta_pcna_resid)

    common_pathways = [
        p for p in df_base.index if p in df_mask.index and p in df_resid.index and str(p).upper() not in prolif_upper
    ]
    if not common_pathways:
        raise ValueError("No non-proliferation pathways shared across base, pathway-masked, and meta-PCNA-resid inputs.")

    b_sub = df_base.loc[common_pathways]
    m_sub = df_mask.loc[common_pathways]
    r_sub = df_resid.loc[common_pathways]

    rho_base = _mean_pairwise_spearman(b_sub)
    rho_mask = _mean_pairwise_spearman(m_sub)
    rho_resid = _mean_pairwise_spearman(r_sub)
    valid_dual_rhos = [v for v in (rho_mask, rho_resid) if np.isfinite(v)]
    dual_stability = float(min(valid_dual_rhos)) if valid_dual_rhos else float("nan")

    # Signal retention under meta-PCNA gene residualization
    base_mag = float(np.nanmean(np.abs(b_sub.to_numpy(dtype=np.float64))))
    resid_mag = float(np.nanmean(np.abs(r_sub.to_numpy(dtype=np.float64))))
    retention = float(resid_mag / base_mag) if base_mag > _EPS else 0.0
    collapsed = bool(retention < collapse_retention_threshold or (np.isfinite(rho_resid) and rho_resid < 0.30))

    # Per-program consensus magnitude & sign consistency across cohorts
    rows: list[dict[str, Any]] = []
    q75_mask = float(np.nanquantile(np.abs(m_sub.mean(axis=1)), 0.75)) if len(common_pathways) >= 4 else 0.0
    q75_resid = float(np.nanquantile(np.abs(r_sub.mean(axis=1)), 0.75)) if len(common_pathways) >= 4 else 0.0

    for p in common_pathways:
        v_base = b_sub.loc[p].dropna().to_numpy(dtype=np.float64)
        v_mask = m_sub.loc[p].dropna().to_numpy(dtype=np.float64)
        v_resid = r_sub.loc[p].dropna().to_numpy(dtype=np.float64)

        mean_b = float(np.mean(v_base))
        mean_m = float(np.mean(v_mask))
        mean_r = float(np.mean(v_resid))

        sign_m = 1.0 if mean_m >= 0.0 else -1.0
        sign_r = 1.0 if mean_r >= 0.0 else -1.0
        cons_m = float(np.mean(np.sign(v_mask) == sign_m)) if len(v_mask) > 0 else 0.0
        cons_r = float(np.mean(np.sign(v_resid) == sign_r)) if len(v_resid) > 0 else 0.0
        same_sign = bool(sign_m == sign_r and abs(mean_m) > _EPS and abs(mean_r) > _EPS)

        in_top_q = bool(abs(mean_m) >= q75_mask - 1e-12 and abs(mean_r) >= q75_resid - 1e-12)
        survives = bool(
            same_sign
            and cons_m >= min_sign_consistency
            and cons_r >= min_sign_consistency
            and in_top_q
        )
        rows.append(
            {
                "pathway": p,
                "mean_base": mean_b,
                "mean_pathway_masked": mean_m,
                "mean_meta_pcna_resid": mean_r,
                "sign_consistency_masked": cons_m,
                "sign_consistency_resid": cons_r,
                "sign_aligned_both": same_sign,
                "top_quartile_both": in_top_q,
                "survives_dual_block": survives,
            }
        )

    prog_df = pd.DataFrame(rows).sort_values("mean_meta_pcna_resid", key=np.abs, ascending=False).reset_index(drop=True)
    surviving = tuple(prog_df.loc[prog_df["survives_dual_block"], "pathway"].tolist())

    # CPTAC-3 protein & phosphoproteomics concordance against consensus residualized RNA attributions
    consensus_rna = r_sub.mean(axis=1)

    def _om_concordance(om_attr: Optional[Mapping[str, float] | pd.Series]) -> tuple[Optional[float], Optional[float]]:
        if om_attr is None:
            return None, None
        om_s = pd.Series(om_attr, dtype=np.float64)
        shared = [p for p in consensus_rna.index if p in om_s.index and np.isfinite(om_s[p])]
        if len(shared) < 2:
            return None, None
        a = consensus_rna.loc[shared].to_numpy(dtype=np.float64)
        b = om_s.loc[shared].to_numpy(dtype=np.float64)
        nonzero = (np.abs(a) > _EPS) & (np.abs(b) > _EPS)
        sign_conc = float(np.mean(np.sign(a[nonzero]) == np.sign(b[nonzero]))) if np.any(nonzero) else 0.0
        rho_om = float(stats.spearmanr(a, b)[0]) if len(shared) >= 3 else float("nan")
        return sign_conc, rho_om

    prot_conc, prot_rho = _om_concordance(cptac3_protein_attributions)
    phospho_conc, phospho_rho = _om_concordance(cptac3_phospho_attributions)

    cptac_checks: list[bool] = []
    if prot_conc is not None:
        cptac_checks.append(prot_conc >= 0.60)
    if phospho_conc is not None:
        cptac_checks.append(phospho_conc >= 0.60)
    cptac3_concordant = all(cptac_checks) if cptac_checks else True

    # Biphasic polarity diagnostics (cGAS-STING high-CIN vs low-CIN; TGF-beta breast vs CRC/PDAC)
    biphasic_out: dict[str, dict[str, Any]] = {}
    polarity_flags: list[bool] = []
    if biphasic_diagnostics_data is not None:
        if "cgas_sting" in biphasic_diagnostics_data:
            d_st = biphasic_diagnostics_data["cgas_sting"]
            hi = np.asarray(d_st["high_cin"], dtype=np.float64)
            lo = np.asarray(d_st["low_cin"], dtype=np.float64)
            mean_hi, mean_lo = float(np.mean(hi)), float(np.mean(lo))
            _, p_mw = stats.mannwhitneyu(hi, lo, alternative="two-sided") if len(hi) > 0 and len(lo) > 0 else (0.0, 1.0)
            inverted = bool(mean_hi > 0.0 and mean_lo < 0.0 and p_mw < 0.05)
            biphasic_out["cgas_sting"] = {
                "high_cin_mean": mean_hi,
                "low_cin_mean": mean_lo,
                "delta_high_minus_low": mean_hi - mean_lo,
                "mannwhitney_p": float(p_mw),
                "polarity_inverted": inverted,
            }
            polarity_flags.append(inverted)

        if "tgf_beta" in biphasic_diagnostics_data:
            d_tgf = biphasic_diagnostics_data["tgf_beta"]
            br = np.asarray(d_tgf["breast"], dtype=np.float64)
            gi = np.asarray(d_tgf["crc_pdac"], dtype=np.float64)
            mean_br, mean_gi = float(np.mean(br)), float(np.mean(gi))
            _, p_mw = stats.mannwhitneyu(br, gi, alternative="two-sided") if len(br) > 0 and len(gi) > 0 else (0.0, 1.0)
            divergent = bool((mean_br * mean_gi < 0.0) and p_mw < 0.05)
            biphasic_out["tgf_beta"] = {
                "breast_mean": mean_br,
                "crc_pdac_mean": mean_gi,
                "delta_breast_minus_crc_pdac": mean_br - mean_gi,
                "mannwhitney_p": float(p_mw),
                "polarity_divergent": divergent,
            }
            polarity_flags.append(divergent)

    biphasic_resolved = all(polarity_flags) if polarity_flags else True

    return DualProliferationAuditResult(
        program_table=prog_df,
        n_non_prolif_programs_surviving=len(surviving),
        surviving_programs=surviving,
        stability_rho_base=rho_base,
        stability_rho_pathway_masked=rho_mask,
        stability_rho_meta_pcna_resid=rho_resid,
        cross_cohort_stability_rho=dual_stability,
        signal_retention_ratio=retention,
        meta_pcna_signal_collapsed=collapsed,
        cptac3_protein_concordance=prot_conc,
        cptac3_protein_rho=prot_rho,
        cptac3_phospho_concordance=phospho_conc,
        cptac3_phospho_rho=phospho_rho,
        cptac3_concordant=cptac3_concordant,
        biphasic_diagnostics=biphasic_out,
        biphasic_polarity_resolved=biphasic_resolved,
    )


# ===========================================================================
# 5. Zero-Shot Human -> In-Vivo MetMap 500 4-View CCLE Evaluator (Q3a / E3.1)
# ===========================================================================
@dataclass(frozen=True)
class MetMapEvalResult:
    """Zero-shot MetMap 500 4-view CCLE evaluation output."""

    results_df: pd.DataFrame
    primary_summary: dict[str, Any]
    kidney_control_summary: dict[str, Any]


def compute_partial_spearman(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    covariates: Optional[pd.DataFrame] = None,
) -> tuple[float, float, int]:
    """Compute covariate-adjusted partial Spearman rho and two-sided Student-t p-value."""
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    n = len(xv)
    if len(yv) != n:
        raise ValueError("x and y must have equal length.")

    valid = np.isfinite(xv) & np.isfinite(yv)
    cov_matrix: Optional[np.ndarray] = None

    if covariates is not None and covariates.shape[1] > 0:
        cov_df = covariates.reset_index(drop=True)
        if len(cov_df) != n:
            raise ValueError("covariates row count must match x and y.")
        # Track non-null mask across covariates
        for col in cov_df.columns:
            if pd.api.types.is_numeric_dtype(cov_df[col]):
                valid &= np.isfinite(cov_df[col].to_numpy(dtype=np.float64))
            else:
                valid &= cov_df[col].notna().to_numpy()

    n_valid = int(np.sum(valid))
    if n_valid < 5:
        return float("nan"), float("nan"), n_valid

    if covariates is not None and covariates.shape[1] > 0:
        cov_sub = covariates.reset_index(drop=True).loc[valid]
        cols_list: list[np.ndarray] = [np.ones((n_valid, 1), dtype=np.float64)]
        for col in cov_sub.columns:
            s = cov_sub[col]
            if pd.api.types.is_numeric_dtype(s):
                arr = s.to_numpy(dtype=np.float64)
                sd = float(np.std(arr))
                if sd > _EPS:
                    cols_list.append(((arr - float(np.mean(arr))) / sd)[:, None])
            else:
                dummies = pd.get_dummies(s.astype(str), drop_first=True, dtype=float)
                if dummies.shape[1] > 0:
                    cols_list.append(dummies.to_numpy(dtype=np.float64))
        cov_matrix = np.hstack(cols_list)
        rank_z = int(np.linalg.matrix_rank(cov_matrix))
        p_adj = rank_z - 1  # exclude intercept
        df = n_valid - p_adj - 2
        if df <= 0:
            return float("nan"), float("nan"), n_valid

        coef_x, *_ = np.linalg.lstsq(cov_matrix, xv[valid], rcond=None)
        coef_y, *_ = np.linalg.lstsq(cov_matrix, yv[valid], rcond=None)
        ex = xv[valid] - cov_matrix @ coef_x
        ey = yv[valid] - cov_matrix @ coef_y
        rx = stats.rankdata(ex, method="average")
        ry = stats.rankdata(ey, method="average")
        rx_c = rx - np.mean(rx)
        ry_c = ry - np.mean(ry)
    else:
        df = n_valid - 2
        rx = stats.rankdata(xv[valid], method="average")
        ry = stats.rankdata(yv[valid], method="average")
        rx_c = rx - np.mean(rx)
        ry_c = ry - np.mean(ry)

    denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if denom <= _EPS:
        return 0.0, 1.0, n_valid

    rho = float(np.clip(np.dot(rx_c, ry_c) / denom, -1.0, 1.0))
    if abs(rho) >= 1.0 - 1e-15:
        p_val = 0.0
    else:
        t_stat = rho * math.sqrt(float(df) / max(1.0 - rho * rho, 1e-15))
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    return rho, p_val, n_valid


def _normalize_id_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "depmap_id" not in out.columns:
        for alt in ("ModelID", "model_id", "id", "cell_line_id"):
            if alt in out.columns:
                out = out.rename(columns={alt: "depmap_id"})
                break
    if "depmap_id" not in out.columns:
        raise ValueError("DataFrame must contain 'depmap_id' (or 'ModelID'/'id').")
    out["depmap_id"] = out["depmap_id"].astype(str)
    return out


def _prepare_metmap_long(metmap_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize MetMap 500 table to long format: (depmap_id, target, endpoint, value)."""
    df = _normalize_id_column(metmap_df)
    if "target" in df.columns and "mean" in df.columns:
        endpoints = ["mean"] + (["penetrance"] if "penetrance" in df.columns else [])
        long_rows: list[pd.DataFrame] = []
        for ep in endpoints:
            sub = df[["depmap_id", "target", ep]].copy()
            sub = sub.rename(columns={ep: "value"})
            sub["endpoint"] = ep
            long_rows.append(sub)
        out = pd.concat(long_rows, ignore_index=True)
    else:
        # Wide format fallback: columns matching All 5, Brain, Lung, Bone, Liver, Kidney
        target_cols = [c for c in df.columns if c != "depmap_id"]
        out = df.melt(id_vars=["depmap_id"], value_vars=target_cols, var_name="target", value_name="value")
        out["endpoint"] = "mean"

    # Canonicalize target names
    target_map = {
        "all 5": "All 5",
        "all5": "All 5",
        "all_5": "All 5",
        "brain": "brain",
        "cns_brain": "brain",
        "lung": "lung",
        "bone": "bone",
        "liver": "liver",
        "kidney": "kidney",
    }
    out["target_norm"] = out["target"].astype(str).str.strip().str.lower().map(
        lambda s: target_map.get(s, s)
    )
    return out


def evaluate_metmap_zeroshot(
    scores_df: pd.DataFrame,
    metmap_df: pd.DataFrame,
    annotation_df: pd.DataFrame,
    views: Sequence[str] = DEFAULT_METMAP_VIEWS,
    primary_view: str = "RNA_DNA",
) -> MetMapEvalResult:
    """Zero-shot human -> in-vivo MetMap 500 4-view CCLE evaluator (Q3a / E3.1).

    Evaluates overall, Jin primary-derived (n=300), pure primary (n=264), DepMap
    consensus Primary, and metastasis-derived (n=188) strata across all requested views,
    computing partial Spearman rho + BH-FDR q adjusted for OncotreeLineage + 3-way
    proliferation check + PrimaryOrMetastasis, and tagging MetMap Kidney explicitly as
    the pre-registered physical arterial-perfusion divergence control.
    """
    sc = _normalize_id_column(scores_df)
    if "view" not in sc.columns:
        sc["view"] = primary_view
    ann = _normalize_id_column(annotation_df).drop_duplicates(subset=["depmap_id"])
    mm_long = _prepare_metmap_long(metmap_df)

    # Identify available proliferation covariates for 3-way check
    prolif_candidates: list[tuple[str, str]] = []
    for label, aliases in (
        ("growth_rate", ("CRISPRInferredModelGrowthRate", "growth_rate")),
        ("doubling_time", ("doubling_time", "DoublingTime", "tsherniak_dt", "Tsherniak_DT")),
        ("meta_pcna", ("meta_pcna", "meta-PCNA", "meta_PCNA")),
    ):
        for col in aliases:
            if col in ann.columns:
                prolif_candidates.append((label, col))
                break
    if not prolif_candidates:
        prolif_controls: list[tuple[str, list[str]]] = [("none", [])]
    else:
        prolif_controls = [(lbl, [col]) for lbl, col in prolif_candidates]
        if len(prolif_candidates) > 1:
            prolif_controls.append(("all_prolif_3way", [col for _, col in prolif_candidates]))
    primary_prolif_label = prolif_controls[0][0]

    # Define pre-registered cell-line origin strata
    def _stratum_masks(df_joined: pd.DataFrame) -> dict[str, np.ndarray]:
        n_rows = len(df_joined)
        masks: dict[str, np.ndarray] = {"overall": np.ones(n_rows, dtype=bool)}

        has_jin = "corrected_site_of_origin" in df_joined.columns
        has_pure = "primary_met_3category" in df_joined.columns
        has_dm = "PrimaryOrMetastasis" in df_joined.columns

        if has_jin:
            jin_low = df_joined["corrected_site_of_origin"].astype(str).str.strip().str.lower()
            masks["jin_primary"] = (jin_low == "primary").to_numpy()
            masks["metastasis_derived"] = (jin_low == "metastasis").to_numpy()
        elif has_dm:
            dm_low = df_joined["PrimaryOrMetastasis"].astype(str).str.strip().str.lower()
            masks["jin_primary"] = (dm_low == "primary").to_numpy()
            masks["metastasis_derived"] = (dm_low == "metastasis").to_numpy()

        if has_pure:
            pure_low = df_joined["primary_met_3category"].astype(str).str.strip().str.lower()
            masks["pure_primary"] = (pure_low == "primary").to_numpy()

        if has_dm:
            dm_prim = (df_joined["PrimaryOrMetastasis"].astype(str).str.strip().str.lower() == "primary").to_numpy()
            if has_jin:
                masks["depmap_consensus_primary"] = masks["jin_primary"] & dm_prim
            else:
                masks["depmap_consensus_primary"] = dm_prim

        return masks

    # Map lowercase score column lookup
    sc_col_map = {str(c).lower(): str(c) for c in sc.columns}
    target_to_score_col = {
        "All 5": sc_col_map.get("p_met"),
        "brain": sc_col_map.get("brain"),
        "lung": sc_col_map.get("lung"),
        "bone": sc_col_map.get("bone"),
        "liver": sc_col_map.get("liver"),
        "kidney": sc_col_map.get("kidney"),
    }

    endpoints = list(dict.fromkeys(mm_long["endpoint"].tolist()))
    available_views = [v for v in views if v in set(sc["view"].astype(str))]
    if not available_views:
        available_views = list(dict.fromkeys(sc["view"].astype(str).tolist()))

    records: list[dict[str, Any]] = []
    primary_targets = ("All 5", "brain", "lung", "bone", "liver")

    for view_name in available_views:
        sc_view = sc[sc["view"].astype(str) == str(view_name)].drop_duplicates(subset=["depmap_id"])
        joined_base = sc_view.merge(ann, on="depmap_id", how="inner")
        if joined_base.empty:
            continue
        strata = _stratum_masks(joined_base)

        for stratum_name, mask in strata.items():
            df_strat = joined_base.loc[mask].copy()
            if len(df_strat) < 5:
                continue

            for ep in endpoints:
                mm_ep = mm_long[mm_long["endpoint"] == ep]
                for prolif_label, prolif_cols in prolif_controls:
                    # Build base covariate column list
                    cov_cols: list[str] = []
                    if "OncotreeLineage" in df_strat.columns:
                        cov_cols.append("OncotreeLineage")
                    cov_cols.extend(prolif_cols)
                    if "PrimaryOrMetastasis" in df_strat.columns and df_strat["PrimaryOrMetastasis"].nunique(dropna=True) > 1:
                        cov_cols.append("PrimaryOrMetastasis")

                    # Primary family: All 5 + Core 4 organs
                    block_rows: list[dict[str, Any]] = []
                    for tgt in primary_targets:
                        score_col = target_to_score_col.get(tgt)
                        if score_col is None or score_col not in df_strat.columns:
                            continue
                        mm_t = mm_ep[mm_ep["target_norm"] == tgt][["depmap_id", "value"]]
                        if mm_t.empty:
                            continue
                        merged = df_strat.merge(mm_t, on="depmap_id", how="inner")
                        cov_df = merged[cov_cols] if cov_cols else None
                        rho, p_val, n_eff = compute_partial_spearman(
                            merged[score_col].to_numpy(dtype=np.float64),
                            merged["value"].to_numpy(dtype=np.float64),
                            covariates=cov_df,
                        )
                        block_rows.append(
                            {
                                "view": view_name,
                                "stratum": stratum_name,
                                "endpoint": ep,
                                "prolif_control": prolif_label,
                                "target": tgt,
                                "score_column": score_col,
                                "comparison": "primary_organ_or_all5",
                                "n": n_eff,
                                "partial_spearman_rho": rho,
                                "p_value": p_val,
                                "q_value": np.nan,
                                "is_divergence_control": False,
                                "control_role": "primary_family",
                            }
                        )

                    if block_rows:
                        q_vals = benjamini_hochberg_fdr([r["p_value"] for r in block_rows])
                        for r_dict, qv in zip(block_rows, q_vals):
                            r_dict["q_value"] = float(qv)
                        records.extend(block_rows)

                    # Pre-registered Kidney physical arterial-perfusion divergence control
                    mm_kid = mm_ep[mm_ep["target_norm"] == "kidney"][["depmap_id", "value"]]
                    if not mm_kid.empty:
                        merged_k = df_strat.merge(mm_kid, on="depmap_id", how="inner")
                        cov_df_k = merged_k[cov_cols] if cov_cols else None

                        kid_col = target_to_score_col.get("kidney")
                        if kid_col is not None and kid_col in merged_k.columns:
                            rho_k, p_k, n_k = compute_partial_spearman(
                                merged_k[kid_col].to_numpy(dtype=np.float64),
                                merged_k["value"].to_numpy(dtype=np.float64),
                                covariates=cov_df_k,
                            )
                            records.append(
                                {
                                    "view": view_name,
                                    "stratum": stratum_name,
                                    "endpoint": ep,
                                    "prolif_control": prolif_label,
                                    "target": "kidney",
                                    "score_column": kid_col,
                                    "comparison": "kidney_organ_head_divergence_control",
                                    "n": n_k,
                                    "partial_spearman_rho": rho_k,
                                    "p_value": p_k,
                                    "q_value": p_k,
                                    "is_divergence_control": True,
                                    "control_role": "physical_arterial_perfusion_divergence_control",
                                }
                            )

                        pmet_col = target_to_score_col.get("All 5")
                        if pmet_col is not None and pmet_col in merged_k.columns:
                            rho_kp, p_kp, n_kp = compute_partial_spearman(
                                merged_k[pmet_col].to_numpy(dtype=np.float64),
                                merged_k["value"].to_numpy(dtype=np.float64),
                                covariates=cov_df_k,
                            )
                            records.append(
                                {
                                    "view": view_name,
                                    "stratum": stratum_name,
                                    "endpoint": ep,
                                    "prolif_control": prolif_label,
                                    "target": "kidney",
                                    "score_column": pmet_col,
                                    "comparison": "kidney_vs_p_met_hematogenous_fitness",
                                    "n": n_kp,
                                    "partial_spearman_rho": rho_kp,
                                    "p_value": p_kp,
                                    "q_value": p_kp,
                                    "is_divergence_control": True,
                                    "control_role": "general_hematogenous_fitness_check",
                                }
                            )

    results_df = pd.DataFrame(records)

    # Extract pre-registered primary E3.1 summary (primary_view, jin_primary, endpoint=mean, primary prolif)
    primary_summary: dict[str, Any] = {
        "view": primary_view,
        "stratum": "jin_primary",
        "prolif_control": primary_prolif_label,
        "all5_rho": float("nan"),
        "all5_q": float("nan"),
        "n_matched_core_organs": 0,
        "matched_core_organs": [],
        "kidney_divergence_ok": True,
    }
    kidney_summary: dict[str, Any] = {
        "tagged_divergence_control": True,
        "expected_organ_head_rho_lt": 0.10,
        "organ_head_rho": float("nan"),
        "hematogenous_p_met_rho": float("nan"),
        "divergence_control_expected_met": True,
    }

    if not results_df.empty:
        sel_view = primary_view if primary_view in set(results_df["view"]) else str(results_df["view"].iloc[0])
        sel_stratum = "jin_primary" if "jin_primary" in set(results_df["stratum"]) else "overall"
        sel_ep = "mean" if "mean" in set(results_df["endpoint"]) else str(results_df["endpoint"].iloc[0])

        sub = results_df[
            (results_df["view"] == sel_view)
            & (results_df["stratum"] == sel_stratum)
            & (results_df["endpoint"] == sel_ep)
            & (results_df["prolif_control"] == primary_prolif_label)
        ]

        all5_rows = sub[sub["target"] == "All 5"]
        if not all5_rows.empty:
            primary_summary["all5_rho"] = float(all5_rows["partial_spearman_rho"].iloc[0])
            primary_summary["all5_q"] = float(all5_rows["q_value"].iloc[0])

        core_rows = sub[sub["target"].isin(CORE_ORGANS)]
        matched = core_rows[
            (core_rows["partial_spearman_rho"] >= 0.20) & (core_rows["q_value"] < 0.05)
        ]["target"].tolist()
        primary_summary["view"] = sel_view
        primary_summary["stratum"] = sel_stratum
        primary_summary["n_matched_core_organs"] = len(matched)
        primary_summary["matched_core_organs"] = matched

        kid_head = sub[sub["comparison"] == "kidney_organ_head_divergence_control"]
        if not kid_head.empty:
            rho_kh = float(kid_head["partial_spearman_rho"].iloc[0])
            kidney_summary["organ_head_rho"] = rho_kh
            ok_kh = bool(np.isnan(rho_kh) or rho_kh < 0.10)
            kidney_summary["divergence_control_expected_met"] = ok_kh
            primary_summary["kidney_divergence_ok"] = ok_kh

        kid_pmet = sub[sub["comparison"] == "kidney_vs_p_met_hematogenous_fitness"]
        if not kid_pmet.empty:
            kidney_summary["hematogenous_p_met_rho"] = float(kid_pmet["partial_spearman_rho"].iloc[0])

    return MetMapEvalResult(
        results_df=results_df,
        primary_summary=primary_summary,
        kidney_control_summary=kidney_summary,
    )


# ===========================================================================
# 6. DepMap 24Q4 Chronos Causal Vulnerability Evaluator (Q3c / E3.3, W-V1-3, W-V1-5)
# ===========================================================================
@dataclass(frozen=True)
class SymmetricUniverseFilterResult:
    """Eligible DepMap gene universe applied symmetrically to reference sets & 4D nulls (W-V1-5)."""

    eligible_genes: frozenset[str]
    removed_common_essentials: frozenset[str]
    removed_prolif: frozenset[str]
    removed_low_expr: frozenset[str]
    min_median_tpm: float

    def __contains__(self, gene: object) -> bool:
        return gene in self.eligible_genes

    def __len__(self) -> int:
        return len(self.eligible_genes)

    def __iter__(self):
        return iter(sorted(self.eligible_genes))

    def filter_set(self, genes: Iterable[str]) -> frozenset[str]:
        """Restrict any reference or null gene set identically to the eligible universe."""
        return frozenset(str(g) for g in genes) & self.eligible_genes


@dataclass(frozen=True)
class DirectionSplitReferenceSets:
    """Direction-split causal metastasis drivers vs suppressors with banned MSigDB sets blocked."""

    drivers: frozenset[str]
    suppressors: frozenset[str]
    cmgene_suppressors: frozenset[str]
    clean_msigdb_sets: dict[str, frozenset[str]]
    blocked_msigdb_sets: tuple[str, ...]
    universe_filtered: bool


@dataclass(frozen=True)
class DepMapChronosResult:
    """Covariate-adjusted DepMap 24Q4 Chronos regression results."""

    primary_df: pd.DataFrame
    secondary_df: pd.DataFrame
    primary_axis: str
    secondary_axes: tuple[str, ...]
    n_cell_lines: int
    n_genes: int
    n_growth_imputed: int
    n_joint_secondary_tests: int


@dataclass(frozen=True)
class MatchedNullEnrichmentResult:
    """1,000 4D proliferation-matched null enrichment audit (W-V1-5)."""

    n_target_genes: int
    n_eligible_universe: int
    n_nulls: int
    obs_mean_stat: float
    null_mean_stats: np.ndarray
    p_matched: float
    obs_es: float
    null_es: np.ndarray
    nes: float
    p_matched_es: float
    balance_max_abs_smd: float
    balance_smd_by_feature: dict[str, float]


def apply_symmetric_depmap_universe_filter(
    gene_universe: Iterable[str],
    common_essentials: Iterable[str],
    prolif_genes: Iterable[str],
    median_log2_tpm: Mapping[str, float] | pd.Series,
    min_median_tpm: float = 1.0,
) -> SymmetricUniverseFilterResult:
    """Apply the EXACT SAME DepMap universe filter to reference sets & all 1,000 4D nulls (W-V1-5).

    Strips:
      1. ``CRISPRInferredCommonEssentials``
      2. Proliferation genes (``E2F_TARGETS`` U ``G2M_CHECKPOINT`` U ``meta-PCNA``)
      3. Low/unexpressed genes with ``median log2(TPM+1) < min_median_tpm`` (default 1.0)
    """
    u_set = {str(g) for g in gene_universe}
    ce_set = {str(g) for g in common_essentials}
    pr_set = {str(g) for g in prolif_genes}
    tpm_map = median_log2_tpm.to_dict() if isinstance(median_log2_tpm, pd.Series) else dict(median_log2_tpm)

    removed_ce = frozenset(u_set & ce_set)
    removed_pr = frozenset(u_set & pr_set)
    removed_low = frozenset(
        g for g in u_set if (g not in tpm_map) or (not np.isfinite(tpm_map[g])) or (float(tpm_map[g]) < min_median_tpm)
    )
    eligible = frozenset(u_set - removed_ce - removed_pr - removed_low)

    return SymmetricUniverseFilterResult(
        eligible_genes=eligible,
        removed_common_essentials=removed_ce,
        removed_prolif=removed_pr,
        removed_low_expr=removed_low,
        min_median_tpm=float(min_median_tpm),
    )


def build_direction_split_reference_sets(
    cmgene_genes: Iterable[str],
    tsgene_genes: Iterable[str],
    msg_suppressors: Iterable[str] = CANONICAL_MSG_SUPPRESSORS,
    banned_sets: Iterable[str] = BANNED_CONTAMINATED_MSIGDB_SETS,
    msigdb_sets: Optional[Mapping[str, Iterable[str]]] = None,
    eligible_universe: Optional[Iterable[str] | SymmetricUniverseFilterResult] = None,
    strict_raise_on_banned: bool = False,
) -> DirectionSplitReferenceSets:
    """Separate metastasis drivers (CMGene \\ (TSGene U MSG)) from suppressors (TSGene U MSG).

    Explicitly blocks proliferation-contaminated MSigDB sets (``BIDUS_METASTASIS_UP``,
    ``WINNEPENNINCKX_MELANOMA_METASTASIS_UP``, ``VANTVEER_BREAST_CANCER_METASTASIS_DN``).
    """
    cm_set = frozenset(str(g) for g in cmgene_genes)
    ts_set = frozenset(str(g) for g in tsgene_genes)
    msg_set = frozenset(str(g) for g in msg_suppressors)
    banned_norm = {str(b).strip().upper() for b in banned_sets}

    suppressors = ts_set | msg_set
    drivers = cm_set - suppressors
    cmgene_suppressors = cm_set & suppressors

    clean_msigdb: dict[str, frozenset[str]] = {}
    blocked: list[str] = []
    if msigdb_sets is not None:
        for set_name, genes in msigdb_sets.items():
            if str(set_name).strip().upper() in banned_norm:
                blocked.append(str(set_name))
                if strict_raise_on_banned:
                    raise ValueError(f"Contaminated MSigDB set {set_name!r} is banned in Q3c.")
            else:
                clean_msigdb[str(set_name)] = frozenset(str(g) for g in genes)

    universe_filtered = False
    if eligible_universe is not None:
        u = (
            eligible_universe.eligible_genes
            if isinstance(eligible_universe, SymmetricUniverseFilterResult)
            else frozenset(str(g) for g in eligible_universe)
        )
        drivers = drivers & u
        suppressors = suppressors & u
        cmgene_suppressors = cmgene_suppressors & u
        clean_msigdb = {k: (v & u) for k, v in clean_msigdb.items()}
        universe_filtered = True

    return DirectionSplitReferenceSets(
        drivers=drivers,
        suppressors=suppressors,
        cmgene_suppressors=cmgene_suppressors,
        clean_msigdb_sets=clean_msigdb,
        blocked_msigdb_sets=tuple(blocked),
        universe_filtered=universe_filtered,
    )


def _ols_single_gene_beta(
    y: np.ndarray,
    score: np.ndarray,
    cov_base: np.ndarray,
    cn: Optional[np.ndarray],
) -> tuple[float, float, float, float, int]:
    """Exact per-gene OLS returning (beta, se, t_stat, p_val, n_eff) for score column 0."""
    mask = np.isfinite(y) & np.isfinite(score) & np.all(np.isfinite(cov_base), axis=1)
    use_cn = cn is not None
    if use_cn:
        mask &= np.isfinite(cn)  # type: ignore[arg-type]

    n_eff = int(np.sum(mask))
    if n_eff < 6:
        return float("nan"), float("nan"), float("nan"), float("nan"), n_eff

    y_m = y[mask]
    s_m = score[mask]
    z_m = cov_base[mask]

    cols: list[np.ndarray] = [s_m[:, None]]
    if use_cn:
        cn_m = cn[mask]  # type: ignore[index]
        if float(np.std(cn_m)) > _EPS:
            cols.append(cn_m[:, None])
    cols.append(z_m)
    X = np.hstack(cols)

    # Drop collinear columns in Z if any, keeping score column 0 intact
    coef, *_ = np.linalg.lstsq(X, y_m, rcond=None)
    resid = y_m - X @ coef
    rank_x = int(np.linalg.matrix_rank(X))
    df = n_eff - rank_x
    if df <= 0:
        return float("nan"), float("nan"), float("nan"), float("nan"), n_eff

    s2 = float(np.dot(resid, resid)) / float(df)
    xtx_inv = np.linalg.pinv(X.T @ X)
    var_beta = float(s2 * xtx_inv[0, 0])
    if var_beta <= _EPS:
        return float(coef[0]), 0.0, 0.0, 1.0, n_eff

    se = math.sqrt(var_beta)
    beta = float(coef[0])
    t_stat = beta / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df))
    return beta, se, t_stat, p_val, n_eff


def _regress_axis_vectorized(
    chronos_mat: np.ndarray,
    cn_mat: Optional[np.ndarray],
    gene_names: Sequence[str],
    score_vec: np.ndarray,
    cov_base: np.ndarray,
    axis_name: str,
) -> pd.DataFrame:
    """Fast exact OLS (Frisch-Waugh-Lovell where complete-case, fallback per-gene on NaNs)."""
    n_cells, n_genes = chronos_mat.shape
    cov_ok = np.isfinite(score_vec) & np.all(np.isfinite(cov_base), axis=1)
    y_all = chronos_mat[cov_ok]
    s_all = score_vec[cov_ok]
    z_all = cov_base[cov_ok]
    c_all = cn_mat[cov_ok] if cn_mat is not None else None
    n_c = y_all.shape[0]

    # Orthonormal basis Q for shared covariate matrix Z
    q_full, r_full = np.linalg.qr(z_all, mode="reduced")
    r_diag = np.abs(np.diag(r_full))
    tol = max(z_all.shape) * np.finfo(np.float64).eps * (float(np.max(r_diag)) if len(r_diag) else 1.0)
    keep_q = r_diag > tol
    Q = q_full[:, keep_q]
    rank_z = Q.shape[1]

    s_tilde = s_all - Q @ (Q.T @ s_all)
    ss_s = float(np.dot(s_tilde, s_tilde))

    betas = np.full(n_genes, np.nan, dtype=np.float64)
    ses = np.full(n_genes, np.nan, dtype=np.float64)
    t_stats = np.full(n_genes, np.nan, dtype=np.float64)
    p_vals = np.full(n_genes, np.nan, dtype=np.float64)
    n_effs = np.zeros(n_genes, dtype=np.int64)

    # Identify genes with 100% finite Chronos & CN for vectorized FWL path
    gene_complete = np.all(np.isfinite(y_all), axis=0)
    if c_all is not None:
        gene_complete &= np.all(np.isfinite(c_all), axis=0)

    comp_idx = np.flatnonzero(gene_complete)
    if len(comp_idx) > 0 and ss_s > _EPS:
        Y_c = y_all[:, comp_idx]
        Y_tilde = Y_c - Q @ (Q.T @ Y_c)

        if c_all is not None:
            C_c = c_all[:, comp_idx]
            C_tilde = C_c - Q @ (Q.T @ C_c)
            # 2x2 normal equations per gene: [ss_s, sc; sc, cc]
            sc = s_tilde @ C_tilde  # (G_c,)
            cc = np.sum(C_tilde * C_tilde, axis=0)  # (G_c,)
            sy = s_tilde @ Y_tilde  # (G_c,)
            cy = np.sum(C_tilde * Y_tilde, axis=0)  # (G_c,)

            cn_has_var = cc > _EPS
            det = ss_s * cc - sc * sc
            valid_2x2 = cn_has_var & (det > _EPS)

            # Case A: gene has non-trivial CN variation -> 2-variable FWL
            if np.any(valid_2x2):
                df2 = n_c - rank_z - 2
                if df2 > 0:
                    idx_a = comp_idx[valid_2x2]
                    beta_s = (cc[valid_2x2] * sy[valid_2x2] - sc[valid_2x2] * cy[valid_2x2]) / det[valid_2x2]
                    beta_c = (-sc[valid_2x2] * sy[valid_2x2] + ss_s * cy[valid_2x2]) / det[valid_2x2]
                    resid_a = (
                        Y_tilde[:, valid_2x2]
                        - s_tilde[:, None] * beta_s[None, :]
                        - C_tilde[:, valid_2x2] * beta_c[None, :]
                    )
                    rss = np.sum(resid_a * resid_a, axis=0)
                    s2 = rss / float(df2)
                    var_b = s2 * (cc[valid_2x2] / det[valid_2x2])
                    se_a = np.sqrt(np.maximum(var_b, 0.0))
                    t_a = np.divide(beta_s, se_a, out=np.zeros_like(beta_s), where=se_a > _EPS)
                    p_a = 2.0 * stats.t.sf(np.abs(t_a), df2)

                    betas[idx_a] = beta_s
                    ses[idx_a] = se_a
                    t_stats[idx_a] = t_a
                    p_vals[idx_a] = p_a
                    n_effs[idx_a] = n_c

            # Case B: gene has zero CN variation -> 1-variable FWL
            fallback_1var = ~valid_2x2
            if np.any(fallback_1var):
                df1 = n_c - rank_z - 1
                if df1 > 0:
                    idx_b = comp_idx[fallback_1var]
                    beta_s = sy[fallback_1var] / ss_s
                    resid_b = Y_tilde[:, fallback_1var] - s_tilde[:, None] * beta_s[None, :]
                    rss = np.sum(resid_b * resid_b, axis=0)
                    s2 = rss / float(df1)
                    se_b = np.sqrt(np.maximum(s2 / ss_s, 0.0))
                    t_b = np.divide(beta_s, se_b, out=np.zeros_like(beta_s), where=se_b > _EPS)
                    p_b = 2.0 * stats.t.sf(np.abs(t_b), df1)

                    betas[idx_b] = beta_s
                    ses[idx_b] = se_b
                    t_stats[idx_b] = t_b
                    p_vals[idx_b] = p_b
                    n_effs[idx_b] = n_c
        else:
            df1 = n_c - rank_z - 1
            if df1 > 0:
                sy = s_tilde @ Y_tilde
                beta_s = sy / ss_s
                resid = Y_tilde - s_tilde[:, None] * beta_s[None, :]
                rss = np.sum(resid * resid, axis=0)
                s2 = rss / float(df1)
                se_1 = np.sqrt(np.maximum(s2 / ss_s, 0.0))
                t_1 = np.divide(beta_s, se_1, out=np.zeros_like(beta_s), where=se_1 > _EPS)
                p_1 = 2.0 * stats.t.sf(np.abs(t_1), df1)

                betas[comp_idx] = beta_s
                ses[comp_idx] = se_1
                t_stats[comp_idx] = t_1
                p_vals[comp_idx] = p_1
                n_effs[comp_idx] = n_c

    # Per-gene exact OLS fallback for genes with missing Chronos/CN entries
    incomp_idx = np.flatnonzero(~gene_complete)
    for j in incomp_idx:
        cn_col = c_all[:, j] if c_all is not None else None
        b_j, se_j, t_j, p_j, n_j = _ols_single_gene_beta(y_all[:, j], s_all, z_all, cn_col)
        betas[j] = b_j
        ses[j] = se_j
        t_stats[j] = t_j
        p_vals[j] = p_j
        n_effs[j] = n_j

    neg_t = -t_stats
    direction = np.where(betas < 0.0, "dependency", "resistance_or_neutral")
    return pd.DataFrame(
        {
            "gene": list(gene_names),
            "axis": axis_name,
            "beta": betas,
            "se": ses,
            "t_stat": t_stats,
            "neg_t_stat": neg_t,
            "p_value": p_vals,
            "n_eff": n_effs,
            "direction": direction,
        }
    )


def run_depmap_chronos_regression(
    chronos_df: pd.DataFrame,
    camp1_scores_df: pd.DataFrame,
    growth_rate_series: pd.Series,
    lineage_series: pd.Series,
    origin_series: pd.Series,
    cn_log2_df: pd.DataFrame,
    primary_axis: str = "p_met",
    secondary_axes: Sequence[str] = CORE_ORGANS,
    impute_growth_with_meta_pcna: bool = False,
    meta_pcna_series: Optional[pd.Series] = None,
) -> DepMapChronosResult:
    """Run covariate-adjusted DepMap 24Q4 Chronos dependency regression (Q3c / E3.3).

    Model:
        Chronos(g,c) ~ beta_g * score(c) + GrowthRate(c) + Lineage(c) + Origin(c) + LocalCopyNumber(g,c)

    Enforces:
      - Listwise complete-case ``GrowthRate`` by default (with optional ``meta-PCNA``
        imputation sensitivity when ``impute_growth_with_meta_pcna=True``).
      - Primary axis (``Head 3 p_met``) BH-FDR across ``n_genes``.
      - Separate pre-registered secondary 4-organ family under **joint BH-FDR across
        ``4 * n_genes``**.
    """
    common_ids = (
        chronos_df.index.intersection(camp1_scores_df.index)
        .intersection(lineage_series.index)
        .intersection(origin_series.index)
        .intersection(growth_rate_series.index)
    )
    if cn_log2_df is not None:
        common_ids = common_ids.intersection(cn_log2_df.index)

    if len(common_ids) < 10:
        raise ValueError(f"Insufficient aligned cell lines across DepMap inputs: n={len(common_ids)}.")

    gr = growth_rate_series.loc[common_ids].astype(np.float64).copy()
    n_imputed = 0
    if impute_growth_with_meta_pcna:
        if meta_pcna_series is None:
            raise ValueError("meta_pcna_series must be provided when impute_growth_with_meta_pcna=True.")
        mp = meta_pcna_series.reindex(common_ids).astype(np.float64)
        obs = gr.notna() & mp.notna()
        miss = gr.isna() & mp.notna()
        if int(obs.sum()) >= 3 and int(miss.sum()) > 0:
            x_obs = mp.loc[obs].to_numpy()
            y_obs = gr.loc[obs].to_numpy()
            slope, intercept = np.polyfit(x_obs, y_obs, deg=1)
            gr.loc[miss] = intercept + slope * mp.loc[miss]
            n_imputed = int(miss.sum())

    lin = lineage_series.loc[common_ids]
    orig = origin_series.loc[common_ids]
    valid_cells = gr.notna() & lin.notna() & orig.notna()
    aligned_ids = common_ids[valid_cells.to_numpy()]
    n_cells = len(aligned_ids)
    if n_cells < 10:
        raise ValueError(f"Insufficient complete-case cell lines after GrowthRate filter: n={n_cells}.")

    # Shared covariate matrix Z = [1, GrowthRate, Lineage_dummies, Origin_dummies]
    z_parts: list[np.ndarray] = [
        np.ones((n_cells, 1), dtype=np.float64),
        gr.loc[aligned_ids].to_numpy(dtype=np.float64)[:, None],
    ]
    lin_d = pd.get_dummies(lin.loc[aligned_ids].astype(str), drop_first=True, dtype=float)
    if lin_d.shape[1] > 0:
        z_parts.append(lin_d.to_numpy(dtype=np.float64))
    orig_d = pd.get_dummies(orig.loc[aligned_ids].astype(str), drop_first=True, dtype=float)
    if orig_d.shape[1] > 0:
        z_parts.append(orig_d.to_numpy(dtype=np.float64))
    cov_base = np.hstack(z_parts)

    genes = list(chronos_df.columns)
    n_genes = len(genes)
    chronos_mat = chronos_df.loc[aligned_ids, genes].to_numpy(dtype=np.float64)

    if cn_log2_df is not None:
        cn_aligned = cn_log2_df.reindex(index=aligned_ids, columns=genes)
        cn_mat: Optional[np.ndarray] = cn_aligned.to_numpy(dtype=np.float64)
    else:
        cn_mat = None

    if primary_axis not in camp1_scores_df.columns:
        raise KeyError(f"primary_axis {primary_axis!r} not found in camp1_scores_df.")

    primary_scores = camp1_scores_df.loc[aligned_ids, primary_axis].to_numpy(dtype=np.float64)
    primary_df = _regress_axis_vectorized(chronos_mat, cn_mat, genes, primary_scores, cov_base, primary_axis)
    primary_df["q_value"] = benjamini_hochberg_fdr(primary_df["p_value"].to_numpy(), n_total_tests=n_genes)
    primary_df["is_dependency_hit"] = (primary_df["beta"] < 0.0) & (primary_df["q_value"] < 0.05)

    present_sec = tuple(ax for ax in secondary_axes if ax in camp1_scores_df.columns)
    sec_frames: list[pd.DataFrame] = []
    for ax in present_sec:
        ax_scores = camp1_scores_df.loc[aligned_ids, ax].to_numpy(dtype=np.float64)
        sec_frames.append(_regress_axis_vectorized(chronos_mat, cn_mat, genes, ax_scores, cov_base, ax))

    n_joint_tests = len(present_sec) * n_genes
    if sec_frames:
        secondary_df = pd.concat(sec_frames, ignore_index=True)
        # Joint BH-FDR strictly across 4 * n_genes (len(present_sec) * n_genes)
        secondary_df["q_value"] = benjamini_hochberg_fdr(
            secondary_df["p_value"].to_numpy(), n_total_tests=n_joint_tests
        )
        secondary_df["is_dependency_hit"] = (secondary_df["beta"] < 0.0) & (secondary_df["q_value"] < 0.05)
    else:
        secondary_df = pd.DataFrame(
            columns=["gene", "axis", "beta", "se", "t_stat", "neg_t_stat", "p_value", "n_eff", "direction", "q_value", "is_dependency_hit"]
        )

    return DepMapChronosResult(
        primary_df=primary_df,
        secondary_df=secondary_df,
        primary_axis=primary_axis,
        secondary_axes=present_sec,
        n_cell_lines=n_cells,
        n_genes=n_genes,
        n_growth_imputed=n_imputed,
        n_joint_secondary_tests=n_joint_tests,
    )


def _preranked_gsea_es(sorted_stats: np.ndarray, hit_mask_sorted: np.ndarray, power: float = 1.0) -> float:
    """Compute signed weighted Kolmogorov-Smirnov (FGSEA-style) enrichment score."""
    n = len(sorted_stats)
    n_hit = int(np.sum(hit_mask_sorted))
    n_miss = n - n_hit
    if n_hit == 0 or n_miss == 0:
        return 0.0

    weights = np.where(hit_mask_sorted, np.abs(sorted_stats) ** power, 0.0)
    sum_w = float(np.sum(weights))
    if sum_w <= _EPS:
        p_hit = np.where(hit_mask_sorted, 1.0 / float(n_hit), 0.0)
    else:
        p_hit = weights / sum_w
    p_miss = np.where(hit_mask_sorted, 0.0, 1.0 / float(n_miss))
    running = np.cumsum(p_hit - p_miss)
    max_pos = float(np.max(running))
    min_neg = float(np.min(running))
    return max_pos if abs(max_pos) >= abs(min_neg) else min_neg


def sample_4d_matched_nulls(
    gene_stats_df: pd.DataFrame,
    target_genes: Iterable[str],
    n_nulls: int = 1000,
    seed: int = 42,
    eligible_universe: Optional[Iterable[str] | SymmetricUniverseFilterResult] = None,
    match_cols: Sequence[str] = METMAP_4D_MATCH_COLS,
    stat_col: str = "neg_t_stat",
    k_neighbors: Optional[int] = None,
) -> MatchedNullEnrichmentResult:
    """Sample 1,000 4D-matched null gene sets and compute empirical p_matched + preranked ES.

    Matches target genes on the 4 standardized features:
    ``(mean_chronos, sd_chronos, r_chronos_growth, mean_ccle_expr)``.
    Applies ``eligible_universe`` symmetrically to BOTH ``target_genes`` and ``gene_stats_df``
    (W-V1-5) so null and target pools are strictly identical.
    """
    if n_nulls < 1:
        raise ValueError("n_nulls must be >= 1.")

    df = gene_stats_df.copy()
    if "gene" in df.columns:
        df = df.set_index("gene")
    df.index = df.index.astype(str)

    # Symmetric universe enforcement (W-V1-5)
    t_set = {str(g) for g in target_genes}
    if eligible_universe is not None:
        u = (
            eligible_universe.eligible_genes
            if isinstance(eligible_universe, SymmetricUniverseFilterResult)
            else frozenset(str(g) for g in eligible_universe)
        )
        df = df.loc[df.index.isin(u)]
        t_set = t_set & u

    required_cols = list(match_cols) + ([stat_col] if stat_col in df.columns else [])
    missing_cols = [c for c in match_cols if c not in df.columns]
    if missing_cols:
        raise KeyError(f"gene_stats_df missing required 4D match columns: {missing_cols}")

    df = df.dropna(subset=required_cols)
    n_elig = len(df)
    target_in_df = [g for g in df.index if g in t_set]
    n_target = len(target_in_df)
    if n_target == 0 or n_elig <= n_target:
        raise ValueError(
            f"Need 0 < n_target ({n_target}) < n_eligible ({n_elig}) for 4D-matched null sampling."
        )

    # Standardize 4 matching features
    feat_raw = df[list(match_cols)].to_numpy(dtype=np.float64)
    feat_mean = np.mean(feat_raw, axis=0)
    feat_sd = np.std(feat_raw, axis=0, ddof=0)
    feat_sd = np.where(feat_sd > _EPS, feat_sd, 1.0)
    feat_z = (feat_raw - feat_mean[None, :]) / feat_sd[None, :]

    gene_to_pos = {g: i for i, g in enumerate(df.index)}
    target_pos = np.asarray([gene_to_pos[g] for g in target_in_df], dtype=np.int64)

    # Pairwise Euclidean distance in standardized 4D space from each target gene to all eligible genes
    target_z = feat_z[target_pos]  # (T, 4)
    dists = np.linalg.norm(target_z[:, None, :] - feat_z[None, :, :], axis=2)  # (T, N)
    # Order candidate pool per target gene by 4D proximity
    k_pool = int(k_neighbors) if k_neighbors is not None else min(max(15, int(0.05 * n_elig)), n_elig)
    k_pool = max(k_pool, min(n_target + 5, n_elig))
    nn_order = np.argsort(dists, axis=1)  # (T, N)

    has_stat = stat_col in df.columns
    stat_vals = df[stat_col].to_numpy(dtype=np.float64) if has_stat else np.zeros(n_elig, dtype=np.float64)

    # Pre-sort stats descending for fast preranked GSEA ES
    desc_order = np.argsort(-stat_vals, kind="mergesort")
    sorted_stats = stat_vals[desc_order]
    inv_desc = np.empty(n_elig, dtype=np.int64)
    inv_desc[desc_order] = np.arange(n_elig, dtype=np.int64)

    obs_mean = float(np.mean(stat_vals[target_pos]))
    obs_hit_mask = np.zeros(n_elig, dtype=bool)
    obs_hit_mask[inv_desc[target_pos]] = True
    obs_es = _preranked_gsea_es(sorted_stats, obs_hit_mask)

    rng = np.random.default_rng(seed)
    null_means = np.empty(n_nulls, dtype=np.float64)
    null_es = np.empty(n_nulls, dtype=np.float64)
    null_feat_means = np.empty((n_nulls, len(match_cols)), dtype=np.float64)

    for r in range(n_nulls):
        chosen = np.empty(n_target, dtype=np.int64)
        used = np.zeros(n_elig, dtype=bool)
        perm_t = rng.permutation(n_target)
        for idx_step, t_i in enumerate(perm_t):
            pool = nn_order[t_i, :k_pool]
            avail = pool[~used[pool]]
            if len(avail) > 0:
                pick = int(avail[rng.integers(0, len(avail))])
            else:
                # Fallback to nearest unused gene in full universe
                full_avail = nn_order[t_i][~used[nn_order[t_i]]]
                pick = int(full_avail[0])
            used[pick] = True
            chosen[idx_step] = pick

        null_means[r] = float(np.mean(stat_vals[chosen]))
        hit_m = np.zeros(n_elig, dtype=bool)
        hit_m[inv_desc[chosen]] = True
        null_es[r] = _preranked_gsea_es(sorted_stats, hit_m)
        null_feat_means[r] = np.mean(feat_z[chosen], axis=0)

    p_matched = float((1 + int(np.sum(null_means >= obs_mean))) / (n_nulls + 1))
    p_matched_es = float((1 + int(np.sum(null_es >= obs_es))) / (n_nulls + 1))

    # Sign-matched NES normalization (FGSEA convention)
    if obs_es >= 0.0:
        pos_null = null_es[null_es > 0.0]
        nes = float(obs_es / np.mean(pos_null)) if len(pos_null) > 0 else 0.0
    else:
        neg_null = null_es[null_es < 0.0]
        nes = float(obs_es / np.mean(np.abs(neg_null))) if len(neg_null) > 0 else 0.0

    target_z_mean = np.mean(target_z, axis=0)
    null_z_grand_mean = np.mean(null_feat_means, axis=0)
    smd = target_z_mean - null_z_grand_mean
    smd_dict = {str(col): float(val) for col, val in zip(match_cols, smd)}

    return MatchedNullEnrichmentResult(
        n_target_genes=n_target,
        n_eligible_universe=n_elig,
        n_nulls=n_nulls,
        obs_mean_stat=obs_mean,
        null_mean_stats=null_means,
        p_matched=p_matched,
        obs_es=obs_es,
        null_es=null_es,
        nes=nes,
        p_matched_es=p_matched_es,
        balance_max_abs_smd=float(np.max(np.abs(smd))),
        balance_smd_by_feature=smd_dict,
    )


# ===========================================================================
# 7. Pre-Registered 3-Tier Verdict Classifier (HB-V1-7; Zero Gray Zones)
# ===========================================================================
@dataclass(frozen=True)
class VerdictDecision:
    """Detailed audit decision returned by classify_experiment_verdict_detailed."""

    exp_id: str
    verdict: Verdict
    reasons: tuple[str, ...]


def _req_float(m: Mapping[str, Any], key: str) -> float:
    if key not in m or m[key] is None:
        raise KeyError(f"Missing required metric key {key!r}.")
    val = float(m[key])
    if not np.isfinite(val):
        raise ValueError(f"Metric {key!r} must be finite; got {val!r}.")
    return val


def _opt_float(m: Mapping[str, Any], key: str, default: Optional[float] = None) -> Optional[float]:
    if key not in m or m[key] is None:
        return default
    val = float(m[key])
    if not np.isfinite(val):
        raise ValueError(f"Metric {key!r} must be finite when supplied; got {val!r}.")
    return val


def _extract_organ_values(m: Mapping[str, Any], key: str) -> list[float]:
    if key not in m or m[key] is None:
        raise KeyError(f"Missing required metric key {key!r}.")
    raw = m[key]
    vals = list(raw.values()) if isinstance(raw, Mapping) else list(raw)
    if not vals:
        raise ValueError(f"Metric {key!r} must be non-empty.")
    out = [float(v) for v in vals]
    if not all(np.isfinite(v) for v in out):
        raise ValueError(f"Metric {key!r} contains non-finite values.")
    return out


def classify_experiment_verdict_detailed(
    exp_id: str,
    metrics_dict: Mapping[str, Any],
) -> VerdictDecision:
    """Evaluate exact pre-registered 3-tier verdict for E1.1-E3.3 with zero gray zones."""
    eid = str(exp_id).strip().upper()
    m = metrics_dict
    reasons: list[str] = []

    if eid == "E1.1":
        d_auc = _req_float(m, "delta_auroc_vs_clin")
        d_auc_ci = _req_float(m, "delta_auroc_ci_lower")
        d_comp = _req_float(m, "delta_vs_best_comparator")
        d_cidx = _opt_float(m, "delta_cindex_vs_clin")
        d_cidx_ci = _opt_float(m, "delta_cindex_ci_lower")
        d_bss = _opt_float(m, "delta_ipcw_bss_missing_omics")

        cidx_conf = d_cidx is not None and d_cidx >= 0.025 and (d_cidx_ci is not None and d_cidx_ci > 0.0)
        auc_conf = d_auc >= 0.030 and d_auc_ci > 0.0
        clin_ci_pos = d_auc_ci > 0.0 or cidx_conf
        comp_conf = d_comp >= 0.015 or (d_bss is not None and d_bss >= 0.020)

        # Lower FALSIFIED triggers
        if d_comp <= 0.0:
            reasons.append(f"Loses to best comparator (delta={d_comp:.4f} <= 0).")
        if not clin_ci_pos:
            reasons.append("95% CI vs Clinical-Only spans 0.")
        if d_auc < 0.015 and not cidx_conf:
            reasons.append(f"Delta AUROC vs Clinical-Only ({d_auc:.4f}) < +0.015.")
        if reasons:
            return VerdictDecision(eid, Verdict.FALSIFIED, tuple(reasons))

        if (auc_conf or cidx_conf) and comp_conf:
            return VerdictDecision(eid, Verdict.CONFIRMED, ("All E1.1 upper criteria met.",))
        return VerdictDecision(
            eid,
            Verdict.PARTIAL_INCONCLUSIVE,
            ("Positive gain over Clinical-Only and comparators, below CONFIRMED upper bar.",),
        )

    if eid == "E1.2":
        d_multi = _req_float(m, "delta_multi_vs_best_single")
        d_multi_ci = _req_float(m, "delta_multi_ci_lower")
        any_below_lin = bool(m.get("any_modality_below_linear", False))
        d_bss = _req_float(m, "delta_ipcw_bss")
        rna_deg = _opt_float(m, "rna_only_nll_degradation", 0.0)
        assert rna_deg is not None

        if d_multi <= 0.0:
            reasons.append(f"Multi-omic does not beat best single-omic (delta={d_multi:.4f} <= 0).")
        if any_below_lin:
            reasons.append("At least one single-modality view degraded below linear baseline.")
        if rna_deg > 0.01:
            reasons.append(f"Cross-modal SSL degraded standalone RNA-only val NLL by {rna_deg:.4f} > 0.01.")
        if d_bss <= 0.0:
            reasons.append(f"Delta IPCW-BSS ({d_bss:.4f}) <= 0.")
        if reasons:
            return VerdictDecision(eid, Verdict.FALSIFIED, tuple(reasons))

        if d_multi_ci > 0.0 and d_bss >= 0.020:
            return VerdictDecision(eid, Verdict.CONFIRMED, ("All E1.2 upper criteria met.",))
        return VerdictDecision(
            eid,
            Verdict.PARTIAL_INCONCLUSIVE,
            ("Positive multi-omic gain without degradation, but CI spans 0 or delta_IPCW-BSS < +0.020.",),
        )

    if eid == "E1.3":
        same_slope = _req_float(m, "same_era_slope")
        same_ece = _req_float(m, "same_era_ece")
        cross_slope = _opt_float(m, "cross_era_slope", same_slope)
        cross_ece = _opt_float(m, "cross_era_recal_ece", same_ece)
        assert cross_slope is not None and cross_ece is not None
        auroc_err = _req_float(m, "ipcw_auroc_error")
        aurc_ok = bool(m.get("aurc_beats_random", True))
        venet_p = _req_float(m, "venet_p_emp")
        meta_p = _req_float(m, "meta_pcna_hr_p")
        shortcut_auc = _req_float(m, "shortcut_probe_auroc")

        if venet_p >= 0.05:
            reasons.append(f"Failed Venet random signature control (p_emp={venet_p:.4f} >= 0.05).")
        if meta_p >= 0.05:
            reasons.append(f"Failed meta-PCNA multivariable control (p={meta_p:.4f} >= 0.05).")
        if shortcut_auc > SHORTCUT_PROBE_MAX_AUROC:
            reasons.append(f"Modality-Mask shortcut probe failed ({shortcut_auc:.4f} > {SHORTCUT_PROBE_MAX_AUROC}).")
        if not (0.65 <= same_slope <= 1.35):
            reasons.append(f"Same-era slope {same_slope:.4f} outside [0.65, 1.35].")
        if not (0.65 <= cross_slope <= 1.35):
            reasons.append(f"Cross-era slope {cross_slope:.4f} outside [0.65, 1.35].")
        if same_ece > 0.08:
            reasons.append(f"Same-era ECE {same_ece:.4f} > 0.08.")
        if cross_ece > 0.08:
            reasons.append(f"Cross-era recalibrated ECE {cross_ece:.4f} > 0.08.")
        if auroc_err < 0.58:
            reasons.append(f"IPCW AUROC_error {auroc_err:.4f} < 0.58.")
        if reasons:
            return VerdictDecision(eid, Verdict.FALSIFIED, tuple(reasons))

        if (
            0.80 <= same_slope <= 1.20
            and same_ece <= 0.05
            and 0.80 <= cross_slope <= 1.20
            and cross_ece <= 0.05
            and auroc_err >= 0.65
            and aurc_ok
        ):
            return VerdictDecision(eid, Verdict.CONFIRMED, ("All E1.3 calibration, UQ & control gates met.",))
        return VerdictDecision(
            eid,
            Verdict.PARTIAL_INCONCLUSIVE,
            ("Controls passed, but calibration or UQ falls in intermediate range.",),
        )

    if eid == "E2.1":
        d_prior = _req_float(m, "delta_auroc_vs_prior")
        d_prior_ci = _req_float(m, "delta_auroc_ci_lower")
        n_beat = int(m["n_core_organs_beat_comparator"])
        persists_meta = bool(m.get("persists_metachronous", True))
        panel_auc = _opt_float(m, "gene_panel_probe_auroc", 0.50)
        assert panel_auc is not None

        if d_prior < 0.020:
            reasons.append(f"Within-cancer delta AUROC vs prior ({d_prior:.4f}) < +0.020.")
        if d_prior_ci <= 0.0:
            reasons.append("Within-cancer delta AUROC 95% CI spans 0.")
        if n_beat <= 1:
            reasons.append(f"Beats best comparator on only {n_beat}/4 core organs (<= 1).")
        if panel_auc > SHORTCUT_PROBE_MAX_AUROC:
            reasons.append(f"GENE_PANEL probe failed ({panel_auc:.4f} > {SHORTCUT_PROBE_MAX_AUROC}).")
        if reasons:
            return VerdictDecision(eid, Verdict.FALSIFIED, tuple(reasons))

        if d_prior >= 0.040 and n_beat >= 3 and persists_meta:
            return VerdictDecision(eid, Verdict.CONFIRMED, ("All E2.1 upper criteria met.",))
        return VerdictDecision(
            eid,
            Verdict.PARTIAL_INCONCLUSIVE,
            ("Intermediate within-lineage organotropism gain.",),
        )

    if eid == "E2.2":
        loco_auc = _req_float(m, "median_strict_loco_auroc")
        if loco_auc < 0.55:
            return VerdictDecision(
                eid, Verdict.FALSIFIED, (f"Median Strict-LOCO AUROC ({loco_auc:.4f}) < 0.55.",)
            )
        if loco_auc >= 0.60:
            return VerdictDecision(
                eid, Verdict.CONFIRMED, (f"Median Strict-LOCO AUROC ({loco_auc:.4f}) >= 0.60.",)
            )
        return VerdictDecision(
            eid,
            Verdict.PARTIAL_INCONCLUSIVE,
            (f"Median Strict-LOCO AUROC ({loco_auc:.4f}) in [0.55, 0.60).",),
        )

    if eid == "E2.3":
        slopes = _extract_organ_values(m, "organ_slopes")
        eces = _extract_organ_values(m, "organ_eces")
        n_dca = int(m["n_core_organs_positive_dca"])

        if any(s < 0.65 or s > 1.35 for s in slopes):
            reasons.append("At least one core organ slope outside [0.65, 1.35].")
        if any(e > 0.08 for e in eces):
            reasons.append("At least one core organ ECE > 0.08.")
        if n_dca <= 1:
            reasons.append(f"Positive DCA Net Benefit on only {n_dca}/4 core organs (<= 1).")
        if reasons:
            return VerdictDecision(eid, Verdict.FALSIFIED, tuple(reasons))

        if all(0.80 <= s <= 1.20 for s in slopes) and all(e <= 0.05 for e in eces) and n_dca >= 4:
            return VerdictDecision(eid, Verdict.CONFIRMED, ("All E2.3 calibration & DCA criteria met.",))
        return VerdictDecision(
            eid,
            Verdict.PARTIAL_INCONCLUSIVE,
            ("Intermediate organ calibration or partial (2-3/4) DCA Net Benefit.",),
        )

    if eid == "E3.1":
        all5_rho = _req_float(m, "all5_rho")
        all5_q = _req_float(m, "all5_q")
        n_matched = int(m["n_matched_core_organs"])
        kidney_ok = bool(m.get("kidney_divergence_ok", True))

        all5_confirmed = all5_rho >= 0.20 and all5_q < 0.05
        all5_partial = all5_rho >= 0.10 and all5_q < 0.05

        if all5_confirmed and n_matched >= 2 and kidney_ok:
            return VerdictDecision(eid, Verdict.CONFIRMED, ("All E3.1 MetMap primary criteria met.",))
        if all5_partial or n_matched >= 1:
            return VerdictDecision(
                eid,
                Verdict.PARTIAL_INCONCLUSIVE,
                ("Partial MetMap transfer (All 5 rho in [0.10, 0.20) or 1/4 core organs or kidney control mismatch).",),
            )
        return VerdictDecision(
            eid,
            Verdict.FALSIFIED,
            ("MetMap All 5 fails (rho < 0.10 or q >= 0.05) and 0/4 core organs match.",),
        )

    if eid == "E3.2":
        n_prog = int(m["n_non_prolif_programs_surviving"])
        rho_stab = _req_float(m, "cross_cohort_stability_rho")
        collapsed = bool(m.get("meta_pcna_signal_collapsed", False))
        cptac_ok = bool(m.get("cptac3_concordant", True))
        biphasic_ok = bool(m.get("biphasic_polarity_resolved", True))

        if rho_stab < 0.30:
            reasons.append(f"Cross-cohort stability rho ({rho_stab:.4f}) < 0.30.")
        if collapsed:
            reasons.append("Signal collapsed under meta-PCNA-residualized gene input ablation.")
        if n_prog < 1:
            reasons.append("Zero non-proliferation programs survived dual proliferation block.")
        if reasons:
            return VerdictDecision(eid, Verdict.FALSIFIED, tuple(reasons))

        if n_prog >= 3 and rho_stab >= 0.50 and cptac_ok and biphasic_ok:
            return VerdictDecision(eid, Verdict.CONFIRMED, ("All E3.2 biological program criteria met.",))
        return VerdictDecision(
            eid,
            Verdict.PARTIAL_INCONCLUSIVE,
            ("Partial biological program replication (1-2 programs or stability in [0.30, 0.50)).",),
        )

    if eid == "E3.3":
        n_hits = int(m["n_hits_fdr_005"])
        p_matched = _req_float(m, "p_matched")

        if n_hits < 3:
            reasons.append(f"Fewer than 3 non-pan-essential hits at FDR < 0.05 (n={n_hits}).")
        if p_matched >= 0.05:
            reasons.append(f"4D-matched null enrichment not significant (p_matched={p_matched:.4f} >= 0.05).")
        if reasons:
            return VerdictDecision(eid, Verdict.FALSIFIED, tuple(reasons))

        if n_hits >= 10 and p_matched < 0.01:
            return VerdictDecision(eid, Verdict.CONFIRMED, ("All E3.3 DepMap Chronos criteria met.",))
        return VerdictDecision(
            eid,
            Verdict.PARTIAL_INCONCLUSIVE,
            ("Intermediate DepMap hits (3-9) or enrichment p_matched in [0.01, 0.05).",),
        )

    raise ValueError(
        f"Unknown exp_id {exp_id!r}. Expected one of E1.1, E1.2, E1.3, E2.1, E2.2, E2.3, E3.1, E3.2, E3.3."
    )


def classify_experiment_verdict(
    exp_id: str,
    metrics_dict: Mapping[str, Any],
) -> Verdict:
    """Return pre-registered 3-tier Verdict (CONFIRMED / PARTIAL-INCONCLUSIVE / FALSIFIED)."""
    return classify_experiment_verdict_detailed(exp_id, metrics_dict).verdict


__all__ = [
    "BANNED_CONTAMINATED_MSIGDB_SETS",
    "CANONICAL_MSG_SUPPRESSORS",
    "DEFAULT_METMAP_VIEWS",
    "METMAP_4D_MATCH_COLS",
    "PROLIFERATION_PATHWAY_NAMES",
    "DepMapChronosResult",
    "DirectionSplitReferenceSets",
    "DualProliferationAuditResult",
    "EnsembleUQResult",
    "IPCWConformalSurvivalResult",
    "IPCWErrorUQResult",
    "MatchedNullEnrichmentResult",
    "MetaPCNACoxResult",
    "MetaPCNAResidualizer",
    "MetMapEvalResult",
    "PathwayAttributionResult",
    "ShortcutProbeResult",
    "SplitConformalBinaryResult",
    "SymmetricUniverseFilterResult",
    "VenetNullResult",
    "VerdictDecision",
    "aggregate_deep_ensemble",
    "apply_meta_pcna_residualizer",
    "apply_symmetric_depmap_universe_filter",
    "benjamini_hochberg_fdr",
    "build_direction_split_reference_sets",
    "classify_experiment_verdict",
    "classify_experiment_verdict_detailed",
    "compute_ipcw_auroc_error_and_aurc",
    "compute_partial_spearman",
    "compute_pathway_ablation_attributions",
    "compute_singscore_n1",
    "dual_proliferation_ablation_audit",
    "evaluate_metmap_zeroshot",
    "fit_meta_pcna_residualizer",
    "ipcw_conformal_survival_lower_bounds",
    "load_meta_pcna_genes",
    "multivariable_meta_pcna_cox_check",
    "run_depmap_chronos_regression",
    "run_gene_panel_shortcut_probe",
    "run_modality_mask_shortcut_probe",
    "run_venet_random_signature_null",
    "sample_4d_matched_nulls",
    "split_conformal_binary_intervals",
]
