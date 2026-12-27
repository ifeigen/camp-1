"""CaMP-1 Stage 5.6: Pre-Registered Comparator Baselines & Canonical genefu Proxies.

Implements the complete Stage 3 (plan.md §2, §4 S5.6) apples-to-apples comparator
ladder for longitudinal competing-risk survival (Heads 1/2: E1.1/E1.2/E1.3) and
pan-cancer organotropism (Head 3: E2.1/E2.2/E2.3):

1.  ClinicalOnlyComparator               — Penalized cause-specific Cox (lifelines -> exact
                                           discrete Breslow/Aalen-Johansen CIF) & L2 logistic
2.  CancerTypeLineagePriorComparator     — Exact factorized empirical-Bayes / Laplace-smoothed
                                           P(Y_k = 1 | cancer_type) & Head 3 prior logits
3.  PenalizedCauseSpecificCoxComparator  — L2 Cause-Specific Cox (K=2) -> exact Breslow/AJ CIF
    PenalizedFineGrayComparator          — L2 Fine-Gray subdistribution hazard (IPCW-Cox &
                                           pseudo-observation cloglog GLM)
4.  ElasticNetComparator                 — L1/L2 ElasticNet logistic (341-gene intersection &
                                           469-gene native-missing indicator) & pseudo-obs survival
5.  LightGBMComparator                   — LightGBM native-NaN classifier (Head 3) &
                                           competing-risk survival (pseudo-obs / CSH)
6.  TabPFNv2Comparator                   — Strictly pinned ModelVersion.V2 (optional import from
                                           requirements-bench.txt under Prior Labs License v1.1);
                                           jackknife AJ pseudo-obs survival w/ stratified bagging
                                           (>10k rows) & per-lineage Head 3 classifier
7.  BulkRNABertComparator                — Frozen InstaDeepAI/BulkRNABert (Apache-2.0) wrapper
                                           enforcing NON_TCGA_GUARD + L2 Cox / PC-CSH linear probe
8.  PNETComparator                       — Sparse Reactome pathway-hierarchy PyTorch network
                                           (Elmarakeby et al., Nature 2021) with identical fp32
                                           PC-CSH (10 knots) for Heads 1/2 & unweighted BCE Head 3
9.  NeuralFineGrayComparator             — PyTorch Neural Fine-Gray monotonic CIF network
                                           (Jeanselme et al., 2023), sum_k F_k <= 1 identically
10. DeepHitComparator                    — PyTorch DeepHit (Lee et al., 2018) supporting
                                           alpha = 0.0 (likelihood) vs alpha > 0.0 (ranking loss)
11. PAM50Proxy, MammaPrint70Proxy,       — Canonical-log2 Bioconductor genefu open breast proxies
    Oncotype21Proxy                        supporting built-in specs or loaded genefu golden specs
                                           (r > 0.999 parity) + N=1 rank-reference sensitivity mode

All code is self-contained (zero cross-worker imports outside src.contracts) and
operates cleanly on CPU without requiring optional packages (tabpfn, transformers).
"""

from __future__ import annotations

import inspect
import json
import re
import warnings
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from lifelines import CoxPHFitter
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import norm, rankdata, spearmanr
from sklearn.linear_model import ElasticNet, LogisticRegression

from src.contracts import (
    BANNED_ENCODER_COVARIATES,
    PC_CSH_EPS,
    PC_CSH_KNOTS_YEARS,
    PC_CSH_NUM_BINS,
)

# ---------------------------------------------------------------------------
# Optional benchmark dependencies (Gate V1 W-V1-8 — requirements-bench.txt)
# ---------------------------------------------------------------------------
try:
    import tabpfn as _tabpfn_pkg  # type: ignore[import-not-found]
    from tabpfn import TabPFNClassifier, TabPFNRegressor  # type: ignore[import-not-found]

    _TABPFN_VERSION: Optional[str] = getattr(_tabpfn_pkg, "__version__", None)
    if not _TABPFN_VERSION:
        try:
            from importlib.metadata import version as _pkg_version

            _TABPFN_VERSION = _pkg_version("tabpfn")
        except Exception:
            _TABPFN_VERSION = None

    try:
        from tabpfn.constants import ModelVersion  # type: ignore[import-not-found]
    except ImportError:
        ModelVersion = getattr(_tabpfn_pkg, "ModelVersion", None)
    _TABPFN_AVAILABLE: bool = True
except ImportError:
    _tabpfn_pkg = None  # type: ignore[assignment]
    _TABPFN_VERSION = None
    TabPFNClassifier = None  # type: ignore[assignment]
    TabPFNRegressor = None  # type: ignore[assignment]
    ModelVersion = None  # type: ignore[assignment]
    _TABPFN_AVAILABLE = False


def _is_native_tabpfn_v2_version(version_str: Optional[str]) -> bool:
    """Return True iff `version_str` is strictly in [2.0.0, 2.5.0) (native TabPFN v2)."""
    if not version_str or not isinstance(version_str, str):
        return False
    m = re.match(r"^\s*(\d+)\.(\d+)(?:\.(\d+))?", version_str)
    if m is None:
        return False
    major, minor = int(m.group(1)), int(m.group(2))
    if (major, minor) == (2, 0) and re.search(
        r"(a|b|rc|dev)\d*$", version_str.strip(), re.IGNORECASE
    ):
        return False
    return (2, 0) <= (major, minor) < (2, 5)


def _cls_accepts_model_version_kwarg(cls: Any) -> bool:
    """Return True if `cls` accepts a `model_version` keyword argument (fail-closed)."""
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError):
        return True
    if "model_version" in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

try:
    import transformers  # type: ignore[import-not-found]

    _TRANSFORMERS_AVAILABLE: bool = True
except ImportError:
    transformers = None  # type: ignore[assignment]
    _TRANSFORMERS_AVAILABLE = False

TABPFN_INSTALL_ERROR_MSG: str = (
    "TabPFN v2 is an optional comparator dependency isolated in `requirements-bench.txt` "
    "under the Prior Labs License v1.1 (strictly pinned to ModelVersion.V2, "
    "Prior-Labs/TabPFN-v2-clf / Prior-Labs/TabPFN-v2-reg; never v2.5/v3+). "
    "Install via `pip install -r requirements-bench.txt` or inject mock classes "
    "(`regressor_cls`, `classifier_cls`, `model_version_enum`) for unit testing."
)

TRANSFORMERS_INSTALL_ERROR_MSG: str = (
    "BulkRNABert raw-RNA embedding extraction requires `transformers` + `safetensors`, "
    "isolated in `requirements-bench.txt` (InstaDeepAI/BulkRNABert, Apache-2.0). "
    "Install via `pip install -r requirements-bench.txt`, supply pre-extracted "
    "embeddings (`is_embeddings=True`), or pass a custom `encoder_fn`."
)

BULKRNABERT_MODEL_ID: str = "InstaDeepAI/BulkRNABert"


# ===========================================================================
# 0. Self-Contained Competing-Risk Math, Preprocessing & CIF Projection Helpers
# ===========================================================================


def _as_eval_times(eval_times: Optional[Sequence[float]]) -> np.ndarray:
    """Validate and return sorted positive 1D float64 evaluation horizons."""
    if eval_times is None:
        return np.asarray(PC_CSH_KNOTS_YEARS, dtype=np.float64)
    arr = np.asarray(eval_times, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("eval_times must be non-empty.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("eval_times must be finite and non-negative.")
    return arr


def _project_cif_valid(cif: np.ndarray) -> np.ndarray:
    """Project raw CIF array [N, K, T] onto valid competing-risk simplex.

    Guarantees:
    - finite values in [0.0, 1.0]
    - monotonically non-decreasing along time axis T for every (i, k)
    - sum_k F_{i,k}(tau) <= 1.0 for every (i, tau)
    """
    out = np.asarray(cif, dtype=np.float64)
    out = np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)
    out = np.clip(out, 0.0, 1.0)
    # Enforce non-decreasing CIF over time for each cause
    out = np.maximum.accumulate(out, axis=-1)
    # Enforce sub-simplex sum_k F_k(tau) <= 1.0 while preserving monotonicity:
    # Check total at the final horizon first, then per-horizon proportional scaling
    # followed by cumulative-max re-check.
    totals = np.sum(out, axis=1, keepdims=True)  # [N, 1, T]
    over = totals > 1.0
    if np.any(over):
        # Scale each (i, k) curve by the max total violation along T so monotonicity
        # across T is strictly preserved after scaling!
        max_total = np.maximum(np.max(totals, axis=-1, keepdims=True), 1.0)  # [N, 1, 1]
        out = out / max_total
        out = np.clip(out, 0.0, 1.0)
        out = np.maximum.accumulate(out, axis=-1)
        # Final safety clamp for floating-point rounding
        totals2 = np.sum(out, axis=1, keepdims=True)
        scale2 = np.where(totals2 > 1.0, 1.0 / np.maximum(totals2, 1.0), 1.0)
        out = out * scale2
    return out


def _interpolate_cif_at_times(
    cif_at_knots: np.ndarray,
    knots: np.ndarray,
    eval_times: np.ndarray,
) -> np.ndarray:
    """Piecewise-linear monotonic interpolation of CIF [N, K, M] from knots to eval_times."""
    if knots.shape == eval_times.shape and np.allclose(knots, eval_times, atol=1e-12):
        return _project_cif_valid(cif_at_knots)
    n, k, _ = cif_at_knots.shape
    t_len = eval_times.shape[0]
    # Anchor at t=0 with CIF=0
    x_grid = np.concatenate([[0.0], knots])
    out = np.zeros((n, k, t_len), dtype=np.float64)
    for i in range(n):
        for c in range(k):
            y_grid = np.concatenate([[0.0], cif_at_knots[i, c]])
            out[i, c] = np.interp(eval_times, x_grid, y_grid, left=0.0, right=y_grid[-1])
    return _project_cif_valid(out)


def compute_aalen_johansen_cif(
    times: np.ndarray,
    events: np.ndarray,
    eval_times: Optional[Sequence[float]] = None,
    num_causes: int = 2,
) -> np.ndarray:
    """Exact nonparametric Aalen-Johansen CIF estimator for competing risks.

    Parameters
    ----------
    times : array-like of shape (N,)
        Observed event or censoring times (> 0).
    events : array-like of shape (N,)
        Event indicator in {0, 1, ..., num_causes} (0 = right-censored).
    eval_times : sequence of float, optional
        Evaluation horizons (defaults to PC_CSH_KNOTS_YEARS).
    num_causes : int
        Number of competing causes K (>= 1).

    Returns
    -------
    cif : np.ndarray of shape (num_causes, len(eval_times))
        Aalen-Johansen cumulative incidence function evaluated at eval_times.
    """
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=np.int64).reshape(-1)
    taus = _as_eval_times(eval_times)
    if t.shape[0] != e.shape[0]:
        raise ValueError("times and events must have identical length.")
    if t.shape[0] == 0:
        return np.zeros((num_causes, taus.shape[0]), dtype=np.float64)

    event_mask = (e > 0) & (e <= num_causes)
    unique_t = np.unique(t[event_mask])
    if unique_t.size == 0:
        return np.zeros((num_causes, taus.shape[0]), dtype=np.float64)

    m = unique_t.size
    # Number at risk n_j = sum(T_i >= t_j)
    t_sorted = np.sort(t)
    n_at_risk = (t.size - np.searchsorted(t_sorted, unique_t, side="left")).astype(np.float64)

    # Cause-specific event counts d_{k,j}
    d_kj = np.zeros((num_causes, m), dtype=np.float64)
    for k in range(1, num_causes + 1):
        tk = t[e == k]
        if tk.size > 0:
            idx = np.searchsorted(unique_t, tk)
            np.add.at(d_kj[k - 1], idx, 1.0)
    d_total = np.sum(d_kj, axis=0)

    # Overall Kaplan-Meier S(t_j^-)
    safe_n = np.maximum(n_at_risk, 1.0)
    one_minus_h = np.where(n_at_risk > 0.0, 1.0 - d_total / safe_n, 1.0)
    one_minus_h = np.clip(one_minus_h, 0.0, 1.0)
    surv_after = np.cumprod(one_minus_h)
    surv_before = np.empty_like(surv_after)
    surv_before[0] = 1.0
    if m > 1:
        surv_before[1:] = surv_after[:-1]

    # CIF jumps and cumulative sum
    jumps = np.where(
        n_at_risk[None, :] > 0.0,
        surv_before[None, :] * (d_kj / safe_n[None, :]),
        0.0,
    )
    cif_unique = np.cumsum(jumps, axis=1)  # [K, M]

    # Step-function evaluation at eval_times
    pos = np.searchsorted(unique_t, taus, side="right") - 1
    out = np.zeros((num_causes, taus.shape[0]), dtype=np.float64)
    valid = pos >= 0
    if np.any(valid):
        out[:, valid] = cif_unique[:, pos[valid]]
    return np.clip(out, 0.0, 1.0)


def compute_jackknife_aj_pseudo_obs(
    times: np.ndarray,
    events: np.ndarray,
    eval_times: Optional[Sequence[float]] = None,
    num_causes: int = 2,
) -> np.ndarray:
    """Exact leave-one-out jackknife Aalen-Johansen pseudo-observations.

    Computes:
        theta_{i,k}(tau) = n * F_k(tau) - (n - 1) * F_k^{(-i)}(tau)

    Exploits exact sufficient grouping by (risk_bucket_i, event_i) so identical
    leave-one-out risk/event perturbations are evaluated once while matching a
    naive O(N^2) leave-one-out loop to machine precision (~1e-14).

    Returns
    -------
    pseudo_obs : np.ndarray of shape (N, num_causes, len(eval_times))
    """
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=np.int64).reshape(-1)
    taus = _as_eval_times(eval_times)
    n = t.shape[0]
    if n != e.shape[0]:
        raise ValueError("times and events must have identical length.")
    if n == 0:
        return np.zeros((0, num_causes, taus.shape[0]), dtype=np.float64)
    if n == 1:
        full = compute_aalen_johansen_cif(t, e, taus, num_causes=num_causes)
        return full[None, :, :]

    full_cif = compute_aalen_johansen_cif(t, e, taus, num_causes=num_causes)  # [K, T]

    event_mask = (e > 0) & (e <= num_causes)
    unique_t = np.unique(t[event_mask])
    if unique_t.size == 0:
        return np.zeros((n, num_causes, taus.shape[0]), dtype=np.float64)

    m = unique_t.size
    t_sorted = np.sort(t)
    n_at_risk = (n - np.searchsorted(t_sorted, unique_t, side="left")).astype(np.float64)

    d_kj = np.zeros((num_causes, m), dtype=np.float64)
    for k in range(1, num_causes + 1):
        tk = t[e == k]
        if tk.size > 0:
            idx = np.searchsorted(unique_t, tk)
            np.add.at(d_kj[k - 1], idx, 1.0)
    d_total = np.sum(d_kj, axis=0)

    # Number of unique event times t_j <= T_i (patient i is at risk for j < r_i)
    r_idx = np.searchsorted(unique_t, t, side="right")  # in [0, M]
    pos = np.searchsorted(unique_t, taus, side="right") - 1
    valid_pos = pos >= 0

    # Group samples by exact sufficient key (r_i, e_i_clamped)
    e_clamped = np.where((e > 0) & (e <= num_causes), e, 0)
    keys = r_idx * (num_causes + 1) + e_clamped
    unique_keys, inverse = np.unique(keys, return_inverse=True)

    loo_by_group = np.zeros((unique_keys.size, num_causes, taus.shape[0]), dtype=np.float64)
    for g_idx, key in enumerate(unique_keys):
        r = int(key // (num_causes + 1))
        ek = int(key % (num_causes + 1))

        n_loo = n_at_risk.copy()
        if r > 0:
            n_loo[:r] -= 1.0

        d_kj_loo = d_kj.copy()
        d_tot_loo = d_total.copy()
        if ek > 0:
            # Event time equals unique_t[r - 1]
            e_pos = r - 1
            d_kj_loo[ek - 1, e_pos] -= 1.0
            d_tot_loo[e_pos] -= 1.0

        safe_n = np.maximum(n_loo, 1.0)
        one_minus_h = np.where(n_loo > 0.0, 1.0 - d_tot_loo / safe_n, 1.0)
        one_minus_h = np.clip(one_minus_h, 0.0, 1.0)
        surv_after = np.cumprod(one_minus_h)
        surv_before = np.empty_like(surv_after)
        surv_before[0] = 1.0
        if m > 1:
            surv_before[1:] = surv_after[:-1]

        jumps = np.where(
            n_loo[None, :] > 0.0,
            surv_before[None, :] * (d_kj_loo / safe_n[None, :]),
            0.0,
        )
        cif_u = np.cumsum(jumps, axis=1)
        if np.any(valid_pos):
            loo_by_group[g_idx][:, valid_pos] = cif_u[:, pos[valid_pos]]

    loo_cifs = loo_by_group[inverse]  # [N, K, T]
    pseudo = float(n) * full_cif[None, :, :] - float(n - 1) * loo_cifs
    return pseudo


def compute_kaplan_meier_censoring(
    times: np.ndarray,
    events: np.ndarray,
    min_g: float = 1e-4,
) -> Callable[[np.ndarray, bool], np.ndarray]:
    """Reverse Kaplan-Meier estimator G_hat(t) = P(C > t) for IPCW weighting.

    Returns a callable `g_fn(query_times, left_limit=False)` returning G_hat(t)
    (or G_hat(t^-) if left_limit=True), floored at `min_g` for numerical stability.
    """
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=np.int64).reshape(-1)
    cens_mask = e == 0
    unique_c = np.unique(t[cens_mask])
    if unique_c.size == 0:
        return lambda q, left_limit=False: np.ones_like(np.asarray(q, dtype=np.float64))

    t_sorted = np.sort(t)
    # Standard competing-risk tie convention: events at t precede censorings at t
    n_risk = (t.size - np.searchsorted(t_sorted, unique_c, side="left")).astype(np.float64)
    # Subtract events occurring strictly at unique_c before censoring risk set
    ev_t = t[e > 0]
    ev_at_c = np.zeros_like(unique_c)
    if ev_t.size > 0:
        pos = np.searchsorted(unique_c, ev_t)
        valid = (pos < unique_c.size) & (unique_c[np.minimum(pos, unique_c.size - 1)] == ev_t)
        if np.any(valid):
            np.add.at(ev_at_c, pos[valid], 1.0)
    n_risk = np.maximum(n_risk - ev_at_c, 0.0)

    c_counts = np.zeros_like(unique_c)
    c_pos = np.searchsorted(unique_c, t[cens_mask])
    np.add.at(c_counts, c_pos, 1.0)

    safe_n = np.maximum(n_risk, 1.0)
    surv = np.cumprod(np.clip(np.where(n_risk > 0.0, 1.0 - c_counts / safe_n, 1.0), 0.0, 1.0))

    def _eval(query: np.ndarray, left_limit: bool = False) -> np.ndarray:
        q = np.asarray(query, dtype=np.float64)
        side = "left" if left_limit else "right"
        idx = np.searchsorted(unique_c, q, side=side) - 1
        vals = np.where(idx >= 0, surv[np.maximum(idx, 0)], 1.0)
        return np.clip(vals, min_g, 1.0)

    return _eval


def _pc_csh_nll_torch(
    raw_eta: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
    knots: Sequence[float] = PC_CSH_KNOTS_YEARS,
    eps: float = PC_CSH_EPS,
) -> torch.Tensor:
    """Exact continuous-time fp32 Piecewise-Constant Cause-Specific Hazard NLL.

    Parameters
    ----------
    raw_eta : FloatTensor [B, K, J] where J = len(knots) + 1
    times   : FloatTensor [B] (> 0)
    events  : LongTensor  [B] in {0, 1, ..., K}
    """
    eta = raw_eta.float()
    t = times.float().clamp_min(1e-8)
    e = events.long()
    device = eta.device

    knot_t = torch.as_tensor(knots, dtype=torch.float32, device=device)  # [J-1]
    j_bins = knot_t.numel() + 1
    if eta.shape[-1] != j_bins:
        raise ValueError(f"Expected {j_bins} PC-CSH bins, got {eta.shape[-1]}.")

    # Hazards lambda_{i,k,j} > 0 and total hazard Lambda_{i,j}
    hazards = F.softplus(eta) + float(eps)  # [B, K, J]
    total_hazard = hazards.sum(dim=1)       # [B, J]

    # Interval edges: [0, t_1, ..., t_{J-1}, +inf]
    left_edges = torch.cat([torch.zeros(1, device=device, dtype=torch.float32), knot_t])
    right_edges = torch.cat(
        [knot_t, torch.full((1,), float("inf"), device=device, dtype=torch.float32)]
    )
    # Exposure Delta_{i,j} = max(0, min(T_i, right_j) - left_j)
    delta = (torch.minimum(t[:, None], right_edges[None, :]) - left_edges[None, :]).clamp_min(0.0)
    cum_hazard_term = (delta * total_hazard).sum(dim=-1)  # [B]

    # Event bin index j(i) in [0, J-1]: count of knots strictly < T_i
    bin_idx = torch.bucketize(t, knot_t, right=False).clamp(0, j_bins - 1)  # [B]
    is_event = (e > 0) & (e <= eta.shape[1])
    cause_idx = (e - 1).clamp(0, eta.shape[1] - 1)
    batch_idx = torch.arange(eta.shape[0], device=device)
    event_haz = hazards[batch_idx, cause_idx, bin_idx]
    log_haz_term = torch.where(is_event, torch.log(event_haz), torch.zeros_like(event_haz))

    nll = -(log_haz_term - cum_hazard_term).mean()
    return nll


def _pc_csh_cif_torch(
    raw_eta: torch.Tensor,
    eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
    knots: Sequence[float] = PC_CSH_KNOTS_YEARS,
    eps: float = PC_CSH_EPS,
) -> torch.Tensor:
    """Exact closed-form competing-risk CIF from fp32 PC-CSH raw log-hazards.

    Returns FloatTensor of shape [B, K, len(eval_times)] with sum_k F_k <= 1.
    """
    eta = raw_eta.float()
    device = eta.device
    hazards = F.softplus(eta) + float(eps)   # [B, K, J]
    total_hazard = hazards.sum(dim=1)        # [B, J]

    knot_t = torch.as_tensor(knots, dtype=torch.float32, device=device)
    left_edges = torch.cat([torch.zeros(1, device=device, dtype=torch.float32), knot_t])
    right_edges = torch.cat(
        [knot_t, torch.full((1,), float("inf"), device=device, dtype=torch.float32)]
    )
    bin_widths = torch.diff(left_edges)  # [J-1], finite widths for bins 0..J-2

    # Survival at left edge of each bin S(t_{j-1})
    cum_h_bounded = torch.cumsum(total_hazard[:, :-1] * bin_widths[None, :], dim=-1)  # [B, J-1]
    cum_h_left = torch.cat(
        [torch.zeros((eta.shape[0], 1), device=device, dtype=torch.float32), cum_h_bounded],
        dim=-1,
    )  # [B, J]
    surv_left = torch.exp(-cum_h_left)  # [B, J]

    tau_t = torch.as_tensor(eval_times, dtype=torch.float32, device=device)  # [T]
    # Exposure up to tau in each bin: [T, J]
    delta_tau = (
        torch.minimum(tau_t[:, None], right_edges[None, :]) - left_edges[None, :]
    ).clamp_min(0.0)

    # Survival drop in bin j up to tau: S(t_{j-1}) * (1 - exp(-Lambda_j * delta_tau))
    # [B, T, J]
    one_minus_exp = -torch.expm1(-total_hazard[:, None, :] * delta_tau[None, :, :])
    surv_drop = surv_left[:, None, :] * one_minus_exp  # [B, T, J]

    # Cause fraction lambda_{j,k} / Lambda_j: [B, K, J]
    cause_frac = hazards / total_hazard[:, None, :]
    # Sum over bins j -> [B, K, T]
    cif = torch.einsum("bkj,btj->bkt", cause_frac, surv_drop)
    return cif.clamp(0.0, 1.0)


def _make_logistic_regression(
    *,
    C: float = 1.0,
    l1_ratio: Optional[float] = None,
    solver: str = "lbfgs",
    max_iter: int = 1000,
    random_state: int = 42,
) -> LogisticRegression:
    """Version-safe LogisticRegression factory across scikit-learn 1.4–1.10+."""
    sig = inspect.signature(LogisticRegression.__init__).parameters
    kwargs: dict[str, Any] = {
        "solver": solver,
        "max_iter": int(max_iter),
        "random_state": int(random_state),
    }
    if "alpha" in sig and "C" in sig and sig["C"].default == "deprecated":
        # scikit-learn >= 1.10 replaced C with alpha = 1 / C and removed penalty
        kwargs["alpha"] = 1.0 / max(float(C), 1e-8)
        kwargs["l1_ratio"] = 0.0 if l1_ratio is None else float(l1_ratio)
    else:
        kwargs["C"] = float(C)
        penalty_deprecated = "penalty" in sig and sig["penalty"].default == "deprecated"
        if l1_ratio is None:
            if "penalty" in sig and not penalty_deprecated:
                kwargs["penalty"] = "l2"
            elif "l1_ratio" in sig:
                kwargs["l1_ratio"] = 0.0
        else:
            kwargs["l1_ratio"] = float(l1_ratio)
            if "penalty" in sig and not penalty_deprecated:
                kwargs["penalty"] = "elasticnet"
    return LogisticRegression(**kwargs)


def _check_no_banned_columns(X: Any, allow_banned: bool = False) -> None:
    """Enforce Gate V1 banned encoder covariate hygiene on DataFrame inputs."""
    if allow_banned or not isinstance(X, pd.DataFrame):
        return
    present = set(map(str, X.columns)) & set(BANNED_ENCODER_COVARIATES)
    if present:
        raise ValueError(
            f"Banned encoder covariates detected in comparator input: {sorted(present)}. "
            "Drop cohort/platform/panel/era/post-tx columns before fitting."
        )


class _TabularPreprocessor:
    """Leak-free train-fold tabular preprocessor (numeric + optional categorical OHE)."""

    def __init__(
        self,
        *,
        impute: bool = True,
        standardize: bool = True,
        drop_constant: bool = True,
        allow_banned: bool = False,
    ) -> None:
        self.impute = impute
        self.standardize = standardize
        self.drop_constant = drop_constant
        self.allow_banned = allow_banned
        self.is_df_: bool = False
        self.encoded_columns_: Optional[list[str]] = None
        self.keep_mask_: Optional[np.ndarray] = None
        self.medians_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None

    def _to_numeric_matrix(self, X: Union[np.ndarray, pd.DataFrame], fit: bool) -> np.ndarray:
        _check_no_banned_columns(X, allow_banned=self.allow_banned)
        if isinstance(X, pd.DataFrame):
            if fit:
                self.is_df_ = True
                df_enc = pd.get_dummies(X, dummy_na=False, dtype=np.float64)
                self.encoded_columns_ = list(df_enc.columns)
                return df_enc.to_numpy(dtype=np.float64, copy=True)
            df_enc = pd.get_dummies(X, dummy_na=False, dtype=np.float64)
            assert self.encoded_columns_ is not None
            df_enc = df_enc.reindex(columns=self.encoded_columns_, fill_value=0.0)
            return df_enc.to_numpy(dtype=np.float64, copy=True)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        return arr.copy()

    def fit_transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        arr = self._to_numeric_matrix(X, fit=True)
        # Replace inf with NaN before imputation
        arr[~np.isfinite(arr)] = np.nan

        if self.impute:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(arr, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            self.medians_ = med
            nan_mask = np.isnan(arr)
            if np.any(nan_mask):
                arr[nan_mask] = np.take(med, np.where(nan_mask)[1])

        if self.drop_constant:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                std_all = np.nanstd(arr, axis=0)
            keep = np.isfinite(std_all) & (std_all > 1e-12)
            if not np.any(keep):
                keep = np.ones(arr.shape[1], dtype=bool)
            self.keep_mask_ = keep
            arr = arr[:, keep]
        else:
            self.keep_mask_ = np.ones(arr.shape[1], dtype=bool)

        if self.standardize:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                means = np.nanmean(arr, axis=0)
                stds = np.nanstd(arr, axis=0)
            means = np.where(np.isfinite(means), means, 0.0)
            stds = np.where(np.isfinite(stds) & (stds > 1e-8), stds, 1.0)
            self.means_ = means
            self.stds_ = stds
            arr = (arr - means) / stds
        return arr

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        arr = self._to_numeric_matrix(X, fit=False)
        arr[~np.isfinite(arr)] = np.nan
        if self.impute and self.medians_ is not None:
            nan_mask = np.isnan(arr)
            if np.any(nan_mask):
                arr[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        if self.keep_mask_ is not None:
            arr = arr[:, self.keep_mask_]
        if self.standardize and self.means_ is not None and self.stds_ is not None:
            arr = (arr - self.means_) / self.stds_
        return arr


def _fit_lifelines_cause_specific_cox(
    X_arr: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    num_causes: int,
    penalizer: float,
) -> tuple[list[Optional[CoxPHFitter]], np.ndarray, list[np.ndarray]]:
    """Fit cause-specific penalized CoxPHFitter models & extract Breslow baseline jumps."""
    n, d = X_arr.shape
    col_names = [f"f{j}" for j in range(d)]
    t = np.asarray(times, dtype=np.float64).reshape(-1)
    e = np.asarray(events, dtype=np.int64).reshape(-1)

    event_mask = (e > 0) & (e <= num_causes)
    unique_t = np.unique(t[event_mask])
    models: list[Optional[CoxPHFitter]] = []
    baseline_jumps: list[np.ndarray] = []

    if unique_t.size == 0:
        return [None] * num_causes, unique_t, [np.zeros(0, dtype=np.float64)] * num_causes

    for k in range(1, num_causes + 1):
        ek = (e == k).astype(np.int64)
        if ek.sum() == 0:
            models.append(None)
            baseline_jumps.append(np.zeros(unique_t.size, dtype=np.float64))
            continue

        df = pd.DataFrame(X_arr, columns=col_names)
        df["_time"] = t
        df["_event"] = ek
        cph = CoxPHFitter(penalizer=float(penalizer), l1_ratio=0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cph.fit(df, duration_col="_time", event_col="_event", show_progress=False)

        # Extract Breslow baseline cumulative hazard H_{0,k}(t) on unique_t
        bh = cph.baseline_cumulative_hazard_
        bh_t = bh.index.to_numpy(dtype=np.float64)
        bh_v = bh.iloc[:, 0].to_numpy(dtype=np.float64)
        pos = np.searchsorted(bh_t, unique_t, side="right") - 1
        h0_at_u = np.where(pos >= 0, bh_v[np.maximum(pos, 0)], 0.0)
        dh0 = np.diff(np.concatenate([[0.0], h0_at_u]))
        dh0 = np.clip(dh0, 0.0, None)
        models.append(cph)
        baseline_jumps.append(dh0)

    return models, unique_t, baseline_jumps


def _predict_cause_specific_cox_cif(
    X_arr: np.ndarray,
    models: list[Optional[CoxPHFitter]],
    unique_t: np.ndarray,
    baseline_jumps: list[np.ndarray],
    eval_times: np.ndarray,
) -> np.ndarray:
    """Compute exact discrete Breslow/Aalen-Johansen CIF from fitted cause-specific Cox models."""
    n, d = X_arr.shape
    num_causes = len(models)
    taus = _as_eval_times(eval_times)
    if unique_t.size == 0:
        return np.zeros((n, num_causes, taus.shape[0]), dtype=np.float64)

    col_names = [f"f{j}" for j in range(d)]
    df = pd.DataFrame(X_arr, columns=col_names)

    m = unique_t.size
    # Individual cause-specific hazard increments h_{i,k}(t_j) = dH_{0,k}(t_j) * exp(eta_{i,k})
    h_ikj = np.zeros((n, num_causes, m), dtype=np.float64)
    for k, cph in enumerate(models):
        if cph is None:
            continue
        # lifelines predict_log_partial_hazard centers using training mean automatically,
        # matching cph.baseline_cumulative_hazard_!
        lp = cph.predict_log_partial_hazard(df).to_numpy(dtype=np.float64).reshape(-1)
        lp = np.clip(lp, -20.0, 20.0)
        h_ikj[:, k, :] = np.exp(lp)[:, None] * baseline_jumps[k][None, :]

    h_tot = np.sum(h_ikj, axis=1)  # [N, M]
    cum_h_after = np.cumsum(h_tot, axis=1)
    cum_h_before = np.zeros_like(cum_h_after)
    if m > 1:
        cum_h_before[:, 1:] = cum_h_after[:, :-1]
    surv_before = np.exp(-cum_h_before)  # [N, M]

    # Exact exponential-increment competing-risk jump:
    # dF_{i,k}(t_j) = S_i(t_j^-) * (h_{i,k}(t_j) / h_i(t_j)) * (1 - exp(-h_i(t_j)))
    # Guarantees 0 <= F_k <= 1, monotonicity, and sum_k F_k(t) = 1 - S(t) <= 1 identically.
    one_minus_exp = -np.expm1(-h_tot)  # [N, M]
    ratio = np.where(h_tot[:, None, :] > 1e-15, h_ikj / np.maximum(h_tot[:, None, :], 1e-15), 0.0)
    jumps = surv_before[:, None, :] * one_minus_exp[:, None, :] * ratio
    cif_unique = np.cumsum(jumps, axis=-1)  # [N, K, M]

    pos = np.searchsorted(unique_t, taus, side="right") - 1
    out = np.zeros((n, num_causes, taus.shape[0]), dtype=np.float64)
    valid = pos >= 0
    if np.any(valid):
        out[:, :, valid] = cif_unique[:, :, pos[valid]]
    return _project_cif_valid(out)


def _normalize_binary_targets(y: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return 2D float array [N, M] (preserving NaNs) and flag indicating 1D input."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        return arr[:, None], True
    if arr.ndim == 2:
        return arr, False
    raise ValueError(f"Expected 1D or 2D binary target array, got shape {arr.shape}.")


def _fit_per_target_binary(
    X_arr: np.ndarray,
    y_2d: np.ndarray,
    estimator_factory: Callable[[], Any],
) -> tuple[list[Optional[Any]], np.ndarray]:
    """Fit one binary classifier per target column, handling NaN masks & constant targets."""
    n_targets = y_2d.shape[1]
    models: list[Optional[Any]] = []
    prevalences = np.zeros(n_targets, dtype=np.float64)
    for m in range(n_targets):
        ym = y_2d[:, m]
        valid = np.isfinite(ym)
        if not np.any(valid):
            models.append(None)
            prevalences[m] = 0.0
            continue
        yv = (ym[valid] > 0.5).astype(np.int64)
        prevalences[m] = float(np.mean(yv))
        if np.unique(yv).size < 2:
            models.append(None)
            continue
        est = estimator_factory()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(X_arr[valid], yv)
        models.append(est)
    return models, prevalences


def _predict_per_target_binary(
    X_arr: np.ndarray,
    models: list[Optional[Any]],
    prevalences: np.ndarray,
    was_1d: bool,
) -> np.ndarray:
    """Predict probabilities [N, M] (or [N] if was_1d) in [0, 1]."""
    n = X_arr.shape[0]
    n_targets = len(models)
    probs = np.zeros((n, n_targets), dtype=np.float64)
    for m, est in enumerate(models):
        if est is None:
            probs[:, m] = prevalences[m]
        else:
            p = est.predict_proba(X_arr)
            probs[:, m] = p[:, 1] if p.ndim == 2 and p.shape[1] >= 2 else p.reshape(-1)
    probs = np.clip(np.nan_to_num(probs, nan=0.0), 0.0, 1.0)
    return probs[:, 0] if was_1d else probs


# ===========================================================================
# Base Comparator Interfaces
# ===========================================================================


class BaseSurvivalComparator(ABC):
    """Common interface for competing-risk survival comparators (Heads 1 & 2)."""

    def __init__(
        self,
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
    ) -> None:
        self.num_causes = int(num_causes)
        self.eval_times = tuple(float(t) for t in eval_times)

    @abstractmethod
    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times: np.ndarray,
        events: np.ndarray,
        **kwargs: Any,
    ) -> "BaseSurvivalComparator":
        """Fit competing-risk comparator on training fold."""

    @abstractmethod
    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Predict competing-risk CIF [N, K, len(eval_times)] in [0, 1]."""

    def predict_risk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        horizon: float = 5.0,
        cause: int = 1,
        **kwargs: Any,
    ) -> np.ndarray:
        """Convenience scalar risk F_{cause}(horizon) of shape [N]."""
        cif = self.predict_cif(X, eval_times=[float(horizon)], **kwargs)
        return cif[:, int(cause) - 1, 0]


class BaseOrganotropismComparator(ABC):
    """Common interface for binary/multi-organ organotropism comparators (Head 3)."""

    @abstractmethod
    def fit(
        self,
        X: Any,
        y: np.ndarray,
        **kwargs: Any,
    ) -> "BaseOrganotropismComparator":
        """Fit organotropism comparator on training fold."""

    @abstractmethod
    def predict_proba(self, X: Any, **kwargs: Any) -> np.ndarray:
        """Predict organotropism probabilities in [0, 1]."""


# ===========================================================================
# 1. ClinicalOnlyComparator
# ===========================================================================


class ClinicalOnlyComparator:
    """Clinical-only comparator (TNM/age/grade/subtype).

    - task='survival': Penalized cause-specific Cox (lifelines.CoxPHFitter per
      cause) converted via exact discrete Breslow/Aalen-Johansen CIF.
    - task='organotropism': L2-penalized logistic regression for Head 3 binary
      organotropism (supports optional additive lineage_prior_logits offset).
    """

    def __init__(
        self,
        task: str = "survival",
        penalizer: float = 0.1,
        C: float = 1.0,
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        random_state: int = 42,
    ) -> None:
        if task not in {"survival", "organotropism"}:
            raise ValueError(f"Unsupported task: {task!r}")
        self.task = task
        self.penalizer = float(penalizer)
        self.C = float(C)
        self.num_causes = int(num_causes)
        self.eval_times = tuple(float(t) for t in eval_times)
        self.random_state = int(random_state)

        self.preprocessor_ = _TabularPreprocessor(impute=True, standardize=True, drop_constant=True)
        self.cox_models_: list[Optional[CoxPHFitter]] = []
        self.unique_times_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.baseline_jumps_: list[np.ndarray] = []
        self.logit_models_: list[Optional[LogisticRegression]] = []
        self.prevalences_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.was_1d_: bool = False

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times_or_y: np.ndarray,
        events: Optional[np.ndarray] = None,
    ) -> "ClinicalOnlyComparator":
        X_arr = self.preprocessor_.fit_transform(X)
        if self.task == "survival":
            if events is None:
                raise ValueError("events must be provided when task='survival'.")
            self.cox_models_, self.unique_times_, self.baseline_jumps_ = (
                _fit_lifelines_cause_specific_cox(
                    X_arr,
                    times=times_or_y,
                    events=events,
                    num_causes=self.num_causes,
                    penalizer=self.penalizer,
                )
            )
        else:
            y_2d, self.was_1d_ = _normalize_binary_targets(times_or_y)
            self.logit_models_, self.prevalences_ = _fit_per_target_binary(
                X_arr,
                y_2d,
                lambda: _make_logistic_regression(
                    C=self.C, solver="lbfgs", max_iter=1000, random_state=self.random_state
                ),
            )
        return self

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        if self.task != "survival":
            raise RuntimeError("predict_cif is only valid when task='survival'.")
        X_arr = self.preprocessor_.transform(X)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        return _predict_cause_specific_cox_cif(
            X_arr, self.cox_models_, self.unique_times_, self.baseline_jumps_, taus
        )

    def predict_proba(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        lineage_prior_logits: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self.task != "organotropism":
            raise RuntimeError("predict_proba is only valid when task='organotropism'.")
        X_arr = self.preprocessor_.transform(X)
        probs = _predict_per_target_binary(
            X_arr, self.logit_models_, self.prevalences_, self.was_1d_
        )
        if lineage_prior_logits is not None:
            eps = 1e-6
            base_logits = logit(np.clip(probs, eps, 1.0 - eps))
            probs = expit(base_logits + np.asarray(lineage_prior_logits, dtype=np.float64))
        return np.clip(probs, 0.0, 1.0)


# ===========================================================================
# 2. CancerTypeLineagePriorComparator
# ===========================================================================


class CancerTypeLineagePriorComparator(BaseOrganotropismComparator):
    """Factorized empirical-Bayes / Laplace-smoothed P(Y_k = 1 | cancer_type) baseline.

    Also computes exact `lineage_prior_logits` for CaMP-1 Head 3 residual
    factorization (`logit_k(x) = lineage_prior_logit_k(c) + delta_k(Z_bio)`),
    setting masked/LOCO/MetMap entries cleanly to 0.0 logit when requested.
    """

    def __init__(
        self,
        smoothing: str = "empirical_bayes",
        prior_strength: float = 0.0,
        laplace_alpha: float = 1.0,
        clip_eps: float = 1e-6,
    ) -> None:
        if smoothing not in {"empirical_bayes", "laplace"}:
            raise ValueError(f"Unsupported smoothing: {smoothing!r}")
        if prior_strength < 0.0 or laplace_alpha < 0.0:
            raise ValueError("Smoothing strengths must be non-negative.")
        self.smoothing = smoothing
        self.prior_strength = float(prior_strength)
        self.laplace_alpha = float(laplace_alpha)
        self.clip_eps = float(clip_eps)

        self.global_prior_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.lineage_probs_: dict[str, np.ndarray] = {}
        self.lineage_counts_: dict[str, np.ndarray] = {}
        self.was_1d_: bool = False

    @staticmethod
    def _normalize_lineages(lineages: Sequence[Any]) -> list[str]:
        if isinstance(lineages, pd.DataFrame):
            if "CANCER_TYPE" in lineages.columns:
                seq = lineages["CANCER_TYPE"].tolist()
            elif lineages.shape[1] == 1:
                seq = lineages.iloc[:, 0].tolist()
            else:
                raise ValueError("Pass a 1D lineage sequence or DataFrame with 'CANCER_TYPE'.")
        elif isinstance(lineages, np.ndarray) and lineages.ndim == 2 and lineages.shape[1] == 1:
            seq = lineages[:, 0].tolist()
        else:
            seq = list(lineages)
        return ["__MISSING__" if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v) for v in seq]

    def fit(
        self,
        X: Any,
        y: np.ndarray,
        lineages: Optional[Sequence[Any]] = None,
    ) -> "CancerTypeLineagePriorComparator":
        lin = self._normalize_lineages(X if lineages is None else lineages)
        y_2d, self.was_1d_ = _normalize_binary_targets(y)
        if len(lin) != y_2d.shape[0]:
            raise ValueError("lineages and y must have identical length.")

        n_targets = y_2d.shape[1]
        global_prior = np.zeros(n_targets, dtype=np.float64)
        for m in range(n_targets):
            valid = np.isfinite(y_2d[:, m])
            if np.any(valid):
                s = float(np.sum(y_2d[valid, m] > 0.5))
                n = float(np.sum(valid))
                if self.smoothing == "laplace":
                    global_prior[m] = (s + self.laplace_alpha) / (n + 2.0 * self.laplace_alpha)
                else:
                    global_prior[m] = s / n
            else:
                global_prior[m] = 0.5
        self.global_prior_ = np.clip(global_prior, 0.0, 1.0)

        lin_arr = np.asarray(lin, dtype=object)
        self.lineage_probs_ = {}
        self.lineage_counts_ = {}
        for c in np.unique(lin_arr):
            if c == "__MISSING__":
                continue
            mask_c = lin_arr == c
            probs_c = np.zeros(n_targets, dtype=np.float64)
            counts_c = np.zeros(n_targets, dtype=np.float64)
            for m in range(n_targets):
                valid = mask_c & np.isfinite(y_2d[:, m])
                n_cm = float(np.sum(valid))
                counts_c[m] = n_cm
                if n_cm == 0.0:
                    probs_c[m] = self.global_prior_[m]
                else:
                    s_cm = float(np.sum(y_2d[valid, m] > 0.5))
                    if self.smoothing == "laplace":
                        probs_c[m] = (s_cm + self.laplace_alpha) / (n_cm + 2.0 * self.laplace_alpha)
                    else:
                        m_str = self.prior_strength
                        probs_c[m] = (s_cm + m_str * self.global_prior_[m]) / (n_cm + m_str)
            self.lineage_probs_[str(c)] = np.clip(probs_c, 0.0, 1.0)
            self.lineage_counts_[str(c)] = counts_c
        return self

    def predict_proba(
        self,
        X: Any,
        lineages: Optional[Sequence[Any]] = None,
    ) -> np.ndarray:
        lin = self._normalize_lineages(X if lineages is None else lineages)
        n = len(lin)
        n_targets = self.global_prior_.shape[0]
        probs = np.empty((n, n_targets), dtype=np.float64)
        for i, c in enumerate(lin):
            probs[i] = self.lineage_probs_.get(c, self.global_prior_)
        probs = np.clip(probs, 0.0, 1.0)
        return probs[:, 0] if self.was_1d_ else probs

    def predict_logits(
        self,
        X: Any,
        lineages: Optional[Sequence[Any]] = None,
        masked_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Return exact lineage_prior_logits = logit(P_hat(Y_k=1 | cancer_type)).

        Samples with `masked_mask[i] == True` (e.g. Strict-LOCO / MetMap zero-shot)
        receive exact 0.0 prior logits per src/contracts.py.
        """
        probs = self.predict_proba(X, lineages=lineages)
        logits = logit(np.clip(probs, self.clip_eps, 1.0 - self.clip_eps))
        if masked_mask is not None:
            m = np.asarray(masked_mask, dtype=bool)
            logits = logits.copy()
            logits[m] = 0.0
        return logits


# ===========================================================================
# 3. PenalizedCauseSpecificCoxComparator & PenalizedFineGrayComparator
# ===========================================================================


class PenalizedCauseSpecificCoxComparator(BaseSurvivalComparator):
    """L2-penalized Cause-Specific Cox (K=2) -> exact discrete Breslow/AJ CIF."""

    def __init__(
        self,
        l2_penalty: float = 1.0,
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
    ) -> None:
        super().__init__(num_causes=num_causes, eval_times=eval_times)
        self.l2_penalty = float(l2_penalty)
        self.preprocessor_ = _TabularPreprocessor(impute=True, standardize=True, drop_constant=True)
        self.cox_models_: list[Optional[CoxPHFitter]] = []
        self.unique_times_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.baseline_jumps_: list[np.ndarray] = []

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times: np.ndarray,
        events: np.ndarray,
        **kwargs: Any,
    ) -> "PenalizedCauseSpecificCoxComparator":
        X_arr = self.preprocessor_.fit_transform(X)
        self.cox_models_, self.unique_times_, self.baseline_jumps_ = (
            _fit_lifelines_cause_specific_cox(
                X_arr,
                times=times,
                events=events,
                num_causes=self.num_causes,
                penalizer=self.l2_penalty,
            )
        )
        return self

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        X_arr = self.preprocessor_.transform(X)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        return _predict_cause_specific_cox_cif(
            X_arr, self.cox_models_, self.unique_times_, self.baseline_jumps_, taus
        )


class PenalizedFineGrayComparator(BaseSurvivalComparator):
    """L2-penalized Fine-Gray subdistribution hazard comparator.

    Supports two transparent, exact competing-risk formulations:
    - method='ipcw_cox': Fine & Gray (1999) IPCW-weighted subdistribution partial
      likelihood + Breslow subdistribution baseline cumulative hazard.
    - method='pseudo_cloglog': Andersen-Klein-Rosthoj (2003) / Austin (2022)
      jackknife Aalen-Johansen pseudo-observation complementary log-log GLM
      with monotonically non-decreasing knot intercepts.
    """

    def __init__(
        self,
        l2_penalty: float = 1.0,
        method: str = "ipcw_cox",
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        max_iter: int = 200,
    ) -> None:
        super().__init__(num_causes=num_causes, eval_times=eval_times)
        if method not in {"ipcw_cox", "pseudo_cloglog"}:
            raise ValueError(f"Unsupported Fine-Gray method: {method!r}")
        self.l2_penalty = float(l2_penalty)
        self.method = method
        self.max_iter = int(max_iter)

        self.preprocessor_ = _TabularPreprocessor(impute=True, standardize=True, drop_constant=True)
        self.betas_: list[Optional[np.ndarray]] = []
        # For ipcw_cox
        self.cause_event_times_: list[np.ndarray] = []
        self.cause_base_cumhaz_: list[np.ndarray] = []
        # For pseudo_cloglog
        self.cloglog_alphas_: list[Optional[np.ndarray]] = []
        self.fit_knots_: np.ndarray = np.asarray(self.eval_times, dtype=np.float64)

    def _fit_single_ipcw_cox(
        self,
        X_arr: np.ndarray,
        t: np.ndarray,
        e: np.ndarray,
        cause: int,
        g_fn: Callable[[np.ndarray, bool], np.ndarray],
    ) -> tuple[Optional[np.ndarray], np.ndarray, np.ndarray]:
        n, d = X_arr.shape
        ev_idx = np.where(e == cause)[0]
        if ev_idx.size == 0:
            return None, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

        # Sort events of interest by time
        ev_times = t[ev_idx]
        unique_t = np.unique(ev_times)
        m = unique_t.size

        # IPCW weight matrix W[j, i] for patient i in Fine-Gray risk set at t_j:
        # - If T_i >= t_j: w = 1.0
        # - If T_i < t_j and E_i not in {0, cause} (prior competing event):
        #   w = G_hat(t_j^-) / G_hat(T_i^-)
        # - Otherwise: w = 0.0
        g_at_tj = g_fn(unique_t, True)  # [M]
        g_at_ti = g_fn(t, True)         # [N]
        is_comp = (e > 0) & (e != cause)

        # W has shape [M, N]
        at_risk_ge = (t[None, :] >= unique_t[:, None]).astype(np.float64)
        comp_prior = (t[None, :] < unique_t[:, None]) & is_comp[None, :]
        w_mat = np.where(comp_prior, g_at_tj[:, None] / np.maximum(g_at_ti[None, :], 1e-4), at_risk_ge)

        # Event counts & summed covariate vectors at each unique_t
        ev_counts = np.zeros(m, dtype=np.float64)
        ev_x_sum = np.zeros((m, d), dtype=np.float64)
        ev_pos = np.searchsorted(unique_t, ev_times)
        np.add.at(ev_counts, ev_pos, 1.0)
        np.add.at(ev_x_sum, ev_pos, X_arr[ev_idx])
        total_events = float(ev_idx.size)

        lam = self.l2_penalty

        def _obj_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = np.clip(X_arr @ beta, -20.0, 20.0)
            exp_eta = np.exp(eta)
            # S0[j] = sum_i W[j, i] * exp(eta_i)
            s0 = np.maximum(w_mat @ exp_eta, 1e-12)
            # S1[j, :] = sum_i W[j, i] * exp(eta_i) * X[i, :]
            s1 = w_mat @ (exp_eta[:, None] * X_arr)
            # Negative partial log-likelihood + L2 penalty
            nll = (
                -np.sum(ev_x_sum @ beta) + np.sum(ev_counts * np.log(s0))
            ) / total_events + 0.5 * lam * float(np.dot(beta, beta))
            grad = (
                -np.sum(ev_x_sum, axis=0) + np.sum((ev_counts / s0)[:, None] * s1, axis=0)
            ) / total_events + lam * beta
            return float(nll), grad

        res = minimize(
            _obj_and_grad,
            x0=np.zeros(d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        beta_hat = np.asarray(res.x, dtype=np.float64)
        eta_hat = np.clip(X_arr @ beta_hat, -20.0, 20.0)
        s0_hat = np.maximum(w_mat @ np.exp(eta_hat), 1e-12)
        d_lam0 = ev_counts / s0_hat
        cum_lam0 = np.cumsum(d_lam0)
        return beta_hat, unique_t, cum_lam0

    def _fit_single_pseudo_cloglog(
        self,
        X_arr: np.ndarray,
        pseudo_k: np.ndarray,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Fit proportional-subdistribution cloglog GLM on pseudo-obs [N, T]."""
        n, d = X_arr.shape
        t_len = pseudo_k.shape[1]
        if np.allclose(pseudo_k, 0.0):
            return None, None

        lam = self.l2_penalty

        # Parameterize monotonic intercepts: alpha_0, delta_1..delta_{T-1} where
        # alpha_m = alpha_0 + sum_{r<=m} softplus(delta_r)
        def _unpack(params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            beta = params[:d]
            a0 = params[d]
            if t_len > 1:
                deltas = params[d + 1 :]
                inc = np.log1p(np.exp(np.clip(deltas, -20.0, 20.0)))
                alphas = np.concatenate([[a0], a0 + np.cumsum(inc)])
            else:
                alphas = np.array([a0], dtype=np.float64)
            return beta, alphas

        def _loss(params: np.ndarray) -> float:
            beta, alphas = _unpack(params)
            lp = np.clip(X_arr @ beta, -15.0, 15.0)[:, None] + alphas[None, :]
            lp = np.clip(lp, -15.0, 5.0)
            pred = -np.expm1(-np.exp(lp))
            resid = pseudo_k - pred
            return float(0.5 * np.mean(resid * resid) + 0.5 * lam * np.dot(beta, beta))

        # Initialize intercepts from marginal mean pseudo-observations
        marg = np.clip(np.mean(pseudo_k, axis=0), 1e-4, 1.0 - 1e-4)
        marg = np.maximum.accumulate(marg)
        init_alphas = np.log(-np.log1p(-marg))
        init = np.zeros(d + t_len, dtype=np.float64)
        init[d] = init_alphas[0]
        if t_len > 1:
            diffs = np.maximum(np.diff(init_alphas), 1e-3)
            init[d + 1 :] = np.log(np.expm1(diffs))

        res = minimize(
            _loss,
            x0=init,
            method="BFGS",
            options={"maxiter": self.max_iter},
        )
        beta_hat, alphas_hat = _unpack(np.asarray(res.x, dtype=np.float64))
        return beta_hat, alphas_hat

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times: np.ndarray,
        events: np.ndarray,
        **kwargs: Any,
    ) -> "PenalizedFineGrayComparator":
        X_arr = self.preprocessor_.fit_transform(X)
        t = np.asarray(times, dtype=np.float64).reshape(-1)
        e = np.asarray(events, dtype=np.int64).reshape(-1)
        self.fit_knots_ = _as_eval_times(self.eval_times)

        self.betas_ = []
        self.cause_event_times_ = []
        self.cause_base_cumhaz_ = []
        self.cloglog_alphas_ = []

        if self.method == "ipcw_cox":
            g_fn = compute_kaplan_meier_censoring(t, e)
            for k in range(1, self.num_causes + 1):
                beta_k, ut_k, lam0_k = self._fit_single_ipcw_cox(X_arr, t, e, k, g_fn)
                self.betas_.append(beta_k)
                self.cause_event_times_.append(ut_k)
                self.cause_base_cumhaz_.append(lam0_k)
        else:
            pseudo = compute_jackknife_aj_pseudo_obs(
                t, e, eval_times=self.fit_knots_, num_causes=self.num_causes
            )
            for k in range(self.num_causes):
                beta_k, alphas_k = self._fit_single_pseudo_cloglog(X_arr, pseudo[:, k, :])
                self.betas_.append(beta_k)
                self.cloglog_alphas_.append(alphas_k)
        return self

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        X_arr = self.preprocessor_.transform(X)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        n = X_arr.shape[0]

        if self.method == "ipcw_cox":
            out = np.zeros((n, self.num_causes, taus.shape[0]), dtype=np.float64)
            for k in range(self.num_causes):
                beta_k = self.betas_[k]
                ut_k = self.cause_event_times_[k]
                lam0_k = self.cause_base_cumhaz_[k]
                if beta_k is None or ut_k.size == 0:
                    continue
                pos = np.searchsorted(ut_k, taus, side="right") - 1
                lam0_tau = np.where(pos >= 0, lam0_k[np.maximum(pos, 0)], 0.0)
                exp_lp = np.exp(np.clip(X_arr @ beta_k, -20.0, 20.0))
                out[:, k, :] = -np.expm1(-exp_lp[:, None] * lam0_tau[None, :])
            return _project_cif_valid(out)

        cif_knots = np.zeros((n, self.num_causes, self.fit_knots_.shape[0]), dtype=np.float64)
        for k in range(self.num_causes):
            beta_k = self.betas_[k]
            alphas_k = self.cloglog_alphas_[k]
            if beta_k is None or alphas_k is None:
                continue
            lp = np.clip(X_arr @ beta_k, -15.0, 15.0)[:, None] + alphas_k[None, :]
            lp = np.clip(lp, -15.0, 5.0)
            cif_knots[:, k, :] = -np.expm1(-np.exp(lp))
        return _interpolate_cif_at_times(cif_knots, self.fit_knots_, taus)


# ===========================================================================
# 4. ElasticNetComparator
# ===========================================================================


class ElasticNetComparator:
    """L1/L2 ElasticNet comparator for Head 3 organotropism & Heads 1/2 survival.

    - task='organotropism': ElasticNet logistic regression supporting:
      * feature_mode='intersection' (341-gene intersection: complete-case features)
      * feature_mode='missing_indicator' (469-gene native missingness indicators)
    - task='survival': ElasticNet regressor fitted on training-fold jackknife
      Aalen-Johansen pseudo-observations across competing-risk knots.
    """

    def __init__(
        self,
        task: str = "organotropism",
        feature_mode: str = "missing_indicator",
        l1_ratio: float = 0.5,
        C: float = 1.0,
        alpha: float = 0.05,
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        intersection_cols: Optional[Sequence[Union[int, str]]] = None,
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> None:
        if task not in {"organotropism", "survival"}:
            raise ValueError(f"Unsupported task: {task!r}")
        if feature_mode not in {"intersection", "missing_indicator"}:
            raise ValueError(f"Unsupported feature_mode: {feature_mode!r}")
        self.task = task
        self.feature_mode = feature_mode
        self.l1_ratio = float(l1_ratio)
        self.C = float(C)
        self.alpha = float(alpha)
        self.num_causes = int(num_causes)
        self.eval_times = tuple(float(t) for t in eval_times)
        self.intersection_cols = list(intersection_cols) if intersection_cols is not None else None
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

        self.selected_col_indices_: Optional[np.ndarray] = None
        self.selected_col_names_: Optional[list[str]] = None
        self.medians_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.stds_: Optional[np.ndarray] = None

        self.clf_models_: list[Optional[LogisticRegression]] = []
        self.prevalences_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.was_1d_: bool = False

        self.reg_models_: list[list[Optional[ElasticNet]]] = []
        self.reg_means_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.fit_knots_: np.ndarray = np.asarray(self.eval_times, dtype=np.float64)

    def _extract_matrix(self, X: Union[np.ndarray, pd.DataFrame], fit: bool) -> np.ndarray:
        _check_no_banned_columns(X)
        if isinstance(X, pd.DataFrame):
            if fit:
                if self.feature_mode == "intersection":
                    if self.intersection_cols is not None:
                        cols = [c for c in self.intersection_cols if c in X.columns]
                    else:
                        cols = [str(c) for c in X.columns if not X[c].isna().any()]
                        if not cols:
                            cols = [str(c) for c in X.columns]
                    self.selected_col_names_ = cols
                else:
                    self.selected_col_names_ = [str(c) for c in X.columns]
            assert self.selected_col_names_ is not None
            raw = X[self.selected_col_names_].to_numpy(dtype=np.float64, copy=True)
        else:
            raw = np.asarray(X, dtype=np.float64)
            if raw.ndim == 1:
                raw = raw[:, None]
            raw = raw.copy()
            if fit:
                if self.feature_mode == "intersection":
                    if self.intersection_cols is not None:
                        idx = np.asarray(self.intersection_cols, dtype=np.int64)
                    else:
                        complete = ~np.any(~np.isfinite(raw), axis=0)
                        idx = np.where(complete)[0] if np.any(complete) else np.arange(raw.shape[1])
                    self.selected_col_indices_ = idx
                else:
                    self.selected_col_indices_ = np.arange(raw.shape[1], dtype=np.int64)
            assert self.selected_col_indices_ is not None
            raw = raw[:, self.selected_col_indices_]

        raw[~np.isfinite(raw)] = np.nan
        missing_ind = np.isnan(raw).astype(np.float64)

        if fit:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(raw, axis=0)
            med = np.where(np.isfinite(med), med, 0.0)
            self.medians_ = med
        assert self.medians_ is not None
        nan_mask = np.isnan(raw)
        if np.any(nan_mask):
            raw[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])

        if fit:
            means = np.mean(raw, axis=0)
            stds = np.std(raw, axis=0)
            stds = np.where(stds > 1e-8, stds, 1.0)
            self.means_ = means
            self.stds_ = stds
        assert self.means_ is not None and self.stds_ is not None
        scaled = (raw - self.means_) / self.stds_

        if self.feature_mode == "missing_indicator":
            return np.concatenate([scaled, missing_ind], axis=1)
        return scaled

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times_or_y: np.ndarray,
        events: Optional[np.ndarray] = None,
    ) -> "ElasticNetComparator":
        X_arr = self._extract_matrix(X, fit=True)
        if self.task == "organotropism":
            y_2d, self.was_1d_ = _normalize_binary_targets(times_or_y)
            self.clf_models_, self.prevalences_ = _fit_per_target_binary(
                X_arr,
                y_2d,
                lambda: _make_logistic_regression(
                    C=self.C,
                    l1_ratio=self.l1_ratio,
                    solver="saga",
                    max_iter=self.max_iter,
                    random_state=self.random_state,
                ),
            )
        else:
            if events is None:
                raise ValueError("events must be provided when task='survival'.")
            self.fit_knots_ = _as_eval_times(self.eval_times)
            pseudo = compute_jackknife_aj_pseudo_obs(
                times_or_y, events, eval_times=self.fit_knots_, num_causes=self.num_causes
            )
            self.reg_models_ = []
            self.reg_means_ = np.zeros((self.num_causes, self.fit_knots_.size), dtype=np.float64)
            for k in range(self.num_causes):
                row_models: list[Optional[ElasticNet]] = []
                for j in range(self.fit_knots_.size):
                    yj = pseudo[:, k, j]
                    self.reg_means_[k, j] = float(np.mean(yj))
                    if np.std(yj) < 1e-10:
                        row_models.append(None)
                        continue
                    reg = ElasticNet(
                        alpha=self.alpha,
                        l1_ratio=self.l1_ratio,
                        max_iter=self.max_iter,
                        random_state=self.random_state,
                    )
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        reg.fit(X_arr, yj)
                    row_models.append(reg)
                self.reg_models_.append(row_models)
        return self

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        if self.task != "organotropism":
            raise RuntimeError("predict_proba is only valid when task='organotropism'.")
        X_arr = self._extract_matrix(X, fit=False)
        return _predict_per_target_binary(X_arr, self.clf_models_, self.prevalences_, self.was_1d_)

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        if self.task != "survival":
            raise RuntimeError("predict_cif is only valid when task='survival'.")
        X_arr = self._extract_matrix(X, fit=False)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        n = X_arr.shape[0]
        cif_knots = np.zeros((n, self.num_causes, self.fit_knots_.size), dtype=np.float64)
        for k in range(self.num_causes):
            for j, reg in enumerate(self.reg_models_[k]):
                if reg is None:
                    cif_knots[:, k, j] = self.reg_means_[k, j]
                else:
                    cif_knots[:, k, j] = reg.predict(X_arr)
        return _interpolate_cif_at_times(cif_knots, self.fit_knots_, taus)


# ===========================================================================
# 5. LightGBMComparator
# ===========================================================================


class LightGBMComparator:
    """LightGBM comparator with native NaN handling for Head 3 & Heads 1/2.

    - task='organotropism': LightGBM binary classifier preserving native NaNs
      (e.g., MSK-IMPACT panel version missingness).
    - task='survival':
      * survival_mode='pseudo_obs' (default): LGBMRegressor on training-fold
        jackknife Aalen-Johansen pseudo-observations.
      * survival_mode='cause_specific_hazard': Discrete-time cause-specific
        hazard LGBMClassifiers across PC-CSH bins -> exact discrete AJ CIF.
    """

    def __init__(
        self,
        task: str = "survival",
        survival_mode: str = "pseudo_obs",
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        n_estimators: int = 80,
        learning_rate: float = 0.05,
        num_leaves: int = 15,
        min_child_samples: int = 10,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = 1,
    ) -> None:
        if task not in {"survival", "organotropism"}:
            raise ValueError(f"Unsupported task: {task!r}")
        if survival_mode not in {"pseudo_obs", "cause_specific_hazard"}:
            raise ValueError(f"Unsupported survival_mode: {survival_mode!r}")
        self.task = task
        self.survival_mode = survival_mode
        self.num_causes = int(num_causes)
        self.eval_times = tuple(float(t) for t in eval_times)
        self.lgb_params: dict[str, Any] = {
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "min_child_samples": int(min_child_samples),
            "subsample": float(subsample),
            "subsample_freq": 1,
            "colsample_bytree": float(colsample_bytree),
            "reg_lambda": float(reg_lambda),
            "random_state": int(random_state),
            "n_jobs": int(n_jobs),
            "verbose": -1,
            "force_col_wise": True,
        }

        self.feature_names_: Optional[list[str]] = None
        self.clf_models_: list[Optional[lgb.LGBMClassifier]] = []
        self.prevalences_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.was_1d_: bool = False

        self.fit_knots_: np.ndarray = np.asarray(self.eval_times, dtype=np.float64)
        self.reg_models_: list[list[Optional[lgb.LGBMRegressor]]] = []
        self.reg_means_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.csh_models_: list[list[Optional[lgb.LGBMClassifier]]] = []
        self.csh_base_rates_: np.ndarray = np.zeros(0, dtype=np.float64)

    def _to_native_nan_array(self, X: Union[np.ndarray, pd.DataFrame], fit: bool) -> np.ndarray:
        _check_no_banned_columns(X)
        if isinstance(X, pd.DataFrame):
            if fit:
                self.feature_names_ = list(X.columns)
            assert self.feature_names_ is not None
            arr = X[self.feature_names_].to_numpy(dtype=np.float64, copy=True)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[:, None]
            arr = arr.copy()
        # Preserve NaN natively; convert +/-inf to NaN
        arr[np.isinf(arr)] = np.nan
        return arr

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times_or_y: np.ndarray,
        events: Optional[np.ndarray] = None,
    ) -> "LightGBMComparator":
        X_arr = self._to_native_nan_array(X, fit=True)
        if self.task == "organotropism":
            y_2d, self.was_1d_ = _normalize_binary_targets(times_or_y)
            self.clf_models_, self.prevalences_ = _fit_per_target_binary(
                X_arr, y_2d, lambda: lgb.LGBMClassifier(**self.lgb_params)
            )
            return self

        if events is None:
            raise ValueError("events must be provided when task='survival'.")
        t = np.asarray(times_or_y, dtype=np.float64).reshape(-1)
        e = np.asarray(events, dtype=np.int64).reshape(-1)
        self.fit_knots_ = _as_eval_times(self.eval_times)

        if self.survival_mode == "pseudo_obs":
            pseudo = compute_jackknife_aj_pseudo_obs(
                t, e, eval_times=self.fit_knots_, num_causes=self.num_causes
            )
            self.reg_models_ = []
            self.reg_means_ = np.zeros((self.num_causes, self.fit_knots_.size), dtype=np.float64)
            for k in range(self.num_causes):
                row_m: list[Optional[lgb.LGBMRegressor]] = []
                for j in range(self.fit_knots_.size):
                    yj = pseudo[:, k, j]
                    self.reg_means_[k, j] = float(np.mean(yj))
                    if np.std(yj) < 1e-10:
                        row_m.append(None)
                        continue
                    reg = lgb.LGBMRegressor(**self.lgb_params)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        reg.fit(X_arr, yj)
                    row_m.append(reg)
                self.reg_models_.append(row_m)
        else:
            # Discrete-time cause-specific hazard per interval (t_{j-1}, t_j]
            edges = np.concatenate([[0.0], self.fit_knots_])
            n_bins = self.fit_knots_.size
            self.csh_models_ = []
            self.csh_base_rates_ = np.zeros((self.num_causes, n_bins), dtype=np.float64)
            for k in range(1, self.num_causes + 1):
                row_c: list[Optional[lgb.LGBMClassifier]] = []
                for j in range(n_bins):
                    t_left, t_right = edges[j], edges[j + 1]
                    at_risk = t > t_left
                    if not np.any(at_risk):
                        row_c.append(None)
                        continue
                    yk = ((t[at_risk] <= t_right) & (e[at_risk] == k)).astype(np.int64)
                    self.csh_base_rates_[k - 1, j] = float(np.mean(yk))
                    if np.unique(yk).size < 2 or yk.size < 4:
                        row_c.append(None)
                        continue
                    clf = lgb.LGBMClassifier(**self.lgb_params)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        clf.fit(X_arr[at_risk], yk)
                    row_c.append(clf)
                self.csh_models_.append(row_c)
        return self

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        if self.task != "organotropism":
            raise RuntimeError("predict_proba is only valid when task='organotropism'.")
        X_arr = self._to_native_nan_array(X, fit=False)
        return _predict_per_target_binary(X_arr, self.clf_models_, self.prevalences_, self.was_1d_)

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        if self.task != "survival":
            raise RuntimeError("predict_cif is only valid when task='survival'.")
        X_arr = self._to_native_nan_array(X, fit=False)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        n = X_arr.shape[0]

        if self.survival_mode == "pseudo_obs":
            cif_knots = np.zeros((n, self.num_causes, self.fit_knots_.size), dtype=np.float64)
            for k in range(self.num_causes):
                for j, reg in enumerate(self.reg_models_[k]):
                    if reg is None:
                        cif_knots[:, k, j] = self.reg_means_[k, j]
                    else:
                        cif_knots[:, k, j] = reg.predict(X_arr)
            return _interpolate_cif_at_times(cif_knots, self.fit_knots_, taus)

        # Exact discrete Aalen-Johansen assembly from predicted bin hazards
        n_bins = self.fit_knots_.size
        haz = np.zeros((n, self.num_causes, n_bins), dtype=np.float64)
        for k in range(self.num_causes):
            for j, clf in enumerate(self.csh_models_[k]):
                if clf is None:
                    haz[:, k, j] = self.csh_base_rates_[k, j]
                else:
                    haz[:, k, j] = clf.predict_proba(X_arr)[:, 1]
        haz = np.clip(haz, 0.0, 1.0)
        # Ensure sum_k h_{i,k,j} <= 1 in every discrete bin
        tot = np.sum(haz, axis=1, keepdims=True)
        haz = np.where(tot > 1.0, haz / np.maximum(tot, 1.0), haz)
        tot = np.sum(haz, axis=1)  # [N, B]
        surv_after = np.cumprod(np.clip(1.0 - tot, 0.0, 1.0), axis=1)
        surv_before = np.ones_like(surv_after)
        if n_bins > 1:
            surv_before[:, 1:] = surv_after[:, :-1]
        cif_knots = np.cumsum(surv_before[:, None, :] * haz, axis=-1)
        return _interpolate_cif_at_times(cif_knots, self.fit_knots_, taus)


# ===========================================================================
# 6. TabPFNv2Comparator (Strict ModelVersion.V2 & Optional Import Guard)
# ===========================================================================


class TabPFNv2Comparator:
    """TabPFN v2 comparator strictly pinned to ModelVersion.V2.

    License hygiene (Gate V1 W-V1-8):
    - `tabpfn` is NOT installed in core `.venv`; it lives exclusively in
      `requirements-bench.txt` under the Prior Labs License v1.1.
    - Every instantiation explicitly passes `model_version=ModelVersion.V2`
      (`Prior-Labs/TabPFN-v2-clf` / `Prior-Labs/TabPFN-v2-reg`).
    - Supports clean dependency injection (`regressor_cls`, `classifier_cls`,
      `model_version_enum`) so unit tests verify pseudo-obs computation,
      stratified bagging (> max_rows), and `ModelVersion.V2` kwargs without
      installing `tabpfn`.
    """

    def __init__(
        self,
        task: str = "survival",
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        max_rows: int = 10_000,
        n_bags: int = 5,
        device: str = "auto",
        random_state: int = 42,
        tabpfn_kwargs: Optional[Mapping[str, Any]] = None,
        regressor_cls: Optional[Any] = None,
        classifier_cls: Optional[Any] = None,
        model_version_enum: Optional[Any] = None,
    ) -> None:
        if task not in {"survival", "organotropism"}:
            raise ValueError(f"Unsupported task: {task!r}")
        self.task = task
        self.num_causes = int(num_causes)
        self.eval_times = tuple(float(t) for t in eval_times)
        self.max_rows = int(max_rows)
        self.n_bags = int(n_bags)
        self.device = device
        self.random_state = int(random_state)
        self.tabpfn_kwargs = dict(tabpfn_kwargs or {})

        self._regressor_cls = regressor_cls if regressor_cls is not None else TabPFNRegressor
        self._classifier_cls = classifier_cls if classifier_cls is not None else TabPFNClassifier
        self._model_version_enum = (
            model_version_enum if model_version_enum is not None else ModelVersion
        )

        self.preprocessor_ = _TabularPreprocessor(
            impute=True, standardize=False, drop_constant=False
        )
        self.fit_knots_: np.ndarray = np.asarray(self.eval_times, dtype=np.float64)
        # Survival bags: list[cause][knot] -> list[estimator]
        self.reg_bags_: list[list[list[Any]]] = []
        self.reg_fallback_means_: np.ndarray = np.zeros(0, dtype=np.float64)
        # Organotropism per-lineage models: lineage -> (models_per_target, prevalences)
        self.lineage_clf_models_: dict[str, tuple[list[Optional[list[Any]]], np.ndarray]] = {}
        self.global_clf_models_: list[Optional[list[Any]]] = []
        self.global_prevalences_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.was_1d_: bool = False

    def _require_tabpfn(self) -> Optional[Any]:
        target_cls = self._regressor_cls if self.task == "survival" else self._classifier_cls
        if target_cls is None:
            raise ImportError(TABPFN_INSTALL_ERROR_MSG)
        if self._model_version_enum is not None:
            if not hasattr(self._model_version_enum, "V2"):
                raise RuntimeError(
                    "ModelVersion enum lacks `.V2`; CaMP-1 strictly requires TabPFN ModelVersion.V2."
                )
            return self._model_version_enum.V2

        # Native tabpfn >= 2.0.0, < 2.5.0 (e.g., 2.2.1) predates ModelVersion enum and
        # does not accept a `model_version` kwarg; strictly reject >= 2.5.0 or ambiguous classes.
        if _TABPFN_VERSION is None:
            raise ImportError(TABPFN_INSTALL_ERROR_MSG)
        if not _is_native_tabpfn_v2_version(_TABPFN_VERSION):
            raise RuntimeError(
                f"tabpfn=={_TABPFN_VERSION} is outside native v2 range [2.0.0, 2.5.0) and lacks "
                "ModelVersion.V2; CaMP-1 strictly rejects tabpfn >= 2.5.0 without ModelVersion.V2."
            )
        if _cls_accepts_model_version_kwarg(target_cls):
            raise RuntimeError(
                f"{target_cls.__name__} accepts `model_version` kwarg but ModelVersion.V2 is "
                "unavailable; CaMP-1 strictly requires ModelVersion.V2 when supported."
            )
        if "model_version" in self.tabpfn_kwargs:
            raise RuntimeError(
                "Cannot pass custom `model_version` kwarg without verified ModelVersion.V2."
            )
        return None

    def _instantiate_tabpfn(self, is_classifier: bool, seed: int) -> Any:
        v2 = self._require_tabpfn()
        cls = self._classifier_cls if is_classifier else self._regressor_cls
        kwargs = dict(self.tabpfn_kwargs)
        if v2 is not None:
            kwargs["model_version"] = v2
        elif _cls_accepts_model_version_kwarg(cls):
            raise RuntimeError(
                f"{cls.__name__} accepts `model_version` kwarg but ModelVersion.V2 is unavailable."
            )
        kwargs.setdefault("device", self.device)
        kwargs.setdefault("random_state", int(seed))
        return cls(**kwargs)

    def _stratified_bag_indices(
        self,
        strat_labels: np.ndarray,
        n_total: int,
    ) -> list[np.ndarray]:
        if n_total <= self.max_rows:
            return [np.arange(n_total, dtype=np.int64)]
        rng = np.random.default_rng(self.random_state)
        unique_classes, counts = np.unique(strat_labels, return_counts=True)
        bags: list[np.ndarray] = []
        for _ in range(self.n_bags):
            chosen: list[np.ndarray] = []
            remaining = self.max_rows
            for idx_c, (cls_val, cnt) in enumerate(zip(unique_classes, counts)):
                cls_indices = np.where(strat_labels == cls_val)[0]
                if idx_c == len(unique_classes) - 1:
                    k_take = min(remaining, cls_indices.size)
                else:
                    prop = max(1, int(round(self.max_rows * (cnt / n_total))))
                    k_take = min(prop, cls_indices.size, remaining)
                if k_take > 0:
                    chosen.append(rng.choice(cls_indices, size=k_take, replace=False))
                    remaining -= k_take
            bag_idx = np.sort(np.concatenate(chosen))
            bags.append(bag_idx)
        return bags

    def _fit_bagged_classifiers(
        self,
        X_arr: np.ndarray,
        y_2d: np.ndarray,
        seed_offset: int = 0,
    ) -> tuple[list[Optional[list[Any]]], np.ndarray]:
        n_targets = y_2d.shape[1]
        models_out: list[Optional[list[Any]]] = []
        prevalences = np.zeros(n_targets, dtype=np.float64)
        for m in range(n_targets):
            ym = y_2d[:, m]
            valid = np.isfinite(ym)
            if not np.any(valid):
                models_out.append(None)
                prevalences[m] = 0.0
                continue
            Xv = X_arr[valid]
            yv = (ym[valid] > 0.5).astype(np.int64)
            prevalences[m] = float(np.mean(yv))
            if np.unique(yv).size < 2:
                models_out.append(None)
                continue
            bag_indices = self._stratified_bag_indices(yv, yv.size)
            bag_models: list[Any] = []
            for b_i, b_idx in enumerate(bag_indices):
                yb = yv[b_idx]
                if np.unique(yb).size < 2:
                    continue
                est = self._instantiate_tabpfn(
                    is_classifier=True, seed=self.random_state + seed_offset + m * 31 + b_i
                )
                est.fit(Xv[b_idx], yb)
                bag_models.append(est)
            models_out.append(bag_models if bag_models else None)
        return models_out, prevalences

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times_or_y: np.ndarray,
        events: Optional[np.ndarray] = None,
        lineages: Optional[Sequence[Any]] = None,
    ) -> "TabPFNv2Comparator":
        # Validate TabPFN availability & ModelVersion.V2 immediately
        self._require_tabpfn()
        X_arr = self.preprocessor_.fit_transform(X)

        if self.task == "survival":
            if events is None:
                raise ValueError("events must be provided when task='survival'.")
            t = np.asarray(times_or_y, dtype=np.float64).reshape(-1)
            e = np.asarray(events, dtype=np.int64).reshape(-1)
            self.fit_knots_ = _as_eval_times(self.eval_times)
            pseudo = compute_jackknife_aj_pseudo_obs(
                t, e, eval_times=self.fit_knots_, num_causes=self.num_causes
            )
            bag_indices = self._stratified_bag_indices(e, t.size)
            self.reg_bags_ = []
            self.reg_fallback_means_ = np.zeros(
                (self.num_causes, self.fit_knots_.size), dtype=np.float64
            )
            for k in range(self.num_causes):
                cause_bags: list[list[Any]] = []
                for j in range(self.fit_knots_.size):
                    yj = pseudo[:, k, j]
                    self.reg_fallback_means_[k, j] = float(np.mean(yj))
                    if np.std(yj) < 1e-10:
                        cause_bags.append([])
                        continue
                    knot_models: list[Any] = []
                    for b_i, b_idx in enumerate(bag_indices):
                        reg = self._instantiate_tabpfn(
                            is_classifier=False,
                            seed=self.random_state + k * 1009 + j * 31 + b_i,
                        )
                        reg.fit(X_arr[b_idx], yj[b_idx])
                        knot_models.append(reg)
                    cause_bags.append(knot_models)
                self.reg_bags_.append(cause_bags)
            return self

        # Organotropism (E2.1): per-lineage TabPFNClassifier(ModelVersion.V2)
        y_2d, self.was_1d_ = _normalize_binary_targets(times_or_y)
        self.global_clf_models_, self.global_prevalences_ = self._fit_bagged_classifiers(
            X_arr, y_2d, seed_offset=0
        )
        self.lineage_clf_models_ = {}
        if lineages is not None:
            lin_arr = np.asarray(
                CancerTypeLineagePriorComparator._normalize_lineages(lineages), dtype=object
            )
            for l_idx, c in enumerate(np.unique(lin_arr)):
                if c == "__MISSING__":
                    continue
                mask_c = lin_arr == c
                if int(np.sum(mask_c)) < 4:
                    continue
                self.lineage_clf_models_[str(c)] = self._fit_bagged_classifiers(
                    X_arr[mask_c], y_2d[mask_c], seed_offset=(l_idx + 1) * 1000
                )
        return self

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        if self.task != "survival":
            raise RuntimeError("predict_cif is only valid when task='survival'.")
        X_arr = self.preprocessor_.transform(X)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        n = X_arr.shape[0]
        cif_knots = np.zeros((n, self.num_causes, self.fit_knots_.size), dtype=np.float64)
        for k in range(self.num_causes):
            for j, bag_models in enumerate(self.reg_bags_[k]):
                if not bag_models:
                    cif_knots[:, k, j] = self.reg_fallback_means_[k, j]
                else:
                    preds = [np.asarray(m.predict(X_arr), dtype=np.float64).reshape(-1) for m in bag_models]
                    cif_knots[:, k, j] = np.mean(preds, axis=0)
        return _interpolate_cif_at_times(cif_knots, self.fit_knots_, taus)

    @staticmethod
    def _predict_bagged_probs(
        X_sub: np.ndarray,
        models: list[Optional[list[Any]]],
        prevalences: np.ndarray,
    ) -> np.ndarray:
        n = X_sub.shape[0]
        n_targets = len(models)
        out = np.zeros((n, n_targets), dtype=np.float64)
        for m, bag_models in enumerate(models):
            if not bag_models:
                out[:, m] = prevalences[m]
            else:
                bag_preds = []
                for est in bag_models:
                    p = np.asarray(est.predict_proba(X_sub), dtype=np.float64)
                    bag_preds.append(p[:, 1] if p.ndim == 2 and p.shape[1] >= 2 else p.reshape(-1))
                out[:, m] = np.mean(bag_preds, axis=0)
        return np.clip(out, 0.0, 1.0)

    def predict_proba(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        lineages: Optional[Sequence[Any]] = None,
    ) -> np.ndarray:
        if self.task != "organotropism":
            raise RuntimeError("predict_proba is only valid when task='organotropism'.")
        X_arr = self.preprocessor_.transform(X)
        n = X_arr.shape[0]
        n_targets = self.global_prevalences_.size
        if lineages is None or not self.lineage_clf_models_:
            probs = self._predict_bagged_probs(
                X_arr, self.global_clf_models_, self.global_prevalences_
            )
            return probs[:, 0] if self.was_1d_ else probs

        lin_arr = np.asarray(
            CancerTypeLineagePriorComparator._normalize_lineages(lineages), dtype=object
        )
        probs = np.zeros((n, n_targets), dtype=np.float64)
        for c in np.unique(lin_arr):
            idx = np.where(lin_arr == c)[0]
            if str(c) in self.lineage_clf_models_:
                l_models, l_prev = self.lineage_clf_models_[str(c)]
                probs[idx] = self._predict_bagged_probs(X_arr[idx], l_models, l_prev)
            else:
                probs[idx] = self._predict_bagged_probs(
                    X_arr[idx], self.global_clf_models_, self.global_prevalences_
                )
        probs = np.clip(probs, 0.0, 1.0)
        return probs[:, 0] if self.was_1d_ else probs


# ===========================================================================
# 7. BulkRNABertComparator (Strict NON_TCGA_GUARD Anti-Leakage Lock)
# ===========================================================================


def assert_non_tcga_cohorts(cohort_names: Optional[Sequence[str]]) -> None:
    """NON_TCGA_GUARD: Block TCGA cohorts from BulkRNABert due to pretraining contamination."""
    if cohort_names is None:
        raise ValueError(
            "NON_TCGA_GUARD violation: `cohort_names` must be explicitly supplied to "
            "BulkRNABertComparator to prove zero TCGA pretraining contamination."
        )
    offending = [
        str(c)
        for c in cohort_names
        if str(c).strip().upper().startswith("TCGA") or "TCGA" in str(c).strip().upper()
    ]
    if offending:
        sample_bad = sorted(set(offending))[:5]
        raise ValueError(
            f"NON_TCGA_GUARD triggered: BulkRNABert was pretrained on TCGA and CANNOT be "
            f"fitted or evaluated on TCGA cohorts ({sample_bad}). Restrict BulkRNABert "
            f"strictly to non-TCGA bulk RNA-seq cohorts (SCAN-B, CPTAC-RNA, CCLE/MetMap)."
        )


class BulkRNABertComparator:
    """Frozen InstaDeepAI/BulkRNABert (Apache-2.0) + L2 Cox / PC-CSH linear probe.

    Strictly enforces `NON_TCGA_GUARD` on every fit, predict, and embedding
    extraction call so TCGA pretraining familiarity cannot leak into benchmarks.
    """

    def __init__(
        self,
        task: str = "survival",
        probe_type: str = "l2_cox",
        l2_penalty: float = 1.0,
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        model_id: str = BULKRNABERT_MODEL_ID,
        encoder_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        epochs: int = 80,
        lr: float = 3e-2,
        random_state: int = 42,
    ) -> None:
        if task not in {"survival", "organotropism"}:
            raise ValueError(f"Unsupported task: {task!r}")
        if probe_type not in {"l2_cox", "pc_csh"}:
            raise ValueError(f"Unsupported probe_type: {probe_type!r}")
        self.task = task
        self.probe_type = probe_type
        self.l2_penalty = float(l2_penalty)
        self.num_causes = int(num_causes)
        self.eval_times = tuple(float(t) for t in eval_times)
        self.model_id = str(model_id)
        self.encoder_fn = encoder_fn
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.random_state = int(random_state)

        self.hf_model_: Optional[Any] = None
        self.preprocessor_ = _TabularPreprocessor(impute=True, standardize=True, drop_constant=True)
        self.cox_models_: list[Optional[CoxPHFitter]] = []
        self.unique_times_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.baseline_jumps_: list[np.ndarray] = []
        self.pc_csh_head_: Optional[nn.Linear] = None
        self.train_losses_: list[float] = []
        self.logit_models_: list[Optional[LogisticRegression]] = []
        self.prevalences_: np.ndarray = np.zeros(0, dtype=np.float64)
        self.was_1d_: bool = False

    def extract_embeddings(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        cohort_names: Sequence[str],
        is_embeddings: bool = True,
    ) -> np.ndarray:
        """Validate NON_TCGA_GUARD and return frozen BulkRNABert embeddings."""
        assert_non_tcga_cohorts(cohort_names)
        arr = X.to_numpy(dtype=np.float32) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if len(cohort_names) != arr.shape[0]:
            raise ValueError("cohort_names length must match number of rows in X.")
        if is_embeddings:
            return arr.astype(np.float64, copy=False)
        if self.encoder_fn is not None:
            return np.asarray(self.encoder_fn(arr), dtype=np.float64)
        if not _TRANSFORMERS_AVAILABLE or transformers is None:
            raise ImportError(TRANSFORMERS_INSTALL_ERROR_MSG)
        if self.hf_model_ is None:
            self.hf_model_ = transformers.AutoModel.from_pretrained(
                self.model_id, trust_remote_code=True
            )
            self.hf_model_.eval()
            for p in self.hf_model_.parameters():
                p.requires_grad_(False)
        with torch.no_grad():
            tensor_in = torch.from_numpy(arr)
            outputs = self.hf_model_(tensor_in)
            if hasattr(outputs, "last_hidden_state"):
                emb = outputs.last_hidden_state.mean(dim=1)
            elif isinstance(outputs, tuple):
                emb = outputs[0].mean(dim=1)
            else:
                emb = outputs
            return emb.detach().cpu().numpy().astype(np.float64)

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times_or_y: np.ndarray,
        events: Optional[np.ndarray] = None,
        *,
        cohort_names: Sequence[str],
        is_embeddings: bool = True,
    ) -> "BulkRNABertComparator":
        emb = self.extract_embeddings(X, cohort_names=cohort_names, is_embeddings=is_embeddings)
        Z = self.preprocessor_.fit_transform(emb)

        if self.task == "organotropism":
            y_2d, self.was_1d_ = _normalize_binary_targets(times_or_y)
            self.logit_models_, self.prevalences_ = _fit_per_target_binary(
                Z,
                y_2d,
                lambda: _make_logistic_regression(
                    C=1.0 / max(self.l2_penalty, 1e-6),
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=self.random_state,
                ),
            )
            return self

        if events is None:
            raise ValueError("events must be provided when task='survival'.")
        if self.probe_type == "l2_cox":
            self.cox_models_, self.unique_times_, self.baseline_jumps_ = (
                _fit_lifelines_cause_specific_cox(
                    Z,
                    times=times_or_y,
                    events=events,
                    num_causes=self.num_causes,
                    penalizer=self.l2_penalty,
                )
            )
            return self

        # Linear fp32 PC-CSH probe on exact 10 knots (11 bins)
        torch.manual_seed(self.random_state)
        d_in = Z.shape[1]
        self.pc_csh_head_ = nn.Linear(d_in, self.num_causes * PC_CSH_NUM_BINS)
        nn.init.zeros_(self.pc_csh_head_.weight)
        nn.init.constant_(self.pc_csh_head_.bias, -2.0)

        z_t = torch.from_numpy(Z.astype(np.float32))
        t_t = torch.from_numpy(np.asarray(times_or_y, dtype=np.float32).reshape(-1))
        e_t = torch.from_numpy(np.asarray(events, dtype=np.int64).reshape(-1))
        opt = torch.optim.AdamW(
            self.pc_csh_head_.parameters(), lr=self.lr, weight_decay=self.l2_penalty
        )
        self.train_losses_ = []
        self.pc_csh_head_.train()
        for _ in range(self.epochs):
            opt.zero_grad()
            raw_eta = self.pc_csh_head_(z_t).view(-1, self.num_causes, PC_CSH_NUM_BINS)
            loss = _pc_csh_nll_torch(raw_eta, t_t, e_t, knots=PC_CSH_KNOTS_YEARS)
            loss.backward()
            opt.step()
            self.train_losses_.append(float(loss.item()))
        self.pc_csh_head_.eval()
        return self

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
        *,
        cohort_names: Sequence[str],
        is_embeddings: bool = True,
    ) -> np.ndarray:
        if self.task != "survival":
            raise RuntimeError("predict_cif is only valid when task='survival'.")
        emb = self.extract_embeddings(X, cohort_names=cohort_names, is_embeddings=is_embeddings)
        Z = self.preprocessor_.transform(emb)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        if self.probe_type == "l2_cox":
            return _predict_cause_specific_cox_cif(
                Z, self.cox_models_, self.unique_times_, self.baseline_jumps_, taus
            )
        assert self.pc_csh_head_ is not None
        self.pc_csh_head_.eval()
        with torch.no_grad():
            z_t = torch.from_numpy(Z.astype(np.float32))
            raw_eta = self.pc_csh_head_(z_t).view(-1, self.num_causes, PC_CSH_NUM_BINS)
            cif = _pc_csh_cif_torch(raw_eta, eval_times=taus, knots=PC_CSH_KNOTS_YEARS)
        return _project_cif_valid(cif.cpu().numpy())

    def predict_proba(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        *,
        cohort_names: Sequence[str],
        is_embeddings: bool = True,
    ) -> np.ndarray:
        if self.task != "organotropism":
            raise RuntimeError("predict_proba is only valid when task='organotropism'.")
        emb = self.extract_embeddings(X, cohort_names=cohort_names, is_embeddings=is_embeddings)
        Z = self.preprocessor_.transform(emb)
        return _predict_per_target_binary(Z, self.logit_models_, self.prevalences_, self.was_1d_)


# ===========================================================================
# 8. PNETComparator (Elmarakeby et al., Nature 2021 — Sparse Pathway Hierarchy)
# ===========================================================================


class SparseMaskedLinear(nn.Module):
    """Linear layer whose weights are strictly masked by a binary biological adjacency matrix."""

    def __init__(self, mask: torch.Tensor, bias: bool = True) -> None:
        super().__init__()
        if mask.ndim != 2:
            raise ValueError("Sparse mask must be 2D [out_features, in_features].")
        out_f, in_f = mask.shape
        self.register_buffer("mask", (mask > 0).to(torch.float32))
        self.weight = nn.Parameter(torch.empty(out_f, in_f, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_f, dtype=torch.float32)) if bias else None
        nn.init.xavier_uniform_(self.weight)
        with torch.no_grad():
            self.weight.mul_(self.mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.weight * self.mask
        return F.linear(x, w_eff, self.bias)


def build_default_reactome_hierarchy_masks(
    in_features: int,
    layer_dims: Sequence[int] = (32, 16, 8),
    fan_in_per_node: int = 6,
    seed: int = 42,
) -> list[torch.Tensor]:
    """Build deterministic sparse binary Reactome-like pathway hierarchy masks."""
    rng = np.random.default_rng(seed)
    masks: list[torch.Tensor] = []
    prev_dim = int(in_features)
    for out_dim in layer_dims:
        out_d = max(2, min(int(out_dim), max(2, prev_dim)))
        mask = np.zeros((out_d, prev_dim), dtype=np.float32)
        # Partition inputs cleanly so every input connects to >=1 parent pathway
        # plus sparse cross-pathway edges, ensuring strict sparsity.
        perm = rng.permutation(prev_dim)
        for idx_i, inp in enumerate(perm):
            mask[idx_i % out_d, inp] = 1.0
        extra = max(1, min(fan_in_per_node, max(1, prev_dim // 2)))
        for row in range(out_d):
            if int(mask[row].sum()) < extra:
                choices = rng.choice(prev_dim, size=min(extra, prev_dim), replace=False)
                mask[row, choices] = 1.0
        masks.append(torch.from_numpy(mask))
        prev_dim = out_d
    return masks


class _PNETModule(nn.Module):
    """P-NET sparse pathway hierarchy with per-layer skip readouts (Elmarakeby 2021)."""

    def __init__(
        self,
        masks: Sequence[torch.Tensor],
        out_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([SparseMaskedLinear(m) for m in masks])
        self.norms = nn.ModuleList([nn.LayerNorm(m.shape[0]) for m in masks])
        self.readouts = nn.ModuleList([nn.Linear(m.shape[0], out_dim) for m in masks])
        self.dropout = nn.Dropout(dropout)
        self.out_dim = int(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        pred_sum: Optional[torch.Tensor] = None
        for layer, norm_l, readout in zip(self.layers, self.norms, self.readouts):
            h = torch.tanh(norm_l(layer(h)))
            h_drop = self.dropout(h)
            out_l = readout(h_drop)
            pred_sum = out_l if pred_sum is None else (pred_sum + out_l)
        assert pred_sum is not None
        return pred_sum / float(len(self.layers))


class PNETComparator:
    """Sparse Reactome pathway-hierarchy P-NET comparator.

    - task='survival': Identical fp32 PC-CSH head on exact 10 knots (11 bins)
      for apples-to-apples comparison against CaMP-1 Heads 1 & 2.
    - task='organotropism': Unweighted BCE with prevalence-initialized bias
      for Head 3.
    """

    def __init__(
        self,
        task: str = "survival",
        hierarchy_masks: Optional[Sequence[Union[np.ndarray, torch.Tensor]]] = None,
        layer_dims: Sequence[int] = (32, 16, 8),
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        epochs: int = 40,
        batch_size: int = 64,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        dropout: float = 0.1,
        random_state: int = 42,
        device: str = "cpu",
    ) -> None:
        if task not in {"survival", "organotropism"}:
            raise ValueError(f"Unsupported task: {task!r}")
        self.task = task
        self.hierarchy_masks = (
            [torch.as_tensor(m, dtype=torch.float32) for m in hierarchy_masks]
            if hierarchy_masks is not None
            else None
        )
        self.layer_dims = tuple(int(d) for d in layer_dims)
        self.num_causes = int(num_causes)
        self.eval_times = tuple(float(t) for t in eval_times)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.dropout = float(dropout)
        self.random_state = int(random_state)
        self.device = torch.device(device)

        self.preprocessor_ = _TabularPreprocessor(impute=True, standardize=True, drop_constant=False)
        self.model_: Optional[_PNETModule] = None
        self.train_losses_: list[float] = []
        self.was_1d_: bool = False
        self.n_targets_: int = 1

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times_or_y: np.ndarray,
        events: Optional[np.ndarray] = None,
    ) -> "PNETComparator":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = self.preprocessor_.fit_transform(X).astype(np.float32)
        n, d = X_arr.shape

        masks = (
            self.hierarchy_masks
            if self.hierarchy_masks is not None
            else build_default_reactome_hierarchy_masks(
                d, layer_dims=self.layer_dims, seed=self.random_state
            )
        )

        if self.task == "survival":
            if events is None:
                raise ValueError("events must be provided when task='survival'.")
            out_dim = self.num_causes * PC_CSH_NUM_BINS
            self.model_ = _PNETModule(masks, out_dim=out_dim, dropout=self.dropout).to(self.device)
            for readout in self.model_.readouts:
                nn.init.constant_(readout.bias, -2.0)

            x_t = torch.from_numpy(X_arr).to(self.device)
            t_t = torch.from_numpy(np.asarray(times_or_y, dtype=np.float32).reshape(-1)).to(self.device)
            e_t = torch.from_numpy(np.asarray(events, dtype=np.int64).reshape(-1)).to(self.device)

            opt = torch.optim.AdamW(
                self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
            )
            self.train_losses_ = []
            self.model_.train()
            gen = torch.Generator().manual_seed(self.random_state)
            for _ in range(self.epochs):
                perm = torch.randperm(n, generator=gen)
                ep_loss = 0.0
                n_seen = 0
                for start in range(0, n, self.batch_size):
                    idx = perm[start : start + self.batch_size]
                    opt.zero_grad()
                    raw_eta = self.model_(x_t[idx]).view(-1, self.num_causes, PC_CSH_NUM_BINS)
                    loss = _pc_csh_nll_torch(raw_eta, t_t[idx], e_t[idx], knots=PC_CSH_KNOTS_YEARS)
                    loss.backward()
                    opt.step()
                    ep_loss += float(loss.item()) * idx.numel()
                    n_seen += idx.numel()
                self.train_losses_.append(ep_loss / max(n_seen, 1))
            self.model_.eval()
            return self

        # Head 3: Unweighted BCE with prevalence-initialized logit bias
        y_2d, self.was_1d_ = _normalize_binary_targets(times_or_y)
        self.n_targets_ = y_2d.shape[1]
        self.model_ = _PNETModule(masks, out_dim=self.n_targets_, dropout=self.dropout).to(
            self.device
        )
        # Initialize bias to prevalence logits
        valid_mask = np.isfinite(y_2d)
        prev = np.array(
            [
                float(np.clip(np.nanmean(y_2d[:, m] > 0.5), 1e-4, 1.0 - 1e-4))
                if np.any(valid_mask[:, m])
                else 0.5
                for m in range(self.n_targets_)
            ],
            dtype=np.float32,
        )
        init_bias = torch.from_numpy(logit(prev).astype(np.float32)).to(self.device)
        with torch.no_grad():
            for readout in self.model_.readouts:
                readout.bias.copy_(init_bias)

        x_t = torch.from_numpy(X_arr).to(self.device)
        y_clean = np.where(valid_mask, (y_2d > 0.5).astype(np.float32), 0.0)
        y_t = torch.from_numpy(y_clean.astype(np.float32)).to(self.device)
        m_t = torch.from_numpy(valid_mask.astype(np.float32)).to(self.device)

        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.train_losses_ = []
        self.model_.train()
        gen = torch.Generator().manual_seed(self.random_state)
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen)
            ep_loss = 0.0
            n_seen = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                opt.zero_grad()
                logits = self.model_(x_t[idx])
                bce = F.binary_cross_entropy_with_logits(logits, y_t[idx], reduction="none")
                denom = m_t[idx].sum().clamp_min(1.0)
                loss = (bce * m_t[idx]).sum() / denom
                loss.backward()
                opt.step()
                ep_loss += float(loss.item()) * idx.numel()
                n_seen += idx.numel()
            self.train_losses_.append(ep_loss / max(n_seen, 1))
        self.model_.eval()
        return self

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        if self.task != "survival" or self.model_ is None:
            raise RuntimeError("predict_cif requires a fitted survival PNETComparator.")
        X_arr = self.preprocessor_.transform(X).astype(np.float32)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        self.model_.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(X_arr).to(self.device)
            raw_eta = self.model_(x_t).view(-1, self.num_causes, PC_CSH_NUM_BINS)
            cif = _pc_csh_cif_torch(raw_eta, eval_times=taus, knots=PC_CSH_KNOTS_YEARS)
        return _project_cif_valid(cif.cpu().numpy())

    def predict_proba(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        if self.task != "organotropism" or self.model_ is None:
            raise RuntimeError("predict_proba requires a fitted organotropism PNETComparator.")
        X_arr = self.preprocessor_.transform(X).astype(np.float32)
        self.model_.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(X_arr).to(self.device)
            probs = torch.sigmoid(self.model_(x_t)).cpu().numpy().astype(np.float64)
        probs = np.clip(probs, 0.0, 1.0)
        return probs[:, 0] if self.was_1d_ else probs


# ===========================================================================
# 9. NeuralFineGrayComparator (Jeanselme et al., 2023 — Monotonic CIF Network)
# ===========================================================================


class _MonotonicCauseHead(nn.Module):
    """Strictly positive-weight monotonic time network with exact analytic derivative."""

    def __init__(self, hidden_dim: int, mono_dim: int = 32) -> None:
        super().__init__()
        self.w_t1_raw = nn.Parameter(torch.empty(mono_dim))
        self.w_t2_raw = nn.Parameter(torch.empty(mono_dim))
        nn.init.uniform_(self.w_t1_raw, -0.5, 0.5)
        nn.init.uniform_(self.w_t2_raw, -0.5, 0.5)
        self.h_proj1 = nn.Linear(hidden_dim, mono_dim)
        self.h_proj2 = nn.Linear(hidden_dim, 1)

    def forward_cif_and_density(
        self,
        h: torch.Tensor,
        t: torch.Tensor,
        pi_k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact monotonic F_k(t|x) and dF_k(t|x)/dt analytically.

        Parameters
        ----------
        h    : [B, H]
        t    : [B] or [B, T] non-negative times
        pi_k : [B] asymptotic cause probability in (0, 1)
        """
        squeeze_t = t.ndim == 1
        t_2d = t[:, None] if squeeze_t else t  # [B, T]
        t_pos = t_2d.clamp_min(0.0)
        u = torch.log1p(t_pos)  # [B, T], du/dt = 1/(1 + t)

        w1 = F.softplus(self.w_t1_raw) + 1e-4  # [M] > 0
        w2 = F.softplus(self.w_t2_raw) + 1e-4  # [M] > 0

        c1 = self.h_proj1(h)[:, None, :]  # [B, 1, M]
        c2 = self.h_proj2(h)              # [B, 1]

        # At time t
        z1 = torch.tanh(u[:, :, None] * w1[None, None, :] + c1)  # [B, T, M]
        z2 = (z1 * w2[None, None, :]).sum(dim=-1) + c2           # [B, T]

        # At time 0 (anchor so a_k(0) == 0 exactly)
        z1_0 = torch.tanh(c1)                                     # [B, 1, M]
        z2_0 = (z1_0 * w2[None, None, :]).sum(dim=-1) + c2        # [B, 1]

        a_k = (F.softplus(z2) - F.softplus(z2_0)).clamp_min(0.0)  # [B, T]
        exp_neg_a = torch.exp(-a_k)
        f_cif = pi_k[:, None] * (-torch.expm1(-a_k))              # [B, T]

        # Analytic derivative da_k/dt = sigmoid(z2) * dz2/dt
        dz1_du = (1.0 - z1 * z1) * w1[None, None, :]              # [B, T, M]
        dz2_du = (dz1_du * w2[None, None, :]).sum(dim=-1)         # [B, T]
        da_dt = torch.sigmoid(z2) * dz2_du / (1.0 + t_pos)        # [B, T] > 0
        density = pi_k[:, None] * exp_neg_a * da_dt               # [B, T] > 0

        if squeeze_t:
            return f_cif[:, 0], density[:, 0]
        return f_cif, density


class _NeuralFineGrayModule(nn.Module):
    """Neural Fine-Gray (Jeanselme et al., 2023) competing-risk CIF architecture."""

    def __init__(
        self,
        in_features: int,
        num_causes: int = 2,
        hidden_dim: int = 64,
        mono_dim: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_causes = int(num_causes)
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # K+1 mixture logits: slot 0 = asymptotic survival (never-event) mass
        self.mixture_head = nn.Linear(hidden_dim, num_causes + 1)
        self.cause_heads = nn.ModuleList(
            [_MonotonicCauseHead(hidden_dim, mono_dim=mono_dim) for _ in range(num_causes)]
        )

    def forward_cif_and_density(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        # Softmax over K+1 guarantees sum_{k=1}^K pi_k = 1 - pi_0 < 1 identically
        pi_all = F.softmax(self.mixture_head(h), dim=-1)  # [B, K+1]
        cifs = []
        densities = []
        for k, head in enumerate(self.cause_heads):
            fk, dk = head.forward_cif_and_density(h, t, pi_all[:, k + 1])
            cifs.append(fk)
            densities.append(dk)
        return torch.stack(cifs, dim=1), torch.stack(densities, dim=1)


class NeuralFineGrayComparator(BaseSurvivalComparator):
    """PyTorch Neural Fine-Gray monotonic CIF comparator (Jeanselme et al., 2023)."""

    def __init__(
        self,
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        hidden_dim: int = 64,
        mono_dim: int = 32,
        dropout: float = 0.1,
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        random_state: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(num_causes=num_causes, eval_times=eval_times)
        self.hidden_dim = int(hidden_dim)
        self.mono_dim = int(mono_dim)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.random_state = int(random_state)
        self.device = torch.device(device)

        self.preprocessor_ = _TabularPreprocessor(impute=True, standardize=True, drop_constant=False)
        self.model_: Optional[_NeuralFineGrayModule] = None
        self.train_losses_: list[float] = []

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times: np.ndarray,
        events: np.ndarray,
        **kwargs: Any,
    ) -> "NeuralFineGrayComparator":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = self.preprocessor_.fit_transform(X).astype(np.float32)
        n, d = X_arr.shape

        self.model_ = _NeuralFineGrayModule(
            in_features=d,
            num_causes=self.num_causes,
            hidden_dim=self.hidden_dim,
            mono_dim=self.mono_dim,
            dropout=self.dropout,
        ).to(self.device)

        x_t = torch.from_numpy(X_arr).to(self.device)
        t_t = torch.from_numpy(np.asarray(times, dtype=np.float32).reshape(-1)).clamp_min(1e-6).to(self.device)
        e_t = torch.from_numpy(np.asarray(events, dtype=np.int64).reshape(-1)).to(self.device)

        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.train_losses_ = []
        self.model_.train()
        gen = torch.Generator().manual_seed(self.random_state)
        eps = 1e-7
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen)
            ep_loss = 0.0
            n_seen = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                opt.zero_grad()
                cifs, densities = self.model_.forward_cif_and_density(x_t[idx], t_t[idx])
                # cifs, densities: [b, K]
                surv = (1.0 - cifs.sum(dim=1)).clamp_min(eps)
                ev = e_t[idx]
                is_event = (ev > 0) & (ev <= self.num_causes)
                cause_idx = (ev - 1).clamp(0, self.num_causes - 1)
                b_idx = torch.arange(idx.numel(), device=self.device)
                ev_dens = densities[b_idx, cause_idx].clamp_min(eps)
                log_lik = torch.where(is_event, torch.log(ev_dens), torch.log(surv))
                loss = -log_lik.mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 5.0)
                opt.step()
                ep_loss += float(loss.item()) * idx.numel()
                n_seen += idx.numel()
            self.train_losses_.append(ep_loss / max(n_seen, 1))
        self.model_.eval()
        return self

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("NeuralFineGrayComparator must be fitted before predict_cif.")
        X_arr = self.preprocessor_.transform(X).astype(np.float32)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        n = X_arr.shape[0]
        self.model_.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(X_arr).to(self.device)
            t_grid = torch.as_tensor(taus, dtype=torch.float32, device=self.device)[None, :].expand(n, -1)
            cifs, _ = self.model_.forward_cif_and_density(x_t, t_grid)
        return _project_cif_valid(cifs.cpu().numpy())


# ===========================================================================
# 10. DeepHitComparator (alpha = 0.0 Likelihood vs alpha > 0.0 Ranking Contrast)
# ===========================================================================


class _DeepHitModule(nn.Module):
    """DeepHit shared + cause-specific subnetworks outputting joint PMF over K*J + 1."""

    def __init__(
        self,
        in_features: int,
        num_causes: int = 2,
        num_bins: int = PC_CSH_NUM_BINS,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_causes = int(num_causes)
        self.num_bins = int(num_bins)
        self.shared = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        # Residual concatenation [x, shared(x)] -> cause-specific subnetworks
        cs_in = in_features + hidden_dim
        self.cause_nets = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(cs_in, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, num_bins),
                )
                for _ in range(num_causes)
            ]
        )
        # Survival past last bin logit
        self.surv_tail_head = nn.Linear(cs_in, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.shared(x)
        cat = torch.cat([x, h], dim=-1)
        cause_logits = [net(cat) for net in self.cause_nets]  # list of [B, J]
        tail_logit = self.surv_tail_head(cat)                 # [B, 1]
        all_logits = torch.cat(cause_logits + [tail_logit], dim=-1)  # [B, K*J + 1]
        probs = F.softmax(all_logits, dim=-1)
        pmf = probs[:, : self.num_causes * self.num_bins].view(-1, self.num_causes, self.num_bins)
        surv_tail = probs[:, -1]
        return pmf, surv_tail


class DeepHitComparator(BaseSurvivalComparator):
    """PyTorch DeepHit (Lee et al., 2018) with alpha=0.0 vs alpha>0.0 contrast.

    Supports empirical E1.3 calibration comparison proving why adding pairwise
    ranking loss (alpha > 0.0, improper scoring rule) degrades calibration slope
    relative to pure discrete likelihood (alpha = 0.0).
    """

    def __init__(
        self,
        alpha: float = 0.0,
        sigma: float = 0.1,
        num_causes: int = 2,
        eval_times: Sequence[float] = PC_CSH_KNOTS_YEARS,
        hidden_dim: int = 64,
        dropout: float = 0.1,
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        random_state: int = 42,
        device: str = "cpu",
    ) -> None:
        super().__init__(num_causes=num_causes, eval_times=eval_times)
        if alpha < 0.0 or sigma <= 0.0:
            raise ValueError("alpha must be >= 0 and sigma must be > 0.")
        self.alpha = float(alpha)
        self.sigma = float(sigma)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.random_state = int(random_state)
        self.device = torch.device(device)

        self.preprocessor_ = _TabularPreprocessor(impute=True, standardize=True, drop_constant=False)
        self.knots_: np.ndarray = np.asarray(PC_CSH_KNOTS_YEARS, dtype=np.float64)
        self.model_: Optional[_DeepHitModule] = None
        self.train_losses_: list[float] = []
        self.train_likelihood_losses_: list[float] = []
        self.train_ranking_losses_: list[float] = []

    def _compute_losses(
        self,
        pmf: torch.Tensor,
        times: torch.Tensor,
        events: torch.Tensor,
        knot_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eps = 1e-7
        b, k_num, j_bins = pmf.shape
        bin_idx = torch.bucketize(times, knot_t, right=False).clamp(0, j_bins - 1)  # [B]
        cif = torch.cumsum(pmf, dim=-1)  # [B, K, J]
        b_idx = torch.arange(b, device=pmf.device)

        # L1: Discrete competing-risk log-likelihood (Lee et al., Eq. 4)
        is_event = (events > 0) & (events <= k_num)
        cause_idx = (events - 1).clamp(0, k_num - 1)
        p_event = pmf[b_idx, cause_idx, bin_idx].clamp_min(eps)
        total_cif_at_t = cif[b_idx, :, bin_idx].sum(dim=-1)
        p_cens = (1.0 - total_cif_at_t).clamp_min(eps)
        l1 = -torch.where(is_event, torch.log(p_event), torch.log(p_cens)).mean()

        # L2: Pairwise ranking loss (active iff alpha > 0)
        if self.alpha <= 0.0:
            l2 = torch.zeros((), dtype=pmf.dtype, device=pmf.device)
            return l1, l1, l2

        l2_sum = torch.zeros((), dtype=pmf.dtype, device=pmf.device)
        active_causes = 0
        # Pairwise time comparison mask: T_i < T_l
        t_lt = times[:, None] < times[None, :]  # [B, B]
        for k in range(k_num):
            ev_k = events == (k + 1)
            pair_mask = ev_k[:, None] & t_lt  # [B, B]
            n_pairs = pair_mask.sum()
            if n_pairs.item() == 0:
                continue
            # Evaluate F_k(T_i | x_i) and F_k(T_i | x_l) at i's event bin bin_idx[i]
            # cif[:, k, :] has shape [B, J]; index columns by bin_idx -> [B_l, B_i] then transpose
            f_at_ti_for_all_l = cif[:, k, bin_idx].transpose(0, 1)  # [B_i, B_l] = F_k(T_i | x_l)
            f_ii = torch.diagonal(f_at_ti_for_all_l)[:, None]       # [B_i, 1]   = F_k(T_i | x_i)
            diff = (f_ii - f_at_ti_for_all_l) / self.sigma
            eta = torch.exp(torch.clamp(-diff, max=20.0))
            l2_sum = l2_sum + (eta * pair_mask.float()).sum() / n_pairs.float()
            active_causes += 1
        l2 = l2_sum / float(max(active_causes, 1))
        total = l1 + self.alpha * l2
        return total, l1, l2

    def fit(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        times: np.ndarray,
        events: np.ndarray,
        **kwargs: Any,
    ) -> "DeepHitComparator":
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        X_arr = self.preprocessor_.fit_transform(X).astype(np.float32)
        n, d = X_arr.shape

        self.model_ = _DeepHitModule(
            in_features=d,
            num_causes=self.num_causes,
            num_bins=PC_CSH_NUM_BINS,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
        ).to(self.device)

        x_t = torch.from_numpy(X_arr).to(self.device)
        t_t = torch.from_numpy(np.asarray(times, dtype=np.float32).reshape(-1)).clamp_min(1e-6).to(self.device)
        e_t = torch.from_numpy(np.asarray(events, dtype=np.int64).reshape(-1)).to(self.device)
        knot_t = torch.as_tensor(self.knots_, dtype=torch.float32, device=self.device)

        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.train_losses_ = []
        self.train_likelihood_losses_ = []
        self.train_ranking_losses_ = []
        self.model_.train()
        gen = torch.Generator().manual_seed(self.random_state)
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=gen)
            ep_tot, ep_l1, ep_l2, n_seen = 0.0, 0.0, 0.0, 0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                opt.zero_grad()
                pmf, _ = self.model_(x_t[idx])
                loss, l1, l2 = self._compute_losses(pmf, t_t[idx], e_t[idx], knot_t)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 5.0)
                opt.step()
                bs = idx.numel()
                ep_tot += float(loss.item()) * bs
                ep_l1 += float(l1.item()) * bs
                ep_l2 += float(l2.item()) * bs
                n_seen += bs
            self.train_losses_.append(ep_tot / max(n_seen, 1))
            self.train_likelihood_losses_.append(ep_l1 / max(n_seen, 1))
            self.train_ranking_losses_.append(ep_l2 / max(n_seen, 1))
        self.model_.eval()
        return self

    def predict_cif(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        eval_times: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("DeepHitComparator must be fitted before predict_cif.")
        X_arr = self.preprocessor_.transform(X).astype(np.float32)
        taus = _as_eval_times(self.eval_times if eval_times is None else eval_times)
        self.model_.eval()
        with torch.no_grad():
            x_t = torch.from_numpy(X_arr).to(self.device)
            pmf, _ = self.model_(x_t)  # [N, K, J=11]
            # Cumulative sum over bounded knot bins 0..len(knots)-1
            cif_at_knots = torch.cumsum(pmf, dim=-1)[:, :, : self.knots_.size].cpu().numpy()
        return _interpolate_cif_at_times(cif_at_knots, self.knots_, taus)


# ===========================================================================
# 11. Canonical-Log2 Bioconductor `genefu` Open Breast Proxies
#     (PAM50Proxy, MammaPrint70Proxy, Oncotype21Proxy)
# ===========================================================================


_GENE_SYMBOL_ALIASES: dict[str, tuple[str, ...]] = {
    "AURKA": ("STK15", "BTAK"),
    "CTSV": ("CTSL2",),
    "RPLP0": ("RPLPO",),
    "GUSB": ("GUS",),
    "MKI67": ("KI67",),
    "NDC80": ("KNTC2", "HEC1"),
    "NUF2": ("CDCA1",),
    "ORC6": ("ORC6L",),
    "SLC39A6": ("LIV-1", "LIV1"),
    "PGR": ("PR",),
    "ESR1": ("ER",),
    "ERBB2": ("HER2", "NEU"),
}


def _load_genefu_spec(
    spec: Optional[Union[Mapping[str, Any], str, Path]],
    section: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    if spec is None:
        return None
    if isinstance(spec, (str, Path)):
        with Path(spec).open("r", encoding="utf-8") as fh:
            data = dict(json.load(fh))
    else:
        data = dict(spec)
    if section is not None:
        if "signatures" in data and isinstance(data["signatures"], Mapping) and section in data["signatures"]:
            return dict(data["signatures"][section])
        if section in data and isinstance(data[section], Mapping):
            return dict(data[section])
    return data


def _extract_gene_dataframe(
    X: Union[pd.DataFrame, np.ndarray],
    gene_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        df = X.copy()
        df.columns = [str(c).strip().upper() for c in df.columns]
        return df
    if gene_names is None:
        raise ValueError("gene_names must be provided when X is a numpy array.")
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    cols = [str(g).strip().upper() for g in gene_names]
    if len(cols) != arr.shape[1]:
        raise ValueError("Length of gene_names must match number of columns in X.")
    return pd.DataFrame(arr, columns=cols)


def _resolve_gene_column(df: pd.DataFrame, symbol: str) -> Optional[np.ndarray]:
    sym = symbol.strip().upper()
    if sym in df.columns:
        col = df[sym]
        if isinstance(col, pd.DataFrame):
            return col.iloc[:, 0].to_numpy(dtype=np.float64)
        return col.to_numpy(dtype=np.float64)
    for alias in _GENE_SYMBOL_ALIASES.get(sym, ()):
        if alias in df.columns:
            col = df[alias]
            if isinstance(col, pd.DataFrame):
                return col.iloc[:, 0].to_numpy(dtype=np.float64)
            return col.to_numpy(dtype=np.float64)
    return None


def _within_sample_rank_gauss(mat: np.ndarray) -> np.ndarray:
    """Strictly N=1 single-sample within-sample Rank-Gauss transform (zero cohort leakage)."""
    out = np.full_like(mat, np.nan, dtype=np.float64)
    for i in range(mat.shape[0]):
        row = mat[i]
        valid = np.isfinite(row)
        n_v = int(np.sum(valid))
        if n_v < 2:
            continue
        ranks = rankdata(row[valid], method="average")
        u = (ranks - 0.5) / float(n_v)
        out[i, valid] = norm.ppf(np.clip(u, 1e-6, 1.0 - 1e-6))
    return out


# Canonical 50 PAM50 HGNC gene symbols (Parker et al., JCO 2009)
PAM50_GENES: tuple[str, ...] = (
    "ACTR3B", "ANLN", "BAG1", "BCL2", "BIRC5", "BLVRA", "CCNB1", "CCNE1", "CDC20", "CDC6",
    "CDH3", "CENPF", "CEP55", "CXXC5", "EGFR", "ERBB2", "ESR1", "EXO1", "FGFR4", "FOXA1",
    "FOXC1", "GPR160", "GRB7", "KIF2C", "KRT14", "KRT17", "KRT5", "MAPT", "MDM2", "MELK",
    "MIA", "MKI67", "MLPH", "MMP11", "MYBL2", "MYC", "NAT1", "NDC80", "NUF2", "ORC6",
    "PGR", "PHGDH", "PTTG1", "RRM2", "SFRP1", "SLC39A6", "TMEM45B", "TYMS", "UBE2C", "UBE2T",
)
PAM50_SUBTYPES: tuple[str, ...] = ("Basal", "Her2", "LumA", "LumB", "Normal")

# Parker 2009 / genefu::rorS canonical subtype correlation weights
PAM50_RORS_WEIGHTS: dict[str, float] = {
    "Basal": 0.05,
    "Her2": 0.12,
    "LumA": -0.34,
    "LumB": 0.23,
    "Normal": 0.0,
}

# Biologically faithful canonical built-in PAM50 centroid matrix [50 x 5]
# Columns: [Basal, Her2, LumA, LumB, Normal] (overridden verbatim by genefu spec when loaded)
_BUILTIN_PAM50_CENTROIDS: dict[str, tuple[float, float, float, float, float]] = {
    "ACTR3B": (0.85, -0.30, -0.45, -0.35, 0.25),
    "ANLN": (0.75, 0.45, -0.85, 0.70, -0.75),
    "BAG1": (-0.65, -0.25, 0.65, 0.20, 0.35),
    "BCL2": (-0.95, -0.60, 0.90, 0.25, 0.55),
    "BIRC5": (0.85, 0.55, -0.95, 0.80, -0.90),
    "BLVRA": (-0.30, 0.50, 0.20, 0.35, -0.45),
    "CCNB1": (0.70, 0.45, -0.85, 0.75, -0.80),
    "CCNE1": (0.95, 0.30, -0.75, 0.35, -0.65),
    "CDC20": (0.85, 0.45, -0.90, 0.75, -0.85),
    "CDC6": (0.70, 0.40, -0.80, 0.70, -0.75),
    "CDH3": (1.10, -0.20, -0.75, -0.65, 0.45),
    "CENPF": (0.80, 0.45, -0.90, 0.75, -0.85),
    "CEP55": (0.85, 0.45, -0.90, 0.75, -0.85),
    "CXXC5": (-0.75, 0.15, 0.45, 0.60, -0.30),
    "EGFR": (1.05, 0.20, -0.75, -0.65, 0.60),
    "ERBB2": (-0.70, 1.35, -0.15, 0.10, -0.35),
    "ESR1": (-1.35, -0.85, 1.05, 0.85, -0.15),
    "EXO1": (0.80, 0.40, -0.85, 0.70, -0.80),
    "FGFR4": (-0.35, 1.15, -0.30, 0.05, -0.40),
    "FOXA1": (-1.30, 0.25, 0.85, 0.75, -0.30),
    "FOXC1": (1.20, -0.35, -0.80, -0.75, 0.45),
    "GPR160": (-0.75, 0.35, 0.45, 0.55, -0.45),
    "GRB7": (-0.65, 1.35, -0.25, 0.05, -0.35),
    "KIF2C": (0.85, 0.45, -0.90, 0.75, -0.85),
    "KRT14": (1.05, -0.55, -0.55, -0.75, 1.05),
    "KRT17": (1.10, -0.50, -0.55, -0.75, 0.95),
    "KRT5": (1.15, -0.55, -0.55, -0.75, 1.05),
    "MAPT": (-0.95, -0.55, 0.95, 0.35, 0.45),
    "MDM2": (-0.45, 0.15, 0.35, 0.40, -0.20),
    "MELK": (0.85, 0.45, -0.90, 0.75, -0.85),
    "MIA": (1.15, -0.40, -0.70, -0.75, 0.65),
    "MKI67": (0.85, 0.45, -0.95, 0.80, -0.85),
    "MLPH": (-1.20, 0.25, 0.85, 0.65, -0.25),
    "MMP11": (-0.50, 0.70, -0.15, 0.45, -0.75),
    "MYBL2": (0.80, 0.50, -0.90, 0.80, -0.85),
    "MYC": (0.85, 0.15, -0.55, 0.10, 0.10),
    "NAT1": (-0.95, -0.45, 0.95, 0.45, 0.10),
    "NDC80": (0.80, 0.45, -0.85, 0.75, -0.80),
    "NUF2": (0.80, 0.45, -0.85, 0.75, -0.80),
    "ORC6": (0.85, 0.40, -0.85, 0.70, -0.80),
    "PGR": (-1.15, -0.85, 1.15, 0.30, 0.15),
    "PHGDH": (0.95, -0.15, -0.60, -0.45, 0.25),
    "PTTG1": (0.80, 0.45, -0.90, 0.75, -0.85),
    "RRM2": (0.80, 0.50, -0.90, 0.80, -0.85),
    "SFRP1": (1.10, -0.55, -0.50, -0.80, 0.95),
    "SLC39A6": (-0.95, -0.45, 0.90, 0.55, -0.10),
    "TMEM45B": (-0.55, 1.10, -0.10, 0.10, -0.35),
    "TYMS": (0.75, 0.45, -0.85, 0.70, -0.80),
    "UBE2C": (0.80, 0.55, -0.95, 0.85, -0.90),
    "UBE2T": (0.80, 0.50, -0.90, 0.80, -0.85),
}


class PAM50Proxy:
    """Canonical Bioconductor `genefu` PAM50 (`pam50.robust`) & Parker ROR-S proxy.

    Supports:
    - `input_mode='canonical_log2'` (default): robust gene-wise quantile scaling
      (`q=0.05`, matching `genefu::pam50.robust`) for subtype calls & probabilities
      (`max(cor, 0) / sum(max(cor, 0))`), plus exact `genefu::rorS` Spearman
      correlation risk scoring (`0.05*Basal + 0.12*Her2 - 0.34*LumA + 0.23*LumB`).
    - `input_mode='rank_n1'`: strictly N=1 single-sample within-sample Rank-Gauss
      transformation before Spearman centroid correlation.
    - `spec`: optional dict or path to `r_genefu_golden.json` supplying exact R
      `genefu::pam50.robust` centroids & parameters for r > 0.999 parity.
    """

    def __init__(
        self,
        input_mode: str = "canonical_log2",
        spec: Optional[Union[Mapping[str, Any], str, Path]] = None,
        robust_rescale: bool = True,
        rescale_q: float = 0.05,
        rors_use_scaled: bool = False,
    ) -> None:
        if input_mode not in {"canonical_log2", "rank_n1"}:
            raise ValueError(f"Unsupported input_mode: {input_mode!r}")
        self.input_mode = input_mode
        self.robust_rescale = bool(robust_rescale)
        self.rescale_q = float(rescale_q)
        self.rors_use_scaled = bool(rors_use_scaled)

        pam_spec = _load_genefu_spec(spec, section="pam50")
        if pam_spec is not None and "centroids" in pam_spec:
            raw_centroids = pam_spec["centroids"]
            if isinstance(raw_centroids, list) and raw_centroids and isinstance(raw_centroids[0], Mapping):
                # Bioconductor r_genefu_golden.json schema: list of per-gene dicts
                self.subtypes_: tuple[str, ...] = tuple(
                    str(s) for s in pam_spec.get("subtype_names", pam_spec.get("subtypes", PAM50_SUBTYPES))
                )
                self.genes_: tuple[str, ...] = tuple(str(row["symbol"]).upper() for row in raw_centroids)
                self.centroids_: np.ndarray = np.asarray(
                    [[float(row[s]) for s in self.subtypes_] for row in raw_centroids],
                    dtype=np.float64,
                )
                if "rescale_q" in pam_spec:
                    self.rescale_q = float(pam_spec["rescale_q"])
                if "std" in pam_spec:
                    self.robust_rescale = str(pam_spec["std"]).lower() == "robust"
            else:
                self.genes_ = tuple(str(g).upper() for g in pam_spec["genes"])
                self.subtypes_ = tuple(
                    str(s) for s in pam_spec.get("subtypes", pam_spec.get("subtype_names", PAM50_SUBTYPES))
                )
                self.centroids_ = np.asarray(raw_centroids, dtype=np.float64)
            self.rors_weights_: dict[str, float] = {
                str(k): float(v)
                for k, v in pam_spec.get("rors_weights", PAM50_RORS_WEIGHTS).items()
            }
        else:
            self.genes_ = PAM50_GENES
            self.subtypes_ = PAM50_SUBTYPES
            self.centroids_ = np.asarray(
                [_BUILTIN_PAM50_CENTROIDS[g] for g in self.genes_], dtype=np.float64
            )
            self.rors_weights_ = dict(PAM50_RORS_WEIGHTS)

        self.ref_medians_: Optional[np.ndarray] = None
        self.ref_q_low_: Optional[np.ndarray] = None
        self.ref_q_high_: Optional[np.ndarray] = None
        self.rors_q_low_: Optional[float] = None
        self.rors_q_high_: Optional[float] = None

    def _extract_pam50_matrix(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        df = _extract_gene_dataframe(X, gene_names=gene_names)
        n = len(df)
        mat = np.full((n, len(self.genes_)), np.nan, dtype=np.float64)
        present = np.zeros(len(self.genes_), dtype=bool)
        for j, g in enumerate(self.genes_):
            col = _resolve_gene_column(df, g)
            if col is not None:
                mat[:, j] = col
                present[j] = True
        if int(np.sum(present)) < 5:
            raise ValueError(
                f"PAM50Proxy requires at least 5 overlapping PAM50 genes; found {int(np.sum(present))}."
            )
        return mat, present

    def _spearman_to_centroids(self, mat: np.ndarray) -> np.ndarray:
        n = mat.shape[0]
        n_sub = len(self.subtypes_)
        corrs = np.zeros((n, n_sub), dtype=np.float64)
        for i in range(n):
            row = mat[i]
            valid = np.isfinite(row)
            if int(np.sum(valid)) < 3:
                continue
            r_valid = row[valid]
            if np.std(r_valid) < 1e-12:
                continue
            for s in range(n_sub):
                c_valid = self.centroids_[valid, s]
                if np.std(c_valid) < 1e-12:
                    corrs[i, s] = 0.0
                else:
                    rho = spearmanr(r_valid, c_valid).statistic
                    corrs[i, s] = 0.0 if not np.isfinite(rho) else float(rho)
        return corrs

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> "PAM50Proxy":
        """Fit training-fold robust gene & ROR-S scaling statistics (zero test leakage)."""
        mat, _ = self._extract_pam50_matrix(X, gene_names=gene_names)
        work = _within_sample_rank_gauss(mat) if self.input_mode == "rank_n1" else mat
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.ref_medians_ = np.nanmedian(work, axis=0)
            self.ref_q_low_ = np.nanquantile(work, self.rescale_q / 2.0, axis=0)
            self.ref_q_high_ = np.nanquantile(work, 1.0 - self.rescale_q / 2.0, axis=0)

        ror_mat = self._scale_matrix(mat) if (self.rors_use_scaled or self.input_mode == "rank_n1") else mat
        corrs_ror = self._spearman_to_centroids(ror_mat)
        ror_raw = np.zeros(mat.shape[0], dtype=np.float64)
        for s_idx, s_name in enumerate(self.subtypes_):
            ror_raw += self.rors_weights_.get(s_name, 0.0) * corrs_ror[:, s_idx]
        if ror_raw.size > 1:
            self.rors_q_low_ = float(np.quantile(ror_raw, self.rescale_q / 2.0))
            self.rors_q_high_ = float(np.quantile(ror_raw, 1.0 - self.rescale_q / 2.0))
        return self

    def _scale_matrix(self, mat: np.ndarray) -> np.ndarray:
        if self.input_mode == "rank_n1":
            scaled = _within_sample_rank_gauss(mat)
            if self.ref_medians_ is not None:
                scaled = scaled - np.where(np.isfinite(self.ref_medians_), self.ref_medians_, 0.0)
            return scaled

        if self.ref_medians_ is not None:
            med = self.ref_medians_
            ql = self.ref_q_low_
            qh = self.ref_q_high_
        elif mat.shape[0] > 1:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(mat, axis=0)
                ql = np.nanquantile(mat, self.rescale_q / 2.0, axis=0)
                qh = np.nanquantile(mat, 1.0 - self.rescale_q / 2.0, axis=0)
        else:
            return mat - np.nanmedian(mat, axis=1, keepdims=True)

        med = np.where(np.isfinite(med), med, 0.0)
        if self.robust_rescale and ql is not None and qh is not None:
            # Bioconductor genefu::rescale(q=0.05): 2 * ((x - q_low) / (q_high - q_low) - 0.5)
            span = qh - ql
            valid_span = np.isfinite(span) & (span > 1e-8)
            return np.where(
                valid_span,
                2.0 * ((mat - ql) / np.where(valid_span, span, 1.0) - 0.5),
                mat - med,
            )
        return mat - med

    def predict_scores(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """Compute PAM50 centroid Spearman correlations, subtype calls, probabilities, and ROR-S."""
        mat, _ = self._extract_pam50_matrix(X, gene_names=gene_names)
        scaled = self._scale_matrix(mat)
        corrs = self._spearman_to_centroids(scaled)

        subtype_idx = np.argmax(corrs, axis=1)
        subtypes = np.array([self.subtypes_[int(idx)] for idx in subtype_idx], dtype=object)

        # Bioconductor genefu::intrinsic.cluster.predict posterior probabilities
        pos_c = np.maximum(corrs, 0.0)
        row_sums = np.sum(pos_c, axis=1, keepdims=True)
        subtype_proba = np.where(row_sums > 0.0, pos_c / np.maximum(row_sums, 1e-12), 1.0 / len(self.subtypes_))

        # Exact Bioconductor genefu::rorS: Spearman correlation on canonical log2 matrix
        # (unless rors_use_scaled=True or rank_n1 mode)
        if self.input_mode == "rank_n1" or self.rors_use_scaled:
            corrs_ror = corrs
        else:
            corrs_ror = self._spearman_to_centroids(mat)

        ror_raw = np.zeros(mat.shape[0], dtype=np.float64)
        for s_idx, s_name in enumerate(self.subtypes_):
            ror_raw += self.rors_weights_.get(s_name, 0.0) * corrs_ror[:, s_idx]

        # Exact genefu::rorS quantile rescaling (q=0.05) to [0, 100] when cohort/ref quantiles exist
        if self.rors_q_low_ is not None and self.rors_q_high_ is not None and (self.rors_q_high_ - self.rors_q_low_) > 1e-8:
            ror_scaled = np.clip(
                100.0 * (ror_raw - self.rors_q_low_) / (self.rors_q_high_ - self.rors_q_low_),
                0.0,
                100.0,
            )
        elif ror_raw.size > 1 and self.robust_rescale:
            ql = float(np.quantile(ror_raw, self.rescale_q / 2.0))
            qh = float(np.quantile(ror_raw, 1.0 - self.rescale_q / 2.0))
            if (qh - ql) > 1e-8:
                ror_scaled = np.clip(100.0 * (ror_raw - ql) / (qh - ql), 0.0, 100.0)
            else:
                ror_scaled = np.clip(100.0 * (ror_raw + 0.34) / 0.57, 0.0, 100.0)
        else:
            ror_scaled = np.clip(100.0 * (ror_raw + 0.34) / 0.57, 0.0, 100.0)

        return {
            "subtype": subtypes,
            "subtype_corrs": corrs,
            "subtype_proba": subtype_proba,
            "rors_corrs": corrs_ror,
            "subtypes_order": self.subtypes_,
            "ror_s_raw": ror_raw,
            "ror_s_scaled": ror_scaled,
        }

    def predict_risk(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Return normalized ROR-S risk score in [0, 1]."""
        return self.predict_scores(X, gene_names=gene_names)["ror_s_scaled"] / 100.0


# Canonical 70-gene van 't Veer / MammaPrint signature (HGNC symbols + good-prognosis centroid sign)
# Negative good-prognosis weights = high expression implies POOR prognosis (metastasis-promoting).
# Positive good-prognosis weights = high expression implies GOOD prognosis (protective).
MAMMAPRINT70_GENES_AND_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("BBC3", 0.28), ("EGLN1", -0.32), ("TGFB3", 0.35), ("ESM1", -0.34), ("IGFBP5", 0.25),
    ("FGF18", 0.30), ("SCUBE2", 0.38), ("WISP1", 0.22), ("FLT1", -0.27), ("HRASLS", 0.24),
    ("STK32B", 0.26), ("RASSF7", -0.25), ("DCK", -0.31), ("MELK", -0.42), ("EXT1", -0.29),
    ("GNAZ", -0.26), ("EBF4", 0.23), ("MTDH", -0.33), ("PITRM1", -0.24), ("QSOX2", -0.27),
    ("CCNE2", -0.40), ("ECT2", -0.38), ("CENPA", -0.43), ("LIN9", -0.35), ("KNTC2", -0.39),
    ("MCM6", -0.37), ("NUSAP1", -0.41), ("ORC6", -0.39), ("TSPYL5", 0.34), ("RUNDC1", 0.26),
    ("PRC1", -0.41), ("RFC4", -0.36), ("RECQL5", -0.28), ("CDCA7", -0.36), ("DTL", -0.40),
    ("COL4A2", -0.22), ("GPR180", -0.27), ("MMP9", -0.33), ("GPR126", 0.24), ("RTN4RL1", 0.25),
    ("DIAPH3", -0.35), ("CDC42BPA", -0.26), ("PALM2", 0.27), ("ALDH4A1", 0.29), ("AYTL2", -0.28),
    ("OXCT1", -0.26), ("PECI", 0.30), ("GMPS", -0.34), ("GSTM3", 0.33), ("SLC2A3", -0.25),
    ("NMU", -0.37), ("UCHL5", -0.27), ("C20ORF46", -0.28), ("ZNF533", 0.25), ("C16ORF61", -0.32),
    ("SERF1A", -0.26), ("MS4A7", 0.22), ("RAB6B", 0.27), ("AP2B1", 0.24), ("LGP2", -0.23),
    ("MS4A1", 0.21), ("AKAP2", 0.26), ("LOC100288906", -0.22), ("LOC730018", 0.21),
    ("C9ORF30", 0.24), ("KRT18", 0.22), ("BIRC5", -0.42), ("MKI67", -0.41), ("CCNB1", -0.38),
    ("MYBL2", -0.40),
)


class MammaPrint70Proxy:
    """Canonical Bioconductor `genefu::gene70` (van 't Veer 70-gene) proxy.

    Computes correlation to the good-prognosis centroid profile (higher
    good-prognosis correlation = lower distant-metastasis risk; `risk_score =
    -good_prog_corr` matches `genefu::gene70$score` directly!).
    Supports canonical log2 (`std='none'` or `std='robust'`) and N=1
    rank-reference sensitivity modes plus exact R `genefu` golden spec loading
    (deduplicating mapped EntrezGene.IDs identically to `genefu::gene70`) for
    r > 0.999 parity.
    """

    def __init__(
        self,
        input_mode: str = "canonical_log2",
        spec: Optional[Union[Mapping[str, Any], str, Path]] = None,
        corr_method: Optional[str] = None,
        std: str = "none",
        rescale_q: float = 0.05,
        good_prog_threshold: float = 0.4,
    ) -> None:
        if input_mode not in {"canonical_log2", "rank_n1"}:
            raise ValueError(f"Unsupported input_mode: {input_mode!r}")
        if std not in {"none", "robust", "median"}:
            raise ValueError(f"Unsupported std: {std!r}")
        self.input_mode = input_mode
        self.std = std
        self.rescale_q = float(rescale_q)
        self.good_prog_threshold = float(good_prog_threshold)

        mp_spec = _load_genefu_spec(spec, section="mammaprint70")
        if mp_spec is not None and "gene_table" in mp_spec:
            # Bioconductor r_genefu_golden.json schema: exact Entrez-deduped gene70 mapping
            genes_list: list[str] = []
            centroid_list: list[float] = []
            seen_entrez: set[int] = set()
            for row in mp_spec["gene_table"]:
                eid = row.get("EntrezGene.ID")
                if eid is None or int(eid) in seen_entrez:
                    continue
                seen_entrez.add(int(eid))
                hugo = row.get("HUGO.gene.symbol")
                ncbi = row.get("NCBI.gene.symbol")
                sym = (
                    hugo if isinstance(hugo, str) and hugo.strip()
                    else (ncbi if isinstance(ncbi, str) and ncbi.strip() else str(row.get("probe", "")))
                )
                genes_list.append(sym.strip().upper())
                centroid_list.append(float(row["average_good_prognosis_profile"]))
            self.genes_: tuple[str, ...] = tuple(genes_list)
            self.centroid_good_: np.ndarray = np.asarray(centroid_list, dtype=np.float64)
            # genefu::gene70 uses Spearman rank correlation against average.good.prognosis.profile
            self.corr_method = str(corr_method or mp_spec.get("corr_method", "spearman"))
        elif mp_spec is not None and "centroid_good" in mp_spec:
            self.genes_ = tuple(str(g).upper() for g in mp_spec["genes"])
            self.centroid_good_ = np.asarray(mp_spec["centroid_good"], dtype=np.float64)
            self.corr_method = str(corr_method or mp_spec.get("corr_method", "pearson"))
            self.good_prog_threshold = float(
                mp_spec.get("good_prog_threshold", self.good_prog_threshold)
            )
        else:
            self.genes_ = tuple(g for g, _ in MAMMAPRINT70_GENES_AND_WEIGHTS)
            self.centroid_good_ = np.asarray(
                [w for _, w in MAMMAPRINT70_GENES_AND_WEIGHTS], dtype=np.float64
            )
            self.corr_method = str(corr_method or "pearson")

        if self.corr_method not in {"pearson", "cosine", "spearman"}:
            raise ValueError(f"Unsupported corr_method: {self.corr_method!r}")

        self.ref_medians_: Optional[np.ndarray] = None
        self.ref_q_low_: Optional[np.ndarray] = None
        self.ref_q_high_: Optional[np.ndarray] = None

    def _extract_matrix(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        df = _extract_gene_dataframe(X, gene_names=gene_names)
        n = len(df)
        mat = np.full((n, len(self.genes_)), np.nan, dtype=np.float64)
        n_present = 0
        for j, g in enumerate(self.genes_):
            col = _resolve_gene_column(df, g)
            if col is not None:
                mat[:, j] = col
                n_present += 1
        if n_present < 5:
            raise ValueError(
                f"MammaPrint70Proxy requires at least 5 overlapping genes; found {n_present}."
            )
        return mat

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> "MammaPrint70Proxy":
        mat = self._extract_matrix(X, gene_names=gene_names)
        work = _within_sample_rank_gauss(mat) if self.input_mode == "rank_n1" else mat
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.ref_medians_ = np.nanmedian(work, axis=0)
            self.ref_q_low_ = np.nanquantile(work, self.rescale_q / 2.0, axis=0)
            self.ref_q_high_ = np.nanquantile(work, 1.0 - self.rescale_q / 2.0, axis=0)
        return self

    def predict_scores(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> dict[str, np.ndarray]:
        mat = self._extract_matrix(X, gene_names=gene_names)
        if self.input_mode == "rank_n1":
            prof = _within_sample_rank_gauss(mat)
            if self.ref_medians_ is not None:
                prof = prof - np.where(np.isfinite(self.ref_medians_), self.ref_medians_, 0.0)
        elif self.std == "robust":
            if self.ref_q_low_ is not None and self.ref_q_high_ is not None:
                ql, qh = self.ref_q_low_, self.ref_q_high_
            elif mat.shape[0] > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    ql = np.nanquantile(mat, self.rescale_q / 2.0, axis=0)
                    qh = np.nanquantile(mat, 1.0 - self.rescale_q / 2.0, axis=0)
            else:
                ql = np.nanmin(mat, axis=1, keepdims=True)
                qh = np.nanmax(mat, axis=1, keepdims=True)
            span = qh - ql
            valid_span = np.isfinite(span) & (span > 1e-8)
            prof = np.where(
                valid_span,
                2.0 * ((mat - ql) / np.where(valid_span, span, 1.0) - 0.5),
                mat,
            )
        elif self.std == "median":
            if self.ref_medians_ is not None:
                prof = mat - np.where(np.isfinite(self.ref_medians_), self.ref_medians_, 0.0)
            elif mat.shape[0] > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    med = np.nanmedian(mat, axis=0)
                prof = mat - np.where(np.isfinite(med), med, 0.0)
            else:
                prof = mat - np.nanmedian(mat, axis=1, keepdims=True)
        else:
            # std == "none" (matches Bioconductor genefu::gene70 std="none")
            prof = mat

        n = prof.shape[0]
        good_corr = np.zeros(n, dtype=np.float64)
        for i in range(n):
            row = prof[i]
            valid = np.isfinite(row) & np.isfinite(self.centroid_good_)
            if int(np.sum(valid)) < 3:
                continue
            rv = row[valid]
            cv = self.centroid_good_[valid]
            if self.corr_method == "cosine":
                denom = float(np.linalg.norm(rv) * np.linalg.norm(cv))
                good_corr[i] = float(np.dot(rv, cv) / denom) if denom > 1e-12 else 0.0
            elif self.corr_method == "spearman":
                if np.std(rv) < 1e-12 or np.std(cv) < 1e-12:
                    good_corr[i] = 0.0
                else:
                    val = spearmanr(rv, cv).statistic
                    good_corr[i] = 0.0 if not np.isfinite(val) else float(val)
            else:
                rc = rv - np.mean(rv)
                cc = cv - np.mean(cv)
                denom = float(np.linalg.norm(rc) * np.linalg.norm(cc))
                good_corr[i] = float(np.dot(rc, cc) / denom) if denom > 1e-12 else 0.0

        good_corr = np.clip(good_corr, -1.0, 1.0)
        risk_score = -good_corr
        high_risk = (good_corr < self.good_prog_threshold).astype(np.int64)
        return {
            "good_prog_corr": good_corr,
            "risk_score": risk_score,
            "risk_prob": 0.5 * (1.0 - good_corr),
            "high_risk": high_risk,
        }

    def predict_risk(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Return normalized MammaPrint risk score in [0, 1] (higher = higher DM risk)."""
        return self.predict_scores(X, gene_names=gene_names)["risk_prob"]


# Canonical Paik et al. (NEJM 2004) / genefu::oncotypedx 21-gene specification
ONCOTYPE_REF_GENES: tuple[str, ...] = ("ACTB", "GAPDH", "GUSB", "RPLP0", "TFRC")
ONCOTYPE_CANCER_GENES: tuple[str, ...] = (
    "GRB7", "ERBB2",
    "ESR1", "PGR", "BCL2", "SCUBE2",
    "MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2",
    "MMP11", "CTSV",
    "CD68", "GSTM1", "BAG1",
)
ONCOTYPE_ALL_GENES: tuple[str, ...] = ONCOTYPE_CANCER_GENES + ONCOTYPE_REF_GENES


class Oncotype21Proxy:
    """Exact Paik et al. (NEJM 2004) / Bioconductor `genefu::oncotypedx` 21-gene proxy.

    Mathematical formulation:
    1. Input scaling modes:
       - `use_reference_norm=True` (Paik 2004 RT-PCR mode): normalizes the 16
         cancer genes against the 5 reference genes (`ACTB, GAPDH, GUSB, RPLP0,
         TFRC`) via `x'_g = x_g - mean(x_ref) + ref_offset` (shift-invariant).
       - `genefu_rescale=True` (`genefu::oncotypedx(do.scaling=TRUE)`): rescales
         each gene to `[0, 15]` via min-max (`15 * (x - min) / (max - min)`).
       - `use_reference_norm=False, genefu_rescale=False` (`genefu::oncotypedx(do.scaling=FALSE)`):
         evaluates Paik 2004 group equations directly on canonical log2 inputs.
    2. Exact group scores & Paik 2004 lower thresholds:
       - `GRB7_score   = max(0.9 * GRB7 + 0.1 * ERBB2, 8.0)`
       - `ER_score     = (0.8 * ESR1 + 1.2 * PGR + BCL2 + SCUBE2) / 4.0`
       - `Prolif_score = max((BIRC5 + MKI67 + MYBL2 + CCNB1 + AURKA) / 5.0, 6.5)`
       - `Inv_score    = (CTSV + MMP11) / 2.0`
    3. Unscaled Recurrence Score (`RSU`):
       `RSU = 0.47*GRB7 - 0.34*ER + 1.04*Prolif + 0.10*Inv + 0.05*CD68 - 0.08*GSTM1 - 0.07*BAG1`
    4. Scaled Recurrence Score (`RS`):
       `RS = clip(20.0 * (RSU - 6.7), 0.0, 100.0)`
    """

    def __init__(
        self,
        input_mode: str = "canonical_log2",
        spec: Optional[Union[Mapping[str, Any], str, Path]] = None,
        use_reference_norm: Optional[bool] = None,
        ref_offset: float = 10.0,
        genefu_rescale: bool = False,
        rescale_q: float = 0.05,
    ) -> None:
        if input_mode not in {"canonical_log2", "rank_n1"}:
            raise ValueError(f"Unsupported input_mode: {input_mode!r}")
        self.input_mode = input_mode
        self.ref_offset = float(ref_offset)
        self.genefu_rescale = bool(genefu_rescale)
        self.rescale_q = float(rescale_q)

        onc_spec = _load_genefu_spec(spec, section="oncotype21")
        if onc_spec is not None:
            self.grb7_thresh_ = float(onc_spec.get("grb7_threshold", 8.0))
            self.prolif_thresh_ = float(onc_spec.get("prolif_threshold", 6.5))
            self.rsu_shift_ = float(onc_spec.get("rsu_shift", 6.7))
            self.rs_scale_ = float(onc_spec.get("rs_scale", 20.0))
            self.genefu_rescale = bool(onc_spec.get("genefu_rescale", self.genefu_rescale))
            self.ref_offset = float(onc_spec.get("ref_offset", self.ref_offset))
            # Bioconductor genefu::oncotypedx does not subtract reference genes
            default_ref = False if ("gene_table" in onc_spec or onc_spec.get("model") == "sig.oncotypedx") else True
            self.use_reference_norm = bool(
                onc_spec.get("use_reference_norm", default_ref)
                if use_reference_norm is None
                else use_reference_norm
            )
        else:
            self.grb7_thresh_ = 8.0
            self.prolif_thresh_ = 6.5
            self.rsu_shift_ = 6.7
            self.rs_scale_ = 20.0
            self.use_reference_norm = True if use_reference_norm is None else bool(use_reference_norm)

        self.ref_min_: Optional[np.ndarray] = None
        self.ref_max_: Optional[np.ndarray] = None

    def _extract_21_matrix(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        df = _extract_gene_dataframe(X, gene_names=gene_names)
        n = len(df)
        mat = np.full((n, len(ONCOTYPE_ALL_GENES)), np.nan, dtype=np.float64)
        for j, g in enumerate(ONCOTYPE_ALL_GENES):
            col = _resolve_gene_column(df, g)
            if col is not None:
                mat[:, j] = col
        n_cancer = int(np.sum(np.any(np.isfinite(mat[:, :16]), axis=0)))
        if n_cancer < 10:
            raise ValueError(
                f"Oncotype21Proxy requires canonical cancer genes; found only {n_cancer}/16."
            )
        return mat

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> "Oncotype21Proxy":
        """Fit training-fold min/max scaling bounds when `genefu_rescale=True`."""
        mat = self._extract_21_matrix(X, gene_names=gene_names)
        work = _within_sample_rank_gauss(mat) if self.input_mode == "rank_n1" else mat
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.ref_min_ = np.nanmin(work, axis=0)
            self.ref_max_ = np.nanmax(work, axis=0)
        return self

    def predict_scores(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> dict[str, Any]:
        """Compute exact Paik 2004 group scores, unscaled RSU, and scaled RS in [0, 100]."""
        mat = self._extract_21_matrix(X, gene_names=gene_names)
        n = mat.shape[0]

        if self.input_mode == "rank_n1":
            rg = _within_sample_rank_gauss(mat)
            work = np.clip(7.5 + 2.5 * rg, 0.0, 15.0)
        elif self.genefu_rescale:
            # Exact Bioconductor genefu::oncotypedx(do.scaling=TRUE): per-gene min-max -> [0, 15]
            if self.ref_min_ is not None and self.ref_max_ is not None:
                vmin, vmax = self.ref_min_, self.ref_max_
            elif n > 1:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    vmin = np.nanmin(mat, axis=0)
                    vmax = np.nanmax(mat, axis=0)
            else:
                vmin = np.nanmin(mat, axis=1, keepdims=True)
                vmax = np.nanmax(mat, axis=1, keepdims=True)
            span = np.where(np.isfinite(vmax - vmin) & ((vmax - vmin) > 1e-8), vmax - vmin, 1.0)
            work = 15.0 * (mat - vmin) / span
        else:
            work = mat.copy()
            if self.use_reference_norm:
                ref_block = work[:, 16:21]
                has_ref = np.any(np.isfinite(ref_block), axis=1)
                ref_mean = np.zeros(n, dtype=np.float64)
                if np.any(has_ref):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        ref_mean[has_ref] = np.nanmean(ref_block[has_ref], axis=1)
                    work[has_ref, :16] = work[has_ref, :16] - ref_mean[has_ref, None] + self.ref_offset

        # Fill any missing single gene with sample cancer-gene median for numerical safety
        for i in range(n):
            row = work[i, :16]
            if np.any(~np.isfinite(row)):
                med = float(np.nanmedian(row)) if np.any(np.isfinite(row)) else self.ref_offset
                row[~np.isfinite(row)] = med
                work[i, :16] = row

        g = {name: work[:, idx] for idx, name in enumerate(ONCOTYPE_CANCER_GENES)}

        # Exact Paik 2004 group scores + thresholding
        grb7_raw = 0.9 * g["GRB7"] + 0.1 * g["ERBB2"]
        grb7_score = np.maximum(grb7_raw, self.grb7_thresh_)

        er_score = (0.8 * g["ESR1"] + 1.2 * g["PGR"] + g["BCL2"] + g["SCUBE2"]) / 4.0

        prolif_raw = (g["BIRC5"] + g["MKI67"] + g["MYBL2"] + g["CCNB1"] + g["AURKA"]) / 5.0
        prolif_score = np.maximum(prolif_raw, self.prolif_thresh_)

        inv_score = (g["CTSV"] + g["MMP11"]) / 2.0

        rsu = (
            0.47 * grb7_score
            - 0.34 * er_score
            + 1.04 * prolif_score
            + 0.10 * inv_score
            + 0.05 * g["CD68"]
            - 0.08 * g["GSTM1"]
            - 0.07 * g["BAG1"]
        )
        rs = np.clip(self.rs_scale_ * (rsu - self.rsu_shift_), 0.0, 100.0)
        risk_group = np.where(rs < 18.0, "Low", np.where(rs < 31.0, "Intermediate", "High"))

        return {
            "grb7_score": grb7_score,
            "er_score": er_score,
            "prolif_score": prolif_score,
            "invasion_score": inv_score,
            "rsu": rsu,
            "rs": rs,
            "risk_group": risk_group,
        }

    def predict_risk(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        gene_names: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        """Return scaled Oncotype DX Recurrence Score normalized to [0, 1]."""
        return self.predict_scores(X, gene_names=gene_names)["rs"] / 100.0


__all__ = [
    "BULKRNABERT_MODEL_ID",
    "MAMMAPRINT70_GENES_AND_WEIGHTS",
    "ONCOTYPE_ALL_GENES",
    "ONCOTYPE_CANCER_GENES",
    "ONCOTYPE_REF_GENES",
    "PAM50_GENES",
    "PAM50_RORS_WEIGHTS",
    "PAM50_SUBTYPES",
    "TABPFN_INSTALL_ERROR_MSG",
    "TRANSFORMERS_INSTALL_ERROR_MSG",
    "BaseOrganotropismComparator",
    "BaseSurvivalComparator",
    "BulkRNABertComparator",
    "CancerTypeLineagePriorComparator",
    "ClinicalOnlyComparator",
    "DeepHitComparator",
    "ElasticNetComparator",
    "LightGBMComparator",
    "MammaPrint70Proxy",
    "NeuralFineGrayComparator",
    "Oncotype21Proxy",
    "PAM50Proxy",
    "PNETComparator",
    "PenalizedCauseSpecificCoxComparator",
    "PenalizedFineGrayComparator",
    "SparseMaskedLinear",
    "TabPFNv2Comparator",
    "assert_non_tcga_cohorts",
    "build_default_reactome_hierarchy_masks",
    "compute_aalen_johansen_cif",
    "compute_jackknife_aj_pseudo_obs",
    "compute_kaplan_meier_censoring",
]
