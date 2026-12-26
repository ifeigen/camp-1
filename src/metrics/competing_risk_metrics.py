"""Audited pure-NumPy/SciPy competing-risk, calibration, IPCW UQ, DCA, and meta-analysis metrics.

Implements CaMP-1 Stage 5 Slice S5.5 (plan.md §2, §3.1, §4 S5.5, §6.4;
deep-research-result.md §3.1-§3.2) with ZERO R runtime dependency:
  - Reverse Kaplan-Meier censoring survival G(t) & G(t-) matching prodlim::prodlim(reverse=TRUE)
  - Exact Aalen-Johansen CIF F_k(t) & O(n log n) exact jackknife pseudo-observations
  - IPCW stability gate enforcing G(tau) >= 0.05 AND n_at_risk(tau) >= 20
  - Exact Graf (1999) / Schoop (2011) IPCW weights, Cause-Specific Brier Score & BSS
  - Exact Blanche (2013) time-dependent AUC Def (i) [AUC_1] & Def (ii) [AUC_2]
  - Exact Wolbers (2014) truncated competing-risk Uno C-index
  - Austin (2022) competing-risk calibration (cloglog pseudo-obs CITL/slope, RCS ICI, AJ ECE)
  - Binary calibration (logistic CITL/slope, spline/LOESS ICI, equal-mass ECE)
  - Gate V1 carry-forward IPCW AUROC_error & IPCW Risk-Coverage AURC (strictly w_i = 0 for censored <= tau)
  - Competing-risk & binary Decision Curve Analysis (Vickers 2016)
  - DerSimonian-Laird (1986) random-effects meta-analysis
  - Paired stratified bootstrap re-fitting G^(b) inside every draw
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
from scipy import optimize, special, stats

from src.contracts import (
    ECE_MIN_EVENTS_10BIN,
    IPCW_MIN_G_TAU,
    IPCW_MIN_N_AT_RISK,
)

ArrayLike = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Input validation & core helper utilities
# ---------------------------------------------------------------------------
def _as_1d_float(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr


def _as_1d_int(x: ArrayLike, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    return arr


def _validate_survival_inputs(
    times: ArrayLike,
    events: ArrayLike,
    risk_pred: Optional[ArrayLike] = None,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    t = _as_1d_float(times, "times")
    e = _as_1d_int(events, "events")
    if t.shape[0] != e.shape[0]:
        raise ValueError(f"times ({t.shape[0]}) and events ({e.shape[0]}) length mismatch")
    if t.shape[0] == 0:
        raise ValueError("times and events must be non-empty")
    if not np.all(np.isfinite(t)):
        raise ValueError("times contains non-finite values")
    p: Optional[np.ndarray] = None
    if risk_pred is not None:
        p = _as_1d_float(risk_pred, "risk_pred")
        if p.shape[0] != t.shape[0]:
            raise ValueError(f"risk_pred ({p.shape[0]}) and times ({t.shape[0]}) length mismatch")
    return t, e, p


def _weighted_roc_auc(
    scores: np.ndarray,
    y_binary: np.ndarray,
    weights: np.ndarray,
) -> float:
    """Exact O(n log n) weighted ROC-AUC with 0.5 tie credit."""
    mask = weights > 0.0
    if not np.any(mask):
        return float("nan")
    s = scores[mask]
    y = y_binary[mask]
    w = weights[mask]

    w_pos = np.where(y == 1, w, 0.0)
    w_neg = np.where(y == 0, w, 0.0)
    total_pos = float(np.sum(w_pos))
    total_neg = float(np.sum(w_neg))
    if total_pos <= 0.0 or total_neg <= 0.0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    wp_ord = w_pos[order]
    wn_ord = w_neg[order]

    # Group identical score values cleanly
    change = np.empty(s_ord.shape[0], dtype=bool)
    change[0] = True
    change[1:] = s_ord[1:] != s_ord[:-1]
    group_starts = np.flatnonzero(change)

    wp_grp = np.add.reduceat(wp_ord, group_starts)
    wn_grp = np.add.reduceat(wn_ord, group_starts)

    cum_neg_below = np.cumsum(wn_grp) - wn_grp
    num = float(np.sum(wp_grp * (cum_neg_below + 0.5 * wn_grp)))
    return num / (total_pos * total_neg)


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted quantile strictly over positive-weight observations."""
    mask = weights > 0.0
    if not np.any(mask):
        return float("nan")
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v, kind="mergesort")
    v_ord = v[order]
    w_ord = w[order]
    cum_w = np.cumsum(w_ord)
    total_w = float(cum_w[-1])
    if total_w <= 0.0:
        return float("nan")
    target = q * total_w
    idx = int(np.searchsorted(cum_w, target, side="left"))
    idx = min(idx, v_ord.shape[0] - 1)
    return float(v_ord[idx])


# ---------------------------------------------------------------------------
# 1. Censoring Survival Estimator: Kaplan-Meier G(t) & G(t-)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CensoringEstimator:
    """Reverse Kaplan-Meier censoring survival estimator G(t) and G(t-)."""

    unique_times: np.ndarray
    survival_right: np.ndarray  # G(t_j) right-continuous at unique_times
    survival_left: np.ndarray   # G(t_j-) left-continuous at unique_times
    n_at_risk: np.ndarray
    n_censored: np.ndarray
    tie_mode: str = "prodlim"

    def eval_right(self, t: Union[float, ArrayLike]) -> Union[float, np.ndarray]:
        """Evaluate right-continuous G(t) = P(C > t)."""
        is_scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if self.unique_times.size == 0:
            out = np.ones_like(t_arr, dtype=np.float64)
        else:
            idx = np.searchsorted(self.unique_times, t_arr, side="right") - 1
            out = np.where(idx < 0, 1.0, self.survival_right[np.maximum(idx, 0)])
        return float(out[0]) if is_scalar else out

    def eval_left(self, t: Union[float, ArrayLike]) -> Union[float, np.ndarray]:
        """Evaluate left-continuous G(t-) = P(C >= t)."""
        is_scalar = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if self.unique_times.size == 0:
            out = np.ones_like(t_arr, dtype=np.float64)
        else:
            idx = np.searchsorted(self.unique_times, t_arr, side="left") - 1
            out = np.where(idx < 0, 1.0, self.survival_right[np.maximum(idx, 0)])
        return float(out[0]) if is_scalar else out


def kaplan_meier_censoring(
    times: ArrayLike,
    events: ArrayLike,
    tie_mode: str = "prodlim",
) -> CensoringEstimator:
    """Kaplan-Meier estimator of censoring survival G(t) = P(C > t).

    Parameters
    ----------
    times : array-like of float
        Observed follow-up / event times.
    events : array-like of int
        Event indicators (`0` = right-censored, `> 0` = failure of any cause).
    tie_mode : {"prodlim", "standard"}, default "prodlim"
        Tie handling when events (`E > 0`) and censorings (`E == 0`) occur at
        the exact same time `t_j`:
        - `"prodlim"`: matches R `prodlim::prodlim(..., reverse=TRUE)` (used by
          `riskRegression::Score`, `timeROC::timeROC`, and `pec::cindex`), where
          failures precede censorings at tied times so risk set for censoring is
          `Y_c(t_j) = #{T_i >= t_j} - #{T_i == t_j, E_i > 0}`.
        - `"standard"`: matches `survival::survfit(Surv(time, event == 0) ~ 1)`
          where `Y_c(t_j) = #{T_i >= t_j}`.
    """
    t, e, _ = _validate_survival_inputs(times, events)
    if tie_mode not in ("prodlim", "standard"):
        raise ValueError(f"Unsupported tie_mode={tie_mode!r}; expected 'prodlim' or 'standard'")

    order = np.argsort(t, kind="mergesort")
    t_ord = t[order]
    e_ord = e[order]
    n = t_ord.shape[0]

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = t_ord[1:] != t_ord[:-1]
    starts = np.flatnonzero(change)

    u_times = t_ord[starts]
    is_cens = (e_ord == 0).astype(np.int64)
    is_ev = (e_ord > 0).astype(np.int64)

    d_cens = np.add.reduceat(is_cens, starts)
    d_ev = np.add.reduceat(is_ev, starts)
    y_total = n - starts

    if tie_mode == "prodlim":
        y_cens = y_total - d_ev
    else:
        y_cens = y_total

    # Only keep times where censoring actually occurs (step locations of G)
    cens_mask = d_cens > 0
    if not np.any(cens_mask):
        return CensoringEstimator(
            unique_times=np.array([], dtype=np.float64),
            survival_right=np.array([], dtype=np.float64),
            survival_left=np.array([], dtype=np.float64),
            n_at_risk=np.array([], dtype=np.int64),
            n_censored=np.array([], dtype=np.int64),
            tie_mode=tie_mode,
        )

    c_times = u_times[cens_mask]
    c_d = d_cens[cens_mask]
    c_y = y_cens[cens_mask]

    with np.errstate(divide="ignore", invalid="ignore"):
        factors = np.where(c_y > 0, 1.0 - c_d / c_y, 0.0)
    factors = np.clip(factors, 0.0, 1.0)

    surv_right = np.cumprod(factors)
    surv_left = np.empty_like(surv_right)
    surv_left[0] = 1.0
    if surv_right.size > 1:
        surv_left[1:] = surv_right[:-1]

    return CensoringEstimator(
        unique_times=c_times,
        survival_right=surv_right,
        survival_left=surv_left,
        n_at_risk=c_y,
        n_censored=c_d,
        tie_mode=tie_mode,
    )


# ---------------------------------------------------------------------------
# 2. Aalen-Johansen CIF & Exact Jackknife Pseudo-Observations
# ---------------------------------------------------------------------------
def aalen_johansen_cif(
    times: ArrayLike,
    events: ArrayLike,
    cause: int = 1,
    eval_times: Optional[Union[float, ArrayLike]] = None,
) -> Union[dict[str, np.ndarray], float, np.ndarray]:
    """Exact Aalen-Johansen Cumulative Incidence Function (CIF) for `cause`.

    Matches `prodlim::prodlim(Hist(time, event) ~ 1)` to machine precision.
    """
    t, e, _ = _validate_survival_inputs(times, events)
    order = np.argsort(t, kind="mergesort")
    t_ord = t[order]
    e_ord = e[order]
    n = t_ord.shape[0]

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = t_ord[1:] != t_ord[:-1]
    starts = np.flatnonzero(change)

    u_times = t_ord[starts]
    d_all = np.add.reduceat((e_ord > 0).astype(np.int64), starts)
    d_cause = np.add.reduceat((e_ord == cause).astype(np.int64), starts)
    y_risk = (n - starts).astype(np.float64)

    ev_mask = d_all > 0
    ev_times = u_times[ev_mask]
    ev_d_all = d_all[ev_mask].astype(np.float64)
    ev_d_cause = d_cause[ev_mask].astype(np.float64)
    ev_y = y_risk[ev_mask]

    if ev_times.size == 0:
        cif_vals = np.array([], dtype=np.float64)
        surv_vals = np.array([], dtype=np.float64)
    else:
        factors = 1.0 - ev_d_all / ev_y
        surv_vals = np.cumprod(factors)
        surv_prev = np.empty_like(surv_vals)
        surv_prev[0] = 1.0
        if surv_vals.size > 1:
            surv_prev[1:] = surv_vals[:-1]
        cif_inc = surv_prev * (ev_d_cause / ev_y)
        cif_vals = np.cumsum(cif_inc)

    if eval_times is None:
        return {
            "times": ev_times,
            "cif": cif_vals,
            "survival": surv_vals,
        }

    is_scalar = np.ndim(eval_times) == 0
    et = np.atleast_1d(np.asarray(eval_times, dtype=np.float64))
    if ev_times.size == 0:
        out = np.zeros_like(et, dtype=np.float64)
    else:
        idx = np.searchsorted(ev_times, et, side="right") - 1
        out = np.where(idx < 0, 0.0, cif_vals[np.maximum(idx, 0)])
    return float(out[0]) if is_scalar else out


def compute_aj_pseudo_observations(
    times: ArrayLike,
    events: ArrayLike,
    tau: float,
    cause: int = 1,
) -> np.ndarray:
    """Exact jackknife Aalen-Johansen pseudo-observations at horizon `tau`.

    Computes `theta_i(tau) = n * F_k(tau) - (n - 1) * F_k^{(-i)}(tau)` in
    O(n log n) exact algebraic time with zero approximation.
    """
    t, e, _ = _validate_survival_inputs(times, events)
    n = t.shape[0]
    if n < 2:
        raise ValueError("At least 2 observations are required for jackknife pseudo-observations")

    # Full-sample AJ quantities at unique event times <= tau
    order = np.argsort(t, kind="mergesort")
    t_ord = t[order]
    e_ord = e[order]

    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = t_ord[1:] != t_ord[:-1]
    starts = np.flatnonzero(change)

    u_times = t_ord[starts]
    d_all_u = np.add.reduceat((e_ord > 0).astype(np.int64), starts)
    d_k_u = np.add.reduceat((e_ord == cause).astype(np.int64), starts)
    y_u = n - starts

    ev_mask = (d_all_u > 0) & (u_times <= tau)
    ev_t = u_times[ev_mask]
    m = ev_t.shape[0]

    if m == 0:
        return np.zeros(n, dtype=np.float64)

    d_all = d_all_u[ev_mask].astype(np.float64)
    d_k = d_k_u[ev_mask].astype(np.float64)
    y = y_u[ev_mask].astype(np.float64)

    # Full-sample prefix arrays (1-indexed via leading sentinel at index 0)
    surv = np.empty(m + 1, dtype=np.float64)
    cif = np.empty(m + 1, dtype=np.float64)
    surv[0] = 1.0
    cif[0] = 0.0
    for j in range(m):
        cif[j + 1] = cif[j] + surv[j] * (d_k[j] / y[j])
        surv[j + 1] = surv[j] * (1.0 - d_all[j] / y[j])

    f_full = cif[m]

    # Prefix arrays when risk set is reduced by 1 (y - 1) and events unchanged
    surv_m1 = np.empty(m + 1, dtype=np.float64)
    cif_m1 = np.empty(m + 1, dtype=np.float64)
    surv_m1[0] = 1.0
    cif_m1[0] = 0.0
    for j in range(m):
        ym1 = y[j] - 1.0
        if ym1 > 0.0:
            cif_m1[j + 1] = cif_m1[j] + surv_m1[j] * (d_k[j] / ym1)
            surv_m1[j + 1] = surv_m1[j] * (1.0 - d_all[j] / ym1)
        else:
            cif_m1[j + 1] = cif_m1[j]
            surv_m1[j + 1] = 0.0

    # Precompute exact suffix CIF per unit survival entering step j+1:
    # suffix_unit[r] = sum_{j=r}^{m-1} (surv[j] / surv[r]) * (d_k[j] / y[j])
    # Computed backwards so it remains valid even if surv[m] == 0!
    suffix_unit = np.zeros(m + 1, dtype=np.float64)
    for j in range(m - 1, -1, -1):
        factor_j = 1.0 - d_all[j] / y[j]
        suffix_unit[j] = (d_k[j] / y[j]) + factor_j * suffix_unit[j + 1]

    f_loo = np.empty(n, dtype=np.float64)

    # Locate each observation relative to ev_t[0..m-1]
    pos = np.searchsorted(ev_t, t, side="left")
    at_ev = (pos < m) & (ev_t[np.minimum(pos, m - 1)] == t)

    # Case 1: t_i does NOT coincide with any event time <= tau
    # Observation i was in risk set for ev_t[0..pos-1] and not in ev_t[pos..m-1]
    not_at = ~at_ev
    if np.any(not_at):
        r = pos[not_at]
        f_loo[not_at] = cif_m1[r] + surv_m1[r] * suffix_unit[r]

    # Case 2: t_i == ev_t[r] for some r in 0..m-1
    if np.any(at_ev):
        idx_at = np.flatnonzero(at_ev)
        r = pos[idx_at]
        e_at = e[idx_at]
        ym1 = y[r] - 1.0
        d_all_loo = d_all[r] - (e_at > 0).astype(np.float64)
        d_k_loo = d_k[r] - (e_at == cause).astype(np.float64)

        s_prev = surv_m1[r]
        c_prev = cif_m1[r]
        with np.errstate(divide="ignore", invalid="ignore"):
            step_cif = np.where(ym1 > 0.0, s_prev * (d_k_loo / ym1), 0.0)
            s_after = np.where(ym1 > 0.0, s_prev * (1.0 - d_all_loo / ym1), 0.0)
        f_loo[idx_at] = c_prev + step_cif + s_after * suffix_unit[r + 1]

    return n * f_full - (n - 1) * f_loo


# ---------------------------------------------------------------------------
# 3. IPCW Stability Gate & Exact Graf (1999) / Schoop (2011) IPCW Weights
# ---------------------------------------------------------------------------
def check_ipcw_stability(
    times: ArrayLike,
    events: ArrayLike,
    tau: float,
    min_g_tau: float = IPCW_MIN_G_TAU,
    min_n_at_risk: int = IPCW_MIN_N_AT_RISK,
) -> dict[str, Any]:
    """Enforce plan.md §6.4 IPCW horizon gate: G(tau) >= 0.05 AND n_at_risk(tau) >= 20."""
    t, e, _ = _validate_survival_inputs(times, events)
    g_est = kaplan_meier_censoring(t, e)
    g_tau = float(g_est.eval_right(tau))
    n_at_risk = int(np.sum(t >= tau))

    reasons: list[str] = []
    if g_tau < min_g_tau:
        reasons.append(f"G(tau)={g_tau:.4f} < {min_g_tau}")
    if n_at_risk < min_n_at_risk:
        reasons.append(f"n_at_risk(tau)={n_at_risk} < {min_n_at_risk}")

    return {
        "stable": len(reasons) == 0,
        "g_tau": g_tau,
        "n_at_risk": n_at_risk,
        "min_g_tau": float(min_g_tau),
        "min_n_at_risk": int(min_n_at_risk),
        "reason": "; ".join(reasons) if reasons else None,
    }


def graf_ipcw_weights(
    times: ArrayLike,
    events: ArrayLike,
    tau: float,
    censoring_est: Optional[CensoringEstimator] = None,
) -> np.ndarray:
    """Exact Graf (1999) / Schoop (2011) IPCW weights at horizon `tau`.

    - `w_i = 1 / G(T_i-)` if `T_i <= tau` and `E_i > 0` (either cause 1 or competing cause)
    - `w_i = 1 / G(tau)`  if `T_i > tau`
    - `w_i = 0.0` STRICTLY if `T_i <= tau` and `E_i == 0` (right-censored before or at `tau`)
    """
    t, e, _ = _validate_survival_inputs(times, events)
    g_est = censoring_est if censoring_est is not None else kaplan_meier_censoring(t, e)

    weights = np.zeros(t.shape[0], dtype=np.float64)

    # Resolved events (cause 1 OR any competing cause) at or before tau
    ev_mask = (t <= tau) & (e > 0)
    if np.any(ev_mask):
        g_left = np.asarray(g_est.eval_left(t[ev_mask]), dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            weights[ev_mask] = np.where(g_left > 0.0, 1.0 / g_left, 0.0)

    # Event-free survivors strictly beyond tau
    surv_mask = t > tau
    if np.any(surv_mask):
        g_tau = float(g_est.eval_right(tau))
        if g_tau > 0.0:
            weights[surv_mask] = 1.0 / g_tau

    # Censored at or before tau remain STRICTLY 0.0
    return weights


# ---------------------------------------------------------------------------
# 4. IPCW Brier Score & IPCW Brier Skill Score (IPA)
# ---------------------------------------------------------------------------
def ipcw_brier_score(
    times: ArrayLike,
    events: ArrayLike,
    risk_pred: ArrayLike,
    tau: float,
    cause: int = 1,
    enforce_stability: bool = True,
) -> float:
    """Cause-specific Graf/Schoop IPCW Brier score matching `riskRegression::Score`."""
    t, e, p = _validate_survival_inputs(times, events, risk_pred)
    assert p is not None
    if enforce_stability:
        stab = check_ipcw_stability(t, e, tau)
        if not stab["stable"]:
            return float("nan")

    w = graf_ipcw_weights(t, e, tau)
    y = ((t <= tau) & (e == cause)).astype(np.float64)
    return float(np.mean(w * np.square(y - p)))


def ipcw_brier_skill_score(
    times: ArrayLike,
    events: ArrayLike,
    risk_pred: ArrayLike,
    tau: float,
    cause: int = 1,
    enforce_stability: bool = True,
) -> float:
    """Cause-specific IPCW Brier Skill Score (IPA) vs Aalen-Johansen marginal null.

    Matches `riskRegression::Score(..., summary='ipa')` (`1 - BS / BS_null`).
    """
    t, e, p = _validate_survival_inputs(times, events, risk_pred)
    assert p is not None
    if enforce_stability:
        stab = check_ipcw_stability(t, e, tau)
        if not stab["stable"]:
            return float("nan")

    w = graf_ipcw_weights(t, e, tau)
    y = ((t <= tau) & (e == cause)).astype(np.float64)

    bs_model = float(np.mean(w * np.square(y - p)))
    f_null = float(aalen_johansen_cif(t, e, cause=cause, eval_times=tau))
    bs_null = float(np.mean(w * np.square(y - f_null)))
    if bs_null <= 0.0:
        return float("nan")
    return 1.0 - bs_model / bs_null


# ---------------------------------------------------------------------------
# 5. Blanche (2013) Time-Dependent AUC: Def (i) [AUC_1] & Def (ii) [AUC_2]
# ---------------------------------------------------------------------------
def blanche_time_dependent_auc(
    times: ArrayLike,
    events: ArrayLike,
    risk_pred: ArrayLike,
    tau: float,
    cause: int = 1,
    definition: str = "i",
    enforce_stability: bool = True,
) -> float:
    """Blanche et al. (2013) competing-risk time-dependent ROC-AUC.

    Matches `riskRegression::Score` AUC and `timeROC::timeROC` to machine precision:
    - Definition (i) [`"i"` / `"1"`]:
        Cases    = {T_i <= tau, E_i == cause} with weight 1 / G(T_i-)
        Controls = {T_j > tau} (weight 1 / G(tau)) UNION
                   {T_j <= tau, E_j > 0, E_j != cause} (weight 1 / G(T_j-))
        (Matches `riskRegression::Score` AUC and `timeROC::timeROC(...)$AUC_2`.)
    - Definition (ii) [`"ii"` / `"2"`]:
        Cases    = {T_i <= tau, E_i == cause} with weight 1 / G(T_i-)
        Controls = {T_j > tau} ONLY (weight 1 / G(tau))
        (Matches `timeROC::timeROC(...)$AUC_1`.)
    """
    t, e, p = _validate_survival_inputs(times, events, risk_pred)
    assert p is not None
    defn = definition.strip().lower()
    if defn in ("i", "1", "def_i"):
        include_competing_controls = True
    elif defn in ("ii", "2", "def_ii"):
        include_competing_controls = False
    else:
        raise ValueError(f"Unsupported definition={definition!r}; expected 'i' or 'ii'")

    if enforce_stability:
        stab = check_ipcw_stability(t, e, tau)
        if not stab["stable"]:
            return float("nan")

    w_all = graf_ipcw_weights(t, e, tau)
    cases = (t <= tau) & (e == cause)
    if include_competing_controls:
        controls = (t > tau) | ((t <= tau) & (e > 0) & (e != cause))
    else:
        controls = t > tau

    involved = cases | controls
    if not np.any(cases) or not np.any(controls):
        return float("nan")

    y_bin = cases[involved].astype(np.int64)
    return _weighted_roc_auc(p[involved], y_bin, w_all[involved])


# ---------------------------------------------------------------------------
# 6. Wolbers (2014) Truncated Competing-Risk Uno C-index
# ---------------------------------------------------------------------------
def wolbers_truncated_c_index(
    times: ArrayLike,
    events: ArrayLike,
    risk_pred: ArrayLike,
    tau: float,
    cause: int = 1,
    enforce_stability: bool = True,
) -> float:
    """Wolbers et al. (2014) truncated competing-risk IPCW concordance index.

    Comparable pairs `(i, j)` for cause `k` truncated at `tau`:
      - Patient `i` experiences cause `k` by `tau`: `T_i <= tau` and `E_i == k`.
      - Type A control `j`: `T_j > T_i` (still event-free past `T_i`),
        pair weight `w_ij = 1 / (G(T_i-) * G(T_i))`.
      - Type B control `j`: `T_j <= T_i` and `E_j > 0, E_j != k` (competing event
        before or at `T_i`, so cause-`k` time is +inf),
        pair weight `w_ij = 1 / (G(T_i-) * G(T_j-))`.

    Matches `pec::cindex(..., cause=cause, eval.times=tau, cens.model='marginal')`.
    """
    t, e, p = _validate_survival_inputs(times, events, risk_pred)
    assert p is not None
    if enforce_stability:
        stab = check_ipcw_stability(t, e, tau)
        if not stab["stable"]:
            return float("nan")

    g_est = kaplan_meier_censoring(t, e)
    g_left = np.asarray(g_est.eval_left(t), dtype=np.float64)
    g_right = np.asarray(g_est.eval_right(t), dtype=np.float64)

    case_idx = np.flatnonzero((t <= tau) & (e == cause))
    if case_idx.size == 0:
        return float("nan")

    comp_mask_all = (e > 0) & (e != cause)
    num = 0.0
    den = 0.0

    for i in case_idx:
        ti = t[i]
        pi = p[i]
        gi_left = g_left[i]
        gi_right = g_right[i]
        if gi_left <= 0.0:
            continue

        # Type A controls: T_j > T_i, plus censorings tied at T_j == T_i
        # (under standard survival tie-breaking, events precede censorings at T_i)
        if gi_right > 0.0:
            type_a = (t > ti) | ((t == ti) & (e == 0))
            if np.any(type_a):
                pj = p[type_a]
                w_a = 1.0 / (gi_left * gi_right)
                conc_a = np.sum((pi > pj).astype(np.float64) + 0.5 * (pi == pj).astype(np.float64))
                n_a = float(pj.size)
                num += w_a * float(conc_a)
                den += w_a * n_a

        # Type B controls: competing event at T_j <= T_i
        type_b = comp_mask_all & (t <= ti)
        if np.any(type_b):
            gj_left = g_left[type_b]
            valid_b = gj_left > 0.0
            if np.any(valid_b):
                pj = p[type_b][valid_b]
                w_b = 1.0 / (gi_left * gj_left[valid_b])
                conc_b = (pi > pj).astype(np.float64) + 0.5 * (pi == pj).astype(np.float64)
                num += float(np.sum(w_b * conc_b))
                den += float(np.sum(w_b))

    if den <= 0.0:
        return float("nan")
    return num / den


# ---------------------------------------------------------------------------
# 7. Austin (2022) Competing-Risk Calibration & Binary Calibration
# ---------------------------------------------------------------------------
def _natural_cubic_spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Harrell restricted cubic spline (RCS) basis matrix with intercept."""
    k = knots.size
    n = x.size
    if k < 3:
        return np.column_stack([np.ones(n, dtype=np.float64), x])

    t_last = knots[-1]
    t_prev = knots[-2]
    denom = t_last - t_prev
    if denom <= 1e-12:
        return np.column_stack([np.ones(n, dtype=np.float64), x])

    scale = (t_last - knots[0]) ** 2
    if scale <= 1e-12:
        return np.column_stack([np.ones(n, dtype=np.float64), x])

    cols = [np.ones(n, dtype=np.float64), x]
    pos_prev = np.maximum(x - t_prev, 0.0) ** 3
    pos_last = np.maximum(x - t_last, 0.0) ** 3
    for j in range(k - 2):
        tk = knots[j]
        term = (
            np.maximum(x - tk, 0.0) ** 3
            - pos_prev * ((t_last - tk) / denom)
            + pos_last * ((t_prev - tk) / denom)
        ) / scale
        cols.append(term)
    return np.column_stack(cols)


def _cloglog(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_clip = np.clip(p, eps, 1.0 - eps)
    return np.log(-np.log(1.0 - p_clip))


def _inv_cloglog(eta: np.ndarray) -> np.ndarray:
    eta_clip = np.clip(eta, -30.0, 4.0)
    return -np.expm1(-np.exp(eta_clip))


def _fit_cloglog_gee(X: np.ndarray, theta: np.ndarray, offset: Optional[np.ndarray] = None, l2: float = 1e-8) -> np.ndarray:
    """Identity-variance cloglog GEE/nonlinear least squares for pseudo-observations.

    Robust even when jackknife pseudo-observations fall slightly outside [0, 1].
    """
    off = np.zeros_like(theta) if offset is None else offset
    p_dim = X.shape[1]

    def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(X @ params + off, -25.0, 3.5)
        exp_eta = np.exp(eta)
        exp_neg_exp = np.exp(-exp_eta)
        mu = 1.0 - exp_neg_exp
        resid = mu - theta
        # d(mu)/d(eta) = exp(eta) * exp(-exp(eta))
        dmu_deta = exp_eta * exp_neg_exp
        loss = 0.5 * float(np.sum(resid * resid)) + 0.5 * l2 * float(np.sum(params * params))
        grad = X.T @ (resid * dmu_deta) + l2 * params
        return loss, grad

    init = np.zeros(p_dim, dtype=np.float64)
    if p_dim == 2 and offset is None:
        init[1] = 1.0
    res = optimize.minimize(
        loss_and_grad,
        init,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 500},
    )
    return res.x


def austin_competing_risk_calibration(
    times: ArrayLike,
    events: ArrayLike,
    risk_pred: ArrayLike,
    tau: float,
    cause: int = 1,
) -> dict[str, Any]:
    """Austin et al. (2022) competing-risk calibration suite at horizon `tau`.

    Computes:
      - Jackknife Aalen-Johansen pseudo-observations `theta_i(tau)`
      - `cloglog` GLM Calibration-in-the-Large (`citl`, alpha_tau with slope=1)
      - `cloglog` GLM Calibration Slope (`slope`, beta_tau) and `intercept`
      - Restricted Cubic Spline (RCS) Integrated Calibration Index (`ici`), `e50`, `e90`
      - Equal-mass quantile Aalen-Johansen `ece` (10 bins if N_events >= 50, else 5 bins)
    """
    t, e, p = _validate_survival_inputs(times, events, risk_pred)
    assert p is not None
    n = t.shape[0]
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    eta = _cloglog(p_clip)
    theta = compute_aj_pseudo_observations(t, e, tau=tau, cause=cause)

    # 1. CITL (slope fixed at 1.0)
    citl_params = _fit_cloglog_gee(np.ones((n, 1), dtype=np.float64), theta, offset=eta, l2=1e-10)
    citl = float(citl_params[0])

    # 2. Calibration slope & intercept
    if float(np.std(eta)) < 1e-12:
        intercept = citl
        slope = float("nan")
    else:
        X_lin = np.column_stack([np.ones(n, dtype=np.float64), eta])
        lin_params = _fit_cloglog_gee(X_lin, theta, l2=1e-10)
        intercept = float(lin_params[0])
        slope = float(lin_params[1])

    # 3. RCS graphical calibration curve -> ICI, E50, E90
    knots = np.unique(np.quantile(eta, [0.10, 0.50, 0.90]))
    if knots.size >= 3 and float(np.std(eta)) >= 1e-12:
        X_rcs = _natural_cubic_spline_basis(eta, knots)
        rcs_params = _fit_cloglog_gee(X_rcs, theta, l2=1e-6)
        obs_smooth = _inv_cloglog(X_rcs @ rcs_params)
    else:
        obs_smooth = np.full(n, float(np.clip(np.mean(theta), 0.0, 1.0)), dtype=np.float64)

    abs_err = np.abs(obs_smooth - p_clip)
    ici = float(np.mean(abs_err))
    e50 = float(np.median(abs_err))
    e90 = float(np.quantile(abs_err, 0.90))

    # 4. Equal-mass quantile Aalen-Johansen ECE (10 bins if N_events >= 50 else 5)
    n_events = int(np.sum((t <= tau) & (e == cause)))
    n_bins = 10 if n_events >= ECE_MIN_EVENTS_10BIN else 5
    n_bins = max(1, min(n_bins, n))

    order = np.argsort(p, kind="mergesort")
    bin_indices = np.array_split(order, n_bins)
    bin_obs: list[float] = []
    bin_pred: list[float] = []
    ece = 0.0
    for b_idx in bin_indices:
        if b_idx.size == 0:
            continue
        obs_b = float(aalen_johansen_cif(t[b_idx], e[b_idx], cause=cause, eval_times=tau))
        pred_b = float(np.mean(p[b_idx]))
        bin_obs.append(obs_b)
        bin_pred.append(pred_b)
        ece += (b_idx.size / n) * abs(obs_b - pred_b)

    return {
        "citl": citl,
        "slope": slope,
        "intercept": intercept,
        "ici": ici,
        "e50": e50,
        "e90": e90,
        "ece": float(ece),
        "n_bins": int(n_bins),
        "n_events": n_events,
        "bin_observed": np.asarray(bin_obs, dtype=np.float64),
        "bin_predicted": np.asarray(bin_pred, dtype=np.float64),
    }


def _fit_logistic_mle(
    X: np.ndarray,
    y: np.ndarray,
    offset: Optional[np.ndarray] = None,
    l2: float = 1e-8,
) -> np.ndarray:
    """Exact L2-stabilized logistic regression MLE via BFGS."""
    off = np.zeros_like(y) if offset is None else offset
    p_dim = X.shape[1]

    def nll_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        z = X @ params + off
        # Numerically stable binary cross-entropy: log(1 + exp(z)) - y * z
        nll = float(np.sum(np.logaddexp(0.0, z) - y * z)) + 0.5 * l2 * float(np.sum(params * params))
        prob = special.expit(z)
        grad = X.T @ (prob - y) + l2 * params
        return nll, grad

    init = np.zeros(p_dim, dtype=np.float64)
    if p_dim == 2 and offset is None:
        init[1] = 1.0
    res = optimize.minimize(
        nll_and_grad,
        init,
        jac=True,
        method="BFGS",
        options={"gtol": 1e-9, "maxiter": 500},
    )
    return res.x


def binary_calibration_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Binary organotropism calibration (Head 3): logistic CITL, slope, RCS ICI, equal-mass ECE."""
    y = _as_1d_float(y_true, "y_true")
    p = _as_1d_float(y_prob, "y_prob")
    if y.shape[0] != p.shape[0] or y.shape[0] == 0:
        raise ValueError("y_true and y_prob must be non-empty and equal length")
    n = y.shape[0]
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    logit_p = special.logit(p_clip)

    # 1. Logistic CITL (slope fixed at 1.0)
    citl_params = _fit_logistic_mle(np.ones((n, 1), dtype=np.float64), y, offset=logit_p, l2=1e-10)
    citl = float(citl_params[0])

    # 2. Logistic slope & intercept
    if float(np.std(logit_p)) < 1e-12:
        intercept = citl
        slope = float("nan")
    else:
        X_lin = np.column_stack([np.ones(n, dtype=np.float64), logit_p])
        lin_params = _fit_logistic_mle(X_lin, y, l2=1e-10)
        intercept = float(lin_params[0])
        slope = float(lin_params[1])

    # 3. RCS logistic smooth curve -> ICI, E50, E90
    knots = np.unique(np.quantile(logit_p, [0.10, 0.50, 0.90]))
    if knots.size >= 3 and float(np.std(logit_p)) >= 1e-12:
        X_rcs = _natural_cubic_spline_basis(logit_p, knots)
        rcs_params = _fit_logistic_mle(X_rcs, y, l2=1e-4)
        obs_smooth = special.expit(X_rcs @ rcs_params)
    else:
        obs_smooth = np.full(n, float(np.mean(y)), dtype=np.float64)

    abs_err = np.abs(obs_smooth - p_clip)
    ici = float(np.mean(abs_err))
    e50 = float(np.median(abs_err))
    e90 = float(np.quantile(abs_err, 0.90))

    # 4. Equal-mass quantile ECE
    eff_bins = max(1, min(int(n_bins), n))
    order = np.argsort(p, kind="mergesort")
    bin_indices = np.array_split(order, eff_bins)
    bin_obs: list[float] = []
    bin_pred: list[float] = []
    ece = 0.0
    for b_idx in bin_indices:
        if b_idx.size == 0:
            continue
        obs_b = float(np.mean(y[b_idx]))
        pred_b = float(np.mean(p[b_idx]))
        bin_obs.append(obs_b)
        bin_pred.append(pred_b)
        ece += (b_idx.size / n) * abs(obs_b - pred_b)

    return {
        "citl": citl,
        "slope": slope,
        "intercept": intercept,
        "ici": ici,
        "e50": e50,
        "e90": e90,
        "ece": float(ece),
        "n_bins": int(eff_bins),
        "bin_observed": np.asarray(bin_obs, dtype=np.float64),
        "bin_predicted": np.asarray(bin_pred, dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# 8. GATE V1 CARRY-FORWARD: IPCW AUROC_error & Risk-Coverage AURC
# ---------------------------------------------------------------------------
def ipcw_auroc_error_and_aurc(
    times: ArrayLike,
    events: ArrayLike,
    risk_pred: ArrayLike,
    uncertainty: ArrayLike,
    tau: float,
    cause: int = 1,
    max_abstention: float = 0.50,
    n_grid: int = 51,
    enforce_stability: bool = True,
) -> dict[str, Any]:
    """Gate V1 Carry-Forward: Graf-IPCW error discrimination (AUROC_error) & Risk-Coverage AURC.

    HARD INVARIANT:
      Patients right-censored at or before `tau` (`T_i <= tau` and `E_i == 0`)
      receive `w_i(tau) = 0.0` STRICTLY and are filtered out before reading
      `risk_pred` or `uncertainty`, guaranteeing ZERO contribution to
      `q_75`, `auroc_error`, and `aurc` under arbitrary perturbation!
    """
    t, e, p = _validate_survival_inputs(times, events, risk_pred)
    assert p is not None
    u = _as_1d_float(uncertainty, "uncertainty")
    if u.shape[0] != t.shape[0]:
        raise ValueError(f"uncertainty ({u.shape[0]}) and times ({t.shape[0]}) length mismatch")
    if not (0.0 < max_abstention < 1.0):
        raise ValueError(f"max_abstention must be in (0, 1), got {max_abstention}")

    stab = check_ipcw_stability(t, e, tau)
    if enforce_stability and not stab["stable"]:
        return {
            "stable": False,
            "q_75": float("nan"),
            "auroc_error": float("nan"),
            "aurc": float("nan"),
            "aurc_random": float("nan"),
            "excess_aurc": float("nan"),
            "aurc_beats_random": False,
            "coverage_grid": np.array([], dtype=np.float64),
            "selective_risk_grid": np.array([], dtype=np.float64),
            "n_resolved": 0,
            "n_censored_zero_weight": int(np.sum((t <= tau) & (e == 0))),
            "stability": stab,
        }

    w = graf_ipcw_weights(t, e, tau)
    # Explicitly assert zero weight on all unresolved censored patients (T <= tau, E == 0)
    cens_unresolved = (t <= tau) & (e == 0)
    w = np.where(cens_unresolved, 0.0, w)

    # Filter strictly to positive-weight resolved observations so censored patients
    # NEVER touch quantile thresholds, ROC ranking, or coverage sorting.
    active = w > 0.0
    n_resolved = int(np.sum(active))
    n_cens_zero = int(np.sum(~active))

    if n_resolved < 2:
        return {
            "stable": bool(stab["stable"]),
            "q_75": float("nan"),
            "auroc_error": float("nan"),
            "aurc": float("nan"),
            "aurc_random": float("nan"),
            "excess_aurc": float("nan"),
            "aurc_beats_random": False,
            "coverage_grid": np.array([], dtype=np.float64),
            "selective_risk_grid": np.array([], dtype=np.float64),
            "n_resolved": n_resolved,
            "n_censored_zero_weight": n_cens_zero,
            "stability": stab,
        }

    w_a = w[active]
    t_a = t[active]
    e_a = e[active]
    p_a = p[active]
    u_a = u[active]

    y_a = ((t_a <= tau) & (e_a == cause)).astype(np.float64)
    r_a = np.abs(y_a - p_a)
    r2_a = np.square(r_a)

    # 1. Graf IPCW-weighted top-quartile residual threshold q_{0.75, IPCW}
    q_75 = _weighted_quantile(r_a, w_a, 0.75)
    y_err = (r_a > q_75).astype(np.int64)

    # 2. Graf IPCW-weighted AUROC_error(u_i, Y_err_i, w_i)
    auroc_error = _weighted_roc_auc(u_a, y_err, w_a)

    # 3. IPCW Risk-Coverage AURC across [1 - max_abstention, 1.0] (0 to 50% abstention)
    # Sort active (resolved) patients by ascending uncertainty (lowest uncertainty retained first).
    # Average tied uncertainties cleanly by grouping equal u values so tie ordering is deterministic.
    order = np.argsort(u_a, kind="mergesort")
    u_ord = u_a[order]
    w_ord = w_a[order]
    wr2_ord = w_ord * r2_a[order]

    change = np.empty(u_ord.shape[0], dtype=bool)
    change[0] = True
    change[1:] = u_ord[1:] != u_ord[:-1]
    starts = np.flatnonzero(change)

    w_grp = np.add.reduceat(w_ord, starts)
    wr2_grp = np.add.reduceat(wr2_ord, starts)

    total_w = float(np.sum(w_grp))
    cum_cov = np.cumsum(w_grp) / total_w
    cum_risk = np.cumsum(wr2_grp) / np.cumsum(w_grp)

    c_min = 1.0 - float(max_abstention)
    cov_grid = np.linspace(c_min, 1.0, int(n_grid))
    # Evaluate selective risk at each IPCW coverage level via right-continuous step lookup
    # (linear interpolation across tied uncertainty blocks if a block spans cov_grid)
    risk_grid = np.empty_like(cov_grid)
    for idx_g, cov_target in enumerate(cov_grid):
        pos = int(np.searchsorted(cum_cov, cov_target, side="left"))
        pos = min(pos, cum_cov.size - 1)
        if pos == 0:
            risk_grid[idx_g] = cum_risk[0]
        else:
            prev_cov = cum_cov[pos - 1]
            curr_cov = cum_cov[pos]
            if curr_cov > prev_cov:
                frac = (cov_target - prev_cov) / (curr_cov - prev_cov)
                w_target = (prev_cov + frac * (curr_cov - prev_cov)) * total_w
                wr2_prev = float(np.sum(wr2_grp[:pos]))
                wr2_curr = wr2_prev + frac * float(wr2_grp[pos])
                risk_grid[idx_g] = wr2_curr / w_target
            else:
                risk_grid[idx_g] = cum_risk[pos]

    # Normalized AURC over [c_min, 1.0] so random abstention baseline equals full IPCW Brier risk
    aurc = float(np.trapezoid(risk_grid, cov_grid) / (1.0 - c_min))
    aurc_random = float(cum_risk[-1])
    excess_aurc = aurc - aurc_random

    return {
        "stable": bool(stab["stable"]),
        "q_75": float(q_75),
        "auroc_error": float(auroc_error),
        "aurc": aurc,
        "aurc_random": aurc_random,
        "excess_aurc": excess_aurc,
        "aurc_beats_random": bool(np.isfinite(aurc) and aurc < aurc_random),
        "coverage_grid": cov_grid,
        "selective_risk_grid": risk_grid,
        "n_resolved": n_resolved,
        "n_censored_zero_weight": n_cens_zero,
        "stability": stab,
    }


# ---------------------------------------------------------------------------
# 9. Decision Curve Analysis (Competing-Risk & Binary)
# ---------------------------------------------------------------------------
def competing_risk_dca(
    times: ArrayLike,
    events: ArrayLike,
    risk_pred: ArrayLike,
    tau: float,
    thresholds: ArrayLike,
    cause: int = 1,
) -> dict[str, np.ndarray]:
    """Vickers et al. (2016) competing-risk Decision Curve Analysis at horizon `tau`."""
    t, e, p = _validate_survival_inputs(times, events, risk_pred)
    assert p is not None
    pts = _as_1d_float(thresholds, "thresholds")
    if np.any((pts <= 0.0) | (pts >= 1.0)):
        raise ValueError("thresholds must lie strictly in (0, 1)")

    n = float(t.shape[0])
    f_all = float(aalen_johansen_cif(t, e, cause=cause, eval_times=tau))

    nb_model = np.empty_like(pts)
    nb_all = np.empty_like(pts)
    nb_none = np.zeros_like(pts)
    nia_100 = np.empty_like(pts)
    treat_frac = np.empty_like(pts)

    for idx, pt in enumerate(pts):
        odds = pt / (1.0 - pt)
        nb_all[idx] = f_all - (1.0 - f_all) * odds
        treated = p >= pt
        pi_t = float(np.sum(treated)) / n
        treat_frac[idx] = pi_t
        if np.any(treated):
            f_treated = float(aalen_johansen_cif(t[treated], e[treated], cause=cause, eval_times=tau))
            nb_model[idx] = f_treated * pi_t - (1.0 - f_treated) * pi_t * odds
        else:
            nb_model[idx] = 0.0
        nia_100[idx] = 100.0 * (nb_model[idx] - nb_all[idx]) / odds

    return {
        "thresholds": pts,
        "net_benefit": nb_model,
        "treat_all": nb_all,
        "treat_none": nb_none,
        "net_interventions_avoided_per_100": nia_100,
        "treat_fraction": treat_frac,
    }


def binary_dca(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    thresholds: ArrayLike,
) -> dict[str, np.ndarray]:
    """Standard binary Decision Curve Analysis (Vickers et al. 2016) for Head 3 organotropism."""
    y = _as_1d_float(y_true, "y_true")
    p = _as_1d_float(y_prob, "y_prob")
    pts = _as_1d_float(thresholds, "thresholds")
    if y.shape[0] != p.shape[0] or y.shape[0] == 0:
        raise ValueError("y_true and y_prob must be non-empty and equal length")
    if np.any((pts <= 0.0) | (pts >= 1.0)):
        raise ValueError("thresholds must lie strictly in (0, 1)")

    n = float(y.shape[0])
    prev = float(np.mean(y))
    nb_model = np.empty_like(pts)
    nb_all = np.empty_like(pts)
    nb_none = np.zeros_like(pts)
    nia_100 = np.empty_like(pts)
    treat_frac = np.empty_like(pts)

    for idx, pt in enumerate(pts):
        odds = pt / (1.0 - pt)
        nb_all[idx] = prev - (1.0 - prev) * odds
        treated = p >= pt
        treat_frac[idx] = float(np.mean(treated))
        tp = float(np.sum((y == 1.0) & treated)) / n
        fp = float(np.sum((y == 0.0) & treated)) / n
        nb_model[idx] = tp - fp * odds
        nia_100[idx] = 100.0 * (nb_model[idx] - nb_all[idx]) / odds

    return {
        "thresholds": pts,
        "net_benefit": nb_model,
        "treat_all": nb_all,
        "treat_none": nb_none,
        "net_interventions_avoided_per_100": nia_100,
        "treat_fraction": treat_frac,
    }


# ---------------------------------------------------------------------------
# 10. DerSimonian-Laird (1986) Random-Effects Meta-Analysis
# ---------------------------------------------------------------------------
def dersimonian_laird_meta(
    effects: ArrayLike,
    variances: ArrayLike,
) -> dict[str, float]:
    """DerSimonian-Laird random-effects meta-analysis across cohorts."""
    y = _as_1d_float(effects, "effects")
    v = _as_1d_float(variances, "variances")
    if y.shape[0] != v.shape[0] or y.shape[0] == 0:
        raise ValueError("effects and variances must be non-empty and equal length")
    if np.any(v <= 0.0) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(v)):
        raise ValueError("effects must be finite and variances strictly positive")

    k = y.shape[0]
    w_fe = 1.0 / v
    sum_w = float(np.sum(w_fe))
    theta_fe = float(np.sum(w_fe * y) / sum_w)

    if k == 1:
        se = float(np.sqrt(v[0]))
        z_crit = float(stats.norm.ppf(0.975))
        z_val = theta_fe / se
        p_val = float(2.0 * stats.norm.sf(abs(z_val)))
        return {
            "pooled_estimate": theta_fe,
            "se": se,
            "ci_low": theta_fe - z_crit * se,
            "ci_high": theta_fe + z_crit * se,
            "p_value": p_val,
            "tau2": 0.0,
            "Q": 0.0,
            "Q_df": 0,
            "Q_p_value": 1.0,
            "i2": 0.0,
            "i2_pct": 0.0,
            "k": 1,
        }

    q_stat = float(np.sum(w_fe * np.square(y - theta_fe)))
    df = k - 1
    c_scale = sum_w - float(np.sum(np.square(w_fe))) / sum_w
    tau2 = max(0.0, (q_stat - df) / c_scale) if c_scale > 0.0 else 0.0
    i2 = max(0.0, (q_stat - df) / q_stat) if q_stat > 0.0 else 0.0
    q_pval = float(stats.chi2.sf(q_stat, df))

    w_re = 1.0 / (v + tau2)
    sum_w_re = float(np.sum(w_re))
    theta_re = float(np.sum(w_re * y) / sum_w_re)
    se_re = float(1.0 / np.sqrt(sum_w_re))

    z_crit = float(stats.norm.ppf(0.975))
    z_val = theta_re / se_re
    p_val = float(2.0 * stats.norm.sf(abs(z_val)))

    return {
        "pooled_estimate": theta_re,
        "se": se_re,
        "ci_low": theta_re - z_crit * se_re,
        "ci_high": theta_re + z_crit * se_re,
        "p_value": p_val,
        "tau2": float(tau2),
        "Q": q_stat,
        "Q_df": int(df),
        "Q_p_value": q_pval,
        "i2": float(i2),
        "i2_pct": float(100.0 * i2),
        "k": int(k),
    }


# ---------------------------------------------------------------------------
# 11. Paired Stratified Bootstrap (Re-fitting G^(b) Inside Every Draw)
# ---------------------------------------------------------------------------
def paired_stratified_bootstrap(
    times: ArrayLike,
    events: ArrayLike,
    pred_a: ArrayLike,
    pred_b: ArrayLike,
    metric_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
    n_boot: int = 1000,
    strata: Optional[ArrayLike] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired stratified bootstrap comparing `pred_a` vs `pred_b`.

    `metric_fn(t_b, e_b, pred_b)` is evaluated on each resampled cohort so any
    censoring estimator G^(b)(t) inside `metric_fn` is strictly re-fit per draw.
    """
    t, e, pa = _validate_survival_inputs(times, events, pred_a)
    pb = _as_1d_float(pred_b, "pred_b")
    assert pa is not None
    if pb.shape[0] != t.shape[0]:
        raise ValueError(f"pred_b ({pb.shape[0]}) and times ({t.shape[0]}) length mismatch")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")

    obs_a = float(metric_fn(t, e, pa))
    obs_b = float(metric_fn(t, e, pb))
    obs_delta = obs_a - obs_b

    strata_arr = e if strata is None else np.asarray(strata)
    if strata_arr.shape[0] != t.shape[0]:
        raise ValueError("strata length mismatch")

    # Pre-split indices per stratum for fast deterministic sampling
    _, inv = np.unique(strata_arr, return_inverse=True)
    n_strata = int(inv.max()) + 1
    stratum_indices = [np.flatnonzero(inv == s) for s in range(n_strata)]

    rng = np.random.default_rng(seed)
    boot_a = np.empty(n_boot, dtype=np.float64)
    boot_b = np.empty(n_boot, dtype=np.float64)
    boot_delta = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx_parts = [
            s_idx[rng.integers(0, s_idx.size, size=s_idx.size)]
            for s_idx in stratum_indices
        ]
        idx = np.concatenate(idx_parts)
        tb = t[idx]
        eb = e[idx]
        va = float(metric_fn(tb, eb, pa[idx]))
        vb = float(metric_fn(tb, eb, pb[idx]))
        boot_a[b] = va
        boot_b[b] = vb
        boot_delta[b] = va - vb

    valid = np.isfinite(boot_a) & np.isfinite(boot_b) & np.isfinite(boot_delta)
    n_valid = int(np.sum(valid))

    if n_valid == 0:
        return {
            "metric_a": obs_a,
            "metric_b": obs_b,
            "delta": obs_delta,
            "se_a": float("nan"),
            "se_b": float("nan"),
            "se_delta": float("nan"),
            "ci_a": (float("nan"), float("nan")),
            "ci_b": (float("nan"), float("nan")),
            "ci_delta": (float("nan"), float("nan")),
            "p_value": float("nan"),
            "n_boot": int(n_boot),
            "n_valid_boot": 0,
        }

    va_v = boot_a[valid]
    vb_v = boot_b[valid]
    vd_v = boot_delta[valid]

    # Two-sided bootstrap p-value for H0: delta == 0
    p_le = (1.0 + float(np.sum(vd_v <= 0.0))) / (n_valid + 1.0)
    p_ge = (1.0 + float(np.sum(vd_v >= 0.0))) / (n_valid + 1.0)
    p_two_sided = min(1.0, 2.0 * min(p_le, p_ge))

    ddof = 1 if n_valid > 1 else 0
    return {
        "metric_a": obs_a,
        "metric_b": obs_b,
        "delta": obs_delta,
        "se_a": float(np.std(va_v, ddof=ddof)),
        "se_b": float(np.std(vb_v, ddof=ddof)),
        "se_delta": float(np.std(vd_v, ddof=ddof)),
        "ci_a": (float(np.quantile(va_v, 0.025)), float(np.quantile(va_v, 0.975))),
        "ci_b": (float(np.quantile(vb_v, 0.025)), float(np.quantile(vb_v, 0.975))),
        "ci_delta": (float(np.quantile(vd_v, 0.025)), float(np.quantile(vd_v, 0.975))),
        "p_value": float(p_two_sided),
        "n_boot": int(n_boot),
        "n_valid_boot": n_valid,
    }
