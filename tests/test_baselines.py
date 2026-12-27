"""Fast CPU unit tests for all 11 CaMP-1 Stage 5.6 comparator baseline families."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression, Ridge

from src.baselines.comparators import (
    MAMMAPRINT70_GENES_AND_WEIGHTS,
    ONCOTYPE_ALL_GENES,
    ONCOTYPE_CANCER_GENES,
    ONCOTYPE_REF_GENES,
    PAM50_GENES,
    PAM50_RORS_WEIGHTS,
    PAM50_SUBTYPES,
    BulkRNABertComparator,
    CancerTypeLineagePriorComparator,
    ClinicalOnlyComparator,
    DeepHitComparator,
    ElasticNetComparator,
    LightGBMComparator,
    MammaPrint70Proxy,
    NeuralFineGrayComparator,
    Oncotype21Proxy,
    PAM50Proxy,
    PNETComparator,
    PenalizedCauseSpecificCoxComparator,
    PenalizedFineGrayComparator,
    TabPFNv2Comparator,
    assert_non_tcga_cohorts,
    build_default_reactome_hierarchy_masks,
    compute_aalen_johansen_cif,
    compute_jackknife_aj_pseudo_obs,
)
from src.contracts import PC_CSH_KNOTS_YEARS


# ---------------------------------------------------------------------------
# Synthetic Competing-Risk & Multi-Organ Fixtures
# ---------------------------------------------------------------------------


def _make_competing_risk_data(
    n: int = 160,
    d: int = 12,
    seed: int = 42,
    inject_nans: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic competing-risk survival data with genuine signal for K=2 causes."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, d))
    beta1 = np.zeros(d)
    beta2 = np.zeros(d)
    beta1[: min(3, d)] = np.array([0.9, -0.7, 0.5])[: min(3, d)]
    if d >= 5:
        beta2[2:5] = [-0.4, 0.8, -0.6]
    else:
        beta2[:d] = np.linspace(-0.4, 0.6, d)

    rate1 = 0.08 * np.exp(np.clip(X @ beta1, -2.5, 2.5))
    rate2 = 0.05 * np.exp(np.clip(X @ beta2, -2.5, 2.5))
    t1 = rng.exponential(1.0 / rate1)
    t2 = rng.exponential(1.0 / rate2)
    c = rng.uniform(2.0, 14.0, size=n)

    t_obs = np.minimum(np.minimum(t1, t2), c)
    events = np.zeros(n, dtype=np.int64)
    events[(t1 <= t2) & (t1 <= c)] = 1
    events[(t2 < t1) & (t2 <= c)] = 2

    if inject_nans:
        mask = rng.random(size=X.shape) < 0.12
        # Keep first 4 columns complete so intersection mode has complete columns
        mask[:, :4] = False
        X = X.copy()
        X[mask] = np.nan
    return X, t_obs, events


def _make_organotropism_data(
    n: int = 200,
    d: int = 14,
    n_organs: int = 4,
    seed: int = 7,
    inject_nans: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic multi-organ binary organotropism data with cancer lineages."""
    rng = np.random.default_rng(seed)
    lineages = rng.choice(["NSCLC", "CRC", "Breast", "Prostate"], size=n, p=[0.35, 0.25, 0.25, 0.15])
    X = rng.normal(0.0, 1.0, size=(n, d))
    lineage_bias = {
        "NSCLC": np.array([0.4, -0.3, -0.2, 0.5]),
        "CRC": np.array([-1.2, -0.9, 1.1, 0.2]),
        "Breast": np.array([-0.3, 0.9, 0.1, -0.1]),
        "Prostate": np.array([-1.5, 1.4, -1.0, -0.8]),
    }
    W = rng.normal(0.0, 0.6, size=(d, n_organs))
    logits = X @ W + np.vstack([lineage_bias[c][:n_organs] for c in lineages])
    probs = expit(logits)
    y = (rng.random(size=(n, n_organs)) < probs).astype(np.float64)

    if inject_nans:
        mask = rng.random(size=X.shape) < 0.15
        mask[:, :5] = False
        X = X.copy()
        X[mask] = np.nan
    return X, y, lineages


def _assert_valid_cif(cif: np.ndarray, n: int, k: int, n_times: int) -> None:
    assert cif.shape == (n, k, n_times), f"Expected {(n, k, n_times)}, got {cif.shape}"
    assert np.all(np.isfinite(cif)), "CIF contains non-finite values"
    assert np.all(cif >= -1e-12) and np.all(cif <= 1.0 + 1e-12), "CIF out of [0, 1]"
    # Monotonic non-decreasing across evaluation horizons
    if n_times > 1:
        diffs = np.diff(cif, axis=-1)
        assert np.all(diffs >= -1e-9), f"CIF not monotonic: min diff={diffs.min()}"
    # Sum across competing causes <= 1.0
    total = np.sum(cif, axis=1)
    assert np.all(total <= 1.0 + 1e-9), f"Sum of cause CIFs exceeds 1: max={total.max()}"


# ---------------------------------------------------------------------------
# 0. Exact Self-Contained Aalen-Johansen & Jackknife Pseudo-Obs Tests
# ---------------------------------------------------------------------------


def test_jackknife_aj_pseudo_obs_matches_bruteforce_exactly() -> None:
    _, times, events = _make_competing_risk_data(n=45, d=4, seed=11)
    eval_times = [1.0, 3.0, 5.0, 10.0]

    fast_pseudo = compute_jackknife_aj_pseudo_obs(times, events, eval_times=eval_times, num_causes=2)
    full_cif = compute_aalen_johansen_cif(times, events, eval_times=eval_times, num_causes=2)

    n = times.size
    brute_pseudo = np.zeros_like(fast_pseudo)
    for i in range(n):
        keep = np.arange(n) != i
        loo = compute_aalen_johansen_cif(times[keep], events[keep], eval_times=eval_times, num_causes=2)
        brute_pseudo[i] = n * full_cif - (n - 1) * loo

    np.testing.assert_allclose(fast_pseudo, brute_pseudo, atol=1e-12, rtol=1e-12)
    # Mean of jackknife pseudo-observations is close to full AJ CIF
    np.testing.assert_allclose(fast_pseudo.mean(axis=0), full_cif, atol=0.05)


# ---------------------------------------------------------------------------
# 1. ClinicalOnlyComparator
# ---------------------------------------------------------------------------


def test_clinical_only_survival_and_organotropism() -> None:
    X, times, events = _make_competing_risk_data(n=140, d=6, seed=1)
    df = pd.DataFrame(X, columns=[f"clin_{i}" for i in range(6)])
    df["subtype"] = np.where(X[:, 0] > 0, "LumB", "LumA")

    surv_model = ClinicalOnlyComparator(task="survival", penalizer=0.5).fit(
        df.iloc[:100], times[:100], events[:100]
    )
    cif = surv_model.predict_cif(df.iloc[100:])
    _assert_valid_cif(cif, n=40, k=2, n_times=len(PC_CSH_KNOTS_YEARS))

    # Banned covariate guard
    df_bad = df.copy()
    df_bad["treatment_era"] = "modern"
    with pytest.raises(ValueError, match="Banned encoder covariates"):
        ClinicalOnlyComparator(task="survival").fit(df_bad, times, events)

    # Organotropism Head 3 + additive lineage_prior_logits
    Xo, yo, _ = _make_organotropism_data(n=150, d=5, n_organs=4, seed=2)
    org_model = ClinicalOnlyComparator(task="organotropism", C=1.0).fit(Xo[:110], yo[:110])
    probs = org_model.predict_proba(Xo[110:])
    assert probs.shape == (40, 4)
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))

    prior_logits = np.full((40, 4), -1.0)
    probs_shifted = org_model.predict_proba(Xo[110:], lineage_prior_logits=prior_logits)
    assert np.all(probs_shifted <= probs + 1e-12)


# ---------------------------------------------------------------------------
# 2. CancerTypeLineagePriorComparator
# ---------------------------------------------------------------------------


def test_cancer_type_lineage_prior_exact_match_and_fallback() -> None:
    lineages = np.array(["NSCLC"] * 40 + ["CRC"] * 30 + ["Breast"] * 30)
    y = np.zeros((100, 3), dtype=np.float64)
    # NSCLC: 0.25, 0.50, 0.10
    y[:10, 0] = 1.0
    y[:20, 1] = 1.0
    y[:4, 2] = 1.0
    # CRC: 0.00, 0.80, 0.30
    y[40:64, 1] = 1.0
    y[40:49, 2] = 1.0
    # Breast: 0.20, 0.10, 0.60
    y[70:76, 0] = 1.0
    y[70:73, 1] = 1.0
    y[70:88, 2] = 1.0

    # Exact unsmoothed within-lineage prevalence
    prior_exact = CancerTypeLineagePriorComparator(
        smoothing="empirical_bayes", prior_strength=0.0
    ).fit(lineages, y)
    q = ["NSCLC", "CRC", "Breast", "UNSEEN_SARCOMA"]
    preds = prior_exact.predict_proba(q)
    assert preds.shape == (4, 3)
    np.testing.assert_allclose(preds[0], [10 / 40, 20 / 40, 4 / 40], atol=1e-12)
    np.testing.assert_allclose(preds[1], [0 / 30, 24 / 30, 9 / 30], atol=1e-12)
    np.testing.assert_allclose(preds[2], [6 / 30, 3 / 30, 18 / 30], atol=1e-12)
    # Unseen lineage falls back to exact global prevalence
    np.testing.assert_allclose(preds[3], y.mean(axis=0), atol=1e-12)

    # Empirical-Bayes shrinkage formula exactness
    m_str = 4.0
    prior_eb = CancerTypeLineagePriorComparator(
        smoothing="empirical_bayes", prior_strength=m_str
    ).fit(lineages, y)
    eb_preds = prior_eb.predict_proba(["NSCLC"])
    expected_nsclc = (np.array([10.0, 20.0, 4.0]) + m_str * y.mean(axis=0)) / (40.0 + m_str)
    np.testing.assert_allclose(eb_preds[0], expected_nsclc, atol=1e-12)

    # Exact lineage_prior_logits + masked LOCO/MetMap entries -> 0.0
    logits = prior_eb.predict_logits(q, masked_mask=np.array([False, False, False, True]))
    assert np.all(np.isfinite(logits))
    np.testing.assert_allclose(expit(logits[:3]), prior_eb.predict_proba(q[:3]), atol=1e-6)
    np.testing.assert_allclose(logits[3], np.zeros(3), atol=1e-12)

    # Laplace smoothing check
    prior_lap = CancerTypeLineagePriorComparator(
        smoothing="laplace", laplace_alpha=1.0
    ).fit(lineages, y)
    lap_crc = prior_lap.predict_proba(["CRC"])[0]
    np.testing.assert_allclose(lap_crc, [(0 + 1) / 32, (24 + 1) / 32, (9 + 1) / 32], atol=1e-12)


# ---------------------------------------------------------------------------
# 3. PenalizedCauseSpecificCoxComparator & PenalizedFineGrayComparator
# ---------------------------------------------------------------------------


def test_penalized_csc_and_fine_gray_comparators() -> None:
    X, times, events = _make_competing_risk_data(n=150, d=8, seed=3)
    X_tr, t_tr, e_tr = X[:110], times[:110], events[:110]
    X_te = X[110:]
    horizons = [1.0, 2.0, 5.0, 10.0]

    csc = PenalizedCauseSpecificCoxComparator(l2_penalty=1.0).fit(X_tr, t_tr, e_tr)
    cif_csc = csc.predict_cif(X_te, eval_times=horizons)
    _assert_valid_cif(cif_csc, n=40, k=2, n_times=4)

    fg_ipcw = PenalizedFineGrayComparator(l2_penalty=1.0, method="ipcw_cox").fit(X_tr, t_tr, e_tr)
    cif_fg_ipcw = fg_ipcw.predict_cif(X_te, eval_times=horizons)
    _assert_valid_cif(cif_fg_ipcw, n=40, k=2, n_times=4)

    fg_pseudo = PenalizedFineGrayComparator(
        l2_penalty=0.5, method="pseudo_cloglog", eval_times=horizons
    ).fit(X_tr, t_tr, e_tr)
    cif_fg_pseudo = fg_pseudo.predict_cif(X_te, eval_times=horizons)
    _assert_valid_cif(cif_fg_pseudo, n=40, k=2, n_times=4)


# ---------------------------------------------------------------------------
# 4. ElasticNetComparator (Intersection, Missing-Indicator & Survival)
# ---------------------------------------------------------------------------


def test_elastic_net_organotropism_modes_and_survival() -> None:
    Xo, yo, _ = _make_organotropism_data(n=160, d=12, n_organs=4, seed=4, inject_nans=True)
    # 341-gene intersection mode (uses only complete columns)
    en_inter = ElasticNetComparator(
        task="organotropism", feature_mode="intersection", l1_ratio=0.5, C=1.0
    ).fit(Xo[:120], yo[:120])
    assert en_inter.selected_col_indices_ is not None
    assert en_inter.selected_col_indices_.size < Xo.shape[1]
    p_inter = en_inter.predict_proba(Xo[120:])
    assert p_inter.shape == (40, 4)
    assert np.all(np.isfinite(p_inter)) and np.all((p_inter >= 0.0) & (p_inter <= 1.0))

    # 469-gene native-missing indicator mode
    en_ind = ElasticNetComparator(
        task="organotropism", feature_mode="missing_indicator", l1_ratio=0.5, C=1.0
    ).fit(Xo[:120], yo[:120])
    p_ind = en_ind.predict_proba(Xo[120:])
    assert p_ind.shape == (40, 4)
    assert np.all(np.isfinite(p_ind)) and np.all((p_ind >= 0.0) & (p_ind <= 1.0))

    # Survival pseudo-obs regressor
    Xs, ts, es = _make_competing_risk_data(n=130, d=8, seed=5, inject_nans=True)
    en_surv = ElasticNetComparator(
        task="survival", feature_mode="missing_indicator", alpha=0.05, l1_ratio=0.5
    ).fit(Xs[:95], ts[:95], es[:95])
    cif_en = en_surv.predict_cif(Xs[95:])
    _assert_valid_cif(cif_en, n=35, k=2, n_times=len(PC_CSH_KNOTS_YEARS))


# ---------------------------------------------------------------------------
# 5. LightGBMComparator (Native NaN Organotropism + Survival)
# ---------------------------------------------------------------------------


def test_lightgbm_organotropism_and_survival_modes() -> None:
    Xo, yo, _ = _make_organotropism_data(n=160, d=10, n_organs=4, seed=6, inject_nans=True)
    lgb_org = LightGBMComparator(task="organotropism", n_estimators=25, num_leaves=7).fit(
        Xo[:120], yo[:120]
    )
    probs = lgb_org.predict_proba(Xo[120:])
    assert probs.shape == (40, 4)
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))

    Xs, ts, es = _make_competing_risk_data(n=140, d=8, seed=7, inject_nans=True)
    for mode in ("pseudo_obs", "cause_specific_hazard"):
        lgb_surv = LightGBMComparator(
            task="survival",
            survival_mode=mode,
            eval_times=[1.0, 2.0, 5.0, 10.0],
            n_estimators=20,
            num_leaves=7,
        ).fit(Xs[:100], ts[:100], es[:100])
        cif = lgb_surv.predict_cif(Xs[100:], eval_times=[1.0, 2.0, 5.0, 10.0])
        _assert_valid_cif(cif, n=40, k=2, n_times=4)


# ---------------------------------------------------------------------------
# 6. TabPFNv2Comparator (Import Guard, ModelVersion.V2 Pinning & Bagging)
# ---------------------------------------------------------------------------


def test_tabpfn_optional_import_guard_and_mocked_v2_pinning() -> None:
    Xs, ts, es = _make_competing_risk_data(n=90, d=6, seed=8)

    # 1) When tabpfn is unavailable (not in core .venv), informative ImportError is raised
    unavail = TabPFNv2Comparator(task="survival")
    unavail._regressor_cls = None
    unavail._model_version_enum = None
    with pytest.raises(ImportError) as exc_info:
        unavail.fit(Xs, ts, es)
    msg = str(exc_info.value)
    assert "requirements-bench.txt" in msg
    assert "Prior Labs License v1.1" in msg
    assert "ModelVersion.V2" in msg

    # 2) Mocked TabPFNRegressor / TabPFNClassifier verifying strict ModelVersion.V2 kwarg
    class MockModelVersion(Enum):
        V2 = "v2"
        V2_5 = "v2.5"

    recorded_reg_calls: list[dict[str, Any]] = []
    recorded_clf_calls: list[dict[str, Any]] = []

    class MockTabPFNRegressor:
        def __init__(self, **kwargs: Any) -> None:
            recorded_reg_calls.append(dict(kwargs))
            self._inner = Ridge(alpha=1.0)

        def fit(self, X: np.ndarray, y: np.ndarray) -> "MockTabPFNRegressor":
            self._inner.fit(X, y)
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return self._inner.predict(X)

    class MockTabPFNClassifier:
        def __init__(self, **kwargs: Any) -> None:
            recorded_clf_calls.append(dict(kwargs))
            self._inner = LogisticRegression(max_iter=200)

        def fit(self, X: np.ndarray, y: np.ndarray) -> "MockTabPFNClassifier":
            self._inner.fit(X, y)
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return self._inner.predict_proba(X)

    # Survival mode with stratified bagging triggered (n=70 > max_rows=35)
    tab_surv = TabPFNv2Comparator(
        task="survival",
        eval_times=[1.0, 5.0, 10.0],
        max_rows=35,
        n_bags=3,
        regressor_cls=MockTabPFNRegressor,
        model_version_enum=MockModelVersion,
    ).fit(Xs[:70], ts[:70], es[:70])

    assert len(recorded_reg_calls) > 0
    assert all(call["model_version"] is MockModelVersion.V2 for call in recorded_reg_calls)
    # Confirm 3 bags per non-degenerate (cause, knot)
    assert any(len(bags) == 3 for cause_bags in tab_surv.reg_bags_ for bags in cause_bags)
    cif_tab = tab_surv.predict_cif(Xs[70:], eval_times=[1.0, 5.0, 10.0])
    _assert_valid_cif(cif_tab, n=20, k=2, n_times=3)

    # Organotropism per-lineage mode (E2.1) + unseen lineage fallback
    Xo, yo, lineages = _make_organotropism_data(n=120, d=6, n_organs=3, seed=9)
    tab_org = TabPFNv2Comparator(
        task="organotropism",
        max_rows=50,
        n_bags=2,
        classifier_cls=MockTabPFNClassifier,
        model_version_enum=MockModelVersion,
    ).fit(Xo[:90], yo[:90], lineages=lineages[:90])

    assert len(recorded_clf_calls) > 0
    assert all(call["model_version"] is MockModelVersion.V2 for call in recorded_clf_calls)
    test_lineages = np.concatenate([lineages[90:115], np.array(["UNSEEN_TYPE"] * 5)])
    probs_tab = tab_org.predict_proba(Xo[90:120], lineages=test_lineages)
    assert probs_tab.shape == (30, 3)
    assert np.all(np.isfinite(probs_tab)) and np.all((probs_tab >= 0.0) & (probs_tab <= 1.0))


def test_tabpfn_native_2_2_1_support_and_strict_v2_5_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.baselines.comparators as comp_mod

    Xs, ts, es = _make_competing_risk_data(n=80, d=6, seed=18)
    Xo, yo, lineages = _make_organotropism_data(n=100, d=6, n_organs=3, seed=19)

    reg_calls: list[dict[str, Any]] = []
    clf_calls: list[dict[str, Any]] = []

    class NativeTabPFN221Regressor:
        """Mimics native tabpfn==2.2.1 signature (no `model_version` kwarg, no `**kwargs`)."""

        def __init__(self, device: str = "auto", random_state: int = 0) -> None:
            reg_calls.append({"device": device, "random_state": random_state})
            self._inner = Ridge(alpha=1.0)

        def fit(self, X: np.ndarray, y: np.ndarray) -> "NativeTabPFN221Regressor":
            self._inner.fit(X, y)
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return self._inner.predict(X)

    class NativeTabPFN221Classifier:
        """Mimics native tabpfn==2.2.1 signature (no `model_version` kwarg, no `**kwargs`)."""

        def __init__(self, device: str = "auto", random_state: int = 0) -> None:
            clf_calls.append({"device": device, "random_state": random_state})
            self._inner = LogisticRegression(max_iter=200)

        def fit(self, X: np.ndarray, y: np.ndarray) -> "NativeTabPFN221Classifier":
            self._inner.fit(X, y)
            return self

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            return self._inner.predict_proba(X)

    class VersionedTabPFNRegressor:
        def __init__(self, model_version: Any = None, device: str = "auto", random_state: int = 0) -> None:
            self.model_version = model_version
            self._inner = Ridge(alpha=1.0)

        def fit(self, X: np.ndarray, y: np.ndarray) -> "VersionedTabPFNRegressor":
            self._inner.fit(X, y)
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return self._inner.predict(X)

    class VarKwargsTabPFNRegressor:
        def __init__(self, **kwargs: Any) -> None:
            self._inner = Ridge(alpha=1.0)

    # 1) Native tabpfn==2.2.1 without ModelVersion enum works cleanly for survival & organotropism
    monkeypatch.setattr(comp_mod, "_TABPFN_VERSION", "2.2.1")
    monkeypatch.setattr(comp_mod, "ModelVersion", None)

    tab_surv = TabPFNv2Comparator(
        task="survival",
        eval_times=[1.0, 5.0],
        max_rows=50,
        n_bags=2,
        regressor_cls=NativeTabPFN221Regressor,
        model_version_enum=None,
    ).fit(Xs[:60], ts[:60], es[:60])
    assert len(reg_calls) > 0
    assert all("model_version" not in c for c in reg_calls)
    cif = tab_surv.predict_cif(Xs[60:], eval_times=[1.0, 5.0])
    _assert_valid_cif(cif, n=20, k=2, n_times=2)

    tab_org = TabPFNv2Comparator(
        task="organotropism",
        max_rows=50,
        n_bags=2,
        classifier_cls=NativeTabPFN221Classifier,
        model_version_enum=None,
    ).fit(Xo[:80], yo[:80], lineages=lineages[:80])
    assert len(clf_calls) > 0
    assert all("model_version" not in c for c in clf_calls)
    probs = tab_org.predict_proba(Xo[80:], lineages=lineages[80:])
    assert probs.shape == (20, 3)
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))

    # 2) Even on 2.2.1, reject classes accepting `model_version` (explicit or **kwargs) when ModelVersion is None
    with pytest.raises(RuntimeError, match="model_version"):
        TabPFNv2Comparator(
            task="survival",
            eval_times=[5.0],
            regressor_cls=VersionedTabPFNRegressor,
            model_version_enum=None,
        ).fit(Xs[:40], ts[:40], es[:40])

    with pytest.raises(RuntimeError, match="model_version"):
        TabPFNv2Comparator(
            task="survival",
            eval_times=[5.0],
            regressor_cls=VarKwargsTabPFNRegressor,
            model_version_enum=None,
        ).fit(Xs[:40], ts[:40], es[:40])

    # 3) Strictly reject tabpfn >= 2.5.0 (and < 2.0.0) when ModelVersion is None
    for bad_ver in ("2.5.0", "2.5.0rc1", "3.0.0", "1.9.9"):
        monkeypatch.setattr(comp_mod, "_TABPFN_VERSION", bad_ver)
        with pytest.raises(RuntimeError, match="2.5.0"):
            TabPFNv2Comparator(
                task="survival",
                eval_times=[5.0],
                regressor_cls=NativeTabPFN221Regressor,
                model_version_enum=None,
            ).fit(Xs[:40], ts[:40], es[:40])

    # 4) tabpfn >= 2.5.0 WITH explicit ModelVersion.V2 continues to work and pins V2
    class MockV2Enum(Enum):
        V2 = "v2"

    monkeypatch.setattr(comp_mod, "_TABPFN_VERSION", "2.5.0")
    tab_v25 = TabPFNv2Comparator(
        task="survival",
        eval_times=[5.0],
        regressor_cls=VersionedTabPFNRegressor,
        model_version_enum=MockV2Enum,
    ).fit(Xs[:40], ts[:40], es[:40])
    assert tab_v25.reg_bags_[0][0][0].model_version is MockV2Enum.V2


# ---------------------------------------------------------------------------
# 7. BulkRNABertComparator (NON_TCGA_GUARD & Non-TCGA Probes)
# ---------------------------------------------------------------------------


def test_bulkrnabert_non_tcga_guard_and_probes() -> None:
    X, times, events = _make_competing_risk_data(n=100, d=16, seed=10)

    # Hard ValueError on any TCGA cohort (case-insensitive) or missing cohort_names
    with pytest.raises(ValueError, match="NON_TCGA_GUARD"):
        assert_non_tcga_cohorts(["SCANB.9206", "TCGA-BRCA"])
    with pytest.raises(ValueError, match="NON_TCGA_GUARD"):
        assert_non_tcga_cohorts(["cptac-tcga-ov"])
    with pytest.raises(ValueError, match="NON_TCGA_GUARD"):
        assert_non_tcga_cohorts(None)

    brb_bad = BulkRNABertComparator(task="survival", probe_type="l2_cox")
    with pytest.raises(ValueError, match="NON_TCGA_GUARD"):
        brb_bad.fit(X, times, events, cohort_names=["TCGA"] * len(X), is_embeddings=True)

    # Clean fit/predict on non-TCGA bulk RNA-seq embeddings: L2 Cox & PC-CSH probes
    cohorts_tr = ["SCANB.9206"] * 70
    cohorts_te = ["CPTAC-3"] * 30

    brb_cox = BulkRNABertComparator(task="survival", probe_type="l2_cox", l2_penalty=1.0).fit(
        X[:70], times[:70], events[:70], cohort_names=cohorts_tr, is_embeddings=True
    )
    cif_cox = brb_cox.predict_cif(X[70:], cohort_names=cohorts_te, is_embeddings=True)
    _assert_valid_cif(cif_cox, n=30, k=2, n_times=len(PC_CSH_KNOTS_YEARS))

    # Even at predict time, passing TCGA triggers hard ValueError
    with pytest.raises(ValueError, match="NON_TCGA_GUARD"):
        brb_cox.predict_cif(X[70:], cohort_names=["TCGA-LUAD"] * 30, is_embeddings=True)

    brb_pccsh = BulkRNABertComparator(
        task="survival", probe_type="pc_csh", l2_penalty=1e-2, epochs=25, lr=5e-2
    ).fit(X[:70], times[:70], events[:70], cohort_names=cohorts_tr, is_embeddings=True)
    assert brb_pccsh.train_losses_[-1] < brb_pccsh.train_losses_[0]
    cif_pc = brb_pccsh.predict_cif(X[70:], cohort_names=cohorts_te, is_embeddings=True)
    _assert_valid_cif(cif_pc, n=30, k=2, n_times=len(PC_CSH_KNOTS_YEARS))

    # Custom encoder_fn path (simulating frozen BulkRNABert forward pass)
    brb_enc = BulkRNABertComparator(
        task="survival",
        probe_type="l2_cox",
        encoder_fn=lambda arr: arr[:, :8] * 0.5,
    ).fit(X[:70], times[:70], events[:70], cohort_names=cohorts_tr, is_embeddings=False)
    cif_enc = brb_enc.predict_cif(X[70:], cohort_names=cohorts_te, is_embeddings=False)
    _assert_valid_cif(cif_enc, n=30, k=2, n_times=len(PC_CSH_KNOTS_YEARS))

    # Organotropism probe on non-TCGA embeddings
    Xo, yo, _ = _make_organotropism_data(n=100, d=12, n_organs=3, seed=101)
    brb_org = BulkRNABertComparator(task="organotropism", l2_penalty=1.0).fit(
        Xo[:70], yo[:70], cohort_names=["SCANB.9206"] * 70, is_embeddings=True
    )
    probs_org = brb_org.predict_proba(Xo[70:], cohort_names=["CPTAC-3"] * 30, is_embeddings=True)
    assert probs_org.shape == (30, 3)
    assert np.all(np.isfinite(probs_org)) and np.all((probs_org >= 0.0) & (probs_org <= 1.0))

    # Optional transformers import guard when raw RNA passed without transformers or encoder_fn
    import src.baselines.comparators as comp_mod

    orig_avail, orig_tf = comp_mod._TRANSFORMERS_AVAILABLE, comp_mod.transformers
    try:
        comp_mod._TRANSFORMERS_AVAILABLE = False
        comp_mod.transformers = None
        brb_raw = BulkRNABertComparator(task="survival", probe_type="l2_cox")
        with pytest.raises(ImportError, match="requirements-bench.txt"):
            brb_raw.extract_embeddings(X[:10], cohort_names=["SCANB.9206"] * 10, is_embeddings=False)
    finally:
        comp_mod._TRANSFORMERS_AVAILABLE = orig_avail
        comp_mod.transformers = orig_tf


# ---------------------------------------------------------------------------
# 8, 9, 10. Neural Comparators: PNET, NeuralFineGray, DeepHit (alpha=0 vs >0)
# ---------------------------------------------------------------------------


def test_pnet_survival_and_organotropism_sparsity_and_loss() -> None:
    X, times, events = _make_competing_risk_data(n=120, d=24, seed=12)
    masks = build_default_reactome_hierarchy_masks(24, layer_dims=(12, 6, 4), seed=12)
    # Confirm masks are strictly sparse
    assert float(masks[0].mean().item()) < 0.75

    pnet_surv = PNETComparator(
        task="survival",
        hierarchy_masks=masks,
        epochs=20,
        batch_size=32,
        lr=1e-2,
        random_state=12,
    ).fit(X[:90], times[:90], events[:90])
    assert pnet_surv.train_losses_[-1] < pnet_surv.train_losses_[0]
    # Verify exact zero-mask enforcement in effective weights
    assert pnet_surv.model_ is not None
    for layer in pnet_surv.model_.layers:
        w_eff = layer.weight.detach() * layer.mask
        assert float(w_eff[layer.mask == 0].abs().max().item()) == 0.0

    cif = pnet_surv.predict_cif(X[90:])
    _assert_valid_cif(cif, n=30, k=2, n_times=len(PC_CSH_KNOTS_YEARS))

    # Head 3 unweighted BCE
    Xo, yo, _ = _make_organotropism_data(n=120, d=24, n_organs=4, seed=13)
    pnet_org = PNETComparator(
        task="organotropism",
        hierarchy_masks=masks,
        epochs=20,
        batch_size=32,
        lr=1e-2,
        random_state=13,
    ).fit(Xo[:90], yo[:90])
    assert pnet_org.train_losses_[-1] < pnet_org.train_losses_[0]
    probs = pnet_org.predict_proba(Xo[90:])
    assert probs.shape == (30, 4)
    assert np.all(np.isfinite(probs)) and np.all((probs >= 0.0) & (probs <= 1.0))


def test_neural_fine_gray_loss_reduction_and_cif_invariants() -> None:
    X, times, events = _make_competing_risk_data(n=120, d=10, seed=14)
    nfg = NeuralFineGrayComparator(
        hidden_dim=32,
        mono_dim=16,
        epochs=25,
        batch_size=32,
        lr=1e-2,
        random_state=14,
    ).fit(X[:90], times[:90], events[:90])
    assert nfg.train_losses_[-1] < nfg.train_losses_[0]
    cif = nfg.predict_cif(X[90:])
    _assert_valid_cif(cif, n=30, k=2, n_times=len(PC_CSH_KNOTS_YEARS))


def test_deephit_alpha_zero_vs_positive_ranking_loss() -> None:
    X, times, events = _make_competing_risk_data(n=120, d=10, seed=15)

    dh_lik = DeepHitComparator(
        alpha=0.0, hidden_dim=32, epochs=25, batch_size=32, lr=1e-2, random_state=15
    ).fit(X[:90], times[:90], events[:90])
    assert dh_lik.train_losses_[-1] < dh_lik.train_losses_[0]
    assert all(r == 0.0 for r in dh_lik.train_ranking_losses_)
    cif_lik = dh_lik.predict_cif(X[90:])
    _assert_valid_cif(cif_lik, n=30, k=2, n_times=len(PC_CSH_KNOTS_YEARS))

    dh_rank = DeepHitComparator(
        alpha=1.0, sigma=0.1, hidden_dim=32, epochs=25, batch_size=32, lr=1e-2, random_state=15
    ).fit(X[:90], times[:90], events[:90])
    assert dh_rank.train_losses_[-1] < dh_rank.train_losses_[0]
    assert all(r > 0.0 for r in dh_rank.train_ranking_losses_)
    cif_rank = dh_rank.predict_cif(X[90:])
    _assert_valid_cif(cif_rank, n=30, k=2, n_times=len(PC_CSH_KNOTS_YEARS))


# ---------------------------------------------------------------------------
# 11. Canonical-Log2 Bioconductor `genefu` Open Breast Proxies
# ---------------------------------------------------------------------------


def test_oncotype21_exact_formula_shift_invariance_and_bounds() -> None:
    rng = np.random.default_rng(21)
    n = 30
    df = pd.DataFrame(rng.uniform(4.0, 12.0, size=(n, len(ONCOTYPE_ALL_GENES))), columns=ONCOTYPE_ALL_GENES)

    # Test legacy alias resolution (STK15 -> AURKA, CTSL2 -> CTSV)
    df_alias = df.rename(columns={"AURKA": "STK15", "CTSV": "CTSL2"})
    proxy = Oncotype21Proxy(input_mode="canonical_log2", use_reference_norm=True)
    res_orig = proxy.predict_scores(df)
    res_alias = proxy.predict_scores(df_alias)
    np.testing.assert_allclose(res_orig["rs"], res_alias["rs"], atol=1e-12)

    # Bounds [0, 100]
    assert np.all((res_orig["rs"] >= 0.0) & (res_orig["rs"] <= 100.0))

    # Exact reference-gene shift invariance: adding sample-specific constants to all 21 genes
    offsets = rng.uniform(-5.0, 8.0, size=(n, 1))
    df_shifted = pd.DataFrame(df.to_numpy() + offsets, columns=df.columns)
    res_shifted = proxy.predict_scores(df_shifted)
    np.testing.assert_allclose(res_orig["rsu"], res_shifted["rsu"], atol=1e-10)
    np.testing.assert_allclose(res_orig["rs"], res_shifted["rs"], atol=1e-10)

    # Exact hand-checked Paik 2004 thresholding & formula on a single sample
    sample = {g: 6.0 for g in ONCOTYPE_CANCER_GENES}
    for r in ONCOTYPE_REF_GENES:
        sample[r] = 10.0  # ref_mean = 10 -> x' = x - 10 + 10 = x
    # GRB7_raw = 6.0 -> clamped to 8.0; Prolif_raw = 6.0 -> clamped to 6.5
    # ER = (0.8*6 + 1.2*6 + 6 + 6)/4 = 6.0; Inv = 6.0
    expected_rsu = 0.47 * 8.0 - 0.34 * 6.0 + 1.04 * 6.5 + 0.10 * 6.0 + 0.05 * 6.0 - 0.08 * 6.0 - 0.07 * 6.0
    expected_rs = np.clip(20.0 * (expected_rsu - 6.7), 0.0, 100.0)
    res_one = proxy.predict_scores(pd.DataFrame([sample]))
    np.testing.assert_allclose(res_one["grb7_score"][0], 8.0, atol=1e-12)
    np.testing.assert_allclose(res_one["prolif_score"][0], 6.5, atol=1e-12)
    np.testing.assert_allclose(res_one["rsu"][0], expected_rsu, atol=1e-12)
    np.testing.assert_allclose(res_one["rs"][0], expected_rs, atol=1e-12)

    # N=1 rank-reference sensitivity mode
    proxy_n1 = Oncotype21Proxy(input_mode="rank_n1")
    rs_n1 = proxy_n1.predict_scores(df.iloc[[0]])["rs"]
    assert rs_n1.shape == (1,) and 0.0 <= rs_n1[0] <= 100.0


def test_pam50_and_mammaprint70_ordering_and_rank_n1() -> None:
    # PAM50: feed exact subtype centroids -> verify exact subtype recovery & ROR-S ordering
    pam = PAM50Proxy(input_mode="canonical_log2", robust_rescale=False)
    # 5 synthetic patients matching each of [Basal, Her2, LumA, LumB, Normal]
    centroid_profiles = pam.centroids_.T  # [5, 50]
    df_pam = pd.DataFrame(centroid_profiles, columns=PAM50_GENES)
    # Fit on zero-centered data or evaluate directly (centroid_profiles already centered across subtypes)
    res_pam = pam.predict_scores(df_pam)
    assert list(res_pam["subtype"]) == list(PAM50_SUBTYPES)
    # Exact Parker ROR-S linear combination check
    expected_ror = sum(
        PAM50_RORS_WEIGHTS[s] * res_pam["rors_corrs"][:, i]
        for i, s in enumerate(PAM50_SUBTYPES)
    )
    np.testing.assert_allclose(res_pam["ror_s_raw"], expected_ror, atol=1e-12)
    # LumA (index 2) must have strictly lowest ROR-S relative to LumB (index 3), Her2 (index 1), Basal (index 0)
    assert res_pam["ror_s_raw"][2] < res_pam["ror_s_raw"][3]
    assert res_pam["ror_s_raw"][2] < res_pam["ror_s_raw"][1]
    assert res_pam["ror_s_raw"][2] < res_pam["ror_s_raw"][0]
    assert np.all((res_pam["ror_s_scaled"] >= 0.0) & (res_pam["ror_s_scaled"] <= 100.0))

    # PAM50 N=1 rank mode
    pam_n1 = PAM50Proxy(input_mode="rank_n1")
    res_n1 = pam_n1.predict_scores(df_pam.iloc[[2]])
    assert res_n1["subtype"][0] == "LumA"
    assert 0.0 <= res_n1["ror_s_scaled"][0] <= 100.0

    # MammaPrint-70: ideal good-prognosis vs poor-prognosis profiles
    mp_genes = [g for g, _ in MAMMAPRINT70_GENES_AND_WEIGHTS]
    mp_w = np.array([w for _, w in MAMMAPRINT70_GENES_AND_WEIGHTS], dtype=np.float64)
    df_mp = pd.DataFrame(
        np.vstack([mp_w, -mp_w, np.zeros_like(mp_w)]),
        columns=mp_genes,
    )
    mp = MammaPrint70Proxy(input_mode="canonical_log2")
    # Fit zero reference median so profile sign is preserved verbatim
    mp.ref_medians_ = np.zeros_like(mp_w)
    res_mp = mp.predict_scores(df_mp)
    np.testing.assert_allclose(res_mp["good_prog_corr"][0], 1.0, atol=1e-12)
    np.testing.assert_allclose(res_mp["good_prog_corr"][1], -1.0, atol=1e-12)
    assert res_mp["risk_score"][1] > res_mp["risk_score"][0]
    assert res_mp["high_risk"][0] == 0 and res_mp["high_risk"][1] == 1

    # MammaPrint-70 N=1 rank mode
    mp_n1 = MammaPrint70Proxy(input_mode="rank_n1")
    r_good = mp_n1.predict_risk(df_mp.iloc[[0]])[0]
    r_poor = mp_n1.predict_risk(df_mp.iloc[[1]])[0]
    assert 0.0 <= r_good < r_poor <= 1.0


def test_genefu_spec_loading_and_optional_r_golden_parity(tmp_path: Path) -> None:
    # 1) Always-on round-trip spec test ensuring JSON spec override works seamlessly
    rng = np.random.default_rng(99)
    n = 25
    custom_genes = [f"G{i}" for i in range(12)]
    custom_centroids = rng.normal(size=(12, 5))
    custom_mp_w = rng.normal(size=12)
    spec_path = tmp_path / "mock_genefu_spec.json"
    spec_payload = {
        "pam50": {
            "genes": custom_genes,
            "subtypes": list(PAM50_SUBTYPES),
            "centroids": custom_centroids.tolist(),
            "rors_weights": PAM50_RORS_WEIGHTS,
        },
        "mammaprint70": {
            "genes": custom_genes,
            "centroid_good": custom_mp_w.tolist(),
            "corr_method": "pearson",
            "good_prog_threshold": 0.4,
        },
    }
    spec_path.write_text(json.dumps(spec_payload), encoding="utf-8")

    df_spec = pd.DataFrame(rng.normal(size=(n, 12)), columns=custom_genes)
    pam_loaded = PAM50Proxy(spec=spec_path)
    mp_loaded = MammaPrint70Proxy(spec=spec_path)
    assert pam_loaded.predict_scores(df_spec)["ror_s_raw"].shape == (n,)
    assert mp_loaded.predict_scores(df_spec)["risk_score"].shape == (n,)

    # 2) Mandatory R Bioconductor genefu 2.42.0 golden parity check (r > 0.999 across all 3)
    golden_path = Path(__file__).resolve().parent / "fixtures" / "r_genefu_golden.json"
    assert golden_path.exists(), f"Missing R genefu golden fixture: {golden_path}"

    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    expr_df = pd.DataFrame(
        golden["expression"]["matrix"],
        columns=golden["expression"]["gene_ids"],
    )
    sigs = golden["signatures"]

    # PAM50 (pam50.robust subtypes + subtype_proba + rorS)
    pam_g = PAM50Proxy(spec=golden_path)
    pam_res = pam_g.predict_scores(expr_df)
    r_pam_out = sigs["pam50"]["outputs"]
    sub_acc = float(np.mean([a == b for a, b in zip(pam_res["subtype"], r_pam_out["subtype"])]))
    assert sub_acc == 1.0, f"PAM50 subtype accuracy={sub_acc:.4f} < 1.0"
    np.testing.assert_allclose(
        pam_res["subtype_proba"],
        np.asarray(r_pam_out["subtype_proba"], dtype=np.float64),
        atol=1e-10,
    )
    r_pam_rors = np.asarray(r_pam_out["rorS"]["score"], dtype=np.float64)
    pam_r = float(pearsonr(pam_res["ror_s_scaled"], r_pam_rors).statistic)
    assert pam_r > 0.999, f"PAM50 ROR-S parity r={pam_r:.6f} <= 0.999"
    np.testing.assert_allclose(pam_res["ror_s_scaled"], r_pam_rors, atol=1e-9)

    # MammaPrint-70 (gene70 std_none & std_robust)
    r_mp_out = sigs["mammaprint70"]["outputs"]
    mp_none = MammaPrint70Proxy(spec=golden_path, std="none")
    mp_none_scores = mp_none.predict_scores(expr_df)["risk_score"]
    mp_r_none = float(
        pearsonr(mp_none_scores, np.asarray(r_mp_out["std_none"]["score"], dtype=np.float64)).statistic
    )
    assert mp_r_none > 0.999, f"MammaPrint-70 (std=none) parity r={mp_r_none:.6f} <= 0.999"
    np.testing.assert_allclose(
        mp_none_scores, np.asarray(r_mp_out["std_none"]["score"], dtype=np.float64), atol=1e-9
    )

    mp_rob = MammaPrint70Proxy(spec=golden_path, std="robust")
    mp_rob_scores = mp_rob.predict_scores(expr_df)["risk_score"]
    mp_r_rob = float(
        pearsonr(mp_rob_scores, np.asarray(r_mp_out["std_robust"]["score"], dtype=np.float64)).statistic
    )
    assert mp_r_rob > 0.999, f"MammaPrint-70 (std=robust) parity r={mp_r_rob:.6f} <= 0.999"
    np.testing.assert_allclose(
        mp_rob_scores, np.asarray(r_mp_out["std_robust"]["score"], dtype=np.float64), atol=1e-9
    )

    # Oncotype-21 (oncotypedx do_scaling_false & do_scaling_true)
    r_onc_out = sigs["oncotype21"]["outputs"]
    onc_false = Oncotype21Proxy(spec=golden_path, genefu_rescale=False)
    onc_false_rs = onc_false.predict_scores(expr_df)["rs"]
    onc_r_false = float(
        pearsonr(onc_false_rs, np.asarray(r_onc_out["do_scaling_false"]["score"], dtype=np.float64)).statistic
    )
    assert onc_r_false > 0.999, f"Oncotype-21 (do_scaling=False) parity r={onc_r_false:.6f} <= 0.999"
    np.testing.assert_allclose(
        onc_false_rs, np.asarray(r_onc_out["do_scaling_false"]["score"], dtype=np.float64), atol=1e-9
    )

    onc_true = Oncotype21Proxy(spec=golden_path, genefu_rescale=True)
    onc_true_rs = onc_true.predict_scores(expr_df)["rs"]
    onc_r_true = float(
        pearsonr(onc_true_rs, np.asarray(r_onc_out["do_scaling_true"]["score"], dtype=np.float64)).statistic
    )
    assert onc_r_true > 0.999, f"Oncotype-21 (do_scaling=True) parity r={onc_r_true:.6f} <= 0.999"
    np.testing.assert_allclose(
        onc_true_rs, np.asarray(r_onc_out["do_scaling_true"]["score"], dtype=np.float64), atol=1e-8
    )
