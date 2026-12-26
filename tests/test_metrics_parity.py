"""Pure-Python R golden-fixture parity & unit test suite for Stage 5 Slice S5.5.

ZERO R runtime calls: all R reference values are loaded deterministically from:
  - tests/fixtures/r_competing_risk_golden.json
  - tests/fixtures/r_genefu_golden.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.metrics.competing_risk_metrics import (
    aalen_johansen_cif,
    austin_competing_risk_calibration,
    binary_calibration_metrics,
    binary_dca,
    blanche_time_dependent_auc,
    check_ipcw_stability,
    competing_risk_dca,
    compute_aj_pseudo_observations,
    dersimonian_laird_meta,
    graf_ipcw_weights,
    ipcw_auroc_error_and_aurc,
    ipcw_brier_score,
    ipcw_brier_skill_score,
    kaplan_meier_censoring,
    paired_stratified_bootstrap,
    wolbers_truncated_c_index,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
CR_FIXTURE_PATH = FIXTURES_DIR / "r_competing_risk_golden.json"
GENEFU_FIXTURE_PATH = FIXTURES_DIR / "r_genefu_golden.json"


@pytest.fixture(scope="module")
def cr_golden() -> dict:
    assert CR_FIXTURE_PATH.is_file(), f"Missing fixture: {CR_FIXTURE_PATH}"
    with CR_FIXTURE_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def genefu_golden() -> dict:
    assert GENEFU_FIXTURE_PATH.is_file(), f"Missing fixture: {GENEFU_FIXTURE_PATH}"
    with GENEFU_FIXTURE_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 1. Exact R Golden-Fixture Parity (prodlim, riskRegression, timeROC, pec)
# ---------------------------------------------------------------------------
def test_prodlim_aalen_johansen_and_censoring_G_parity(cr_golden: dict) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    eval_times = np.asarray(cr_golden["prodlim"]["eval_times"], dtype=np.float64)

    aj_c1 = aalen_johansen_cif(times, events, cause=1, eval_times=eval_times)
    aj_c2 = aalen_johansen_cif(times, events, cause=2, eval_times=eval_times)
    g_est = kaplan_meier_censoring(times, events)
    g_vals = g_est.eval_right(eval_times)

    ref_c1 = np.asarray(cr_golden["prodlim"]["aj_cif_cause1"], dtype=np.float64)
    ref_c2 = np.asarray(cr_golden["prodlim"]["aj_cif_cause2"], dtype=np.float64)
    ref_g = np.asarray(cr_golden["prodlim"]["censoring_survival_G"], dtype=np.float64)

    np.testing.assert_allclose(aj_c1, ref_c1, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(aj_c2, ref_c2, atol=1e-6, rtol=0.0)
    np.testing.assert_allclose(g_vals, ref_g, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize(
    "case_key,pred_key,cause,tau",
    [
        ("cause1_tau2", "pred_c1_2y", 1, 2.0),
        ("cause1_tau5", "pred_c1_5y", 1, 5.0),
        ("cause1_tau5_weak", "pred_c1_5y_weak", 1, 5.0),
        ("cause2_tau5", "pred_c2_5y", 2, 5.0),
    ],
)
def test_riskregression_brier_bss_and_auc_parity(
    cr_golden: dict, case_key: str, pred_key: str, cause: int, tau: float
) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    preds = np.asarray(cr_golden["data"][pred_key], dtype=np.float64)
    ref = cr_golden["riskRegression_Score"][case_key]

    bs = ipcw_brier_score(times, events, preds, tau=tau, cause=cause)
    bss = ipcw_brier_skill_score(times, events, preds, tau=tau, cause=cause)
    auc_def_i = blanche_time_dependent_auc(times, events, preds, tau=tau, cause=cause, definition="i")

    assert abs(bs - ref["brier"]) < 1e-6, f"{case_key} Brier diff: {abs(bs - ref['brier'])}"
    assert abs(bss - ref["ipa"]) < 1e-6, f"{case_key} BSS/IPA diff: {abs(bss - ref['ipa'])}"
    assert abs(auc_def_i - ref["auc"]) < 1e-6, f"{case_key} AUC diff: {abs(auc_def_i - ref['auc'])}"


@pytest.mark.parametrize(
    "case_key,pred_key,cause,tau",
    [
        ("cause1_tau2", "pred_c1_2y", 1, 2.0),
        ("cause1_tau5", "pred_c1_5y", 1, 5.0),
        ("cause2_tau5", "pred_c2_5y", 2, 5.0),
    ],
)
def test_timeroc_blanche_def_i_and_def_ii_parity(
    cr_golden: dict, case_key: str, pred_key: str, cause: int, tau: float
) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    preds = np.asarray(cr_golden["data"][pred_key], dtype=np.float64)
    ref = cr_golden["timeROC"][case_key]

    auc_def_i = blanche_time_dependent_auc(times, events, preds, tau=tau, cause=cause, definition="i")
    auc_def_ii = blanche_time_dependent_auc(times, events, preds, tau=tau, cause=cause, definition="ii")

    # In R timeROC::timeROC, AUC_2 = Def (i) [controls = T>tau U competing<=tau]
    # and AUC_1 = Def (ii) [controls = T>tau only].
    assert abs(auc_def_i - ref["AUC_2"]) < 1e-6, f"{case_key} Def(i)/AUC_2 diff: {abs(auc_def_i - ref['AUC_2'])}"
    assert abs(auc_def_ii - ref["AUC_1"]) < 1e-6, f"{case_key} Def(ii)/AUC_1 diff: {abs(auc_def_ii - ref['AUC_1'])}"
    assert abs(auc_def_i - ref["def_i"]) < 1e-6
    assert abs(auc_def_ii - ref["def_ii"]) < 1e-6


@pytest.mark.parametrize(
    "case_key,pred_key,cause,tau",
    [
        ("cause1_tau2", "pred_c1_2y", 1, 2.0),
        ("cause1_tau5", "pred_c1_5y", 1, 5.0),
        ("cause2_tau5", "pred_c2_5y", 2, 5.0),
    ],
)
def test_wolbers_truncated_c_index_parity(
    cr_golden: dict, case_key: str, pred_key: str, cause: int, tau: float
) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    preds = np.asarray(cr_golden["data"][pred_key], dtype=np.float64)
    ref_c = float(cr_golden["pec_cindex_wolbers"][case_key])

    c_idx = wolbers_truncated_c_index(times, events, preds, tau=tau, cause=cause)
    assert 0.5 < c_idx < 1.0
    assert abs(c_idx - ref_c) < 1e-6, f"{case_key} C-index diff: py={c_idx:.10f} vs R={ref_c:.10f}"

    # Sanity bounds: constant predictions -> 0.5; reversed predictions -> 1 - c_idx
    c_const = wolbers_truncated_c_index(times, events, np.full_like(preds, 0.25), tau=tau, cause=cause)
    c_rev = wolbers_truncated_c_index(times, events, -preds, tau=tau, cause=cause)
    assert abs(c_const - 0.5) < 1e-12
    assert abs((c_idx + c_rev) - 1.0) < 1e-12


def test_aj_pseudo_observations_exact_vs_bruteforce(cr_golden: dict) -> None:
    # Subset of 80 observations including the tied times at 1.50 and 3.25
    times = np.asarray(cr_golden["data"]["times"][:100], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"][:100], dtype=np.int64)
    tau = 5.0

    fast_theta = compute_aj_pseudo_observations(times, events, tau=tau, cause=1)
    n = times.size
    f_full = float(aalen_johansen_cif(times, events, cause=1, eval_times=tau))
    brute_theta = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        f_loo = float(aalen_johansen_cif(times[mask], events[mask], cause=1, eval_times=tau))
        brute_theta[i] = n * f_full - (n - 1) * f_loo

    np.testing.assert_allclose(fast_theta, brute_theta, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. GATE V1 CARRY-FORWARD CRITICAL: Censored Zero-Weight Invariance
# ---------------------------------------------------------------------------
def test_gate_v1_ipcw_auroc_error_and_aurc_strict_zero_weight_on_censored(cr_golden: dict) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    preds = np.asarray(cr_golden["data"]["pred_c1_5y"], dtype=np.float64)
    tau = 5.0

    # Construct informative uncertainty correlated with true error
    rng = np.random.default_rng(123)
    y_ind = ((times <= tau) & (events == 1)).astype(np.float64)
    true_err = np.abs(y_ind - preds)
    uncertainty = true_err + rng.normal(0.0, 0.15, size=times.size)
    uncertainty = np.clip(uncertainty, 0.01, 2.0)

    # Verify Graf IPCW weights are STRICTLY 0.0 on all patients censored <= tau
    w = graf_ipcw_weights(times, events, tau=tau)
    cens_before_tau = (times <= tau) & (events == 0)
    assert np.sum(cens_before_tau) > 10, "Fixture must have substantial early censoring"
    assert np.all(w[cens_before_tau] == 0.0)
    assert np.all(w[~cens_before_tau] > 0.0)

    base = ipcw_auroc_error_and_aurc(times, events, preds, uncertainty, tau=tau, cause=1)
    assert base["stable"] is True
    assert base["auroc_error"] > 0.70
    assert base["aurc_beats_random"] is True
    assert base["aurc"] < base["aurc_random"]
    assert base["n_censored_zero_weight"] == int(np.sum(cens_before_tau))

    # Arbitrary extreme perturbations on ALL patients right-censored <= tau
    for p_val, u_val in [(0.0, 0.0), (1.0, 1.0), (1e6, 1e6), (-1e6, -1e6), (0.9999, 1e9)]:
        p_pert = preds.copy()
        u_pert = uncertainty.copy()
        p_pert[cens_before_tau] = p_val
        u_pert[cens_before_tau] = u_val

        res_pert = ipcw_auroc_error_and_aurc(times, events, p_pert, u_pert, tau=tau, cause=1)
        assert res_pert["q_75"] - base["q_75"] == 0.0
        assert res_pert["auroc_error"] - base["auroc_error"] == 0.0
        assert res_pert["aurc"] - base["aurc"] == 0.0
        assert res_pert["aurc_random"] - base["aurc_random"] == 0.0


# ---------------------------------------------------------------------------
# 3. IPCW Stability Gate (G(tau) >= 0.05 AND n_at_risk(tau) >= 20)
# ---------------------------------------------------------------------------
def test_ipcw_stability_gate_enforcement(cr_golden: dict) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    preds = np.asarray(cr_golden["data"]["pred_c1_5y"], dtype=np.float64)

    # Healthy horizon
    ok = check_ipcw_stability(times, events, tau=2.0)
    assert ok["stable"] is True
    assert ok["g_tau"] >= 0.05
    assert ok["n_at_risk"] >= 20
    assert ok["reason"] is None

    # Violate n_at_risk < 20 (very late horizon beyond almost all follow-up)
    late_tau = float(np.quantile(times, 0.96))  # ~12 patients left at risk (< 20)
    fail_risk = check_ipcw_stability(times, events, tau=late_tau)
    assert fail_risk["stable"] is False
    assert fail_risk["n_at_risk"] < 20
    assert np.isnan(ipcw_brier_score(times, events, preds, tau=late_tau, enforce_stability=True))
    assert np.isnan(ipcw_brier_skill_score(times, events, preds, tau=late_tau, enforce_stability=True))
    assert np.isnan(blanche_time_dependent_auc(times, events, preds, tau=late_tau, enforce_stability=True))
    assert np.isnan(wolbers_truncated_c_index(times, events, preds, tau=late_tau, enforce_stability=True))

    # Violate G(tau) < 0.05 while keeping n_at_risk >= 20
    t_heavy = np.concatenate([np.linspace(0.1, 1.9, 500), np.linspace(2.5, 5.0, 25)])
    e_heavy = np.concatenate([np.zeros(500, dtype=np.int64), np.ones(25, dtype=np.int64)])
    fail_g = check_ipcw_stability(t_heavy, e_heavy, tau=2.0)
    assert fail_g["n_at_risk"] == 25
    assert fail_g["g_tau"] < 0.05
    assert fail_g["stable"] is False


# ---------------------------------------------------------------------------
# 4. Austin Competing-Risk Calibration & Binary Calibration
# ---------------------------------------------------------------------------
def test_austin_competing_risk_calibration_and_adaptive_bins(cr_golden: dict) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    preds_5y = np.asarray(cr_golden["data"]["pred_c1_5y"], dtype=np.float64)
    preds_2y = np.asarray(cr_golden["data"]["pred_c1_2y"], dtype=np.float64)

    cal_5y = austin_competing_risk_calibration(times, events, preds_5y, tau=5.0, cause=1)
    assert np.isfinite(cal_5y["citl"])
    assert 0.5 < cal_5y["slope"] < 1.6
    assert 0.0 <= cal_5y["ici"] < 0.15
    assert 0.0 <= cal_5y["ece"] < 0.15
    assert cal_5y["n_bins"] == (10 if cal_5y["n_events"] >= 50 else 5)

    # Test adaptive 5-bin rule when N_events < 50
    small_cal = austin_competing_risk_calibration(times[:80], events[:80], preds_2y[:80], tau=2.0, cause=1)
    assert small_cal["n_events"] < 50
    assert small_cal["n_bins"] == 5

    # Test 10-bin rule on larger well-calibrated synthetic cohort (N_events >= 50)
    rng = np.random.default_rng(77)
    n_big = 800
    x = rng.normal(size=n_big)
    r1 = 0.12 * np.exp(0.7 * x)
    r2 = 0.05 * np.exp(-0.2 * x)
    t1 = rng.exponential(1.0 / r1)
    t2 = rng.exponential(1.0 / r2)
    c = rng.uniform(3.0, 8.0, size=n_big)
    t_sim = np.minimum(np.minimum(t1, t2), c)
    e_sim = np.where(c < np.minimum(t1, t2), 0, np.where(t1 <= t2, 1, 2))
    p_true = (r1 / (r1 + r2)) * (1.0 - np.exp(-(r1 + r2) * 5.0))

    cal_big = austin_competing_risk_calibration(t_sim, e_sim, p_true, tau=5.0, cause=1)
    assert cal_big["n_events"] >= 50
    assert cal_big["n_bins"] == 10
    assert abs(cal_big["citl"]) < 0.15
    assert 0.85 <= cal_big["slope"] <= 1.15
    assert cal_big["ece"] < 0.06
    assert cal_big["ici"] < 0.06


def test_binary_calibration_metrics() -> None:
    rng = np.random.default_rng(99)
    n = 1500
    logit_p = rng.normal(-0.8, 1.1, size=n)
    p = 1.0 / (1.0 + np.exp(-logit_p))
    y = rng.binomial(1, p).astype(np.float64)

    cal_good = binary_calibration_metrics(y, p, n_bins=10)
    assert abs(cal_good["citl"]) < 0.15
    assert 0.85 <= cal_good["slope"] <= 1.15
    assert cal_good["ece"] < 0.04
    assert cal_good["ici"] < 0.04
    assert cal_good["n_bins"] == 10

    # Overconfident (extreme logits -> calibration slope < 0.6)
    p_over = 1.0 / (1.0 + np.exp(-2.5 * logit_p))
    cal_over = binary_calibration_metrics(y, p_over, n_bins=10)
    assert cal_over["slope"] < 0.55
    assert cal_over["ece"] > cal_good["ece"]


# ---------------------------------------------------------------------------
# 5. Competing-Risk DCA & Binary DCA
# ---------------------------------------------------------------------------
def test_competing_risk_and_binary_dca(cr_golden: dict) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    preds = np.asarray(cr_golden["data"]["pred_c1_5y"], dtype=np.float64)
    thresholds = np.array([0.10, 0.15, 0.20, 0.25, 0.30])

    dca_cr = competing_risk_dca(times, events, preds, tau=5.0, thresholds=thresholds, cause=1)
    assert np.all(dca_cr["treat_none"] == 0.0)
    # Well-informed model should outperform treat-all and treat-none across moderate thresholds
    assert np.all(dca_cr["net_benefit"] > dca_cr["treat_all"])
    assert np.all(dca_cr["net_benefit"] > 0.0)
    assert np.all(dca_cr["net_interventions_avoided_per_100"] > 0.0)

    # Binary DCA sanity
    rng = np.random.default_rng(101)
    logit_p = rng.normal(-1.2, 1.2, size=1000)
    p = 1.0 / (1.0 + np.exp(-logit_p))
    y = rng.binomial(1, p).astype(np.float64)
    dca_bin = binary_dca(y, p, thresholds=np.array([0.10, 0.20, 0.30]))
    assert np.all(dca_bin["net_benefit"] > dca_bin["treat_all"])
    assert np.all(dca_bin["net_benefit"] > dca_bin["treat_none"])
    assert np.all(dca_bin["net_interventions_avoided_per_100"] > 0.0)


# ---------------------------------------------------------------------------
# 6. DerSimonian-Laird Random-Effects Meta-Analysis
# ---------------------------------------------------------------------------
def test_dersimonian_laird_meta_analysis() -> None:
    # Homogeneous effects -> Q == 0, tau2 == 0, I2 == 0
    hom = dersimonian_laird_meta([0.05, 0.05, 0.05], [0.001, 0.002, 0.004])
    assert abs(hom["pooled_estimate"] - 0.05) < 1e-12
    assert hom["tau2"] == 0.0
    assert hom["i2"] == 0.0
    assert abs(hom["Q"]) < 1e-12
    expected_se = 1.0 / np.sqrt(1.0 / 0.001 + 1.0 / 0.002 + 1.0 / 0.004)
    assert abs(hom["se"] - expected_se) < 1e-12

    # Heterogeneous effects -> tau2 > 0, I2 > 0, RE SE > FE SE
    eff = np.array([0.01, 0.08, 0.14, 0.03])
    var = np.array([0.0004, 0.0005, 0.0006, 0.0004])
    het = dersimonian_laird_meta(eff, var)
    fe_se = 1.0 / np.sqrt(np.sum(1.0 / var))
    assert het["tau2"] > 0.0
    assert 0.0 < het["i2"] < 1.0
    assert het["se"] > fe_se
    assert het["ci_low"] < het["pooled_estimate"] < het["ci_high"]

    # Single-study edge case
    single = dersimonian_laird_meta([0.04], [0.0004])
    assert abs(single["pooled_estimate"] - 0.04) < 1e-12
    assert abs(single["se"] - 0.02) < 1e-12
    assert single["k"] == 1


# ---------------------------------------------------------------------------
# 7. Paired Stratified Bootstrap (Re-fitting G^(b) Inside Every Draw)
# ---------------------------------------------------------------------------
def test_paired_stratified_bootstrap_refits_censoring(cr_golden: dict) -> None:
    times = np.asarray(cr_golden["data"]["times"], dtype=np.float64)
    events = np.asarray(cr_golden["data"]["events"], dtype=np.int64)
    pred_strong = np.asarray(cr_golden["data"]["pred_c1_5y"], dtype=np.float64)
    pred_weak = np.asarray(cr_golden["data"]["pred_c1_5y_weak"], dtype=np.float64)

    expected_counts = {int(k): int(np.sum(events == k)) for k in (0, 1, 2)}
    observed_draws = []

    def metric_with_audit(t_b: np.ndarray, e_b: np.ndarray, p_b: np.ndarray) -> float:
        # Verify stratification preserves exact event/censoring counts in every draw
        for k, cnt in expected_counts.items():
            assert int(np.sum(e_b == k)) == cnt
        observed_draws.append(float(kaplan_meier_censoring(t_b, e_b).eval_right(5.0)))
        return blanche_time_dependent_auc(t_b, e_b, p_b, tau=5.0, cause=1, definition="i")

    res = paired_stratified_bootstrap(
        times, events, pred_strong, pred_weak, metric_with_audit, n_boot=120, seed=42
    )
    assert res["n_valid_boot"] == 120
    assert res["delta"] > 0.0
    assert res["ci_delta"][0] > 0.0
    assert res["p_value"] < 0.05
    # Verify G^(b)(5.0) actually varied across bootstrap draws (proving inside-draw refit)
    assert np.std(observed_draws) > 1e-4

    # Reproducibility check
    res2 = paired_stratified_bootstrap(
        times,
        events,
        pred_strong,
        pred_weak,
        lambda t_b, e_b, p_b: blanche_time_dependent_auc(t_b, e_b, p_b, tau=5.0, cause=1),
        n_boot=50,
        seed=42,
    )
    res3 = paired_stratified_bootstrap(
        times,
        events,
        pred_strong,
        pred_weak,
        lambda t_b, e_b, p_b: blanche_time_dependent_auc(t_b, e_b, p_b, tau=5.0, cause=1),
        n_boot=50,
        seed=42,
    )
    assert res2["ci_delta"] == res3["ci_delta"]


# ---------------------------------------------------------------------------
# 8. Fixture Integrity Check for r_genefu_golden.json
# ---------------------------------------------------------------------------
def test_r_genefu_golden_fixture_integrity(genefu_golden: dict) -> None:
    meta = genefu_golden["metadata"]
    assert meta["n_samples"] == 60
    assert meta["n_genes"] >= 100
    assert "R" in meta["package_versions"]
    assert "genefu" in meta["package_versions"]

    expr = genefu_golden["expression"]
    mat = np.asarray(expr["matrix"], dtype=np.float64)
    assert mat.shape == (60, meta["n_genes"])
    assert np.all(np.isfinite(mat))

    sigs = genefu_golden["signatures"]
    assert set(sigs.keys()) == {"pam50", "mammaprint70", "oncotype21"}

    # PAM50
    pam = sigs["pam50"]
    assert len(pam["centroids"]) == 50
    assert len(pam["outputs"]["subtype"]) == 60
    assert len(set(pam["outputs"]["subtype"])) == 5  # All 5 PAM50 subtypes represented

    # MammaPrint-70
    mp70 = sigs["mammaprint70"]
    assert mp70["n_signature_rows"] == 70
    assert len(mp70["gene_table"]) == 70
    scores_mp = np.asarray(mp70["outputs"]["std_none"]["score"], dtype=np.float64)
    assert scores_mp.shape == (60,)
    assert np.all(np.isfinite(scores_mp))
    assert np.std(scores_mp) > 0.05

    # Oncotype-21
    onco = sigs["oncotype21"]
    assert onco["n_signature_rows"] == 21
    assert len(onco["gene_table"]) == 21
    scores_onco = np.asarray(onco["outputs"]["do_scaling_true"]["score"], dtype=np.float64)
    assert scores_onco.shape == (60,)
    assert np.all(np.isfinite(scores_onco))
    assert np.std(scores_onco) > 1.0
