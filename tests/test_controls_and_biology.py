"""Fast CPU unit tests for Stage 5 Slice S5.7 (src/eval/controls_and_biology.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.contracts import CORE_ORGANS, SHORTCUT_PROBE_MAX_AUROC, Verdict
from src.eval.controls_and_biology import (
    BANNED_CONTAMINATED_MSIGDB_SETS,
    CANONICAL_MSG_SUPPRESSORS,
    DEFAULT_METMAP_VIEWS,
    aggregate_deep_ensemble,
    apply_meta_pcna_residualizer,
    apply_symmetric_depmap_universe_filter,
    benjamini_hochberg_fdr,
    build_direction_split_reference_sets,
    classify_experiment_verdict,
    classify_experiment_verdict_detailed,
    compute_ipcw_auroc_error_and_aurc,
    compute_pathway_ablation_attributions,
    compute_singscore_n1,
    dual_proliferation_ablation_audit,
    evaluate_metmap_zeroshot,
    fit_meta_pcna_residualizer,
    ipcw_conformal_survival_lower_bounds,
    load_meta_pcna_genes,
    multivariable_meta_pcna_cox_check,
    run_depmap_chronos_regression,
    run_gene_panel_shortcut_probe,
    run_modality_mask_shortcut_probe,
    run_venet_random_signature_null,
    sample_4d_matched_nulls,
    split_conformal_binary_intervals,
)


# ---------------------------------------------------------------------------
# 1. Venet (2011) Random Signatures & meta-PCNA Controls
# ---------------------------------------------------------------------------
class TestVenetAndMetaPCNA:
    def test_load_real_meta_pcna_129_symbols(self) -> None:
        genes = load_meta_pcna_genes("data/venet_meta_pcna_131.json")
        assert len(genes) == 129
        assert len(set(genes)) == 129
        assert "PCNA" in genes
        assert "MKI67" in genes
        assert "TOP2A" in genes
        assert "AURKA" in genes

    def test_singscore_strictly_n1_sample_invariance(self) -> None:
        rng = np.random.default_rng(7)
        genes = [f"G{i}" for i in range(100)]
        df = pd.DataFrame(rng.normal(size=(20, 100)), columns=genes)
        sig = genes[:15]

        s_orig = compute_singscore_n1(df, sig)
        assert np.all((s_orig >= -0.5) & (s_orig <= 0.5))

        # Mutate rows 1..19 drastically; row 0 score MUST be bit-for-bit invariant
        df_mod = df.copy()
        df_mod.iloc[1:, :] = rng.normal(loc=50.0, scale=20.0, size=(19, 100))
        s_mod = compute_singscore_n1(df_mod, sig)
        np.testing.assert_allclose(s_orig[0], s_mod[0], rtol=0.0, atol=1e-15)

        # Single-row call equals batch row 0
        s_single = compute_singscore_n1(df.iloc[[0]], sig)
        np.testing.assert_allclose(s_orig[0], s_single[0], rtol=0.0, atol=1e-15)

    def test_venet_random_signature_exact_p_emp_formula(self) -> None:
        rng = np.random.default_rng(123)
        n_samples, n_genes = 80, 200
        genes = [f"G{i}" for i in range(n_genes)]
        y = rng.normal(size=n_samples)
        X = rng.normal(size=(n_samples, n_genes))
        # Inject strong signal into first 15 genes
        X[:, :15] += 2.0 * y[:, None]
        expr_df = pd.DataFrame(X, columns=genes)

        def score_fn(sig_scores: np.ndarray) -> float:
            r, _ = stats.spearmanr(sig_scores, y)
            return float(abs(r))

        res = run_venet_random_signature_null(
            expr_df=expr_df,
            n_genes_sig=15,
            score_fn=score_fn,
            n_random=100,
            seed=42,
            obs_genes=genes[:15],
        )
        assert res.n_random == 100
        assert len(res.null_metrics) == 100
        expected_p = (1 + int(np.sum(res.null_metrics >= res.obs_metric))) / 101.0
        assert res.p_emp == pytest.approx(expected_p, abs=1e-15)
        assert res.p_emp == pytest.approx(1.0 / 101.0, abs=1e-15)
        assert res.passed is True

        # Exact boundary check via compute_p_emp
        median_null = float(np.median(res.null_metrics))
        n_ge = int(np.sum(res.null_metrics >= median_null))
        assert res.compute_p_emp(median_null) == pytest.approx((1 + n_ge) / 101.0, abs=1e-15)

    def test_leak_free_meta_pcna_residualizer(self) -> None:
        rng = np.random.default_rng(99)
        n_train, n_test, n_genes = 150, 80, 40
        genes = [f"G{i}" for i in range(n_genes)]

        m_train = rng.normal(size=n_train)
        m_test = rng.normal(loc=0.5, scale=1.2, size=n_test)
        true_slopes = rng.uniform(-2.0, 2.0, size=n_genes)
        true_means = rng.uniform(4.0, 10.0, size=n_genes)

        X_train = pd.DataFrame(
            true_means[None, :] + m_train[:, None] * true_slopes[None, :] + rng.normal(scale=0.5, size=(n_train, n_genes)),
            columns=genes,
        )
        X_test = pd.DataFrame(
            true_means[None, :] + m_test[:, None] * true_slopes[None, :] + rng.normal(scale=0.5, size=(n_test, n_genes)),
            columns=genes,
        )

        # Fit strictly on train
        resid_model = fit_meta_pcna_residualizer(X_train, m_train)
        X_train_resid = apply_meta_pcna_residualizer(X_train, m_train, resid_model)
        X_test_resid = apply_meta_pcna_residualizer(X_test, m_test, resid_model)

        # On train: correlation with meta_pcna must vanish identically for EVERY gene
        train_corrs = [abs(np.corrcoef(X_train_resid[g], m_train)[0, 1]) for g in genes]
        assert max(train_corrs) < 1e-12

        # On test: strong correlation is drastically removed without refitting
        raw_test_corrs = [abs(np.corrcoef(X_test[g], m_test)[0, 1]) for g in genes]
        resid_test_corrs = [abs(np.corrcoef(X_test_resid[g], m_test)[0, 1]) for g in genes]
        assert np.mean(raw_test_corrs) > 0.70
        assert np.mean(resid_test_corrs) < 0.15

        # Prove zero test-set refitting: transforming a 1-row test slice matches batch row 0 bit-for-bit
        single_row_resid = apply_meta_pcna_residualizer(X_test.iloc[[0]], m_test[:1], resid_model)
        np.testing.assert_allclose(
            single_row_resid.to_numpy(), X_test_resid.iloc[[0]].to_numpy(), rtol=0.0, atol=1e-15
        )

    def test_multivariable_meta_pcna_cox_check(self) -> None:
        rng = np.random.default_rng(17)
        n = 400
        meta_pcna = rng.normal(size=n)
        indep_signal = rng.normal(size=n)
        clin_stage = rng.integers(1, 4, size=n).astype(float)

        # True hazard depends on indep_signal + meta_pcna + stage
        lin_pred = 0.8 * indep_signal + 0.5 * meta_pcna + 0.4 * clin_stage
        t_event = rng.exponential(scale=np.exp(-lin_pred))
        t_cens = rng.exponential(scale=2.5, size=n)
        times = np.minimum(t_event, t_cens)
        events = (t_event <= t_cens).astype(int)

        # Independent predictor passes
        res_pass = multivariable_meta_pcna_cox_check(
            times=times,
            events=events,
            pred_score=indep_signal + 0.4 * meta_pcna,
            meta_pcna_score=meta_pcna,
            clinical_covariates=pd.DataFrame({"stage": clin_stage}),
        )
        assert res_pass.passed is True
        assert res_pass.p_value < 1e-4
        assert res_pass.hr > 1.3

        # Pure meta-PCNA proxy + noise fails after meta-PCNA adjustment
        pure_prolif_proxy = meta_pcna + rng.normal(scale=0.5, size=n)
        res_fail = multivariable_meta_pcna_cox_check(
            times=times,
            events=events,
            pred_score=pure_prolif_proxy,
            meta_pcna_score=meta_pcna,
            clinical_covariates=pd.DataFrame({"stage": clin_stage}),
        )
        assert res_fail.passed is False
        assert res_fail.p_value > 0.05


# ---------------------------------------------------------------------------
# 2. Shortcut & Leakage Tripwire Probes
# ---------------------------------------------------------------------------
class TestShortcutProbes:
    def test_modality_mask_probe_pass_and_fail(self) -> None:
        rng = np.random.default_rng(21)
        n = 300
        folds = np.arange(n) % 5
        y = rng.integers(0, 2, size=n)

        # Clean: modality flags independent of y
        clean_flags = rng.integers(0, 2, size=(n, 6))
        res_clean = run_modality_mask_shortcut_probe(clean_flags, y, folds)
        assert res_clean.passed is True
        assert res_clean.tripwire_triggered is False
        assert res_clean.oof_auroc <= SHORTCUT_PROBE_MAX_AUROC

        # Leaky: modality 2 strongly encodes y
        leaky_flags = clean_flags.copy()
        flip = rng.random(n) < 0.85
        leaky_flags[:, 2] = np.where(flip, y, 1 - y)
        res_leaky = run_modality_mask_shortcut_probe(leaky_flags, y, folds)
        assert res_leaky.passed is False
        assert res_leaky.tripwire_triggered is True
        assert res_leaky.oof_auroc > 0.75

    def test_gene_panel_probe_pass_and_fail(self) -> None:
        rng = np.random.default_rng(22)
        n = 300
        folds = np.arange(n) % 5
        y = rng.integers(0, 2, size=n)

        # Clean: random panel assignment
        panels_clean = rng.choice(["IMPACT341", "IMPACT410", "IMPACT468"], size=n)
        res_clean = run_gene_panel_shortcut_probe(panels_clean, y, folds)
        assert res_clean.passed is True
        assert res_clean.oof_auroc <= SHORTCUT_PROBE_MAX_AUROC

        # Leaky: panel version predicts y
        panels_leaky = np.where(
            y == 1,
            rng.choice(["IMPACT468", "IMPACT410"], size=n, p=[0.85, 0.15]),
            rng.choice(["IMPACT341", "IMPACT410"], size=n, p=[0.80, 0.20]),
        )
        res_leaky = run_gene_panel_shortcut_probe(panels_leaky, y, folds)
        assert res_leaky.passed is False
        assert res_leaky.tripwire_triggered is True
        assert res_leaky.oof_auroc > 0.75


# ---------------------------------------------------------------------------
# 3. Deep Ensemble UQ, Split-Conformal & IPCW Conformalized Survival
# ---------------------------------------------------------------------------
class TestEnsembleUQAndConformal:
    def test_deep_ensemble_uq_properties_and_mahalanobis(self) -> None:
        rng = np.random.default_rng(31)
        # Identical members -> JS div == 0, logit SD == 0, epistemic var == 0
        p0 = rng.uniform(0.05, 0.95, size=(50,))
        identical = np.tile(p0[None, :], (5, 1))
        uq_id = aggregate_deep_ensemble(identical)
        np.testing.assert_allclose(uq_id.js_divergence, 0.0, atol=1e-12)
        np.testing.assert_allclose(uq_id.logit_sd, 0.0, atol=1e-12)
        np.testing.assert_allclose(uq_id.epistemic_var, 0.0, atol=1e-12)
        np.testing.assert_allclose(uq_id.aleatoric_var + uq_id.epistemic_var, uq_id.total_var, atol=1e-12)

        # Disagreeing members -> JS div > 0, logit SD > 0, law of total variance holds
        disagree = np.clip(p0[None, :] + rng.normal(scale=0.15, size=(5, 50)), 0.01, 0.99)
        train_z = rng.normal(loc=0.0, scale=1.0, size=(200, 16))
        test_z_id = rng.normal(loc=0.0, scale=1.0, size=(25, 16))
        test_z_ood = rng.normal(loc=4.0, scale=1.0, size=(25, 16))
        test_z = np.vstack([test_z_id, test_z_ood])

        uq_dis = aggregate_deep_ensemble(disagree, member_latents=test_z, train_latents=train_z)
        assert np.all(uq_dis.js_divergence >= 0.0)
        assert float(np.mean(uq_dis.js_divergence)) > 0.005
        assert np.all(uq_dis.logit_sd > 0.0)
        np.testing.assert_allclose(
            uq_dis.aleatoric_var + uq_dis.epistemic_var, uq_dis.total_var, atol=1e-12
        )
        assert uq_dis.mahalanobis_distance is not None
        assert float(np.mean(uq_dis.mahalanobis_distance[25:])) > 3.0 * float(
            np.mean(uq_dis.mahalanobis_distance[:25])
        )

    def test_split_conformal_binary_coverage(self) -> None:
        rng = np.random.default_rng(41)
        n_cal, n_test = 600, 1000
        alpha = 0.10

        p_true_cal = rng.uniform(0.05, 0.95, size=n_cal)
        y_cal = rng.binomial(1, p_true_cal)
        p_hat_cal = np.clip(p_true_cal + rng.normal(scale=0.05, size=n_cal), 0.01, 0.99)

        p_true_test = rng.uniform(0.05, 0.95, size=n_test)
        y_test = rng.binomial(1, p_true_test)
        p_hat_test = np.clip(p_true_test + rng.normal(scale=0.05, size=n_test), 0.01, 0.99)

        res = split_conformal_binary_intervals(p_hat_cal, y_cal, p_hat_test, alpha=alpha)
        in_interval = (y_test >= res.lower - 1e-12) & (y_test <= res.upper + 1e-12)
        in_set = np.where(y_test == 1, res.include_one, res.include_zero)
        np.testing.assert_array_equal(in_interval, in_set)

        emp_coverage = float(np.mean(in_interval))
        assert emp_coverage >= 1.0 - alpha - 0.03

    def test_ipcw_conformal_survival_lower_bounds_coverage(self) -> None:
        rng = np.random.default_rng(51)
        n_cal, n_test = 1000, 1000
        tau = 5.0
        alpha = 0.10

        # True survival times T ~ exp(linear predictor + noise), with ~35% random right censoring
        x_cal = rng.normal(size=n_cal)
        t_true_cal = np.exp(1.2 + 0.5 * x_cal + rng.normal(scale=0.4, size=n_cal))
        c_cal = rng.exponential(scale=8.0, size=n_cal)
        obs_t_cal = np.minimum(t_true_cal, c_cal)
        obs_e_cal = (t_true_cal <= c_cal).astype(int)
        pred_time_cal = np.minimum(np.exp(1.2 + 0.5 * x_cal), tau)

        x_test = rng.normal(size=n_test)
        t_true_test = np.exp(1.2 + 0.5 * x_test + rng.normal(scale=0.4, size=n_test))
        pred_time_test = np.minimum(np.exp(1.2 + 0.5 * x_test), tau)

        res = ipcw_conformal_survival_lower_bounds(
            cal_times=obs_t_cal,
            cal_events=obs_e_cal,
            cal_scores=pred_time_cal,
            test_scores=pred_time_test,
            tau=tau,
            alpha=alpha,
        )
        assert res.ipcw_stable is True
        assert np.all((res.lower_bounds >= 0.0) & (res.lower_bounds <= tau))
        assert float(np.mean(res.lower_bounds)) > 0.5  # non-trivial lower bounds

        # Coverage on true survival times must achieve >= 1 - alpha - finite-sample slack
        coverage = float(np.mean(t_true_test >= res.lower_bounds))
        assert coverage >= 1.0 - alpha - 0.03

    def test_ipcw_auroc_error_and_aurc(self) -> None:
        rng = np.random.default_rng(52)
        n = 500
        tau = 5.0
        t_true = rng.exponential(scale=4.0, size=n)
        c_time = rng.exponential(scale=10.0, size=n)
        times = np.minimum(t_true, c_time)
        events = (t_true <= c_time).astype(int)

        # True event indicator at tau, with noisy predictions whose error scales with uncertainty
        y_true_tau = (t_true <= tau).astype(float)
        uncertainty = rng.uniform(0.05, 1.0, size=n)
        noise = rng.normal(scale=0.5 * uncertainty)
        pred_cif = np.clip(0.35 + 0.3 * y_true_tau + noise, 0.01, 0.99)

        # Make uncertainty directly correlated with absolute error
        abs_err = np.abs(y_true_tau - pred_cif)
        informative_u = abs_err + rng.normal(scale=0.10, size=n)
        res = compute_ipcw_auroc_error_and_aurc(times, events, pred_cif, informative_u, tau=tau)
        assert res.ipcw_stable is True
        assert res.auroc_error > 0.75
        assert res.aurc_gain > 0.0


# ---------------------------------------------------------------------------
# 4. Counterfactual Pathway Attribution & Dual Proliferation Audit
# ---------------------------------------------------------------------------
class TestPathwayAttributionAndDualProlif:
    def test_pathway_ablation_and_dual_proliferation_audit(self) -> None:
        rng = np.random.default_rng(61)
        pathways = [
            "HALLMARK_E2F_TARGETS",
            "HALLMARK_G2M_CHECKPOINT",
            "HALLMARK_EMT",
            "HALLMARK_HYPOXIA",
            "REACTOME_STING",
            "HALLMARK_CHOLESTEROL_HOMEOSTASIS",
            "HALLMARK_OXPHOS",
            "HALLMARK_GLYCOLYSIS",
            "HALLMARK_ANGIOGENESIS",
            "HALLMARK_DNA_REPAIR",
        ]
        X = pd.DataFrame(rng.uniform(0.5, 1.5, size=(40, len(pathways))), columns=pathways)
        weights = np.array([0.9, 0.8, 0.7, 0.6, 0.55, 0.5, -0.4, 0.1, 0.05, 0.02])

        def predict_fn(df: pd.DataFrame) -> np.ndarray:
            return df.to_numpy(dtype=np.float64) @ weights

        attr = compute_pathway_ablation_attributions(
            predict_fn, X, {p: p for p in pathways}
        )
        assert attr.mean_attributions["HALLMARK_E2F_TARGETS"] > 0.7
        assert attr.mean_attributions["HALLMARK_EMT"] > 0.5
        assert attr.mean_attributions["HALLMARK_OXPHOS"] < -0.3

        # Build 4 cohorts with consistent non-prolif biology across both blocks
        base_vec = pd.Series(weights, index=pathways)
        cohorts_base = {f"C{i}": base_vec + rng.normal(scale=0.04, size=len(pathways)) for i in range(4)}
        cohorts_mask = {
            f"C{i}": base_vec.copy().where(~base_vec.index.isin(["HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT"]), 0.0)
            + rng.normal(scale=0.04, size=len(pathways))
            for i in range(4)
        }
        cohorts_resid = {
            f"C{i}": 0.9 * cohorts_mask[f"C{i}"] + rng.normal(scale=0.03, size=len(pathways))
            for i in range(4)
        }

        cptac_prot = {p: float(base_vec[p] * 0.8) for p in pathways[2:]}
        cptac_phospho = {p: float(base_vec[p] * 0.7) for p in pathways[2:]}
        biphasic = {
            "cgas_sting": {
                "high_cin": rng.normal(loc=0.4, scale=0.1, size=30),
                "low_cin": rng.normal(loc=-0.3, scale=0.1, size=30),
            },
            "tgf_beta": {
                "breast": rng.normal(loc=0.35, scale=0.1, size=30),
                "crc_pdac": rng.normal(loc=-0.25, scale=0.1, size=30),
            },
        }

        audit = dual_proliferation_ablation_audit(
            cohort_attributions_base=cohorts_base,
            cohort_attributions_pathway_masked=cohorts_mask,
            cohort_attributions_meta_pcna_resid=cohorts_resid,
            cptac3_protein_attributions=cptac_prot,
            cptac3_phospho_attributions=cptac_phospho,
            biphasic_diagnostics_data=biphasic,
        )
        assert audit.cross_cohort_stability_rho > 0.80
        assert audit.meta_pcna_signal_collapsed is False
        assert audit.cptac3_concordant is True
        assert audit.biphasic_polarity_resolved is True
        assert audit.biphasic_diagnostics["cgas_sting"]["polarity_inverted"] is True
        assert audit.biphasic_diagnostics["tgf_beta"]["polarity_divergent"] is True
        assert audit.n_non_prolif_programs_surviving >= 2


# ---------------------------------------------------------------------------
# 5. Zero-Shot MetMap 500 4-View CCLE Evaluator
# ---------------------------------------------------------------------------
class TestMetMapZeroshot:
    def test_metmap_4view_signal_recovery_confounder_null_and_kidney_control(self) -> None:
        rng = np.random.default_rng(71)
        n = 240
        ids = [f"ACH-{i:06d}" for i in range(n)]
        lineages = rng.choice(["Lung", "Breast", "Melanoma", "CNS", "Bowel"], size=n)
        lin_eff = pd.Series(lineages).map({"Lung": 0.4, "Breast": 0.1, "Melanoma": 0.8, "CNS": 0.2, "Bowel": -0.3}).to_numpy()
        growth = rng.normal(size=n)
        dt = -0.7 * growth + rng.normal(scale=0.3, size=n)
        meta_pcna = 0.8 * growth + rng.normal(scale=0.3, size=n)

        jin_origin = np.array(["primary"] * 150 + ["metastasis"] * 90)
        pure_origin = np.array(["primary"] * 130 + ["mixed"] * 20 + ["metastasis"] * 90)
        depmap_origin = np.array(["Primary"] * 140 + ["Metastasis"] * 100)

        annotation_df = pd.DataFrame(
            {
                "depmap_id": ids,
                "OncotreeLineage": lineages,
                "CRISPRInferredModelGrowthRate": growth,
                "doubling_time": dt,
                "meta_pcna": meta_pcna,
                "corrected_site_of_origin": jin_origin,
                "primary_met_3category": pure_origin,
                "PrimaryOrMetastasis": depmap_origin,
            }
        )

        # True metastasis biology orthogonal to lineage + growth
        bio_all5 = rng.normal(size=n)
        bio_brain = rng.normal(size=n)
        bio_lung = rng.normal(size=n)
        bio_bone = rng.normal(size=n)

        # MetMap outcomes:
        # - All 5, Brain, Lung have real intrinsic biology + lineage + growth
        # - Liver is pure growth confounder (no biology)
        # - Kidney is arterial perfusion noise + general hematogenous fitness (bio_all5), orthogonal to kidney head
        metmap_rows = []
        target_vals = {
            "All 5": 0.7 * bio_all5 + 0.6 * lin_eff + 0.7 * growth + rng.normal(scale=0.5, size=n),
            "Brain": 0.8 * bio_brain + 0.5 * lin_eff + 0.5 * growth + rng.normal(scale=0.5, size=n),
            "Lung": 0.7 * bio_lung + 0.4 * lin_eff + 0.5 * growth + rng.normal(scale=0.5, size=n),
            "Bone": 0.2 * bio_bone + 0.4 * lin_eff + 0.6 * growth + rng.normal(scale=0.7, size=n),
            "Liver": 0.9 * growth + 0.6 * lin_eff + rng.normal(scale=0.5, size=n),  # pure confounder!
            "Kidney": 0.5 * bio_all5 + 0.4 * growth + rng.normal(scale=0.7, size=n),
        }
        for tgt, vals in target_vals.items():
            for i, cid in enumerate(ids):
                metmap_rows.append(
                    {
                        "depmap_id": cid,
                        "target": tgt,
                        "mean": float(vals[i]),
                        "penetrance": float(1.0 / (1.0 + np.exp(-vals[i]))),
                    }
                )
        metmap_df = pd.DataFrame(metmap_rows)

        # Build all 4 views (RNA_DNA has strong biology; liver score is pure growth confounder!)
        score_frames = []
        for view in DEFAULT_METMAP_VIEWS:
            scale = 1.0 if view == "RNA_DNA" else 0.7
            score_frames.append(
                pd.DataFrame(
                    {
                        "depmap_id": ids,
                        "view": view,
                        "p_met": scale * bio_all5 + 0.5 * growth + rng.normal(scale=0.4, size=n),
                        "brain": scale * bio_brain + 0.4 * growth + rng.normal(scale=0.4, size=n),
                        "lung": scale * bio_lung + 0.4 * growth + rng.normal(scale=0.4, size=n),
                        "bone": scale * bio_bone + 0.4 * growth + rng.normal(scale=0.5, size=n),
                        "liver": 0.9 * growth + 0.6 * lin_eff + rng.normal(scale=0.4, size=n),  # pure growth/lin confounder!
                        "kidney": rng.normal(size=n),  # orthogonal to Kidney arterial perfusion!
                    }
                )
            )
        scores_df = pd.concat(score_frames, ignore_index=True)

        res = evaluate_metmap_zeroshot(scores_df, metmap_df, annotation_df, views=DEFAULT_METMAP_VIEWS)
        df = res.results_df

        # All 4 views and all 5 strata evaluated
        assert set(DEFAULT_METMAP_VIEWS).issubset(set(df["view"]))
        assert {"overall", "jin_primary", "pure_primary", "depmap_consensus_primary", "metastasis_derived"}.issubset(
            set(df["stratum"])
        )
        # 3-way proliferation check present
        assert {"growth_rate", "doubling_time", "meta_pcna", "all_prolif_3way"}.issubset(
            set(df["prolif_control"])
        )

        # In primary RNA_DNA view on jin_primary, All 5 + Brain + Lung recover strong partial rho
        sub = df[
            (df["view"] == "RNA_DNA")
            & (df["stratum"] == "jin_primary")
            & (df["endpoint"] == "mean")
            & (df["prolif_control"] == "growth_rate")
        ]
        all5_row = sub[sub["target"] == "All 5"].iloc[0]
        brain_row = sub[sub["target"] == "brain"].iloc[0]
        lung_row = sub[sub["target"] == "lung"].iloc[0]
        liver_row = sub[sub["target"] == "liver"].iloc[0]
        kid_head = sub[sub["comparison"] == "kidney_organ_head_divergence_control"].iloc[0]
        kid_pmet = sub[sub["comparison"] == "kidney_vs_p_met_hematogenous_fitness"].iloc[0]

        assert all5_row["partial_spearman_rho"] > 0.50 and all5_row["q_value"] < 1e-4
        assert brain_row["partial_spearman_rho"] > 0.50 and brain_row["q_value"] < 1e-4
        assert lung_row["partial_spearman_rho"] > 0.45 and lung_row["q_value"] < 1e-4

        # Pure growth+lineage confounder on Liver is nullified after covariate adjustment!
        assert abs(liver_row["partial_spearman_rho"]) < 0.20
        assert liver_row["q_value"] > 0.05 or abs(liver_row["partial_spearman_rho"]) < 0.18

        # W-V2-4: Exact monotone-transform invariance of rank-before-OLS compute_partial_spearman
        from src.eval.controls_and_biology import compute_partial_spearman
        cov_df = pd.DataFrame({"g": growth[:150], "lin": lineages[:150]})
        r1, p1, n1 = compute_partial_spearman(bio_all5[:150], target_vals["All 5"][:150], cov_df)
        cov_df_mono = pd.DataFrame({"g": np.exp(growth[:150]), "lin": lineages[:150]})
        r2, p2, n2 = compute_partial_spearman(
            np.exp(bio_all5[:150]),
            np.sinh(target_vals["All 5"][:150]),
            cov_df_mono,
        )
        assert n1 == n2 == 150
        assert abs(r1 - r2) < 1e-12
        assert abs(p1 - p2) < 1e-12

        # Kidney explicitly tagged as physical arterial-perfusion divergence control
        assert bool(kid_head["is_divergence_control"]) is True
        assert kid_head["control_role"] == "physical_arterial_perfusion_divergence_control"
        assert kid_head["partial_spearman_rho"] < 0.15
        assert res.kidney_control_summary["tagged_divergence_control"] is True
        assert kid_pmet["partial_spearman_rho"] > 0.25  # tracks general hematogenous fitness p_met

        # Primary summary feeds directly into E3.1 CONFIRMED verdict
        assert res.primary_summary["n_matched_core_organs"] >= 2
        assert classify_experiment_verdict("E3.1", res.primary_summary) == Verdict.CONFIRMED


# ---------------------------------------------------------------------------
# 6. DepMap 24Q4 Chronos Causal Vulnerability Evaluator (W-V1-3, W-V1-5)
# ---------------------------------------------------------------------------
class TestDepMapChronos:
    def test_symmetric_universe_filter_and_direction_split_sets(self) -> None:
        universe = [f"G{i}" for i in range(50)] + ["MKI67", "RPL5", "LOWEXPR", "NME1", "CDH1", "TP53", "SREBF1", "SCD"]
        common_ess = ["RPL5", "G0", "G1"]
        prolif = ["MKI67", "G2", "G3"]
        tpm = {g: 3.5 for g in universe}
        tpm["LOWEXPR"] = 0.2
        tpm["G4"] = 0.8

        filt = apply_symmetric_depmap_universe_filter(
            gene_universe=universe,
            common_essentials=common_ess,
            prolif_genes=prolif,
            median_log2_tpm=tpm,
            min_median_tpm=1.0,
        )
        assert "RPL5" not in filt
        assert "MKI67" not in filt
        assert "LOWEXPR" not in filt
        assert "G4" not in filt
        assert "SREBF1" in filt
        assert "SCD" in filt

        # Direction split & contaminated MSigDB blocklist
        cmgene = ["SREBF1", "SCD", "NME1", "CDH1", "TP53", "MKI67", "RPL5", "LOWEXPR"]
        tsgene = ["TP53"]
        msigdb = {
            "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION": ["SREBF1", "G10", "G11"],
            "BIDUS_METASTASIS_UP": ["MKI67", "G10"],
            "WINNEPENNINCKX_MELANOMA_METASTASIS_UP": ["MKI67", "G11"],
            "VANTVEER_BREAST_CANCER_METASTASIS_DN": ["MKI67", "G12"],
        }
        ref = build_direction_split_reference_sets(
            cmgene_genes=cmgene,
            tsgene_genes=tsgene,
            msg_suppressors=CANONICAL_MSG_SUPPRESSORS,
            msigdb_sets=msigdb,
            eligible_universe=filt,
        )
        assert ref.drivers.isdisjoint(ref.suppressors)
        assert {"SREBF1", "SCD"} == ref.drivers
        assert {"TP53", "NME1", "CDH1"}.issubset(ref.suppressors)
        # Universe filter stripped MKI67, RPL5, LOWEXPR from drivers symmetrically
        assert "MKI67" not in ref.drivers
        assert "RPL5" not in ref.drivers
        assert "LOWEXPR" not in ref.drivers
        # Contaminated sets blocked
        assert set(ref.blocked_msigdb_sets) == set(BANNED_CONTAMINATED_MSIGDB_SETS)
        assert "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION" in ref.clean_msigdb_sets
        for b in BANNED_CONTAMINATED_MSIGDB_SETS:
            assert b not in ref.clean_msigdb_sets

        with pytest.raises(ValueError):
            build_direction_split_reference_sets(
                cmgene_genes=cmgene,
                tsgene_genes=tsgene,
                msigdb_sets={"BIDUS_METASTASIS_UP": ["G10"]},
                strict_raise_on_banned=True,
            )

    def test_chronos_regression_driver_recovery_confounder_rejection_and_joint_fdr(self) -> None:
        rng = np.random.default_rng(81)
        n_cells = 180
        n_genes = 60
        cell_ids = [f"ACH-{i:06d}" for i in range(n_cells)]
        genes = ["TRUE_DRIVER_1", "TRUE_DRIVER_2", "GROWTH_CONFOUND", "CN_CONFOUND"] + [
            f"BG_{i}" for i in range(n_genes - 4)
        ]

        growth = rng.normal(size=n_cells)
        meta_pcna = 0.85 * growth + rng.normal(scale=0.3, size=n_cells)
        lineage = rng.choice(["Lung", "Breast", "Melanoma", "Bowel"], size=n_cells)
        origin = rng.choice(["Primary", "Metastasis"], size=n_cells)
        cn_mat = rng.normal(size=(n_cells, n_genes))

        # True orthogonal metastasis score + partial correlation with growth & CN_CONFOUND
        p_met_ortho = rng.normal(size=n_cells)
        p_met = p_met_ortho + 0.5 * growth + 0.5 * cn_mat[:, 3]

        chronos = rng.normal(loc=-0.1, scale=0.25, size=(n_cells, n_genes))
        # Inject TRUE metastasis dependencies (negative beta on p_met)
        chronos[:, 0] += -0.35 * p_met - 0.15 * growth - 0.10 * cn_mat[:, 0]
        chronos[:, 1] += -0.30 * p_met - 0.10 * growth
        # Inject pure GrowthRate confounder (zero true p_met effect)
        chronos[:, 2] += -0.60 * growth
        # Inject pure LocalCopyNumber DNA-cutting artifact (zero true p_met effect)
        chronos[:, 3] += -0.70 * cn_mat[:, 3]

        chronos_df = pd.DataFrame(chronos, index=cell_ids, columns=genes)
        cn_df = pd.DataFrame(cn_mat, index=cell_ids, columns=genes)
        scores_df = pd.DataFrame(
            {
                "p_met": p_met,
                "brain": rng.normal(size=n_cells),
                "bone": rng.normal(size=n_cells),
                "liver": rng.normal(size=n_cells),
                "lung": rng.normal(size=n_cells),
            },
            index=cell_ids,
        )
        # Put 10 missing GrowthRate entries to test listwise default vs meta-PCNA imputation sensitivity
        growth_s = pd.Series(growth, index=cell_ids)
        growth_s.iloc[:10] = np.nan
        lineage_s = pd.Series(lineage, index=cell_ids)
        origin_s = pd.Series(origin, index=cell_ids)
        meta_pcna_s = pd.Series(meta_pcna, index=cell_ids)

        res = run_depmap_chronos_regression(
            chronos_df=chronos_df,
            camp1_scores_df=scores_df,
            growth_rate_series=growth_s,
            lineage_series=lineage_s,
            origin_series=origin_s,
            cn_log2_df=cn_df,
            primary_axis="p_met",
            secondary_axes=CORE_ORGANS,
            impute_growth_with_meta_pcna=False,
        )

        # Listwise complete-case excluded the 10 NaN GrowthRate lines
        assert res.n_cell_lines == n_cells - 10
        assert res.n_growth_imputed == 0

        prim = res.primary_df.set_index("gene")
        # Recovers both true metastasis drivers with beta < 0 and q < 0.05
        assert prim.loc["TRUE_DRIVER_1", "beta"] < -0.20
        assert prim.loc["TRUE_DRIVER_1", "q_value"] < 1e-4
        assert bool(prim.loc["TRUE_DRIVER_1", "is_dependency_hit"]) is True
        assert prim.loc["TRUE_DRIVER_2", "beta"] < -0.15
        assert prim.loc["TRUE_DRIVER_2", "q_value"] < 1e-4

        # Rejects pure GrowthRate and pure LocalCopyNumber confounders!
        assert prim.loc["GROWTH_CONFOUND", "q_value"] > 0.10
        assert bool(prim.loc["GROWTH_CONFOUND", "is_dependency_hit"]) is False
        assert prim.loc["CN_CONFOUND", "q_value"] > 0.10
        assert bool(prim.loc["CN_CONFOUND", "is_dependency_hit"]) is False

        # Secondary 4-organ family uses exact joint 4 * n_genes BH-FDR!
        assert res.n_joint_secondary_tests == 4 * n_genes
        assert len(res.secondary_df) == 4 * n_genes
        expected_joint_q = benjamini_hochberg_fdr(
            res.secondary_df["p_value"].to_numpy(), n_total_tests=4 * n_genes
        )
        np.testing.assert_allclose(res.secondary_df["q_value"].to_numpy(), expected_joint_q, atol=1e-15)

        # Sensitivity run with meta-PCNA imputation restores all 10 missing GrowthRate lines
        res_imp = run_depmap_chronos_regression(
            chronos_df=chronos_df,
            camp1_scores_df=scores_df,
            growth_rate_series=growth_s,
            lineage_series=lineage_s,
            origin_series=origin_s,
            cn_log2_df=cn_df,
            impute_growth_with_meta_pcna=True,
            meta_pcna_series=meta_pcna_s,
        )
        assert res_imp.n_cell_lines == n_cells
        assert res_imp.n_growth_imputed == 10

    def test_4d_matched_nulls_symmetric_universe_and_enrichment(self) -> None:
        rng = np.random.default_rng(91)
        n_genes = 250
        genes = [f"G{i}" for i in range(n_genes)]

        # Create 4D gene statistics + neg_t_stat
        df_stats = pd.DataFrame(
            {
                "gene": genes,
                "mean_chronos": rng.normal(loc=-0.2, scale=0.25, size=n_genes),
                "sd_chronos": rng.uniform(0.05, 0.35, size=n_genes),
                "r_chronos_growth": rng.normal(loc=0.0, scale=0.2, size=n_genes),
                "mean_ccle_expr": rng.uniform(0.2, 8.0, size=n_genes),
                "neg_t_stat": rng.normal(loc=0.0, scale=1.0, size=n_genes),
            }
        )
        # Ensure first 20 genes are well expressed and carry genuine driver enrichment
        df_stats.loc[:19, "mean_ccle_expr"] = rng.uniform(3.0, 6.0, size=20)
        df_stats.loc[:19, "neg_t_stat"] = rng.normal(loc=2.5, scale=0.4, size=20)

        # Add a common essential & prolif gene inside target_genes to prove symmetric filter strips both
        common_ess = ["G0", "G240"]
        prolif = ["G1", "G241"]
        tpm_map = dict(zip(df_stats["gene"], df_stats["mean_ccle_expr"]))
        filt = apply_symmetric_depmap_universe_filter(genes, common_ess, prolif, tpm_map, min_median_tpm=1.0)

        res = sample_4d_matched_nulls(
            gene_stats_df=df_stats,
            target_genes=genes[:20],  # includes G0 (common_ess) and G1 (prolif)
            n_nulls=200,
            seed=42,
            eligible_universe=filt,
        )
        assert res.n_target_genes == 18  # G0 and G1 stripped symmetrically!
        assert res.n_eligible_universe == len(filt)
        assert res.p_matched == pytest.approx(1.0 / 201.0, abs=1e-15)
        assert res.p_matched_es < 0.01
        assert res.obs_es > 0.4
        assert res.nes > 1.5
        # 4D covariate balance between target set and matched nulls is tight
        assert res.balance_max_abs_smd < 0.35


# ---------------------------------------------------------------------------
# 7. Pre-Registered 3-Tier Verdict Classifier (ALL 9 Experiments, Zero Gray Zones)
# ---------------------------------------------------------------------------
class TestThreeTierVerdictClassifier:
    @pytest.mark.parametrize(
        "exp_id,confirmed_m,partial_m,falsified_m",
        [
            (
                "E1.1",
                {"delta_auroc_vs_clin": 0.030, "delta_auroc_ci_lower": 0.005, "delta_vs_best_comparator": 0.015},
                {"delta_auroc_vs_clin": 0.020, "delta_auroc_ci_lower": 0.002, "delta_vs_best_comparator": 0.010},
                {"delta_auroc_vs_clin": 0.014, "delta_auroc_ci_lower": 0.001, "delta_vs_best_comparator": 0.020},
            ),
            (
                "E1.2",
                {
                    "delta_multi_vs_best_single": 0.015,
                    "delta_multi_ci_lower": 0.002,
                    "any_modality_below_linear": False,
                    "delta_ipcw_bss": 0.020,
                    "rna_only_nll_degradation": 0.005,
                },
                {
                    "delta_multi_vs_best_single": 0.015,
                    "delta_multi_ci_lower": -0.002,
                    "any_modality_below_linear": False,
                    "delta_ipcw_bss": 0.012,
                    "rna_only_nll_degradation": 0.005,
                },
                {
                    "delta_multi_vs_best_single": 0.020,
                    "delta_multi_ci_lower": 0.005,
                    "any_modality_below_linear": False,
                    "delta_ipcw_bss": 0.025,
                    "rna_only_nll_degradation": 0.011,
                },
            ),
            (
                "E1.3",
                {
                    "same_era_slope": 0.95,
                    "same_era_ece": 0.04,
                    "cross_era_slope": 0.85,
                    "cross_era_recal_ece": 0.05,
                    "ipcw_auroc_error": 0.65,
                    "aurc_beats_random": True,
                    "venet_p_emp": 0.0099,
                    "meta_pcna_hr_p": 0.001,
                    "shortcut_probe_auroc": 0.55,
                },
                {
                    "same_era_slope": 0.72,
                    "same_era_ece": 0.06,
                    "cross_era_slope": 0.85,
                    "cross_era_recal_ece": 0.05,
                    "ipcw_auroc_error": 0.61,
                    "aurc_beats_random": True,
                    "venet_p_emp": 0.01,
                    "meta_pcna_hr_p": 0.01,
                    "shortcut_probe_auroc": 0.60,
                },
                {
                    "same_era_slope": 0.95,
                    "same_era_ece": 0.04,
                    "cross_era_slope": 0.95,
                    "cross_era_recal_ece": 0.04,
                    "ipcw_auroc_error": 0.70,
                    "aurc_beats_random": True,
                    "venet_p_emp": 0.01,
                    "meta_pcna_hr_p": 0.01,
                    "shortcut_probe_auroc": 0.61,
                },
            ),
            (
                "E2.1",
                {
                    "delta_auroc_vs_prior": 0.040,
                    "delta_auroc_ci_lower": 0.010,
                    "n_core_organs_beat_comparator": 3,
                    "persists_metachronous": True,
                    "gene_panel_probe_auroc": 0.54,
                },
                {
                    "delta_auroc_vs_prior": 0.030,
                    "delta_auroc_ci_lower": 0.005,
                    "n_core_organs_beat_comparator": 2,
                    "persists_metachronous": True,
                    "gene_panel_probe_auroc": 0.55,
                },
                {
                    "delta_auroc_vs_prior": 0.019,
                    "delta_auroc_ci_lower": 0.002,
                    "n_core_organs_beat_comparator": 4,
                    "persists_metachronous": True,
                    "gene_panel_probe_auroc": 0.55,
                },
            ),
            (
                "E2.2",
                {"median_strict_loco_auroc": 0.60},
                {"median_strict_loco_auroc": 0.55},
                {"median_strict_loco_auroc": 0.5499},
            ),
            (
                "E2.3",
                {
                    "organ_slopes": {"brain": 0.80, "bone": 1.0, "liver": 1.1, "lung": 1.20},
                    "organ_eces": {"brain": 0.05, "bone": 0.03, "liver": 0.04, "lung": 0.02},
                    "n_core_organs_positive_dca": 4,
                },
                {
                    "organ_slopes": {"brain": 0.70, "bone": 1.0, "liver": 1.1, "lung": 1.30},
                    "organ_eces": {"brain": 0.07, "bone": 0.03, "liver": 0.04, "lung": 0.02},
                    "n_core_organs_positive_dca": 3,
                },
                {
                    "organ_slopes": {"brain": 0.64, "bone": 1.0, "liver": 1.1, "lung": 1.0},
                    "organ_eces": {"brain": 0.04, "bone": 0.03, "liver": 0.04, "lung": 0.02},
                    "n_core_organs_positive_dca": 4,
                },
            ),
            (
                "E3.1",
                {"all5_rho": 0.20, "all5_q": 0.049, "n_matched_core_organs": 2, "kidney_divergence_ok": True},
                {"all5_rho": 0.15, "all5_q": 0.02, "n_matched_core_organs": 1, "kidney_divergence_ok": True},
                {"all5_rho": 0.09, "all5_q": 0.04, "n_matched_core_organs": 0, "kidney_divergence_ok": True},
            ),
            (
                "E3.2",
                {
                    "n_non_prolif_programs_surviving": 3,
                    "cross_cohort_stability_rho": 0.50,
                    "meta_pcna_signal_collapsed": False,
                    "cptac3_concordant": True,
                    "biphasic_polarity_resolved": True,
                },
                {
                    "n_non_prolif_programs_surviving": 2,
                    "cross_cohort_stability_rho": 0.40,
                    "meta_pcna_signal_collapsed": False,
                },
                {
                    "n_non_prolif_programs_surviving": 4,
                    "cross_cohort_stability_rho": 0.60,
                    "meta_pcna_signal_collapsed": True,
                },
            ),
            (
                "E3.3",
                {"n_hits_fdr_005": 10, "p_matched": 0.0099},
                {"n_hits_fdr_005": 6, "p_matched": 0.02},
                {"n_hits_fdr_005": 2, "p_matched": 0.001},
            ),
        ],
    )
    def test_all_9_experiments_confirmed_partial_falsified(
        self,
        exp_id: str,
        confirmed_m: dict,
        partial_m: dict,
        falsified_m: dict,
    ) -> None:
        assert classify_experiment_verdict(exp_id, confirmed_m) == Verdict.CONFIRMED
        assert classify_experiment_verdict(exp_id, partial_m) == Verdict.PARTIAL_INCONCLUSIVE
        assert classify_experiment_verdict(exp_id, falsified_m) == Verdict.FALSIFIED

    def test_boundary_sweep_zero_gray_zones(self) -> None:
        # Exhaustive numerical boundary sweeps verifying zero unassigned gray zones
        for v in np.linspace(0.45, 0.75, 61):
            verdict = classify_experiment_verdict("E2.2", {"median_strict_loco_auroc": float(v)})
            assert verdict in (Verdict.CONFIRMED, Verdict.PARTIAL_INCONCLUSIVE, Verdict.FALSIFIED)
            if v >= 0.60:
                assert verdict == Verdict.CONFIRMED
            elif v >= 0.55:
                assert verdict == Verdict.PARTIAL_INCONCLUSIVE
            else:
                assert verdict == Verdict.FALSIFIED

        # E1.1 alternative C-index & missing-omics BSS paths
        assert (
            classify_experiment_verdict(
                "E1.1",
                {
                    "delta_auroc_vs_clin": 0.010,
                    "delta_auroc_ci_lower": -0.001,
                    "delta_cindex_vs_clin": 0.026,
                    "delta_cindex_ci_lower": 0.003,
                    "delta_vs_best_comparator": 0.005,
                    "delta_ipcw_bss_missing_omics": 0.025,
                },
            )
            == Verdict.CONFIRMED
        )
        # E1.1 comparator loss => FALSIFIED
        assert (
            classify_experiment_verdict(
                "E1.1",
                {"delta_auroc_vs_clin": 0.050, "delta_auroc_ci_lower": 0.020, "delta_vs_best_comparator": 0.0},
            )
            == Verdict.FALSIFIED
        )

        # E3.3 exact boundaries around n_hits in {2, 3, 9, 10} and p_matched in {0.009, 0.01, 0.049, 0.05}
        assert classify_experiment_verdict("E3.3", {"n_hits_fdr_005": 10, "p_matched": 0.01}) == Verdict.PARTIAL_INCONCLUSIVE
        assert classify_experiment_verdict("E3.3", {"n_hits_fdr_005": 10, "p_matched": 0.05}) == Verdict.FALSIFIED
        assert classify_experiment_verdict("E3.3", {"n_hits_fdr_005": 3, "p_matched": 0.005}) == Verdict.PARTIAL_INCONCLUSIVE
        assert classify_experiment_verdict("E3.3", {"n_hits_fdr_005": 2, "p_matched": 0.005}) == Verdict.FALSIFIED

        # E2.3 exact boundary on n_core_organs_positive_dca = 1 vs 2 vs 4
        assert (
            classify_experiment_verdict(
                "E2.3",
                {"organ_slopes": [1.0, 1.0, 1.0, 1.0], "organ_eces": [0.02] * 4, "n_core_organs_positive_dca": 1},
            )
            == Verdict.FALSIFIED
        )
        assert (
            classify_experiment_verdict(
                "E2.3",
                {"organ_slopes": [1.0, 1.0, 1.0, 1.0], "organ_eces": [0.02] * 4, "n_core_organs_positive_dca": 2},
            )
            == Verdict.PARTIAL_INCONCLUSIVE
        )

        # Unknown experiment raises ValueError
        with pytest.raises(ValueError):
            classify_experiment_verdict_detailed("E9.9", {})
