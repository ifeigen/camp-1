# CaMP-1: Universal Pan-Cancer Metastasis & Organotropism Predictor (`camp-1`) - Live Updates

| Stage / Step | Maps To | What It Does | Key Output | Status |
|---|---|---|---|---|
| **Stage 1: Problem Statement & Triage** | `Q1–Q3` | Track A A100-scale triage (🟢 GREEN); lock pan-cancer + organotropism + MetMap `Q1–Q3` & falsification gates | `problem-statement.md` | **DONE** |
| **Stage 2: Literature & Deep Research** | `Q1–Q3` | 12-track deep research across 5 data tiers, A100 architectures, CR math, calibration, organotropism & SOTA (`ff67c0f`) | `deep-research-result.md` | **DONE** |
| **Stage 3: Plan & Gate V1** | `Q1–Q3` | Remediated all `HB-V1-1..7` & `W-V1-1..8` in `plan.md` → **Gate `V1` Round 2 `GO` (`417b9fd`)** | `plan.md` | **DONE** |
| **Stage 4: Multi-Tier Data & Splits** | `Q1–Q3` | Ingested & verified all Tiers 1–5 + all 12 browser-staged files (`SCANB.9206` 4 SHA-256s, `DepMap 24Q4` 8 MD5s), SCAN-B errata diff, Item #4 overlaps, `GSE46691` audit, and 4-step `CPTAC↔TCGA` dedup (`604_T` quarantined; `CPTAC-3` max Jaccard `0.0062`) | `data/dataset_manifest.json`, `data/pathway_vocab_v1.json`, `data/splits/*.json` | **DONE** |
| **Stage 5: Production Code & Gate V2** | `Q1–Q3` | Built all slices `S5.1–S5.8` (`src/`, `tests/`, AGPLv3 `LICENSE`, isolated `requirements-bench.txt`), R 4.5.3 golden fixtures (`riskRegression`/`timeROC`/`genefu`), `101/101` tests passing (0 skipped), CLI synthetic smoke + real `SIGTERM` resume + SHA-256 `repro.json` → **HARD STOP GATE `V2`** | `src/`, `tests/`, `tests/fixtures/*.json`, `LICENSE` | **DONE (HARD STOP · GATE `V2`)** |
| **Stage 6: Qualia A100 Execution & Gate V3** | `Q1–Q3` | Run `<90 min` checkpointed A100 shards (`~33.5–39.5 GPU-h`), Strict-LOCO, ModDrop, MetMap/DepMap & Venet nulls → push & stop pods → **Gate `V3`** | `results/`, `repro.json` | **PENDING (LOCKED UNTIL GATE `V2` `GO`)** |
| **Stage 7: Interpret & Viz** | `Q1–Q3` | `Interpreter` mechanistic synthesis + `Data` anomaly checks & publication figures | `runs/camp-1/{analysis,viz}/` | **PENDING** |
| **Stage 8: Paper & Gate V4** | `Q1–Q3` | Write LaTeX preprint grounded in `INTERPRETATION.md` + `gate-V3.md` → **Hard Stop Gate `V4`** | `paper/*.pdf` | **PENDING** |
| **Stage 9: Release & Outreach** | — | Private GH backup → public AGPLv3 tag → Zenodo Concept DOI → open `Publisher` | GH Release + DOI | **PENDING** |

- **Deliverable:** Full Stage 5 codebase (`S5.1–S5.8`) merged cleanly on `main` (`101 passed, 0 failed, 0 skipped` in pure-Python `pytest` with zero R runtime dependency; standalone CLI `--synthetic-smoke` completed in `11.6s` verifying `31` output SHA-256 digests in `repro.json`).
- **Exact next step:** **HARD STOP — GATE `V2`.** Hand commit `<HEAD>` to `BTW` to draft the cold adversarial `Verifier` prompt (`runs/camp-1/audits/gate-V2.md`). Do NOT launch Stage 6 Qualia compute and do NOT flip `state/projects/camp-1.json` to Stage 6 until `Verifier` returns `GO`.

## Stage 5 Verification Summary (Gate `V2` Audit Evidence)
- **License & Legal Split:** Verbatim GNU AGPLv3 [LICENSE](file://wsl.localhost/Debian/home/ifeigen/lab/workspaces/camp-1/LICENSE); `tabpfn` (`ModelVersion.V2`, Prior Labs License v1.1) isolated strictly in [requirements-bench.txt](file://wsl.localhost/Debian/home/ifeigen/lab/workspaces/camp-1/requirements-bench.txt) with optional import guards; strict two-track isolation (`CaMP1CoreModel` vs `CaMP1TropismFrozenModel` byte-identical frozen trunk vs `CaMP1TropismForkedModel` deep-copied co-regularized ablation).
- **Exact Model Size (`S5.4`):** `BioBridge` = **`24,750,124`** inference parameters (`25,954,812` including SSL pretraining heads); canonical `877`-entity vocabulary (padded `896`, **zero `[MISSING]` sentinel tokens**), `d=384, H=6`, 8L SwiGLU/QK-Norm SDPA Transformer, Perceiver IO (`M=64`), `fp32` `PC-CSH` with exact 10 knots `[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0]` yr (`11` bins).
- **Pure-Python Test Suite (`101 passed, 0 failed, 0 skipped`):**
  - `tests/test_data_and_tokens.py`: **17 passed** (real Stage 4 `SCAN-B` `TreatGroup=="None"` `700`/`524` DRFi, `MSK-MET` `15,632`/`13,085`/`9,580`, `CPTAC-2 BRCA 604`/`604_T`/`CPT000814` hard-excluded, `GSE25066` `pathologic_response_pcr_rd` banned, `GSE46691` deferred disposition, exact `0.0` `N=1` sample invariance, zero `[MISSING]` tokens, `W-V1-1` signed-magnitude phospho polarity).
  - `tests/test_losses_and_model.py`: **15 passed** (`fp32` `PC-CSH` under `bf16` autocast, analytical parity `atol=1e-6`, asymmetric stop-grad distillation zero teacher grad, `CaMP1TropismFrozenModel` byte-identical trunk, factorized lineage-prior residual).
  - `tests/test_metrics_parity.py`: **20 passed** vs R `4.5.3` (`riskRegression 2026.12.19`, `timeROC 0.4.1`, `prodlim 2026.3.11`, `pec 2025.6.24`, generated via WSL-local `micromamba` on `E:`, zero `C:` writes):
    - `max_abs_err_brier = 2.279e-14`, `max_abs_err_bss = 3.095e-14`, `max_abs_err_auc (Def i & ii) = 4.907e-14`, `max_abs_err_cindex = 3.153e-14`, `max_abs_err_aj_G = 4.396e-14` (all `<< 1e-6`).
    - Gate `V1` carry-forward Graf IPCW `AUROC_error`/AURC invariance on right-censored `< tau` cases: **exact `0.0`** perturbation delta (`w_i(tau) = 0`).
  - `tests/test_baselines.py`: **14 passed** (all 11 comparator families, `TabPFN v2` `ModelVersion.V2` guard, `BulkRNABert` `NON_TCGA_GUARD`, `DeepHit` `alpha=0` vs `alpha>0`, and R `4.5.3` `genefu 2.42.0` golden parity):
    - **`PAM50`:** Pearson `r = 1.000000` (`60/60` subtype accuracy `1.0000`, `rorS_err = 5.054e-13`, `proba_err = 4.929e-14`).
    - **`MammaPrint-70`:** Pearson `r = 1.000000` (`std_none_err = 4.859e-14`, `std_robust_err = 4.946e-14`).
    - **`Oncotype-21`:** Pearson `r = 1.000000` (`do_scaling_false_err = 9.074e-12`, `do_scaling_true_err = 2.288e-11`).
  - `tests/test_controls_and_biology.py`: **26 passed** (Venet 100-random `p_emp=(1+sum)/101`, real 129-symbol `meta-PCNA` leak-free residualizer, shortcut probes `<= 0.60`, ensemble UQ/conformal, `MetMap 500` 4-view + `Kidney` divergence control, `DepMap 24Q4` Chronos FWL + joint `4*n_genes` BH-FDR + symmetric `W-V1-5` universe filter + 1,000 4D nulls, zero-gray-zone 3-tier `Verdict` classifier for all 9 experiments `E1.1–E3.3`).
  - `tests/test_e2e_smoke.py`: **9 passed** (`6A -> 6B-core -> 6B-tropism-frozen -> 6B-tropism-forked -> 6C-loco -> 6C-moddrop -> 6D`, real subprocess `SIGTERM` atomic checkpoint-resume, `GSE25066` `F1 + F2` scorer, Strict-LOCO isolation guard, gradient-conflict circuit breaker, `24.75M` full-model forward check, CLI `--synthetic-smoke` + `--verify-repro` tamper detection).

## Gate `V1` Carry-Forward Status (All Enforced in Stage 5 Code & Tests)
- **Browser-Staged Mandatory Files:** All 4 `SCANB.9206` SHA-256s + 8 `DepMap 24Q4` MD5s verified (`99e9e09`); wired in `src/data/ingest_and_manifest.py`.
- **CPTAC-2 Quarantine (`604`/`604_T`/`CPT000814`):** Hard-excluded & unit-tested in `S5.1`.
- **Graf IPCW Weighting (`w_i(tau)=0` for censored `< tau`):** Enforced & proven `0.0` exact invariance in `S5.5` (`test_metrics_parity.py`).
- **Stage 7/8 Carry-Forward Disclosures:** `W-V1-4` (`AGE_AT_SURGERY` missingness by lineage) and `Amendment A4` (transductive-SSL OOF vs. 100% strict inductive external holdouts) preserved for Stage 7/8 manuscript reporting.

## Milestone Log
- **2026-12-27 (Stage 1 + Stage 2 — `ff67c0f`):** Completed Track A A100 triage + `problem-statement.md` and 12-track Stage 2 deep research bible (`deep-research-result.md`).
- **2026-12-27 (Stage 3 — Gate `V1` R1 `be9ff22` → R2 `GO` `417b9fd`):** Resolved all `HB-V1-1..7` & `W-V1-1..8`; cold `Verifier` returned **`GO`** at `417b9fd2bc9074e4c145c419917d850f7acc3c98`.
- **2026-12-27 (Stage 4 — Sealed `99e9e09`):** Verified all Tiers 1–5 + 12 browser-staged files, SCAN-B errata diff, Item #4 overlaps, `GSE46691` disposition, and `CPTAC-2 BRCA 604_T` quarantine (`CPTAC-3` max Jaccard `0.0062`).
- **2026-12-27 (Stage 5 — Gate `V2` Ready):** Shipped `S5.1–S5.8` (`src/`, `tests/`, AGPLv3 `LICENSE`, R 4.5.3 golden fixtures, `101/101` tests passed, `1e-14` competing-risk parity, `r=1.000000` `genefu` parity, `24,750,124` inference params, CLI smoke + `SIGTERM` resume + SHA-256 `repro.json`). **HARD STOP at Gate `V2`.**
