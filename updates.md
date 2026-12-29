# CaMP-1: Universal Pan-Cancer Metastasis & Organotropism Predictor (`camp-1`) - Live Updates

| Stage / Step | Maps To | What It Does | Key Output | Status |
|---|---|---|---|---|
| **Stage 1: Problem Statement & Triage** | `Q1–Q3` | Track A A100-scale triage (🟢 GREEN); lock pan-cancer + organotropism + MetMap `Q1–Q3` & falsification gates | `problem-statement.md` | **DONE** |
| **Stage 2: Literature & Deep Research** | `Q1–Q3` | 12-track deep research across 5 data tiers, A100 architectures, CR math, calibration, organotropism & SOTA (`ff67c0f`) | `deep-research-result.md` | **DONE** |
| **Stage 3: Plan & Gate V1** | `Q1–Q3` | Remediated all `HB-V1-1..7` & `W-V1-1..8` in `plan.md` → **Gate `V1` Round 2 `GO` (`417b9fd`)** | `plan.md` | **DONE** |
| **Stage 4: Multi-Tier Data & Splits** | `Q1–Q3` | Ingested & verified all Tiers 1–5 + all 12 browser-staged files (`SCANB.9206` 4 SHA-256s, `DepMap 24Q4` 8 MD5s), plus Gate `V2` R2 additions (`GPL96`/`GPL570`/`GPL10558`/`GPL25318`, `METABRIC` mRNA/CNA/mutations/`METABRIC_173`, `hg19` RefSeq coords) | `data/dataset_manifest.json`, `data/pathway_vocab_v1.json`, `data/splits/*.json` | **DONE** |
| **Stage 5: Production Code & Gate V2** | `Q1–Q3` | Remediated ALL Gate `V2` Round 1 findings (`HB-V2-1..5` + `W-V2-1..5`) → **Gate `V2` Round 2 `GO` (`625893b`)** + pre-launch polishes (`W-V2-R2-1`, `W-V2-R2-2`, comparator fixes, `run_stage6_qualia.sh`) | `src/`, `tests/`, `scripts/run_stage6_qualia.sh`, `data/dataset_manifest.json` | **DONE (GATE `V2` `GO`)** |
| **Stage 6: Qualia A100 Execution & Gate V3** | `Q1–Q3` | Completed all **44/44** shards (`190/190` SHA-256 verified in `results/repro.json` at `ed26f3d`), pulled Stage 6 `results/`, completed Rule #8 naming cleanup and exposed one unified public `CaMP1` class (`$0` local) → **HARD STOP: Gate `V3`** | `results/`, `results/repro.json`, unified `CaMP1`, `scripts/verify_camp1_parity_and_latency.py` | **COMPLETE — READY FOR GATE `V3`** |
| **Stage 7: Interpret & Viz** | `Q1–Q3` | `Interpreter` mechanistic synthesis + `Data` anomaly checks & publication figures | `runs/camp-1/{analysis,viz}/` | **PENDING** |
| **Stage 8: Paper & Gate V4** | `Q1–Q3` | Write LaTeX preprint grounded in `INTERPRETATION.md` + `gate-V3.md` → **Hard Stop Gate `V4`** | `paper/*.pdf` | **PENDING** |
| **Stage 9: Release & Outreach** | — | Private GH backup → public AGPLv3 tag → Zenodo Concept DOI → open `Publisher` | GH Release + DOI | **PENDING** |

- **Deliverable:** Stage 6 compute **100% complete (`44/44` shards, `190/190` SHA-256 verified in `results/repro.json` at `ed26f3d`)**, followed by the mandatory `\$0` local naming purge (`AGENTS.md` Rule #8) and unified public `CaMP1` inference class refactor (preserving `strict=True` / `max_abs_diff == 0.0` weight parity and clean internal permissive-base vs. CC BY 4.0 Head 3 checkpoint separation).
- **Exact next step:** Run full `pytest` + `scripts/verify_camp1_parity_and_latency.py` on Qualia's free Workspace CPU pod (where the 33 `.pt` checkpoints live), then halt at **Gate `V3`** (`runs/camp-1/audits/gate-V3.md`) before Stage 7 (`Interpreter` + `Data`).

## Gate `V2` Round 1 Remediation Summary (`HB-V2-1..5` & `W-V2-1..5`)
- **`HB-V2-1` (Production Stage 6 CLI, `stage_cache/` Bridge, Batched Eval, Multi-Seed Ensemble JS UQ):**
  - Added [src/data/stage_cache_builder.py](file://wsl.localhost/Debian/home/ifeigen/lab/workspaces/camp-1/src/data/stage_cache_builder.py) converting all real Stage 4 cohorts into pre-tokenized `stage_cache/tokens/*.pt` shards (`CPTAC-2:<CANCER>` names + canonical lineages passed into `assert_strict_loco_isolation` per `W-V2-5`, leak-free empirical training-fold lineage priors for `MSK-MET`, chunked low-RAM C-engine loading).
  - Wired [src/train/qualia_runner.py](file://wsl.localhost/Debian/home/ifeigen/lab/workspaces/camp-1/src/train/qualia_runner.py) `main()` to run real `stage_cache/` data + `CaMP1ArchConfig.production()` (`24,750,124` params) by default across **all 9 stages** (`6A`, `6B-core`, `6B-tropism-frozen`, `6B-tropism-forked`, `6B-comp-neural`, `6B-comp-tabpfn`, `6C-loco`, `6C-moddrop`, `6D`), keeping `--synthetic-smoke` strictly behind its flag.
  - Mini-batched all inference/eval loops (`_batched_core_forward`, `_batched_tropism_forward`, `_compute_paired_alignment_cosine`) at `batch_size=config.batch_size` with `torch.no_grad()` + `fp32` output casts.
  - Wired `run_stage_6d_external_eval(..., core_checkpoints=...)` to compute true multi-seed ensemble Jensen-Shannon divergence via `aggregate_deep_ensemble` (`uq_method="deep_ensemble_js_divergence"`, verified with 2 real seeds in `test_hb_v2_1_real_data_mini_smoke_pipeline`).
- **`HB-V2-2` (`CPTAC-3` Tumor-Only RNA & Adjacent-Normal Rejection):**
  - Updated `_filter_cptac_omics_matrix` in [src/data/ingest_and_manifest.py](file://wsl.localhost/Debian/home/ifeigen/lab/workspaces/camp-1/src/data/ingest_and_manifest.py) to hard-drop `*_A`/`*_N` adjacent normals before stripping `_T`, deduplicate tumor aliquots, and enforce `is_quarantined_cptac_id` (verified live across all 7 `CPTAC-3` cohorts: `CCRCC=103`, `GBM=99`, `HNSCC=108`, `LSCC=108`, `LUAD=110`, `PDAC=105`, `UCEC=95` tumor-only RNA cols, `0` adjacent normals).
- **`HB-V2-3` (4-Platform GEO GPL `N=1` HGNC Mapping & Non-Breast GEO Survival Parsing):**
  - Downloaded & SHA-256 hash-pinned official NCBI GEO platform tables `GPL96`, `GPL570`, `GPL10558`, `GPL25318` under `data/raw/geo_platforms/` (logged in `data/dataset_manifest.json`).
  - Added `load_gpl_probe_to_hgnc_map` + strictly `N=1` deterministic per-sample median collapse (`collapse_probes_to_hgnc_n1`, zero cross-sample statistics; real `GSE2034`/`GSE7390`/`GSE25066`/`GSE39582`/`GSE65858`/`GSE116918` tokenize to `>700` canonical entities with `RNA_flag=True`).
  - Parsed standardized `time_years`, `event_cr`, `has_valid_survival`, and cohort hygiene/strata (`GSE39582` `adj_ctx` + `Non Tumoral`/`M1` drop, `GSE31210` `n=204` complete-resection filter, `GSE14333` verified Jorissen `DFS_Cens` polarity `event = 1 - DFS_Cens`, etc.) across all 8 active Tier 2 non-breast GEO cohorts.
- **`HB-V2-4` (Multi-Omic DNA, METABRIC, and DepMap Loaders):**
  - Added `load_tcga_mc3_mutations` + `load_tcga_gene_cna` (SNP6 `.seg` mapped via SHA-256-pinned UCSC `hg19_ncbiRefSeqCurated.txt.gz`) into `load_tcga_cohort`.
  - Added `load_cptac_maf_mutations` (`_T` stripped, `_A`/`_N` dropped, `604` quarantined) + Ensembl-to-HGNC CNV loading into `load_cptac_cohort`.
  - Fetched `panel_METABRIC_173.json` (173 exact genes), `brca_metabric_mutations.tsv.gz` (`13,183` calls), `brca_metabric_cna.parquet` (`18,420 x 2,173`), and `brca_metabric_mrna.parquet` (`18,243 x 1,980`) via cBioPortal REST API ([scripts/fetch_metabric_omics.py](file://wsl.localhost/Debian/home/ifeigen/lab/workspaces/camp-1/scripts/fetch_metabric_omics.py), SHA-256 logged in `data/dataset_manifest.json`), wired into `load_metabric_cohort(..., load_omics=True)` with exact 173-gene `dna_assayed_genes`.
  - Added `load_depmap_somatic_mutations`, `CRISPRGeneEffect.csv`, and `load_depmap_common_essentials` into `load_metmap_depmap_cohort` (fixing empty-header `['']` CSV bug + 50x line-prefix scan).
- **`HB-V2-5` (Stage 6A SSL Correctness & CUDA `GradScaler`/`bf16` Fix):**
  - `_make_paired_ssl_batches` emits exact `paired_mask = has_rna_or_prot & has_dna` (`False` for RNA-only `SCAN-B`, `True` for genuinely paired `TCGA`/`CPTAC-2`/`METABRIC`), passing `paired_mask`, `distill_mask`, and `same_patient_mask` into `CrossModalSSLLoss` (both `6A` and `6B-tropism-forked`).
  - Implemented genuine 30% masked MultiMAE (`_apply_multimae_token_mask` zeroes masked input features & clears input `modality_mask` at `mae_mask` positions — zero unmasked identity leakage!) + cross-modal entity reconstruction on paired views (`_align_cross_modal_targets`).
  - Added `_make_grad_scaler` strictly disabling `GradScaler` whenever `bf16` is active across all 4 training loops.
- **`W-V2-1..W-V2-5` (All 5 Warnings Resolved):**
  - `W-V2-1`: Cosine+warmup LR scheduler persisted in `scheduler_state_dict`, best-validation checkpoint tracking (`best_val_loss`), and real biological/lineage shortcut-probe targets in `run_stage_6a_ssl`.
  - `W-V2-2`: Reconciled `CPTAC-3` canonical competing deaths = **`115`** within `n_valid_pfs = 673` (`PFS_days > 0`) vs raw `131` (`16` `PFS_days == NaN` rows: `GBM: 8, HNSCC: 2, LSCC: 5, PDAC: 1`) documented in `data/dataset_manifest.json` and `plan.md`.
  - `W-V2-3`: Delegated `controls_and_biology.compute_ipcw_auroc_error_and_aurc` directly to R-parity-verified `competing_risk_metrics.ipcw_auroc_error_and_aurc`.
  - `W-V2-4`: Rank-transformed `x`, `y`, and continuous covariates before OLS residualization in `compute_partial_spearman` (monotone-transform invariance verified to `< 1e-12`).
  - `W-V2-5`: Pre-tokenized `stage_cache/` `.pt` shards + chunked C-engine `SCAN-B`/`TCGA` loaders + explicit `CPTAC-2:<CANCER>` cohort names & `sample_lineages` enforced in `assert_strict_loco_isolation`.

## Stage 5 Verification Summary (`106 passed, 0 failed, 0 skipped`)
- `tests/test_baselines.py`: **14 passed** (all 11 comparator families + R `4.5.3` `genefu 2.42.0` `r = 1.000000` parity)
- `tests/test_controls_and_biology.py`: **26 passed** (Venet, `meta-PCNA`, shortcut probes, delegated IPCW UQ `W-V2-3`, rank-before-OLS partial Spearman `W-V2-4`, MetMap, DepMap, 3-tier `Verdict`)
- `tests/test_data_and_tokens.py`: **20 passed** (all Stage 4 cohorts + `HB-V2-2`, `HB-V2-3`, `HB-V2-4` real-data regression tests)
- `tests/test_e2e_smoke.py`: **11 passed** (synthetic smoke `6A->6D`, real-data production CLI subprocess `SIGTERM`, `HB-V2-5` SSL/MultiMAE/`GradScaler`, and 10-cohort real-data mini-smoke `HB-V2-1` with 2-seed ensemble JS UQ)
- `tests/test_losses_and_model.py`: **15 passed** (`24,750,124`-param `CaMP-1`, `fp32` `PC-CSH`, byte-identical two-track isolation)
- `tests/test_metrics_parity.py`: **20 passed** (R `4.5.3` `<= 1e-14` parity + exact `0.0` censored-`< tau` IPCW UQ invariance)

## Milestone Log
- **2026-12-27 (Stage 1 + Stage 2 — `ff67c0f`):** Completed Track A A100 triage + `problem-statement.md` and 12-track Stage 2 deep research bible (`deep-research-result.md`).
- **2026-12-27 (Stage 3 — Gate `V1` R1 `be9ff22` → R2 `GO` `417b9fd`):** Resolved all `HB-V1-1..7` & `W-V1-1..8`; cold `Verifier` returned **`GO`**.
- **2026-12-27 (Stage 4 — Sealed `99e9e09`):** Verified all Tiers 1–5 + 12 browser-staged files, `GSE46691` disposition, and `CPTAC-2 BRCA 604_T` quarantine.
- **2026-12-27 (Stage 5 — Gate `V2` R2 `GO` `625893b` → Stage 6 Pre-Launch Ready):** Cold `Verifier` returned **`STATUS: GO`** on `625893b` (`106/106` passing). Applied `W-V2-R2-1` + `W-V2-R2-2` + comparator CLI fixes + `scripts/run_stage6_qualia.sh`, verified `4/4` targeted pre-launch tests, advanced `state/projects/camp-1.json` to Stage 6 (`render_dashboard.py`), and pushed to private `ifeigen/camp-1`.
- **2026-12-29 (Stage 6 Complete `ed26f3d` + `\$0` Local Rule #8 Naming Cleanup & Unified `CaMP1`):** Completed all `44/44` Stage 6 shards (`190/190` SHA-256 verified in `results/repro.json` on Qualia Max) and pulled all Stage 6 `results/`. Executed the 100% local Rule #8 naming cleanup, exposed one unified public `CaMP1` inference class (`strict=True` loading + `max_abs_diff == 0.0` parity + clean internal permissive-base vs. CC BY 4.0 Head 3 separation), and added `scripts/verify_camp1_parity_and_latency.py` for Qualia free-CPU verification prior to Gate `V3`.
