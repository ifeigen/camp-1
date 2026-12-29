# CaMP-1: Universal Pan-Cancer Metastasis & Organotropism Predictor — Stage 1 Triage & Problem Statement

> **Plain-English Identity Box**
> - **Sole Public Model Name:** `CaMP-1` (*Cancer Metastasis Predictor - 1*; Research Use Only; unfrozen-trunk check referred to solely as `"CaMP-1 (unfrozen-trunk ablation)"`).
> - **Inputs → Outputs:** Takes any available subset of primary-tumor biomarkers (transcriptomics, somatic DNA/CNA panels, mass-spec proteomics/phosphoproteomics, and clinical covariates) and outputs calibrated competing-risk distant-metastasis probabilities $p_\tau \in [0, 1]$, a 4-organ colonization vector $\mathbf{p}_{\text{organ}} \in [0, 1]^4$ (`brain`, `bone`, `liver`, `lung`), epistemic uncertainty, and pathway attributions.
> - **Baselines to Beat:** `Clinical-Only`, `Cancer-Type Lineage Prior`, `PenalizedCS-Cox`, `PenalizedFineGray`, `ElasticNet`, `LightGBM`, `TabPFN v2`, `P-NET`, `NeuralFineGray`, `DeepHit`, `genefu` clinical breast proxies (`PAM50`, `MammaPrint-70`, `Oncotype-21`), 100 Venet random signatures, and `meta-PCNA`.
> - **Approved New Terms:** `CaMP-1` only (zero unconsented nicknames, lifted paper names, or split public sub-model names).

- **Project Slug:** `camp-1`
- **Track:** Track A (Computational Biology / ML / Open-Science Audit — Qualia Max A100 GPU Scale)
- **Date:** 2026-12-27
- **Status:** Stage 1 Revised Draft (A100 Pan-Cancer + Organotropism + MetMap Moonshot) — Pending User Review before Stage 2

---

## 1. The Core Scientific Vision (`CaMP-1`)

Most published metastasis predictors are narrow, single-cohort, single-modality binary classifiers that conflate metastatic biopsies with primary tumors, ignore right-censoring and competing risks, output uncalibrated probabilities, and collapse across cohorts or assays.

**CaMP-1 (Cancer Metastasis Predictor - 1)** aims for the highest scientific ceiling while enforcing steel-grade statistical physics and falsification discipline: a **first-principles, A100-scale, modality-flexible pan-cancer biological foundation/latent model** (masked biomarker / pathway-token Transformer + multi-task competing-risk & organotropism heads) that accepts **arbitrary subsets of primary-tumor biomarkers**—transcriptomics (RNA-seq / microarray), somatic mutations & copy-number alterations (WES / targeted panels), proteomics / phosphoproteomics (mass-spec), and standard clinical covariates, handling missing modalities and missing biomarkers natively—and outputs three unified, auditable quantities:

1. **Calibrated Continuous Metastasis Risk $p_\tau \in [0, 1]$:** Horizon-calibrated cumulative incidence / competing-risk probability $P(T_{\text{DM}} \le \tau, \text{event}=\text{DM} \mid X)$ where longitudinal follow-up exists (accounting for right-censoring and non-cancer death competing risks), alongside strictly separated pan-cancer metastatic propensity heads where cross-sectional/retrospective mapping exists.
2. **Organotropism Probability Vector $\mathbf{p}_{\text{organ}} \in [0, 1]^K$:** Calibrated site-specific colonization probabilities predicting **where** a primary tumor will metastasize (core organs: **brain, bone, liver, lung**, plus kidney in MetMap alignment and secondary distant sites in MSK-MET).
3. **Calibrated Uncertainty & Causal Biological Program Attributions:** Epistemic/aleatoric uncertainty intervals (for out-of-distribution abstention) paired with interpretable pathway/program attributions that bridge **human clinical metastasis** to ***in-vivo* experimental metastasis physics (`MetMap 500`)** and **`DepMap` CRISPR causal vulnerabilities** distinct from generic proliferation.

---

## 2. Stage 1 Feasibility Triage (`protocols/triage.md` — Track A, A100 Scale)

### Verdict: 🟢 GREEN — Proceed to Full Execution (Qualia Max A100 Pipeline)
All five open data tiers spanning longitudinal human distant metastasis, pan-cancer organotropism, multi-omic proteomics, *in-vivo* barcoded metastasis physics, and CRISPR dependencies are verified at primary consortium portals; Qualia Max A100 compute unlocks full masked-token multimodal representation learning, ensemble calibration, and exhaustive negative-control sweeps; and strict primary-only, multi-head endpoint-separated guardrails make every ambitious claim cleanly falsifiable.

### 4-Point Feasibility Audit

1. **Primary Public Data Availability & Licensing (PASS — 5-Tier Open Consortium Landscape)**
   All datasets are publicly downloadable from primary portals with verifiable SHA-256 manifests (no paywalled tables, no DACO-gated bottlenecks, no undocumented scrapes):
   - **Tier 1 — Pure Longitudinal Human Distant Metastasis (`DRFi` / `DMFS`, Untreated vs. Modern Treated Separated):**
     - **SCAN-B** (`GSE202203` / `GSE96058`, NCBI GEO + companion Mendeley Data release; $n \approx 3,207+$ prospective primary breast tumors, bulk RNA-seq + **DRFi** [Distant Recurrence-Free Interval], modern systemic-therapy era).
     - **Untreated Historical & Independent GEO DMFS Cohorts** (`GSE2034` Wang $n=286$ untreated lymph-node-negative, `GSE7390` Desmedt $n=198$ untreated, `GSE25066` Hatzis $n=508$ neoadjuvant-treated; plus open non-breast solid-tumor longitudinal GEO cohorts with distant-metastasis / relapse tracking such as colorectal `GSE39582` Marisa $n=566$, to be audited in Stage 2).
   - **Tier 2 — Pan-Cancer Longitudinal Primary Cohorts (`RFS` / `PFI` / `DFI` / `DSS` + Competing Death):**
     - **TCGA PanCanAtlas** (NCI GDC + **TCGA-CDR** Liu et al., *Cell* 2018; ~10,000+ primary `-01` solid tumors across **33 cancer types**; RNA-seq, somatic WES mutations, CNA, clinical AJCC staging, `PFI`/`DFI`/`DSS`/`OS` + competing non-cancer death tracking).
     - **METABRIC** (`brca_metabric`, cBioPortal; $n \approx 1,980$ primary tumors, Illumina microarray + targeted DNA panel + 20-year `RFS` / distant relapse / `DSS`).
   - **Tier 3 — Pan-Cancer Clinical/Genomic Metastasis & Organotropism:**
     - **MSK-MET** (`msk_met_2021`, cBioPortal, CC BY-NC-ND 4.0; **$n \approx 25,775$ patients across 50 tumor types**; MSK-IMPACT somatic mutations, CNA, FGA/CIN, TMB, MSI, `IS_DIST_MET_MAPPED`, `MET_COUNT`, and discrete organ-specific distant metastasis indicators: brain, bone, liver, lung, adrenal, peritoneum, etc. — **strictly filtered to primary tumor biopsies only**).
   - **Tier 4 — Pan-Cancer Proteomics & Phosphoproteomics:**
     - **CPTAC Pan-Cancer** (NCI PDC / cBioPortal / LinkedOmics; ~1,000+ primary tumors across ~10 solid tumor types with matched mass-spec global proteomics, phosphoproteomics, RNA-seq, WES/CNA, and clinical follow-up / metastasis status).
   - **Tier 5 — In-Vivo Causal Metastasis Physics & Functional Dependencies:**
     - **Broad Institute MetMap 500** (`depmap.org/metmap`, Jin et al., *Nature* 2020; ~500 human cancer cell lines across 21 lineages assayed *in vivo* via DNA barcoding for organ-specific metastatic potential and penetrance across **5 organs: brain, lung, liver, kidney, bone**).
     - **Broad DepMap Portal** (matched CCLE RNA-seq, somatic mutations, CNA, proteomics, and **Chronos CRISPR gene-dependency screens** + cell-line doubling times) for testing causal anti-metastatic vulnerabilities distinct from pan-essentiality and proliferation.
   - *Stage 2/4 Audit Obligation:* Verify exact download URLs, licenses, primary-sample counts per cohort, organ-label definitions, and treatment-era metadata before locking `plan.md` at Gate `V1`.

2. **Leakage, Confounding & Negative-Control Feasibility (PASS — Ironclad Guardrails)**
   - **Primary-Only Biopsy Rule (Zero Stromal Leakage):** Exclude all metastatic biopsies (e.g., TCGA `-06`, MSK-MET `SAMPLE_TYPE != Primary`) from inputs so CaMP-1 cannot cheat by detecting host-organ parenchyma (liver hepatocytes, brain glia, lung epithelia).
   - **Strict Multi-Head Endpoint Separation (Never Conflate Labels):** A shared biological latent representation $z = f_\theta(X_{\text{obs}}, M_{\text{mask}})$ feeds **distinct, non-conflated endpoint heads**:
     1. *Head 1 (Pure Distant Metastasis Competing-Risk CIF):* Trained/evaluated strictly on `DRFi`/`DMFS` cohorts, modeling non-cancer death as a competing risk and right-censoring via IPCW-aware discrete-time cause-specific / Fine–Gray objectives.
     2. *Head 2 (Composite Progression/Relapse Risk):* Trained/evaluated strictly on `RFS`/`PFI`/`DFI` (`TCGA PanCanAtlas`, `METABRIC`, `CPTAC`), audited for transfer to Head 1 without mixing labels.
     3. *Head 3 (Pan-Cancer Metastatic Propensity & Multi-Label Organotropism $\mathbf{p}_{\text{organ}} \in [0, 1]^K$):* Trained/evaluated on primary-only `MSK-MET` (`IS_DIST_MET_MAPPED == TRUE`) and organ-annotated longitudinal subsets, explicitly benchmarked against a **Cancer-Type Lineage Prior** baseline.
     4. *Head 4 (In-Vivo Experimental Metastasis Probe — Held Out for Causal Bridging):* `MetMap 500` organ penetrance/potential is **strictly held out** from human supervised training so zero-shot / cross-domain human $\to$ *in-vivo* transfer is an honest causal physics test.
   - **Treatment-Era Stratification:** Evaluate **untreated historical cohorts** (`GSE2034`, `GSE7390` — pure natural history of metastatic dissemination) separately from **modern treated cohorts** (`SCAN-B`, `TCGA`, `MSK-MET` — metastasis under modern systemic therapy).
   - **Brutal Baselines & Negative Controls:**
     - `Clinical-Only` baseline (AJCC TNM stage, tumor size, nodal status, grade, age, cancer type/subtype).
     - `Cancer-Type Lineage Prior` baseline (predicting organotropism from primary histology alone).
     - Classical / linear ML baselines (Penalized Cox / Fine–Gray, ElasticNet Logistic, GBDT / RSF) on identical splits.
     - Established clinical gene panels (PAM50, MammaPrint-70, Oncotype-21 proxies where applicable).
     - **Negative controls:** 100 size-matched **Venet random gene signatures** (Venet et al., *PLoS Comput Biol* 2011), **meta-PCNA / cell-cycle proliferation-only** baseline, **proliferation-adjusted** residual tests, and **label/modality-permutation nulls**.
   - **Zero-Leakage Cross-Cohort, Cross-Platform & LOCO Splits:** All rank/pathway tokenization, scaling, feature selection, and calibration are fit strictly inside training folds; evaluation enforces consortium-level external holdouts, cross-platform holdouts (RNA-seq $\leftrightarrow$ microarray $\leftrightarrow$ proteomics), **Leave-One-Cancer-Out (LOCO)** pan-cancer splits, and systematic **modality-dropout ablations**.

3. **Compute & Budget Fit (PASS — Qualia Max A100 GPU Hardened Pipeline)**
   - **Compute Budget:** Full-year access to **Qualia Max A100 GPUs** supports full-scale masked biomarker/pathway-token Transformer pretraining (unsupervised/self-supervised across primary multi-omic profiles + multi-task supervised training), deep-ensemble / conformal uncertainty quantification, 100-replicate Venet random-signature sweeps, and full LOCO + modality-dropout ablation matrices.
   - **Qualia Cloud Hardening (`PIPELINE.md` Section 3):**
     - Resumable `< 2h` `SIGTERM`-safe stages with atomic write-and-rename checkpoints, `.done.json` markers written only on full verification, and persisted `stage_cache/` matrices.
     - Local SSD virtual environment (`/tmp/venv`, symlinked `.venv -> /tmp/venv`, `pip install --prefer-binary`, guarded resumes `[ -x .venv/bin/python ] || (...)`) — never build `.venv` on JuiceFS.
     - 3-attempt `.part` download retries + cached external API calls; push artifacts to private GH and stop pods immediately upon stage completion.

4. **Scientific & Clinical Falsifiability (PASS)**
   - Every core research question (`Q1–Q3`) has explicit, pre-registered quantitative pass/fail thresholds below.
   - **Honest Dual-Outcome Publishability:** If CaMP-1 succeeds across Q1–Q3, it establishes a landmark open, modality-flexible, calibrated pan-cancer metastasis & organotropism model validated against *in-vivo* physics and causal CRISPR dependencies. If key moonshot hypotheses fail (e.g., neural attention fails to beat linear pathway survival models, organotropism collapses to lineage priors under LOCO, or human $\to$ MetMap transfer fails in immune-gated organs), the brutal negative result cleanly delivers a high-impact mechanistic and methodological audit of what tumor-intrinsic biomarkers can and cannot predict.

---

## 3. Research Questions & Sub-Questions (`Q1–Q3`)

### Q1 — Universal Modality-Flexible Metastasis Risk ($p_\tau \in [0, 1]$) & Cross-Cohort Calibration
**Question:** Can an A100-trained, modality-flexible biological model (`CaMP-1`: masked biomarker / pathway-token Transformer with competing-risk & endpoint-separated heads) accept arbitrary primary-tumor biomarker subsets and output a **calibrated continuous metastasis probability $p_\tau \in [0, 1]$** that beats clinical TNM baselines, linear/GBDT models, established clinical gene panels, and Venet/proliferation negative controls on strict external, cross-platform, and untreated-vs-treated cohorts?

- **Q1a (Incremental Discrimination & Competing-Risk Performance Across Eras):** Under strict endpoint separation (pure `DRFi`/`DMFS` vs. composite `RFS`/`PFI`) and competing-risks evaluation (IPCW cause-specific Brier score, Uno's C-index, time-dependent AUROC at $\tau = 5\text{ yr}$ and $10\text{ yr}$), does `Clinical + CaMP-1` outperform `Clinical-Only` staging, classical linear/GBDT survival baselines, and established clinical gene panels (PAM50/MammaPrint/Oncotype proxies) on **both** untreated historical (`GSE2034`, `GSE7390`) and modern treated (`SCAN-B`, `METABRIC`, `TCGA`) external cohorts?
- **Q1b (Native Missing-Modality & Arbitrary Biomarker Subset Generalization):** Without retraining per assay, how well does `CaMP-1`'s masked biomarker-token encoder perform across arbitrary input subsets at inference time—`RNA-only`, `DNA-panel-only` (MSK-IMPACT genes), `Proteomics-only` (CPTAC), `Clinical + DNA`, `Clinical + RNA`, and `Full Multi-Omic`—and does adding modalities monotonically improve discrimination and IPCW Brier score on matched multi-omic patients?
- **Q1c (Cross-Platform Calibration, Uncertainty & Negative-Control Survival):** On unseen cohorts and platforms (RNA-seq $\leftrightarrow$ microarray $\leftrightarrow$ proteomics) without target-cohort refitting, does `CaMP-1` maintain well-calibrated 0–1 probabilities (calibration slope, ECE, IPCW Brier Skill Score) with calibrated epistemic uncertainty intervals that identify OOD/high-error samples—while **strictly beating** 100 size-matched Venet random gene signatures and remaining significant after adjusting for `meta-PCNA` proliferation?

### Q2 — Pan-Cancer Organotropism ($\mathbf{p}_{\text{organ}} \in [0, 1]^K$) Beyond Cancer-Type Lineage Priors
**Question:** Beyond predicting *whether* a primary tumor will metastasize, can `CaMP-1` output calibrated organ-specific colonization probabilities $\mathbf{p}_{\text{organ}} \in [0, 1]^K$ (brain, bone, liver, lung, and secondary distant sites) from primary-tumor biomarkers alone that significantly beat cancer-type lineage priors, generalize to unseen tumor lineages, and deliver clinical surveillance utility?

- **Q2a (Within-Cancer-Type Organotropism Over Lineage Priors & Linear Models):** On primary-only `MSK-MET` (`msk_met_2021`, 50 tumor types) and organ-annotated longitudinal subsets, does `CaMP-1` predict distant colonization sites (brain, bone, liver, lung) **within** each major cancer type—outperforming both the `Cancer-Type Lineage Prior` baseline and linear/GBDT genomic models (mutations, CNA, FGA/CIN, TMB, MSI) on within-lineage AUROC, AUPRC, and Brier Skill Score?
- **Q2b (Leave-One-Cancer-Out [LOCO] Pan-Cancer Generalization):** When an entire primary tumor lineage is held out during training (LOCO splits), do `CaMP-1`'s organotropism heads retain above-chance organ ranking—quantifying how much metastatic organotropism is driven by **shared pan-cancer molecular programs** vs. lineage-specific tissue priors?
- **Q2c (Per-Organ Calibration & Clinical Surveillance Net Benefit):** Are `CaMP-1`'s organotropism probabilities well-calibrated per target organ (calibration slope & ECE), and does `Clinical + CaMP-1` deliver positive **Decision Curve Analysis (DCA) net benefit** over `Clinical + Lineage Prior`, `Screen-All`, and `Screen-None` across clinically actionable organ-surveillance thresholds (e.g., brain MRI or bone/liver staging)?

### Q3 — Unifying Human Metastasis with In-Vivo Causal Physics (`MetMap 500` + `DepMap` CRISPR)
**Question:** Do `CaMP-1`'s human-trained latent representations and biological program attributions capture **causal, tumor-intrinsic metastasis physics**—quantitatively transferring to Broad's *in-vivo* `MetMap 500` organ-colonization assay and nominating `DepMap` CRISPR anti-metastatic vulnerabilities distinct from generic cell proliferation?

- **Q3a (Zero-Shot Human $\to$ In-Vivo `MetMap 500` Organ Physics Bridge):** Without training on `MetMap 500` outcomes, do `CaMP-1`'s human-trained metastatic propensity ($p$) and organotropism ($\mathbf{p}_{\text{organ}}$) outputs applied to CCLE cell-line biomarkers correlate with *in-vivo* metastatic potential and penetrance across `MetMap 500`'s **5 organs (brain, lung, liver, bone, kidney)** after adjusting for cancer lineage and cell-line doubling time—and which organs transfer (tumor-intrinsic physics) vs. diverge (host immune/stromal microenvironment gap)?
- **Q3b (Cross-Domain Biological Program Attribution Beyond Proliferation):** Using stability-checked attention and counterfactual pathway ablation across human multi-omic cohorts (`TCGA`, `SCAN-B`, `CPTAC`, `MSK-MET`) and `MetMap 500`, which reproducible non-proliferation biological programs (e.g., EMT/plasticity, chromosomal instability/cGAS-STING, organ-specific metabolic adaptation such as lipid/SREBF1 biosynthesis in brain tropism, ECM/adhesion, immune evasion) drive overall metastasis vs. specific organ colonization?
- **Q3c (Causal Anti-Metastatic Vulnerability Nomination via `DepMap` CRISPR):** Conditioning `DepMap` Chronos CRISPR gene-dependency scores on `CaMP-1`'s high-metastatic-risk and organ-tropic latent axes (strictly excluding DepMap common-essential genes and regressing out proliferation / doubling time), does `CaMP-1` nominate proliferation-independent genetic vulnerabilities significantly enriched for experimentally validated metastasis regulators—and distinct from random and proliferation-matched gene sets?

---

## 4. Explicit Quantitative Falsification Criteria

All criteria below are evaluated on **locked, strictly held-out external / cross-cohort / LOCO / zero-shot splits** with 1,000 stratified bootstrap resamples (95% CIs) and Benjamini–Hochberg FDR control where multiple hypotheses are tested:

| Question | Core Hypothesis Confirmed (PASS) | Hypothesis Falsified (FAIL / Pivot to Rigorous Audit Finding) |
|---|---|---|
| **Q1 (Universal Risk, Missing Modalities & Calibration)** | **(1)** On external pure-DMFS/DRFi cohorts (both untreated & modern treated) and pan-cancer external splits, `Clinical + CaMP-1` beats `Clinical-Only` by pooled $\Delta\text{AUROC}_{5\text{yr}} \ge +0.03$ (or $\Delta\text{C-index} \ge +0.025$, 95% CI > 0) **AND** beats best linear/GBDT baseline by $\ge +0.015$ AUROC/C-index (or $\Delta\text{IPCW-BSS} \ge +0.02$ across missing-modality inference tests); **(2)** multi-omic input beats best single-omic subset on paired `CPTAC`/`TCGA` cohorts; **(3)** external calibration slope $\in [0.80, 1.20]$ and $\text{ECE} \le 0.05$ without target-cohort refitting, with uncertainty ranking OOD error ($\text{AUROC}_{\text{error}} \ge 0.65$); **(4)** beats 95th percentile of 100 Venet random signatures ($p_{\text{emp}} < 0.05$) and retains $p < 0.05$ hazard ratio after `meta-PCNA` adjustment. | External incremental gain over `Clinical-Only` is $< +0.015$ (or 95% CI spans 0), **OR** `CaMP-1` fails to beat linear/GBDT models or degrades below single-modality linear models under missing-modality dropout, **OR** external calibration collapses (slope outside $[0.65, 1.35]$ or $\text{ECE} > 0.08$), **OR** signal fails Venet random-signature / `meta-PCNA` proliferation controls. |
| **Q2 (Pan-Cancer Organotropism)** | **(1)** On primary-only `MSK-MET`, `CaMP-1` beats `Cancer-Type Lineage Prior` by macro within-cancer $\Delta\text{AUROC} \ge +0.04$ (95% CI > 0) across core organs (brain, bone, liver, lung) **AND** beats linear/GBDT genomic baselines on $\ge 3/4$ core organs; **(2)** per-organ calibration slope $\in [0.80, 1.20]$ and $\text{ECE} \le 0.05$; **(3)** positive DCA net benefit over `Clinical + Lineage Prior` across actionable surveillance thresholds; **(4)** retains median LOCO $\text{AUROC} \ge 0.60$ on held-out tumor lineages. | Within-cancer organotropism gain over `Cancer-Type Lineage Prior` is $< +0.02$ (or 95% CI spans 0), **OR** fails to beat linear genomic models, **OR** LOCO performance collapses to chance ($\text{AUROC} < 0.55$, proving organotropism is purely lineage-locked rather than pan-cancer). |
| **Q3 (In-Vivo MetMap Physics & Causal CRISPR Targets)** | **(1)** Zero-shot human-trained `CaMP-1` risk/organ scores correlate with `MetMap 500` *in-vivo* overall metastatic potential and $\ge 2/5$ matched organs (Spearman $\rho \ge 0.20$, FDR $q < 0.05$) **after** adjusting for lineage and doubling time; **(2)** $\ge 3$ non-proliferation biological programs replicate across $\ge 75\%$ of human cohorts + `MetMap 500` (attribution stability $\rho \ge 0.50$); **(3)** `DepMap` CRISPR vulnerability screen yields $\ge 10$ non-pan-essential, proliferation-independent metastasis dependencies (FDR $q < 0.05$) significantly enriched (GSEA/Fisher $p < 0.01$) for curated metastasis regulators above random/proliferation-matched nulls. | Zero-shot human $\to$ `MetMap 500` correlation collapses ($\rho < 0.10$ or $q \ge 0.05$) across all 5 organs after lineage + doubling-time control, **OR** biological attributions fail cross-cohort stability ($\rho < 0.30$) / reduce purely to proliferation, **OR** nominated `DepMap` CRISPR hits are indistinguishable from pan-essential / doubling-time correlates *(yielding a rigorous tumor-intrinsic vs. host-microenvironment decomposition audit)*. |

---

## 5. Planned Role Handovers & Gate Checkpoints

- **Stage 2 (`deep-research` + `git init`):** Run deep literature & dataset audit across all 5 tiers + competing-risk / masked-omics Transformer architectures $\to$ `git init` & commit S1+S2 $\to$ open **`BTW`** (and open **`Teacher`** early if competing-risk survival math, masked multimodal Transformers, or cancer organotropism biology is new).
- **Stage 3 (`plan.md`):** Map every experiment, Qualia A100 checkpoint stage, baseline, negative control, and stop rule 1:1 to `Q1–Q3` $\to$ **HARD STOP — Gate `V1` (Plan Audit)** via cold `Verifier`.
- **Stage 4 (`data/dataset_manifest.json`):** Primary consortium ingestion across Tiers 1–5 with SHA-256 verification, primary-only filters, strict endpoint separation, untreated-vs-treated tagging, and leakage-free external/LOCO splits.
- **Stage 5 (`src/` + `tests/`):** Open **`Teacher`**; present a brief design overview before each core module and build in readable slices citing `file:line` + unit tests + A100-compatible smoke dry-run $\to$ **HARD STOP — Gate `V2` (Code & Smoke Audit)**.
- **Stage 6 (Qualia Max A100 Execution):** Resumable `< 2h` `SIGTERM`-hardened stages (`/tmp/venv`, atomic `.done.json`, `stage_cache/`), push results & `repro.json` to private GH, stop pods $\to$ **HARD STOP — Gate `V3` (Results Audit)**.
- **Stage 7 (Interpret & Viz):** Open **`Interpreter`** (`runs/camp-1/analysis/INTERPRETATION.md`) + **`Data`** (`runs/camp-1/viz/FIGURES_MANIFEST.md`).
- **Stage 8 (Writing):** Manuscript grounded in `INTERPRETATION.md` + `gate-V3.md` + `protocols/paper-style.md` $\to$ **HARD STOP — Gate `V4` (Paper Audit)**.
- **Stage 9 (Publication):** Private GH backup $\to$ public release tag $\to$ Zenodo Concept DOI $\to$ Open **`Publisher`**.
