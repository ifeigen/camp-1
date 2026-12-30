# Metastasis and Organ Colonization Prediction Models (`CaMP-1`)

**Author:** Immanuel A. Garibaldi ([ORCID 0009-0007-9210-6599](https://orcid.org/0009-0007-9210-6599))  
**Code License:** GNU Affero General Public License v3.0 (`AGPLv3`; see [LICENSE](LICENSE))  
**Preprint (Zenodo DOI):** [10.5281/zenodo.25775465](https://doi.org/10.5281/zenodo.25775465)  
**Pretrained Weights (Hugging Face):** [https://huggingface.co/ifeigen/camp-1](https://huggingface.co/ifeigen/camp-1) *(cleanly separable `24.75M` permissive survival backbone + `0.89M` `CC BY 4.0` organotropism head loaded under one unified `CaMP1` class)*  
**Clinical Scope:** **Research Use Only.** Not validated for clinical decision-making.

---

## Overview & Honest Outcome Summary

This repository contains the complete, reproducible codebase, cohort manifests, unit tests, audited results, and LaTeX preprint (`paper/main.pdf`) for a pre-registered pan-cancer benchmark of metastasis and organ-colonization prediction models spanning **34,618 tokenized primary tumor and preclinical profiles across 18 public cohorts**.

The benchmark introduces **`CaMP-1`** (*Cancer Metastasis Predictor 1*, `25,639,986` parameters, `151.06 ms` single-patient CPU median latency) and evaluates it head-to-head against seven established and modern model families: penalized cause-specific Cox, penalized Fine–Gray, ElasticNet, `LightGBM`, `TabPFN v2`, `P-NET`, and `NeuralFineGray` (plus `DeepHit` calibration contrasts and canonical `genefu` breast proxies).

**Anti-HARKing Disclosure:** Under locked pre-registered falsification criteria ([plan.md](plan.md)), **8 of 9 superiority hypotheses for `CaMP-1` were `FALSIFIED` (`E1.1`, `E1.2`, `E1.3`, `E2.1`, `E2.2`, `E3.1`, `E3.2`, `E3.3`) and 1 evaluated to `PARTIAL-INCONCLUSIVE` (`E2.3`)**:

| Exp. | Question | Summary Result (Audited at `8af1c6e`) | Verdict |
|---|---|---|---|
| **E1.1** | Longitudinal DMFS & RFS/PFI | Internal 5-fold OOF (`n = 15,448`): calibrated (`ECE 0.0116–0.0274`), but trails `LightGBM`/`P-NET`/`NeuralFineGray` in `AUC5y` (`SCAN-B 0.7202`, `TCGA 0.6656`, `METABRIC 0.6517`). External 11 GEO microarrays (`n = 2,985`): DerSimonian–Laird pooled `AUC = 0.4824` (`95% CI [0.444, 0.521]`) vs `genefu` breast proxies `0.618–0.716` (rank-only). | **`FALSIFIED`** |
| **E1.2** | Missing-modality `CPTAC-3` (`n = 673`) | `Full Multi-Omic` (`1y 0.5800`, `2y 0.6012`; raw `T = 1.0` `BSS -0.0459 / -0.1007`) degrades below `Clin+RNA` (`0.6522 / 0.6406`) and `Clin-only` (`0.6394 / 0.6129`); `5y` masked `NA` (`n_at_risk = 8`). | **`FALSIFIED`** |
| **E1.3** | Calibration, UQ & controls | Internal `SCAN-B` passes Venet (`p = 0.0099`) and `meta-PCNA`+clinical Cox (`n = 4,664`, `HR = 1.110`, `p = 0.0307`). External GEO fails calibration (`ECE 0.084–0.248`), Venet (`p = 0.703/0.832`), `meta-PCNA`-only Cox (`p = 0.160/0.994`), and exposes a monotonic `pred_prob`–`epistemic_uq` `AUROC_error` artifact. | **`FALSIFIED`** |
| **E2.1** | Within-lineage `MSK-MET` (`n = 13,085`) | Unbiased within-fold within-lineage (`LineagePrior = 0.5000`): `CaMP-1` (`0.5345–0.5520`) beats prior on `4/4` core organs (`p <= 0.014`) and passes `GENE_PANEL` probes (`<= 0.5964`), but loses `4/4` to `LightGBM` (`0.5529–0.5903`) and `3/4` to `TabPFN v2` (`0.5425–0.5851`). Frozen trunk beats `CaMP-1 (unfrozen-trunk ablation)` on `4/4` organs (Fold 0). | **`FALSIFIED`** |
| **E2.2** | Strict-LOCO (`10` lineages, `n = 10,793`) | Median core-4 `AUROC = 0.5245 < 0.55` (Ovarian `0.5761` down to Breast inversion `0.3475`), proving targeted DNA-panel organotropism is predominantly lineage-locked. | **`FALSIFIED`** |
| **E2.3** | Per-organ calibration & DCA (`n = 13,085`) | `CaMP-1` passes calibration on `4/4` core organs (`slope 0.881–0.972`, `ECE 0.0060–0.0127`) and yields positive incremental DCA on `2/4` (`liver +0.00132`, `lung +0.00117`). `TabPFN v2` achieves positive DCA on `4/4` core organs (`+0.00189` to `+0.00450`). | **`PARTIAL-INCONCLUSIVE`** |
| **E3.1** | Zero-shot `MetMap 500` (`n = 250` primary) | Primary `RNA+DNA` `mean`: `All 5 rho = +0.1521` (`q = 0.0553`), `0/4` core organs (`-0.1453` to `-0.0327`); `Kidney` control `-0.0223`. Exploratory `penetrance` transfers positively on `All 5` (`q = 0.0018`) while collinear organ residuals invert negatively. | **`FALSIFIED`** |
| **E3.2** | Dual proliferation block (`71` pathways) | `0/71` surviving non-proliferation programs (`stability_rho = 0.2975` base, `0.1271` `meta-PCNA`-residualized; `CPTAC-3` protein `rho = -0.035`, phospho `-0.150`). | **`FALSIFIED`** |
| **E3.3** | `DepMap 24Q4` Chronos (`409 x 17,548`) | `0` single-gene hits at `FDR q < 0.05` (`min q = 0.1617`); modest polygenic 4D-matched set-level enrichment (`NES = 1.1450`, `p_matched = 0.0060`, `lambda_GC = 1.1424`). | **`FALSIFIED`** |

### Scope Separation
- **8-Model Internal Head-to-Head:** `SCANB.9206`, `METABRIC`, `TCGA PanCanAtlas` (`n = 15,448` strict 5-fold OOF), and `MSK-MET` (`n = 13,085` strict 5-fold OOF).
- **Zero-Shot External & Preclinical Evaluation (`CaMP-1` + Domain Controls):** `Strict-LOCO` (`10` held-out lineages, `n = 10,793`), `CPTAC-3` (`n = 673`, `tau = 1, 2 yr`), `11` external GEO microarray cohorts (`n = 2,985`, with rank-only `genefu` breast controls on `GSE2034`/`GSE7390`), `MetMap 500`, and `DepMap 24Q4`.

---

## Unified Public `CaMP1` Interface

`CaMP-1` ships as a **single unified model class** (`src/models/camp1_transformer.py`, re-exported from `src/models/__init__.py`) loading the permissive survival backbone (`24,750,124` parameters) and the `CC BY 4.0` `MSK-MET` organotropism head (`889,862` parameters) while keeping the two weight archives cleanly separable on disk:

```python
from src.models import CaMP1

model = CaMP1.from_checkpoints(
    base_checkpoint="results/6B-core-s0_core_model.pt",
    organotropism_checkpoint="results/6B-tropism-s0_tropism_frozen.pt",
    verify_trunk_match=True,
)
outputs = model(batch, compute_cif_values=True, apply_calibration=True)
# outputs.head1_cif     -> Pure DMFS/DRFi competing-risk cumulative incidence
# outputs.head2_cif     -> Composite RFS/PFI competing-risk cumulative incidence
# outputs.head3_probs   -> [brain, bone, liver, lung, p_met, kidney] probabilities

# Export cleanly separable state dicts for Hugging Face / Zenodo distribution:
separated = model.export_separated_state_dicts()
# separated["base_permissive"]        -> trunk + Head 1 + Head 2 (24,750,124 params)
# separated["organotropism_cc_by_4"]  -> Head 3 only (889,862 params)
```

All `33/33` trained checkpoints verified `strict=True` loading (`max_param_abs_diff == 0.0`), `5/5` unified seed pairs verified `max_output_abs_diff == 0.0`, and single-patient CPU latency measured `151.06 ms` median across 8 threads ([results/camp1_parity_latency_report.json](results/camp1_parity_latency_report.json)).

---

## Repository Layout

```text
camp-1/
├── LICENSE                       # GNU AGPLv3
├── README.md                     # This file
├── problem-statement.md          # Locked Q1-Q3 scope & Plain-English Identity Box
├── plan.md                       # Pre-registered experimental protocol & 3-tier gates
├── deep-research-result.md       # 5-tier data & literature audit
├── paper/
│   ├── main.tex                  # Track A manuscript source (amsart)
│   ├── references.bib            # 56 live-verified primary references (55 DOIs + 1 NeurIPS URL)
│   ├── figures/                  # 7 imported vector PDF figures (Fig 1-4, S1-S3)
│   └── main.pdf                  # Compiled preprint PDF
├── src/
│   ├── contracts.py              # Shared schemas, knots, entity counts (877/896)
│   ├── data/                     # Ingestion, manifest validation & stage_cache builder
│   ├── features/                 # Strictly N=1 single-sample rank & pathway tokenizer
│   ├── losses/                   # fp32 PC-CSH competing-risk & cross-modal SSL losses
│   ├── models/                   # Unified CaMP1 Transformer & Perceiver IO heads
│   ├── metrics/                  # Audited competing-risk metrics (R parity <= 1e-14)
│   ├── baselines/                # Classical, GBDT, P-NET, NFG, DeepHit, TabPFN v2, genefu
│   ├── eval/                     # Venet, meta-PCNA, UQ, MetMap 500, DepMap 24Q4
│   └── train/                    # SIGTERM-safe Qualia A100/CPU shard runner
├── scripts/
│   ├── run_stage6_qualia.sh      # Cost-isolated --cpu-prep & --gpu-block <1..4> runner
│   └── verify_camp1_parity_and_latency.py
├── tests/                        # Pure-Python unit tests & R golden parity fixtures
├── data/                         # Manifests, deterministic pathway vocab & split JSONs (no raw data)
└── results/                      # Audited parquets, summaries & SHA-256 repro.json (164/164)
```

---

## Reproduction Commands

### 1. Environment Installation
Core runtime dependencies (`AGPLv3`-compatible) are separated from optional benchmark dependencies (`tabpfn` under Prior Labs License v1.1 in `requirements-bench.txt`):

```bash
python3 -m venv .venv
.venv/bin/pip install --prefer-binary -r requirements.txt
# Optional: tabular benchmark comparators (TabPFN v2)
.venv/bin/pip install --prefer-binary -r requirements-bench.txt
```

### 2. Verify Audited Results & Checkpoints
```bash
# Verify SHA-256 parity of all tracked result artifacts against results/repro.json
.venv/bin/python -m src.train.qualia_runner --verify-repro results/repro.json

# Verify strict=True checkpoint loading, zero unified output drift, and B=1 CPU latency
.venv/bin/python scripts/verify_camp1_parity_and_latency.py

# Run full test suite (recommended on a >=16 GB RAM CPU node)
.venv/bin/pytest -v
```

### 3. End-to-End Multi-Tier Data Ingestion & Stage 6 Compute
Raw consortium data are not redistributed. Stage browser-gated `SCANB.9206` (`10.17632/yzxtxn4nmd.4`) into `data/staged/scanb_9206/` and `DepMap 24Q4` (`10.25452/figshare.plus.27993248.v1`) into `data/staged/depmap_24q4/`, then run:

```bash
# Free CPU node: verify all 158 data hashes, pre-tokenize all 18 cohorts, run classical baselines
bash scripts/run_stage6_qualia.sh --cpu-prep

# A100 80GB GPU node: unattended <90 min SIGTERM-resumable compute blocks
bash scripts/run_stage6_qualia.sh --gpu-block 1   # 6A SSL + 6B survival ensemble (s0..s4)
bash scripts/run_stage6_qualia.sh --gpu-block 2   # 6B organotropism + neural & TabPFN v2
bash scripts/run_stage6_qualia.sh --gpu-block 3   # 10-lineage 100% inductive Strict-LOCO
bash scripts/run_stage6_qualia.sh --gpu-block 4   # 6C ModDrop + 6D external eval + repro.json
```

### 4. Rebuild Manuscript PDF
```bash
cd paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

---

## Citation

```bibtex
@misc{garibaldi2026camp1,
  author       = {Garibaldi, Immanuel A.},
  title        = {Metastasis and Organ Colonization Prediction Models},
  year         = {2026},
  howpublished = {Preprint (Zenodo DOI: 10.5281/zenodo.25775465)},
  url          = {https://github.com/ifeigen/camp-1}
}
```
