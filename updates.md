# CaMP-1: Universal Pan-Cancer Metastasis & Organotropism Predictor (`camp-1`) - Live Updates

| Stage / Step | Maps To | What It Does | Key Output | Status |
|---|---|---|---|---|
| **Stage 1: Problem Statement & Triage** | `Q1–Q3` | Track A A100-scale triage (🟢 GREEN); lock pan-cancer + organotropism + MetMap `Q1–Q3` & falsification gates | `problem-statement.md` | **DONE** |
| **Stage 2: Literature & Deep Research** | `Q1–Q3` | 12-track deep research across 5 data tiers, A100 architectures, CR math, calibration, organotropism & SOTA; `git init` & S1+S2 commit | `deep-research-result.md` | **DONE** |
| **Stage 3: Plan & Gate V1** | `Q1–Q3` | Map every A100 stage, baseline, Venet/lineage-prior control & stop rule 1:1 to `Q1–Q3` → **Hard Stop Gate `V1`** | `plan.md` | **NEXT UP** |
| **Stage 4: Multi-Tier Data & Splits** | `Q1–Q3` | Ingest SCAN-B, GEO DMFS, METABRIC, TCGA, MSK-MET, CPTAC, MetMap 500, DepMap (SHA-256, primary-only, strict splits) | `data/dataset_manifest.json` | **PENDING** |
| **Stage 5: Active-Learning Code & Gate V2** | `Q1–Q3` | Build masked biomarker Transformer, competing-risk/organotropism heads & controls in readable slices (`file:line`) → **Hard Stop Gate `V2`** | `src/`, `tests/` | **PENDING** |
| **Stage 6: Qualia A100 Execution & Gate V3** | `Q1–Q3` | Run `<2h` checkpointed A100 training, missing-modality/LOCO/MetMap/DepMap evals & nulls → push & stop pods → **Hard Stop Gate `V3`** | `results/`, `repro.json` | **PENDING** |
| **Stage 7: Interpret & Viz** | `Q1–Q3` | `Interpreter` mechanistic synthesis + `Data` anomaly checks & publication figures | `runs/camp-1/{analysis,viz}/` | **PENDING** |
| **Stage 8: Paper & Gate V4** | `Q1–Q3` | Write LaTeX preprint grounded in `INTERPRETATION.md` + `gate-V3.md` → **Hard Stop Gate `V4`** | `paper/*.pdf` | **PENDING** |
| **Stage 9: Release & Outreach** | — | Private GH backup → public tag → Zenodo Concept DOI → open `Publisher` | GH Release + DOI | **PENDING** |

- **Deliverable:** Synthesized all 12 verified specialist tracks into [deep-research-result.md](file://wsl.localhost/Debian/home/ifeigen/lab/workspaces/camp-1/deep-research-result.md) and initialized the `camp-1` git repository with Stage 1 + Stage 2 committed at `ff67c0f` (`ff67c0f1f928f5d3b6a770215a203cca6aff4225`).
- **Exact next step:** Open **`BTW`** (and optionally **`Teacher`** early) to inspect `deep-research-result.md` and resolve the Stage 3 design decisions (e.g., `MSK-MET` Zenodo CC-BY verification, `MSK-CHORD` Phase-2 scope, DepMap 24Q4 staging) before drafting `plan.md` for Gate `V1`.

## Milestone Log
- **2026-12-27 (Stage 1 + Stage 2 — `ff67c0f`):** Completed Track A A100 triage + `problem-statement.md` and 12-track Stage 2 deep research bible (`deep-research-result.md`); ran `git init` and committed Stage 1 + Stage 2 (`ff67c0f1f928f5d3b6a770215a203cca6aff4225`).
