"""CaMP-1 Real-Data Bridge & Pre-Tokenized `stage_cache/` Shard Builder (HB-V2-1, W-V2-5).

Converts sealed Stage 4 cohorts (`src/data/ingest_and_manifest.py`) into strictly
`N=1` `SampleInput` / `SingleSampleTokens` shards cached under `stage_cache/tokens/*.pt`,
eliminating multi-GB text scanning during Qualia A100 training epochs and enforcing
zero-leakage SSL, Strict-LOCO, and CPTAC-2 `604_T` quarantine boundaries.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from src.contracts import (
    ALL_TROPISM_TARGETS,
    CPTAC2_CANCERS,
    CPTAC3_CANCERS,
    HeadName,
    Modality,
    N_TROPISM_TARGETS,
    TOP10_STRICT_LOCO_LINEAGES,
    TreatmentEra,
)
from src.data.ingest_and_manifest import (
    DEFAULT_REPO_ROOT,
    LOCO_LINEAGE_TO_TCGA_TYPES,
    NONBREAST_GEO_SPECS,
    assert_ssl_boundary,
    load_cptac_cohort,
    load_cptac_maf_mutations,
    load_gse7390_cohort,
    load_gse2034_cohort,
    load_gse25066_cohort,
    load_metabric_cohort,
    load_metmap_depmap_cohort,
    load_msk_met_cohort,
    load_nonbreast_geo_cohort,
    load_scanb_cohort,
    load_scanb_expression_chunked,
    load_tcga_cohort,
)
from src.features.single_sample_tokens import (
    EntityVocabulary,
    SampleInput,
    SingleSampleTokenizer,
    SingleSampleTokens,
)

# ---------------------------------------------------------------------------
# Canonical Lineage Taxonomy Mapping (TCGA/CPTAC codes <-> MSK-MET Cancer Types)
# ---------------------------------------------------------------------------
TCGA_OR_CPTAC_TO_CANONICAL_LINEAGE: dict[str, str] = {
    "BRCA": "Breast Cancer",
    "LUAD": "Non-Small Cell Lung Cancer",
    "LUSC": "Non-Small Cell Lung Cancer",
    "LSCC": "Non-Small Cell Lung Cancer",
    "COAD": "Colorectal Cancer",
    "READ": "Colorectal Cancer",
    "CRC": "Colorectal Cancer",
    "PRAD": "Prostate Cancer",
    "PAAD": "Pancreatic Cancer",
    "PDAC": "Pancreatic Cancer",
    "UCEC": "Endometrial Cancer",
    "UCS": "Endometrial Cancer",
    "BLCA": "Bladder Cancer",
    "LIHC": "Hepatobiliary Cancer",
    "CHOL": "Hepatobiliary Cancer",
    "ESCA": "Esophagogastric Cancer",
    "STAD": "Esophagogastric Cancer",
    "OV": "Ovarian Cancer",
    "HNSCC": "Head and Neck Cancer",
    "HNSC": "Head and Neck Cancer",
    "GBM": "Glioma",
    "LGG": "Glioma",
    "CCRCC": "Renal Cell Carcinoma",
    "KIRC": "Renal Cell Carcinoma",
    "KIRP": "Renal Cell Carcinoma",
    "KICH": "Renal Cell Carcinoma",
    "SKCM": "Melanoma",
    "THCA": "Thyroid Cancer",
    "SARC": "Soft Tissue Sarcoma",
    "CESC": "Cervical Cancer",
    "TGCT": "Germ Cell Tumor",
    "MESO": "Mesothelioma",
    "ACC": "Adrenocortical Carcinoma",
    "UVM": "Melanoma",
    "DLBC": "Lymphoma",
    "THYM": "Thymic Tumor",
}

CANONICAL_LINEAGE_LIST: tuple[str, ...] = tuple(
    dict.fromkeys(
        list(TOP10_STRICT_LOCO_LINEAGES)
        + sorted(set(TCGA_OR_CPTAC_TO_CANONICAL_LINEAGE.values()))
    )
)
LINEAGE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_LINEAGE_LIST)}


def canonicalize_lineage(raw_lineage: Any) -> str:
    """Map TCGA/CPTAC/MSK-MET cancer labels to canonical lineage strings."""
    s = str(raw_lineage or "").strip()
    if not s or s.lower() in ("nan", "none", "na", "unknown"):
        return "Unknown"
    up = s.upper()
    if up in TCGA_OR_CPTAC_TO_CANONICAL_LINEAGE:
        return TCGA_OR_CPTAC_TO_CANONICAL_LINEAGE[up]
    return s


def get_lineage_id(canonical_lineage: str) -> int:
    """Return deterministic integer lineage_id (0..K-1) or hash-bucketed fallback."""
    if canonical_lineage in LINEAGE_TO_ID:
        return LINEAGE_TO_ID[canonical_lineage]
    if canonical_lineage == "Unknown":
        return -1
    # Deterministic non-negative bucket within [len(CANONICAL_LINEAGE_LIST), 63]
    digest = int(hashlib.sha256(canonical_lineage.encode("utf-8")).hexdigest()[:8], 16)
    base = len(CANONICAL_LINEAGE_LIST)
    span = max(1, 64 - base)
    return base + (digest % span)


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _atomic_torch_save_local(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        torch.save(obj, tmp)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _group_mutations_by_sample(mut_df: Optional[pd.DataFrame]) -> dict[str, list[dict[str, Any]]]:
    """Index somatic mutation DataFrame by `Tumor_Sample_Barcode` in O(M) time."""
    if mut_df is None or mut_df.empty:
        return {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    cols = [c for c in ("Hugo_Symbol", "Variant_Classification", "HGVSp_Short", "is_hotspot") if c in mut_df.columns]
    for sid, sub in mut_df.groupby("Tumor_Sample_Barcode", sort=False):
        grouped[str(sid)] = sub[cols].to_dict(orient="records")
    return grouped


def _tokenize_records(
    samples: Sequence[SampleInput],
    tokenizer: SingleSampleTokenizer,
) -> list[SingleSampleTokens]:
    return [tokenizer.tokenize_sample(s, training=False) for s in samples]


def compute_empirical_lineage_priors(
    lineages: Sequence[str],
    targets: np.ndarray,
    train_mask: np.ndarray,
    laplace_alpha: float = 1.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fit leak-free empirical log-odds lineage priors strictly on training fold.

    Returns `(lineage_to_logits, global_fallback_logits)` each of shape `[6]`.
    """
    y_tr = np.asarray(targets[train_mask], dtype=np.float64)
    lin_tr = np.asarray(lineages, dtype=object)[train_mask]
    n_tr = max(1, len(y_tr))
    g_p = np.clip((np.nansum(y_tr, axis=0) + laplace_alpha) / (n_tr + 2.0 * laplace_alpha), 1e-4, 1.0 - 1e-4)
    global_logits = np.log(g_p / (1.0 - g_p)).astype(np.float32)

    lin_map: dict[str, np.ndarray] = {}
    for lin in sorted({str(x) for x in lin_tr}):
        m = lin_tr == lin
        n_l = int(np.sum(m))
        if n_l == 0:
            continue
        p_l = np.clip((np.nansum(y_tr[m], axis=0) + laplace_alpha) / (n_l + 2.0 * laplace_alpha), 1e-4, 1.0 - 1e-4)
        lin_map[lin] = np.log(p_l / (1.0 - p_l)).astype(np.float32)
    return lin_map, global_logits


# ---------------------------------------------------------------------------
# Per-Cohort Real Stage 4 -> SampleInput + Metadata Builders
# ---------------------------------------------------------------------------
def build_scanb_shard(
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
    *,
    repo_root: Optional[Path | str] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pre-tokenized SCAN-B (`SCANB.9206`) shard preserving `TreatGroup == 'None'`."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    cohort = load_scanb_cohort(repo_root=root, drfi_only=False, load_omics=False)
    clin = cohort.clinical.copy()
    clin = clin[clin["GEX.assay"].notna()].reset_index(drop=True)

    if max_samples is not None and len(clin) > max_samples:
        # Stratified sample ensuring both TreatGroup=="None" DRFi and treated DRFi are represented
        rng = np.random.default_rng(seed)
        none_drfi = clin[(clin["TreatGroup"].astype(str) == "None") & clin["has_valid_drfi"]]
        other_drfi = clin[(clin["TreatGroup"].astype(str) != "None") & clin["has_valid_drfi"]]
        n_none = min(len(none_drfi), max(2, max_samples // 2))
        n_other = min(len(other_drfi), max_samples - n_none)
        parts = []
        if n_none > 0:
            parts.append(none_drfi.iloc[rng.choice(len(none_drfi), size=n_none, replace=False)])
        if n_other > 0:
            parts.append(other_drfi.iloc[rng.choice(len(other_drfi), size=n_other, replace=False)])
        clin = pd.concat(parts, ignore_index=True)

    assay_ids = clin["GEX.assay"].astype(str).tolist()
    rna_df = load_scanb_expression_chunked(repo_root=root, sample_ids=assay_ids, map_to_hgnc=True)
    rna_cols = set(rna_df.columns)

    samples: list[SampleInput] = []
    lineages: list[str] = []
    folds: list[int] = []
    times: list[float] = []
    events: list[int] = []
    heads: list[int] = []
    treat_groups: list[str] = []
    lid_brca = get_lineage_id("Breast Cancer")

    for _, row in clin.iterrows():
        aid = str(row["GEX.assay"])
        if aid not in rna_cols:
            continue
        pid = str(row["Patient"])
        clin_dict: dict[str, Any] = {"CANCER_TYPE": lid_brca}
        age_v = _safe_float(row.get("Age (5-year range, e.g., 35(31-35), 40(36-40), 45(41-45) etc.)"))
        if age_v is not None:
            clin_dict["AGE"] = age_v
        sz_v = _safe_float(row.get("Size.mm"))
        if sz_v is not None:
            clin_dict["TUMOR_SIZE_CM"] = sz_v / 10.0
        ln_str = str(row.get("LNstatus", "")).strip()
        if ln_str in ("NodeNegative", "N0"):
            clin_dict["AJCC_N"] = 0
        elif ln_str in ("NodePositive", "N+"):
            clin_dict["AJCC_N"] = 1
        gr_v = _safe_float(row.get("NHG"))
        if gr_v is not None:
            clin_dict["GRADE"] = gr_v
        clin_dict["SEX"] = 0  # Female breast cohort

        samples.append(
            SampleInput(
                sample_id=pid,
                cohort_name="SCANB.9206",
                rna=rna_df[aid],
                clinical_dict=clin_dict,
                lineage_id=lid_brca,
            )
        )
        lineages.append("Breast Cancer")
        folds.append(int(row["fold"]) if pd.notna(row.get("fold")) else 0)
        has_drfi = bool(row.get("has_valid_drfi", False))
        t_val = _safe_float(row.get("time_years")) if has_drfi else None
        e_val = _safe_float(row.get("event_cr")) if has_drfi else None
        times.append(float(t_val) if (t_val is not None and t_val > 0) else 0.0)
        events.append(int(e_val) if (e_val is not None and has_drfi) else -1)
        heads.append(1 if (has_drfi and t_val is not None and t_val > 0 and e_val is not None) else 0)
        treat_groups.append(str(row.get("TreatGroup", "Unknown")).strip())

    tokens = _tokenize_records(samples, tokenizer)
    return {
        "cohort_slug": "scanb_9206",
        "cohort_name": "SCANB.9206",
        "tokens": tokens,
        "sample_ids": [s.sample_id for s in samples],
        "cohort_names": [s.cohort_name for s in samples],
        "lineages": lineages,
        "folds": np.asarray(folds, dtype=np.int64),
        "times": np.asarray(times, dtype=np.float32),
        "events": np.asarray(events, dtype=np.int64),
        "heads": np.asarray(heads, dtype=np.int64),
        "treat_groups": treat_groups,
    }


def build_tcga_shard(
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
    *,
    repo_root: Optional[Path | str] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pre-tokenized TCGA PanCanAtlas shard (RNA + MC3 mutations + gene-level CNA)."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    base = load_tcga_cohort(repo_root=root, endpoint="PFI", m0_only=True, load_omics=False)
    clin = base.clinical.copy()

    if max_samples is not None and len(clin) > max_samples:
        rng = np.random.default_rng(seed)
        # Ensure multi-lineage representation (including BRCA, LUAD, COAD if available)
        chosen_idx: list[int] = []
        for pref in ("BRCA", "LUAD", "COAD", "PRAD", "PAAD", "UCEC"):
            sub_idx = clin.index[clin["type"] == pref].tolist()
            if sub_idx and len(chosen_idx) < max_samples:
                chosen_idx.append(int(sub_idx[0]))
        rem = [i for i in range(len(clin)) if i not in set(chosen_idx)]
        need = max(0, max_samples - len(chosen_idx))
        if need > 0 and rem:
            chosen_idx.extend(rng.choice(rem, size=min(need, len(rem)), replace=False).tolist())
        clin = clin.iloc[sorted(chosen_idx)].reset_index(drop=True)

    pts = clin["bcr_patient_barcode"].astype(str).tolist()
    cohort = load_tcga_cohort(
        repo_root=root,
        endpoint="PFI",
        m0_only=True,
        load_omics=True,
        omics_modalities=("rna", "mutations", "cna"),
        sample_subset=pts,
        cna_target_genes=list(vocab.driver_genes),
    )
    rna_df = cohort.omics.get("rna", pd.DataFrame())
    cna_df = cohort.omics.get("cna", pd.DataFrame())
    mut_by_pt = _group_mutations_by_sample(cohort.omics.get("mutations"))
    wes_genes = vocab.get_panel_gene_set("WES")

    samples: list[SampleInput] = []
    lineages: list[str] = []
    raw_types: list[str] = []
    folds: list[int] = []
    times: list[float] = []
    events: list[int] = []
    heads: list[int] = []
    treat_groups: list[str] = []

    for _, row in cohort.clinical.iterrows():
        pt = str(row["bcr_patient_barcode"])
        raw_ct = str(row.get("type", "Unknown")).strip()
        canon_lin = canonicalize_lineage(raw_ct)
        lid = get_lineage_id(canon_lin)

        rna_s = rna_df[pt] if pt in rna_df.columns else None
        cna_s = cna_df[pt] if pt in cna_df.columns else None
        mut_list = mut_by_pt.get(pt)
        has_dna = (cna_s is not None) or (mut_list is not None)

        clin_dict: dict[str, Any] = {"CANCER_TYPE": lid}
        age_v = _safe_float(row.get("age_at_initial_pathologic_diagnosis"))
        if age_v is not None:
            clin_dict["AGE"] = age_v
        g_str = str(row.get("gender", "")).upper().strip()
        if g_str == "FEMALE":
            clin_dict["SEX"] = 0
        elif g_str == "MALE":
            clin_dict["SEX"] = 1

        samples.append(
            SampleInput(
                sample_id=pt,
                cohort_name="TCGA",
                rna=rna_s,
                dna_mutations=mut_list if has_dna else None,
                dna_cna=cna_s,
                dna_assayed_genes=wes_genes if has_dna else None,
                dna_cna_is_continuous=True,
                clinical_dict=clin_dict,
                lineage_id=lid,
            )
        )
        lineages.append(canon_lin)
        raw_types.append(raw_ct)
        folds.append(int(row["fold"]) if pd.notna(row.get("fold")) else 0)
        times.append(float(row["time_years"]))
        events.append(int(row["event_cr"]))
        heads.append(2)
        treat_groups.append("TCGA_MIXED")

    tokens = _tokenize_records(samples, tokenizer)
    return {
        "cohort_slug": "tcga_pancan",
        "cohort_name": "TCGA",
        "tokens": tokens,
        "sample_ids": [s.sample_id for s in samples],
        "cohort_names": [s.cohort_name for s in samples],
        "lineages": lineages,
        "raw_types": raw_types,
        "folds": np.asarray(folds, dtype=np.int64),
        "times": np.asarray(times, dtype=np.float32),
        "events": np.asarray(events, dtype=np.int64),
        "heads": np.asarray(heads, dtype=np.int64),
        "treat_groups": treat_groups,
    }


def build_metabric_shard(
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
    *,
    repo_root: Optional[Path | str] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pre-tokenized METABRIC shard (RNA + exact 173-gene DNA panel + discrete CNA)."""
    import pyarrow.parquet as pq

    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    base = load_metabric_cohort(repo_root=root, load_omics=False)
    clin = base.clinical.copy()
    cbio_dir = root / "data/raw/cbioportal"
    mrna_cols = set(pq.ParquetFile(cbio_dir / "brca_metabric_mrna.parquet").schema.names) if (cbio_dir / "brca_metabric_mrna.parquet").exists() else set()
    cna_cols = set(pq.ParquetFile(cbio_dir / "brca_metabric_cna.parquet").schema.names) if (cbio_dir / "brca_metabric_cna.parquet").exists() else set()

    has_any = clin["sampleId"].astype(str).isin(mrna_cols | cna_cols)
    if has_any.any():
        clin = clin[has_any].reset_index(drop=True)

    if max_samples is not None and len(clin) > max_samples:
        rng = np.random.default_rng(seed)
        both = clin[clin["sampleId"].astype(str).isin(mrna_cols & cna_cols)]
        pool = both if len(both) >= max_samples else clin
        idx = rng.choice(len(pool), size=min(max_samples, len(pool)), replace=False)
        clin = pool.iloc[sorted(idx)].reset_index(drop=True)

    cohort = load_metabric_cohort(
        repo_root=root,
        load_omics=True,
        sample_subset=clin["sampleId"].astype(str).tolist(),
    )
    clin = cohort.clinical.copy()
    rna_df = cohort.omics.get("rna", pd.DataFrame())
    cna_df = cohort.omics.get("cna", pd.DataFrame())
    mut_by_sid = _group_mutations_by_sample(cohort.omics.get("mutations"))
    panel_173 = frozenset(cohort.assay_masks.get("dna_assayed_genes", []))

    lid_brca = get_lineage_id("Breast Cancer")
    samples: list[SampleInput] = []
    folds: list[int] = []
    times: list[float] = []
    events: list[int] = []

    for _, row in clin.iterrows():
        sid = str(row["sampleId"])
        rna_s = rna_df[sid] if sid in rna_df.columns else None
        cna_s = cna_df[sid] if sid in cna_df.columns else None
        mut_list = mut_by_sid.get(sid)
        has_dna = bool(panel_173) and ((cna_s is not None) or (mut_list is not None))

        clin_dict: dict[str, Any] = {"CANCER_TYPE": lid_brca, "SEX": 0}
        age_v = _safe_float(row.get("AGE_AT_DIAGNOSIS"))
        if age_v is not None:
            clin_dict["AGE"] = age_v
        sz_v = _safe_float(row.get("TUMOR_SIZE"))
        if sz_v is not None:
            clin_dict["TUMOR_SIZE_CM"] = sz_v / 10.0
        ln_v = _safe_float(row.get("LYMPH_NODES_EXAMINED_POSITIVE"))
        if ln_v is not None:
            clin_dict["AJCC_N"] = 1 if ln_v > 0 else 0
        gr_v = _safe_float(row.get("GRADE"))
        if gr_v is not None:
            clin_dict["GRADE"] = gr_v

        samples.append(
            SampleInput(
                sample_id=sid,
                cohort_name="METABRIC",
                rna=rna_s,
                dna_mutations=mut_list if has_dna else None,
                dna_cna=cna_s if has_dna else None,
                dna_assayed_genes=panel_173 if has_dna else None,
                dna_cna_is_continuous=False,
                clinical_dict=clin_dict,
                lineage_id=lid_brca,
            )
        )
        folds.append(int(row["fold"]) if pd.notna(row.get("fold")) else 0)
        times.append(float(row["time_years"]))
        events.append(int(row["event_cr"]))

    tokens = _tokenize_records(samples, tokenizer)
    return {
        "cohort_slug": "metabric",
        "cohort_name": "METABRIC",
        "tokens": tokens,
        "sample_ids": [s.sample_id for s in samples],
        "cohort_names": [s.cohort_name for s in samples],
        "lineages": ["Breast Cancer"] * len(samples),
        "folds": np.asarray(folds, dtype=np.int64),
        "times": np.asarray(times, dtype=np.float32),
        "events": np.asarray(events, dtype=np.int64),
        "heads": np.full(len(samples), 2, dtype=np.int64),
        "treat_groups": ["METABRIC_MIXED"] * len(samples),
    }


def build_cptac_shard(
    phase: str,
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
    *,
    repo_root: Optional[Path | str] = None,
    max_per_cancer: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pre-tokenized CPTAC-2 (SSL-only) or CPTAC-3 (7 locked external) 4-way shard.

    Uses explicit `CPTAC-2:<CANCER>` / `CPTAC-3:<CANCER>` cohort names AND canonical
    lineages so `assert_strict_loco_isolation` always isolates individual lineages (`W-V2-5`).
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    phase_key = "CPTAC-2" if phase.strip().upper() in ("CPTAC2", "CPTAC-2") else "CPTAC-3"
    base_cohort = load_cptac_cohort(
        phase_key.lower().replace("-", ""),
        repo_root=root,
        load_omics=False,
    )
    wes_genes = vocab.get_panel_gene_set("WES")
    rng = np.random.default_rng(seed)

    samples: list[SampleInput] = []
    cohort_names: list[str] = []
    lineages: list[str] = []
    raw_cancers: list[str] = []
    times: list[float] = []
    events: list[int] = []
    heads: list[int] = []
    has_valid_pfs: list[bool] = []

    # Pre-select case_ids across all cancers and scan PanCan Union MAF ONCE (avoids 7x redundant gzip scans)
    selected_by_cancer: dict[str, list[str]] = {}
    all_selected_ids: list[str] = []
    for cancer in base_cohort.metadata["cancers"]:
        sub_clin = base_cohort.clinical[base_cohort.clinical["cancer_type"] == cancer].reset_index(drop=True)
        if phase_key == "CPTAC-3":
            valid_sub = sub_clin[sub_clin["has_valid_pfs"]]
            if len(valid_sub) > 0:
                sub_clin = valid_sub.reset_index(drop=True)
        if max_per_cancer is not None and len(sub_clin) > max_per_cancer:
            idx = rng.choice(len(sub_clin), size=max_per_cancer, replace=False)
            sub_clin = sub_clin.iloc[sorted(idx)].reset_index(drop=True)
        cids = sub_clin["case_id"].astype(str).tolist()
        selected_by_cancer[cancer] = cids
        all_selected_ids.extend(cids)

    maf_all = load_cptac_maf_mutations(repo_root=root, case_ids=sorted(set(all_selected_ids)))
    mut_by_cid_all = _group_mutations_by_sample(maf_all)
    del maf_all

    for cancer in base_cohort.metadata["cancers"]:
        # Load ONE cancer at a time strictly for selected case_ids (keeps local WSL RAM < 400 MiB!)
        c_cohort = load_cptac_cohort(
            cancer,
            repo_root=root,
            load_omics=True,
            omics_modalities=("proteomics", "phospho", "rna", "cna"),
            sample_subset=selected_by_cancer[cancer],
        )
        c_om = c_cohort.omics.get(cancer, {})
        rna_df = c_om.get("rna", pd.DataFrame())
        prot_df = c_om.get("proteomics", pd.DataFrame())
        phos_df = c_om.get("phospho", pd.DataFrame())
        cna_df = c_om.get("cna", pd.DataFrame())
        mut_by_cid = mut_by_cid_all

        canon_lin = canonicalize_lineage(cancer)
        lid = get_lineage_id(canon_lin)
        c_tag = f"{phase_key}:{cancer}"

        for _, row in c_cohort.clinical.iterrows():
            cid = str(row["case_id"])
            rna_s = rna_df[cid] if cid in rna_df.columns else None
            prot_s = prot_df[cid] if cid in prot_df.columns else None
            phos_s = phos_df[cid] if cid in phos_df.columns else None
            cna_s = cna_df[cid] if cid in cna_df.columns else None
            mut_list = mut_by_cid.get(cid)
            has_dna = (cna_s is not None) or (mut_list is not None)

            clin_dict: dict[str, Any] = {"CANCER_TYPE": lid}
            age_v = _safe_float(row.get("age"))
            if age_v is not None:
                clin_dict["AGE"] = age_v

            samples.append(
                SampleInput(
                    sample_id=f"{cancer}:{cid}",
                    cohort_name=c_tag,
                    rna=rna_s,
                    proteomics=prot_s,
                    phospho=phos_s,
                    dna_mutations=mut_list if has_dna else None,
                    dna_cna=cna_s,
                    dna_assayed_genes=wes_genes if has_dna else None,
                    dna_cna_is_continuous=True,
                    clinical_dict=clin_dict,
                    lineage_id=lid,
                )
            )
            cohort_names.append(c_tag)
            lineages.append(canon_lin)
            raw_cancers.append(cancer)
            vp = bool(row.get("has_valid_pfs", False))
            has_valid_pfs.append(vp)
            times.append(float(row["time_years"]) if vp else 0.0)
            events.append(int(row["event_cr"]) if vp else -1)
            heads.append(2 if (phase_key == "CPTAC-3" and vp) else 0)
        del c_cohort, c_om, rna_df, prot_df, phos_df, cna_df
        gc.collect()

    tokens = _tokenize_records(samples, tokenizer)
    slug = "cptac2_ssl" if phase_key == "CPTAC-2" else "cptac3_ext"
    return {
        "cohort_slug": slug,
        "cohort_name": phase_key,
        "tokens": tokens,
        "sample_ids": [s.sample_id for s in samples],
        "cohort_names": cohort_names,
        "lineages": lineages,
        "raw_cancers": raw_cancers,
        "folds": np.full(len(samples), -1, dtype=np.int64),
        "times": np.asarray(times, dtype=np.float32),
        "events": np.asarray(events, dtype=np.int64),
        "heads": np.asarray(heads, dtype=np.int64),
        "has_valid_pfs": np.asarray(has_valid_pfs, dtype=bool),
        "treat_groups": [f"{phase_key}_MODERN"] * len(samples),
        "metadata": base_cohort.metadata,
    }


def build_msk_met_shard(
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
    *,
    repo_root: Optional[Path | str] = None,
    subset: str = "marginal",
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pre-tokenized MSK-MET shard with exact IMPACT341/410/468 assay-coverage masks."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    base = load_msk_met_cohort(repo_root=root, subset=subset, load_omics=False)
    clin = base.clinical.copy()

    if max_samples is not None and len(clin) > max_samples:
        rng = np.random.default_rng(seed)
        chosen: list[int] = []
        # Ensure Top-10 lineages and positive/negative outcomes are represented
        for lin in TOP10_STRICT_LOCO_LINEAGES:
            sub_idx = clin.index[clin["CANCER_TYPE"] == lin].tolist()
            if sub_idx and len(chosen) < max_samples:
                k = min(len(sub_idx), max(1, max_samples // len(TOP10_STRICT_LOCO_LINEAGES)))
                chosen.extend(rng.choice(sub_idx, size=k, replace=False).tolist())
        chosen = list(dict.fromkeys(chosen))[:max_samples]
        rem = [i for i in range(len(clin)) if i not in set(chosen)]
        if len(chosen) < max_samples and rem:
            chosen.extend(rng.choice(rem, size=min(max_samples - len(chosen), len(rem)), replace=False).tolist())
        clin = clin.iloc[sorted(chosen)].reset_index(drop=True)

    cohort = load_msk_met_cohort(
        repo_root=root,
        subset=subset,
        load_omics=True,
        sample_subset=clin["SAMPLE_ID"].astype(str).tolist(),
    )
    cna_df = cohort.omics.get("cna", pd.DataFrame())
    mut_by_sid = _group_mutations_by_sample(cohort.omics.get("mutations"))
    panels = cohort.assay_masks["panel_gene_sets"]

    samples: list[SampleInput] = []
    lineages: list[str] = []
    folds: list[int] = []
    targets: list[list[float]] = []
    gene_panels: list[str] = []
    post_surg: list[bool] = []
    post_seq: list[bool] = []

    for _, row in cohort.clinical.iterrows():
        sid = str(row["SAMPLE_ID"])
        ct = canonicalize_lineage(row.get("CANCER_TYPE", "Unknown"))
        lid = get_lineage_id(ct)
        panel_name = str(row.get("GENE_PANEL", "IMPACT468")).strip().upper()
        if panel_name in ("IM3", "IMPACT341"):
            assayed = frozenset(panels["IMPACT341"])
        elif panel_name in ("IM5", "IMPACT410"):
            assayed = frozenset(panels["IMPACT410"])
        else:
            assayed = frozenset(panels["IMPACT468"])

        globals_dict: dict[str, float] = {}
        for g_key, c_col in (("TMB", "TMB_NONSYNONYMOUS"), ("FGA", "FGA"), ("MSI_SCORE", "MSI_SCORE")):
            v = _safe_float(row.get(c_col))
            if v is not None:
                globals_dict[g_key] = v

        clin_dict: dict[str, Any] = {"CANCER_TYPE": lid}
        sex_str = str(row.get("SEX", "")).upper().strip()
        if sex_str == "FEMALE":
            clin_dict["SEX"] = 0
        elif sex_str == "MALE":
            clin_dict["SEX"] = 1
        age_v = _safe_float(row.get("AGE_AT_SEQ_REPORT"))
        if age_v is not None:
            clin_dict["AGE"] = age_v

        cna_s = cna_df[sid] if sid in cna_df.columns else None
        mut_list = mut_by_sid.get(sid)

        samples.append(
            SampleInput(
                sample_id=sid,
                cohort_name="MSK-MET",
                dna_mutations=mut_list,
                dna_cna=cna_s,
                dna_assayed_genes=assayed,
                dna_cna_is_continuous=False,
                globals_dict=globals_dict,
                clinical_dict=clin_dict,
                lineage_id=lid,
            )
        )
        lineages.append(ct)
        folds.append(int(row["fold"]) if pd.notna(row.get("fold")) else 0)
        targets.append([float(row.get(f"y_{t}", 0.0)) for t in ALL_TROPISM_TARGETS])
        gene_panels.append(panel_name)
        post_surg.append(bool(row.get("is_post_surgery_metachronous", False)))
        post_seq.append(bool(row.get("is_post_sequencing_metachronous", False)))

    tokens = _tokenize_records(samples, tokenizer)
    return {
        "cohort_slug": f"msk_met_{subset}",
        "cohort_name": "MSK-MET",
        "tokens": tokens,
        "sample_ids": [s.sample_id for s in samples],
        "cohort_names": ["MSK-MET"] * len(samples),
        "lineages": lineages,
        "folds": np.asarray(folds, dtype=np.int64),
        "targets": np.asarray(targets, dtype=np.float32),
        "gene_panels": gene_panels,
        "is_post_surgery_metachronous": np.asarray(post_surg, dtype=bool),
        "is_post_sequencing_metachronous": np.asarray(post_seq, dtype=bool),
    }


def build_geo_shard(
    gse_id: str,
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
    *,
    repo_root: Optional[Path | str] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pre-tokenized locked external GEO shard (GPL-mapped HGNC RNA + endpoints)."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    gse = gse_id.strip().upper()
    if gse == "GSE2034":
        base = load_gse2034_cohort(repo_root=root, load_omics=False)
        cancer_type = "Breast Cancer"
    elif gse == "GSE7390":
        base = load_gse7390_cohort(repo_root=root, load_omics=False)
        cancer_type = "Breast Cancer"
    elif gse == "GSE25066":
        base = load_gse25066_cohort(repo_root=root, load_omics=False)
        cancer_type = "Breast Cancer"
    else:
        base = load_nonbreast_geo_cohort(gse, repo_root=root, load_omics=False)
        cancer_type = str(base.metadata.get("cancer_type", "Unknown"))

    clin = base.clinical.copy()
    if "has_valid_survival" in clin.columns:
        valid = clin[clin["has_valid_survival"]]
        if len(valid) > 0:
            clin = valid.reset_index(drop=True)
    else:
        clin = clin[pd.to_numeric(clin["time_years"], errors="coerce").gt(0) & pd.to_numeric(clin["event_cr"], errors="coerce").notna()].reset_index(drop=True)

    if max_samples is not None and len(clin) > max_samples:
        rng = np.random.default_rng(seed)
        ev1 = clin[clin["event_cr"] == 1.0]
        ev0 = clin[clin["event_cr"] != 1.0]
        n1 = min(len(ev1), max(2, max_samples // 2))
        n0 = min(len(ev0), max_samples - n1)
        parts = []
        if n1 > 0:
            parts.append(ev1.iloc[rng.choice(len(ev1), size=n1, replace=False)])
        if n0 > 0:
            parts.append(ev0.iloc[rng.choice(len(ev0), size=n0, replace=False)])
        clin = pd.concat(parts, ignore_index=True)

    gsms = clin["gsm"].astype(str).tolist()
    if gse == "GSE2034":
        cohort = load_gse2034_cohort(repo_root=root, load_omics=True, sample_subset=gsms)
    elif gse == "GSE7390":
        cohort = load_gse7390_cohort(repo_root=root, load_omics=True, sample_subset=gsms)
    elif gse == "GSE25066":
        cohort = load_gse25066_cohort(repo_root=root, load_omics=True, sample_subset=gsms)
    else:
        cohort = load_nonbreast_geo_cohort(gse, repo_root=root, load_omics=True, sample_subset=gsms)

    rna_df = cohort.omics["rna"]
    lid = get_lineage_id(canonicalize_lineage(cancer_type))

    samples: list[SampleInput] = []
    times: list[float] = []
    events: list[int] = []
    adj_ctx: list[str] = []

    for _, row in cohort.clinical.iterrows():
        gsm = str(row["gsm"])
        if gsm not in rna_df.columns:
            continue
        t_v = _safe_float(row.get("time_years"))
        e_v = _safe_float(row.get("event_cr"))
        if t_v is None or t_v <= 0 or e_v is None:
            continue
        samples.append(
            SampleInput(
                sample_id=gsm,
                cohort_name=gse,
                rna=rna_df[gsm],
                clinical_dict={"CANCER_TYPE": lid},
                lineage_id=lid,
            )
        )
        times.append(float(t_v))
        events.append(int(e_v))
        adj_ctx.append(str(row.get("adj_ctx", "NA")))

    tokens = _tokenize_records(samples, tokenizer)
    return {
        "cohort_slug": gse.lower(),
        "cohort_name": gse,
        "head": cohort.head.value,
        "endpoint": cohort.endpoint,
        "treatment_era": cohort.treatment_era.value,
        "tokens": tokens,
        "sample_ids": [s.sample_id for s in samples],
        "cohort_names": [gse] * len(samples),
        "lineages": [canonicalize_lineage(cancer_type)] * len(samples),
        "times": np.asarray(times, dtype=np.float32),
        "events": np.asarray(events, dtype=np.int64),
        "adj_ctx": adj_ctx,
    }


def build_metmap_depmap_shard(
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
    *,
    repo_root: Optional[Path | str] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build pre-tokenized Tier 5 MetMap 500 + DepMap 24Q4 + Gygi shard."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    base = load_metmap_depmap_cohort(repo_root=root, stratum="all", load_omics=False)
    clin = base.clinical.copy()

    if max_samples is not None and len(clin) > max_samples:
        rng = np.random.default_rng(seed)
        prim_gygi = clin[clin["is_jin_pure_primary"] & clin["has_gygi_proteomics"] & clin["growth_rate_mean"].notna()]
        pool = prim_gygi if len(prim_gygi) >= max_samples else clin
        idx = rng.choice(len(pool), size=min(max_samples, len(pool)), replace=False)
        clin = pool.iloc[sorted(idx)].reset_index(drop=True)

    mids = clin["ModelID"].astype(str).tolist()
    cohort = load_metmap_depmap_cohort(repo_root=root, stratum="all", load_omics=True, sample_subset=mids)
    rna_df = cohort.omics.get("rna", pd.DataFrame())          # ModelID x Gene
    cn_df = cohort.omics.get("cn_log2", pd.DataFrame())       # ModelID x Gene
    gygi_df = cohort.omics.get("gygi_proteomics", pd.DataFrame())  # Gene x CCLE_name
    mut_by_mid = _group_mutations_by_sample(cohort.omics.get("mutations"))
    wes_genes = vocab.get_panel_gene_set("WES")

    samples: list[SampleInput] = []
    for _, row in cohort.clinical.iterrows():
        mid = str(row["ModelID"])
        ccle = str(row["CCLE_name"])
        rna_s = rna_df.loc[mid] if mid in rna_df.index else None
        cn_s = cn_df.loc[mid] if mid in cn_df.index else None
        prot_s = gygi_df[ccle] if ccle in gygi_df.columns else None
        mut_list = mut_by_mid.get(mid)
        has_dna = (cn_s is not None) or (mut_list is not None)

        samples.append(
            SampleInput(
                sample_id=mid,
                cohort_name="MetMap500",
                rna=rna_s,
                proteomics=prot_s,
                dna_mutations=mut_list if has_dna else None,
                dna_cna=cn_s,
                dna_assayed_genes=wes_genes if has_dna else None,
                dna_cna_is_continuous=True,
                # CANCER_TYPE strictly omitted (zero-shot MetMap evaluation)
                clinical_dict={},
                lineage_id=-1,
            )
        )

    tokens = _tokenize_records(samples, tokenizer)
    # Build long MetMap table & annotation table compatible with evaluate_metmap_zeroshot
    mm_rows: list[dict[str, Any]] = []
    for _, row in cohort.clinical.iterrows():
        mid = str(row["ModelID"])
        for tgt in ("All 5", "Brain", "Lung", "Liver", "Bone", "Kidney"):
            mcol = f"metmap_mean_{tgt}"
            pcol = f"metmap_pen_{tgt}"
            if mcol in row and pd.notna(row[mcol]):
                mm_rows.append(
                    {
                        "depmap_id": mid,
                        "target": tgt,
                        "mean": float(row[mcol]),
                        "penetrance": float(row[pcol]) if pcol in row and pd.notna(row[pcol]) else float("nan"),
                    }
                )
    annot_df = pd.DataFrame(
        {
            "depmap_id": cohort.clinical["ModelID"].astype(str),
            "lineage": cohort.clinical["OncotreeLineage"].fillna("Unknown").astype(str),
            "growth_rate": pd.to_numeric(cohort.clinical["growth_rate_mean"], errors="coerce"),
            "corrected_site_of_origin": cohort.clinical["corrected_site_of_origin"].astype(str),
            "primary_met_3category": cohort.clinical["primary_met_3category"].astype(str),
            "PrimaryOrMetastasis": cohort.clinical["PrimaryOrMetastasis"].fillna("Unknown").astype(str),
        }
    )
    return {
        "cohort_slug": "metmap_depmap",
        "cohort_name": "MetMap500",
        "tokens": tokens,
        "sample_ids": [s.sample_id for s in samples],
        "cohort_names": ["MetMap500"] * len(samples),
        "metmap_long_df": pd.DataFrame(mm_rows),
        "annotation_df": annot_df,
        "crispr_chronos": cohort.omics.get("crispr_chronos", pd.DataFrame()),
        "cn_log2": cn_df,
        "rna": rna_df,
        "common_essentials": cohort.omics.get("common_essentials", []),
    }


# ---------------------------------------------------------------------------
# Full Stage Cache Builder & Loader
# ---------------------------------------------------------------------------
ALL_CACHE_COHORTS: tuple[str, ...] = (
    "scanb",
    "tcga",
    "metabric",
    "cptac2",
    "cptac3",
    "msk_met",
    "gse2034",
    "gse7390",
    "gse25066",
    "gse39582",
    "gse31210",
    "gse50081",
    "gse116918",
    "gse30219",
    "gse65858",
    "gse14333",
    "gse17536",
    "metmap",
)


def build_stage_cache(
    cache_dir: Path | str,
    *,
    repo_root: Optional[Path | str] = None,
    cohorts: Sequence[str] = ALL_CACHE_COHORTS,
    max_per_cohort: Optional[int] = None,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Pre-tokenize Stage 4 cohorts into `<cache_dir>/tokens/<slug>.pt` shards."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    cdir = Path(cache_dir)
    tok_dir = cdir / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)

    vocab = EntityVocabulary.from_files(repo_root=root)
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    built: dict[str, Any] = {}
    t0_all = time.time()

    for key in cohorts:
        k = key.strip().lower()
        t0 = time.time()
        out_name_map = {
            "scanb": "scanb_9206.pt",
            "tcga": "tcga_pancan.pt",
            "metabric": "metabric.pt",
            "cptac2": "cptac2_ssl.pt",
            "cptac3": "cptac3_ext.pt",
            "msk_met": "msk_met_marginal.pt",
            "metmap": "metmap_depmap.pt",
        }
        fname = out_name_map.get(k, f"{k}.pt")
        out_path = tok_dir / fname
        if out_path.exists() and not overwrite:
            shard = torch.load(out_path, map_location="cpu", weights_only=False)
            built[k] = {"path": str(out_path), "n_samples": len(shard["tokens"]), "cached": True}
            continue

        if k == "scanb":
            shard = build_scanb_shard(vocab, tokenizer, repo_root=root, max_samples=max_per_cohort, seed=seed)
        elif k == "tcga":
            shard = build_tcga_shard(vocab, tokenizer, repo_root=root, max_samples=max_per_cohort, seed=seed)
        elif k == "metabric":
            shard = build_metabric_shard(vocab, tokenizer, repo_root=root, max_samples=max_per_cohort, seed=seed)
        elif k == "cptac2":
            mpc = max(2, max_per_cohort // len(CPTAC2_CANCERS)) if max_per_cohort is not None else None
            shard = build_cptac_shard("CPTAC-2", vocab, tokenizer, repo_root=root, max_per_cancer=mpc, seed=seed)
        elif k == "cptac3":
            mpc = max(2, max_per_cohort // len(CPTAC3_CANCERS)) if max_per_cohort is not None else None
            shard = build_cptac_shard("CPTAC-3", vocab, tokenizer, repo_root=root, max_per_cancer=mpc, seed=seed)
        elif k == "msk_met":
            shard = build_msk_met_shard(vocab, tokenizer, repo_root=root, subset="marginal", max_samples=max_per_cohort, seed=seed)
        elif k == "metmap":
            shard = build_metmap_depmap_shard(vocab, tokenizer, repo_root=root, max_samples=max_per_cohort, seed=seed)
        elif k.startswith("gse"):
            shard = build_geo_shard(k.upper(), vocab, tokenizer, repo_root=root, max_samples=max_per_cohort, seed=seed)
        else:
            raise ValueError(f"Unknown cache cohort key: {key!r}")

        shard["built_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_torch_save_local(shard, out_path)
        built[k] = {
            "path": str(out_path),
            "n_samples": len(shard["tokens"]),
            "elapsed_sec": round(time.time() - t0, 2),
            "cached": False,
        }
        del shard
        gc.collect()

    index_path = cdir / "cache_index.json"
    index_payload = {
        "schema_version": "camp1_stage_cache_v1",
        "built_utc": datetime.now(timezone.utc).isoformat(),
        "max_per_cohort": max_per_cohort,
        "elapsed_total_sec": round(time.time() - t0_all, 2),
        "cohorts": built,
    }
    tmp_idx = index_path.with_suffix(".json.tmp")
    tmp_idx.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    os.replace(tmp_idx, index_path)
    return index_payload


def load_stage_cache_shard(cache_dir: Path | str, slug: str) -> dict[str, Any]:
    """Load a pre-tokenized `.pt` shard from `<cache_dir>/tokens/<slug>.pt`."""
    p = Path(cache_dir) / "tokens" / f"{slug}.pt"
    if not p.exists():
        raise FileNotFoundError(
            f"Pre-tokenized stage_cache shard missing: {p}. Run `python -m src.data.stage_cache_builder --cache-dir {cache_dir}` first."
        )
    return torch.load(p, map_location="cpu", weights_only=False)


def assemble_core_pool(
    cache_dir: Path | str,
    *,
    fold: int = 0,
    include_ssl_only_cptac2: bool = True,
    held_out_loco_lineage: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble Stage 6A/6B-Core pool from pre-tokenized `stage_cache/` shards with boundary checks."""
    shards = [
        load_stage_cache_shard(cache_dir, "scanb_9206"),
        load_stage_cache_shard(cache_dir, "tcga_pancan"),
        load_stage_cache_shard(cache_dir, "metabric"),
    ]
    if include_ssl_only_cptac2:
        shards.append(load_stage_cache_shard(cache_dir, "cptac2_ssl"))

    tokens: list[SingleSampleTokens] = []
    sample_ids: list[str] = []
    cohort_names: list[str] = []
    lineages: list[str] = []
    folds: list[int] = []
    times: list[float] = []
    events: list[int] = []
    heads: list[int] = []
    treat_groups: list[str] = []

    tcga_banned = LOCO_LINEAGE_TO_TCGA_TYPES.get(held_out_loco_lineage or "", frozenset())

    for sh in shards:
        for i, tok in enumerate(sh["tokens"]):
            cname = str(sh["cohort_names"][i])
            lin = str(sh["lineages"][i])
            if held_out_loco_lineage is not None:
                if lin == held_out_loco_lineage or lin.upper() in tcga_banned:
                    continue
                if held_out_loco_lineage == "Breast Cancer" and cname in ("SCANB.9206", "METABRIC", "CPTAC-2:BRCA"):
                    continue
                if held_out_loco_lineage == "Colorectal Cancer" and cname == "CPTAC-2:COAD":
                    continue
                if held_out_loco_lineage == "Ovarian Cancer" and cname == "CPTAC-2:OV":
                    continue
            tokens.append(tok)
            sample_ids.append(str(sh["sample_ids"][i]))
            cohort_names.append(cname)
            lineages.append(lin)
            folds.append(int(sh["folds"][i]))
            times.append(float(sh["times"][i]))
            events.append(int(sh["events"][i]))
            heads.append(int(sh["heads"][i]))
            treat_groups.append(str(sh["treat_groups"][i]))

    assert_ssl_boundary(
        cohort_names,
        held_out_loco_lineage=held_out_loco_lineage,
        sample_lineages=lineages,
    )

    folds_arr = np.asarray(folds, dtype=np.int64)
    heads_arr = np.asarray(heads, dtype=np.int64)
    # Supervised Core uses only Head 1 & Head 2 samples (excludes SSL-only CPTAC-2 & non-DRFi SCAN-B)
    sup_mask = heads_arr > 0
    is_train_mask = folds_arr != int(fold)
    return {
        "tokens": tokens,
        "sample_ids": sample_ids,
        "cohort_names": cohort_names,
        "lineages": lineages,
        "folds": folds_arr,
        "times": np.asarray(times, dtype=np.float32),
        "events": np.asarray(events, dtype=np.int64),
        "heads": heads_arr,
        "treat_groups": treat_groups,
        "supervised_mask": sup_mask,
        "is_train_mask": is_train_mask,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Build pre-tokenized Stage 6 stage_cache/ shards from Stage 4 data.")
    p.add_argument("--cache-dir", type=str, default="stage_cache")
    p.add_argument("--repo-root", type=str, default=str(DEFAULT_REPO_ROOT))
    p.add_argument("--cohorts", nargs="+", default=list(ALL_CACHE_COHORTS))
    p.add_argument("--max-per-cohort", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    summary = build_stage_cache(
        cache_dir=args.cache_dir,
        repo_root=args.repo_root,
        cohorts=args.cohorts,
        max_per_cohort=args.max_per_cohort,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


__all__ = [
    "ALL_CACHE_COHORTS",
    "CANONICAL_LINEAGE_LIST",
    "LINEAGE_TO_ID",
    "TCGA_OR_CPTAC_TO_CANONICAL_LINEAGE",
    "assemble_core_pool",
    "build_cptac_shard",
    "build_geo_shard",
    "build_metabric_shard",
    "build_metmap_depmap_shard",
    "build_msk_met_shard",
    "build_scanb_shard",
    "build_stage_cache",
    "build_tcga_shard",
    "canonicalize_lineage",
    "compute_empirical_lineage_priors",
    "get_lineage_id",
    "load_stage_cache_shard",
]

if __name__ == "__main__":
    sys.exit(main())
