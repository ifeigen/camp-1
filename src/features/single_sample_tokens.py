"""CaMP-1 Stage 5 Slice S5.2: Strictly N=1 single-sample multimodal tokenization
and canonical 877-entity biological vocabulary packing (zero [MISSING] tokens).

Key guarantees (plan.md §3.2, §4, W-V1-1):
1. Canonical 877-entity vocabulary (350 pathways + 505 OncoKB/IMPACT drivers
   with IMPACT341 core first + 12 globals + 10 clinicals = 877, padded 896).
2. Strictly N=1 RNA normalization: HGNC protein-coding restriction, exact
   single-sample `singscore` in [-0.5, +0.5], within-sample Rank-Gauss
   Phi^{-1}((R - 0.5) / N), and sparse k=8 pathway subfactors with exact
   coverage renormalization sqrt(|G_p| / |G_p_obs|), emitted iff coverage >= 50%.
   ZERO cohort z-scoring, ZERO GSVA/ComBat/cohort-norm ssGSEA.
3. Strictly N=1 CPTAC TMT proteomics relative-rank encoder (distinct modality,
   emitted iff >= 3 observed proteins in pathway; ZERO MNAR imputation).
4. Strictly N=1 signed-magnitude + dispersion phosphoproteomics encoder (W-V1-1):
   per-protein max-abs signed site score preserving activation (+)/inhibition (-)
   polarity + active-site dispersion across multi-site phosphoproteins; emitted
   iff >= 3 observed proteins in pathway.
5. 6-channel masked DNA panel encoder enforcing exact assay-coverage mask
   A_{i,g} in {0, 1}: unassayed genes are completely omitted (NEVER zero-filled);
   pathway DNA summary computed strictly over assayed genes.
6. Zero `[MISSING]` sentinel tokens: unobserved entities are strictly absent from
   `entity_ids`. Supports ModDrop, panel-downgrade, stochastic `CANCER_TYPE` drop
   (p=0.50 in train; forced drop in LOCO/MetMap), and hard rejection of banned
   encoder covariates (`cohort_id`, `assay_platform`, `GENE_PANEL`,
   `treatment_era`, `pathologic_response_pcr_rd`).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm, rankdata

from src.contracts import (
    CANCER_TYPE_ENTITY_ID,
    CLINICAL_ENTITY_NAMES,
    CLINICAL_ENTITY_OFFSET,
    CLINICAL_SCALAR_DIM,
    DNA_CHANNEL_DIM,
    DRIVER_ENTITY_OFFSET,
    GLOBAL_ENTITY_NAMES,
    GLOBAL_ENTITY_OFFSET,
    GLOBAL_SCALAR_DIM,
    Modality,
    N_CLINICAL_ENTITIES,
    N_DRIVER_ENTITIES,
    N_GLOBAL_ENTITIES,
    N_MODALITIES,
    N_PADDED_ENTITIES,
    N_PATHWAY_ENTITIES,
    N_TOTAL_ENTITIES,
    N_TROPISM_TARGETS,
    PATHWAY_BOTTLENECK_K,
    PATHWAY_ENTITY_OFFSET,
    PHOSPHO_SCALAR_DIM,
    PROT_SCALAR_DIM,
    RNA_SCALAR_DIM,
    TokenBatch,
)
from src.data.ingest_and_manifest import (
    DEFAULT_REPO_ROOT,
    assert_no_banned_covariates,
    load_hgnc_protein_coding,
    load_impact_panels,
)

# ---------------------------------------------------------------------------
# 36 Curated OncoKB / Metastasis-Physics Drivers Disjoint from IMPACT468 (469 + 36 = 505)
# All 36 verified valid HGNC protein-coding symbols & disjoint from IMPACT468.
# ---------------------------------------------------------------------------
EXTRA_METASTASIS_DRIVERS_36: tuple[str, ...] = (
    "ALDOB",
    "ANGPTL4",
    "BRMS1",
    "CD82",
    "CDH2",
    "CGAS",
    "CKB",
    "CLDN2",
    "GJA1",
    "HIF1A",
    "KISS1",
    "LOX",
    "MAF",
    "MMP14",
    "MMP2",
    "MMP9",
    "MTSS1",
    "NME1",
    "PCDH7",
    "PEBP1",
    "PIP4K2C",
    "POSTN",
    "PTHLH",
    "RELB",
    "SCD",
    "SNAI1",
    "SNAI2",
    "SREBF1",
    "ST6GALNAC5",
    "TNC",
    "TNFSF11",
    "TWIST1",
    "VCAM1",
    "VIM",
    "ZEB1",
    "ZEB2",
)

# Somatic variant classification groups for 6-channel DNA encoding
TRUNCATING_LOF_CLASSES: frozenset[str] = frozenset(
    {
        "Nonsense_Mutation",
        "Frame_Shift_Del",
        "Frame_Shift_Ins",
        "Splice_Site",
        "Translation_Start_Site",
        "Nonstop_Mutation",
        "Splice_Region",
    }
)

MISSENSE_NONSYN_CLASSES: frozenset[str] = frozenset(
    {
        "Missense_Mutation",
        "In_Frame_Del",
        "In_Frame_Ins",
    }
)

_RANK_GAUSS_CLIP: float = 5.0
_DEFAULT_RNA_MIN_COVERAGE: float = 0.50
_DEFAULT_PROT_MIN_OBSERVED: int = 3
_DEFAULT_PHOSPHO_MIN_OBSERVED: int = 3


# ---------------------------------------------------------------------------
# Canonical 877-Entity Vocabulary Builder
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EntityVocabulary:
    """Canonical shared biological entity vocabulary (877 entities, padded 896).

    Index layout:
      [0 .. 349]   350 pathway programs from `data/pathway_vocab_v1.json`
      [350 .. 854] 505 OncoKB/IMPACT driver genes (IMPACT341 core first, then
                   IMPACT410 delta, IMPACT468 delta, then 36 metastasis drivers)
      [855 .. 866] 12 global genomic-instability & macro-state entities
      [867 .. 876] 10 clinical covariate entities (CANCER_TYPE == 867)
    """

    pathway_names: tuple[str, ...]
    pathway_genes: tuple[tuple[str, ...], ...]
    pathway_gene_sets: tuple[frozenset[str], ...]
    driver_genes: tuple[str, ...]
    global_names: tuple[str, ...]
    clinical_names: tuple[str, ...]
    impact341_genes: frozenset[str]
    impact410_genes: frozenset[str]
    impact468_genes: frozenset[str]
    protein_coding_genes: frozenset[str]
    ensembl_to_symbol: Mapping[str, str]
    entity_to_id: Mapping[str, int]
    id_to_entity: tuple[str, ...]
    driver_to_id: Mapping[str, int]
    pathway_to_id: Mapping[str, int]
    global_to_id: Mapping[str, int]
    clinical_to_id: Mapping[str, int]

    @property
    def n_total(self) -> int:
        return len(self.id_to_entity)

    @property
    def n_padded(self) -> int:
        return N_PADDED_ENTITIES

    def get_panel_gene_set(self, panel_name: str) -> frozenset[str]:
        key = str(panel_name).strip().upper()
        if key in ("IMPACT341", "IM3"):
            return self.impact341_genes
        if key in ("IMPACT410", "IM5"):
            return self.impact410_genes
        if key in ("IMPACT468", "IM6"):
            return self.impact468_genes
        if key == "WES":
            return frozenset(self.driver_genes) | self.protein_coding_genes
        raise ValueError(f"Unknown panel name: '{panel_name}'")

    @classmethod
    def from_files(cls, repo_root: Optional[Path | str] = None) -> "EntityVocabulary":
        """Build deterministic 877-entity vocabulary from sealed Stage 4 files."""
        root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
        vocab_path = root / "data/pathway_vocab_v1.json"
        vdata = json.loads(vocab_path.read_text(encoding="utf-8"))
        raw_pathways = sorted(vdata["pathways"], key=lambda p: int(p["index"]))
        if len(raw_pathways) != N_PATHWAY_ENTITIES:
            raise ValueError(
                f"Expected {N_PATHWAY_ENTITIES} pathways in {vocab_path}, got {len(raw_pathways)}"
            )

        pathway_names = tuple(str(p["name"]) for p in raw_pathways)
        pathway_genes = tuple(tuple(sorted({str(g).strip() for g in p["genes"] if str(g).strip()})) for p in raw_pathways)
        pathway_gene_sets = tuple(frozenset(gs) for gs in pathway_genes)

        panels = load_impact_panels(repo_root=root)
        p341 = sorted(panels["IMPACT341"])
        p341_set = set(p341)
        p410_extra = sorted(g for g in panels["IMPACT410"] if g not in p341_set)
        p410_set = p341_set | set(p410_extra)
        p468_extra = sorted(g for g in panels["IMPACT468"] if g not in p410_set)
        p468_set = p410_set | set(p468_extra)
        extra_36 = [g for g in EXTRA_METASTASIS_DRIVERS_36 if g not in p468_set]

        driver_genes = tuple(p341 + p410_extra + p468_extra + extra_36)
        if len(driver_genes) != N_DRIVER_ENTITIES:
            raise ValueError(
                f"Expected exactly {N_DRIVER_ENTITIES} driver entities, got {len(driver_genes)} "
                f"(341={len(p341)}, +410={len(p410_extra)}, +468={len(p468_extra)}, +extra={len(extra_36)})"
            )

        pc_genes, ens_map = load_hgnc_protein_coding(repo_root=root)
        return cls._assemble(
            pathway_names=pathway_names,
            pathway_genes=pathway_genes,
            pathway_gene_sets=pathway_gene_sets,
            driver_genes=driver_genes,
            impact341_genes=frozenset(p341),
            impact410_genes=frozenset(p410_set),
            impact468_genes=frozenset(p468_set),
            protein_coding_genes=frozenset(pc_genes),
            ensembl_to_symbol=ens_map,
        )

    @classmethod
    def _assemble(
        cls,
        pathway_names: tuple[str, ...],
        pathway_genes: tuple[tuple[str, ...], ...],
        pathway_gene_sets: tuple[frozenset[str], ...],
        driver_genes: tuple[str, ...],
        impact341_genes: frozenset[str],
        impact410_genes: frozenset[str],
        impact468_genes: frozenset[str],
        protein_coding_genes: frozenset[str],
        ensembl_to_symbol: Mapping[str, str],
    ) -> "EntityVocabulary":
        id_to_entity = (
            pathway_names + driver_genes + GLOBAL_ENTITY_NAMES + CLINICAL_ENTITY_NAMES
        )
        assert len(pathway_names) == N_PATHWAY_ENTITIES
        assert len(driver_genes) == N_DRIVER_ENTITIES
        assert len(GLOBAL_ENTITY_NAMES) == N_GLOBAL_ENTITIES
        assert len(CLINICAL_ENTITY_NAMES) == N_CLINICAL_ENTITIES
        assert len(id_to_entity) == N_TOTAL_ENTITIES

        pathway_to_id = {name: PATHWAY_ENTITY_OFFSET + i for i, name in enumerate(pathway_names)}
        driver_to_id = {gene: DRIVER_ENTITY_OFFSET + i for i, gene in enumerate(driver_genes)}
        global_to_id = {name: GLOBAL_ENTITY_OFFSET + i for i, name in enumerate(GLOBAL_ENTITY_NAMES)}
        clinical_to_id = {name: CLINICAL_ENTITY_OFFSET + i for i, name in enumerate(CLINICAL_ENTITY_NAMES)}
        assert clinical_to_id["CANCER_TYPE"] == CANCER_TYPE_ENTITY_ID

        entity_to_id = {**pathway_to_id, **driver_to_id, **global_to_id, **clinical_to_id}
        return cls(
            pathway_names=pathway_names,
            pathway_genes=pathway_genes,
            pathway_gene_sets=pathway_gene_sets,
            driver_genes=driver_genes,
            global_names=GLOBAL_ENTITY_NAMES,
            clinical_names=CLINICAL_ENTITY_NAMES,
            impact341_genes=impact341_genes,
            impact410_genes=impact410_genes,
            impact468_genes=impact468_genes,
            protein_coding_genes=protein_coding_genes,
            ensembl_to_symbol=dict(ensembl_to_symbol),
            entity_to_id=entity_to_id,
            id_to_entity=id_to_entity,
            driver_to_id=driver_to_id,
            pathway_to_id=pathway_to_id,
            global_to_id=global_to_id,
            clinical_to_id=clinical_to_id,
        )


# ---------------------------------------------------------------------------
# Strictly N=1 Mathematical Primitives (Zero Cohort Statistics!)
# ---------------------------------------------------------------------------
def _clean_single_sample_vector(
    values: Mapping[str, float] | pd.Series,
    ensembl_to_symbol: Optional[Mapping[str, str]] = None,
    allowed_symbols: Optional[frozenset[str] | set[str]] = None,
) -> dict[str, float]:
    """Collapse a single sample's raw gene/protein map to finite HGNC symbols."""
    acc: dict[str, list[float]] = defaultdict(list)
    items = values.items() if isinstance(values, Mapping) else values.items()
    for raw_key, raw_val in items:
        if raw_val is None:
            continue
        try:
            v = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        sym = str(raw_key).strip()
        if "|" in sym:
            sym = sym.split("|", 1)[0].strip()
        if sym.startswith("ENSG") and ensembl_to_symbol is not None:
            sym = ensembl_to_symbol.get(sym.split(".", 1)[0], sym)
        if not sym or sym == "?":
            continue
        if allowed_symbols is not None and sym not in allowed_symbols:
            continue
        acc[sym].append(v)
    return {sym: float(np.mean(vs)) for sym, vs in acc.items()}


def compute_rank_gauss_single_sample(
    gene_values: Mapping[str, float],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Compute strictly N=1 fractional ranks R in [1, N], u=(R-0.5)/N, and Rank-Gauss Phi^{-1}(u).

    Uses ONLY the single sample's own gene vector; zero cohort mean/std/quantiles.
    """
    if not gene_values:
        return {}, {}, {}
    genes = sorted(gene_values.keys())
    arr = np.array([gene_values[g] for g in genes], dtype=np.float64)
    n = len(arr)
    ranks = rankdata(arr, method="average")  # in [1, N]
    u = (ranks - 0.5) / float(n)
    z = np.clip(norm.ppf(u), -_RANK_GAUSS_CLIP, _RANK_GAUSS_CLIP)
    rank_map = {g: float(r) for g, r in zip(genes, ranks)}
    u_map = {g: float(uv) for g, uv in zip(genes, u)}
    z_map = {g: float(zv) for g, zv in zip(genes, z)}
    return rank_map, u_map, z_map


def compute_single_sample_singscore(
    ranks: Mapping[str, float],
    n_total_genes: int,
    pathway_genes: Sequence[str],
) -> tuple[float, int]:
    """Exact single-sample `singscore` in [-0.5, +0.5] (Foroutan et al., 2018).

    Returns `(score, n_observed)`. When all pathway genes occupy the lowest ranks
    `1..m`, score == -0.5; when they occupy the highest ranks `N-m+1..N`,
    score == +0.5; random expectation == 0.0.
    """
    obs_ranks = [ranks[g] for g in pathway_genes if g in ranks]
    m = len(obs_ranks)
    if m == 0 or n_total_genes <= 0:
        return 0.0, 0
    if m >= n_total_genes:
        return 0.0, m
    mean_r = float(np.mean(obs_ranks))
    r_min = (m + 1.0) / 2.0
    r_max = (2.0 * n_total_genes - m + 1.0) / 2.0
    denom = r_max - r_min
    if denom <= 0.0:
        return 0.0, m
    score = (mean_r - r_min) / denom - 0.5
    return float(np.clip(score, -0.5, 0.5)), m


def compute_pathway_subfactors(
    z_scores: Mapping[str, float],
    pathway_genes: Sequence[str],
    k: int = PATHWAY_BOTTLENECK_K,
) -> tuple[np.ndarray, int, float]:
    """Compute k=8 sparse pathway-masked bottleneck subfactors with coverage renormalization.

    Partitions canonical sorted pathway genes into `k` deterministic strided
    buckets (`idx % k`) and multiplies by `sqrt(|G_p| / |G_p_obs|)` so subfactor
    variance stays invariant across platforms with partial gene coverage.

    Returns `(subfactors[k], n_observed, coverage_fraction)`.
    """
    total = len(pathway_genes)
    sub = np.zeros(k, dtype=np.float32)
    if total == 0:
        return sub, 0, 0.0

    bucket_sums = np.zeros(k, dtype=np.float64)
    bucket_nominal = np.zeros(k, dtype=np.float64)
    n_obs = 0
    for idx, gene in enumerate(pathway_genes):
        b = idx % k
        bucket_nominal[b] += 1.0
        zv = z_scores.get(gene)
        if zv is not None:
            bucket_sums[b] += zv
            n_obs += 1

    if n_obs == 0:
        return sub, 0, 0.0

    cov_frac = n_obs / float(total)
    renorm = math.sqrt(float(total) / float(n_obs))
    denom = np.maximum(bucket_nominal, 1.0)
    sub = (renorm * (bucket_sums / denom)).astype(np.float32)
    return sub, n_obs, cov_frac


# ---------------------------------------------------------------------------
# Modality-Specific Strictly N=1 Encoders
# ---------------------------------------------------------------------------
def encode_rna_single_sample(
    rna_expr: Mapping[str, float] | pd.Series,
    vocab: EntityVocabulary,
    min_pathway_coverage: float = _DEFAULT_RNA_MIN_COVERAGE,
    restrict_protein_coding: bool = True,
) -> dict[str, Any]:
    """Strictly N=1 RNA normalizer -> pathway subfactors/scalars, driver scalars, globals."""
    allowed = vocab.protein_coding_genes if (restrict_protein_coding and vocab.protein_coding_genes) else None
    clean = _clean_single_sample_vector(
        rna_expr,
        ensembl_to_symbol=vocab.ensembl_to_symbol,
        allowed_symbols=allowed,
    )
    if not clean:
        return {"pathway_scalar": {}, "pathway_subfactors": {}, "driver_scalar": {}, "globals": {}}

    ranks, u_map, z_map = compute_rank_gauss_single_sample(clean)
    n_genes = len(clean)

    pathway_scalar: dict[int, np.ndarray] = {}
    pathway_subfactors: dict[int, np.ndarray] = {}
    for p_idx, p_genes in enumerate(vocab.pathway_genes):
        sub, n_obs, cov = compute_pathway_subfactors(z_map, p_genes, k=PATHWAY_BOTTLENECK_K)
        if cov < min_pathway_coverage or n_obs == 0:
            continue
        ss, _ = compute_single_sample_singscore(ranks, n_genes, p_genes)
        obs_z = np.array([z_map[g] for g in p_genes if g in z_map], dtype=np.float64)
        iqr_z = float(np.percentile(obs_z, 75) - np.percentile(obs_z, 25)) if len(obs_z) >= 2 else 0.0
        eid = PATHWAY_ENTITY_OFFSET + p_idx
        pathway_scalar[eid] = np.array([ss, iqr_z], dtype=np.float32)
        pathway_subfactors[eid] = sub

    driver_scalar: dict[int, np.ndarray] = {}
    for gene, eid in vocab.driver_to_id.items():
        if gene in z_map:
            driver_scalar[eid] = np.array([u_map[gene] - 0.5, z_map[gene]], dtype=np.float32)

    raw_arr = np.array(list(clean.values()), dtype=np.float64)
    med = float(np.median(raw_arr))
    iqr = float(np.percentile(raw_arr, 75) - np.percentile(raw_arr, 25)) if len(raw_arr) >= 2 else 0.0
    mad = float(np.median(np.abs(raw_arr - med))) * 1.4826
    globals_out = {
        "RNA_DISPERSION": float(mad),
        "RNA_MEDIAN_IQR": float(iqr),
    }
    return {
        "pathway_scalar": pathway_scalar,
        "pathway_subfactors": pathway_subfactors,
        "driver_scalar": driver_scalar,
        "globals": globals_out,
        "n_observed_genes": n_genes,
    }


def encode_proteomics_single_sample(
    prot_abund: Mapping[str, float] | pd.Series,
    vocab: EntityVocabulary,
    min_pathway_proteins: int = _DEFAULT_PROT_MIN_OBSERVED,
) -> dict[str, Any]:
    """Strictly N=1 CPTAC TMT proteomics relative-rank encoder (zero MNAR imputation)."""
    clean = _clean_single_sample_vector(
        prot_abund,
        ensembl_to_symbol=vocab.ensembl_to_symbol,
        allowed_symbols=None,
    )
    if not clean:
        return {"pathway_scalar": {}, "pathway_subfactors": {}, "driver_scalar": {}, "globals": {}}

    ranks, u_map, z_map = compute_rank_gauss_single_sample(clean)
    n_prots = len(clean)

    pathway_scalar: dict[int, np.ndarray] = {}
    pathway_subfactors: dict[int, np.ndarray] = {}
    for p_idx, p_genes in enumerate(vocab.pathway_genes):
        sub, n_obs, _ = compute_pathway_subfactors(z_map, p_genes, k=PATHWAY_BOTTLENECK_K)
        if n_obs < min_pathway_proteins:
            continue
        ss, _ = compute_single_sample_singscore(ranks, n_prots, p_genes)
        obs_z = np.array([z_map[g] for g in p_genes if g in z_map], dtype=np.float64)
        iqr_z = float(np.percentile(obs_z, 75) - np.percentile(obs_z, 25)) if len(obs_z) >= 2 else 0.0
        eid = PATHWAY_ENTITY_OFFSET + p_idx
        pathway_scalar[eid] = np.array([ss, iqr_z], dtype=np.float32)
        pathway_subfactors[eid] = sub

    driver_scalar: dict[int, np.ndarray] = {}
    for gene, eid in vocab.driver_to_id.items():
        if gene in z_map:
            driver_scalar[eid] = np.array([u_map[gene] - 0.5, z_map[gene]], dtype=np.float32)

    raw_arr = np.array(list(clean.values()), dtype=np.float64)
    med = float(np.median(raw_arr))
    mad = float(np.median(np.abs(raw_arr - med))) * 1.4826
    return {
        "pathway_scalar": pathway_scalar,
        "pathway_subfactors": pathway_subfactors,
        "driver_scalar": driver_scalar,
        "globals": {"PROT_DISPERSION": float(mad)},
        "n_observed_proteins": n_prots,
    }


def _extract_phospho_gene_symbol(
    site_key: str,
    ensembl_to_symbol: Mapping[str, str],
) -> str:
    """Parse gene symbol from CPTAC BCM (`ENSG...|ENSP...|S123|PEP|1`) or `GENE:S123` keys."""
    s = str(site_key).strip()
    if "|" in s:
        head = s.split("|", 1)[0].strip()
    elif ":" in s:
        head = s.split(":", 1)[0].strip()
    elif "_" in s and not s.startswith("ENSG"):
        head = s.split("_", 1)[0].strip()
    else:
        head = s
    if head.startswith("ENSG"):
        return ensembl_to_symbol.get(head.split(".", 1)[0], head)
    return head


def encode_phospho_single_sample(
    phospho_sites: Mapping[str, float] | pd.Series,
    vocab: EntityVocabulary,
    min_pathway_proteins: int = _DEFAULT_PHOSPHO_MIN_OBSERVED,
    center_mode: str = "median",
) -> dict[str, Any]:
    """Strictly N=1 signed-magnitude + active-site dispersion phosphoproteomics encoder (W-V1-1).

    For each protein `g` with observed site scores `{z_{g,1}, ..., z_{g,m}}`:
      - `signed_max_abs(g) = z_{g, j*}` where `j* = argmax_j |z_{g,j}|`, strictly
        preserving activation (+) vs inhibition (-) polarity without cancellation.
      - `active_site_dispersion(g) = std(z_g)` for multi-site phosphoproteins
        (`m >= 2`; `0.0` if single-site), capturing multi-site divergence.
    Emits pathway phospho tokens iff `>= min_pathway_proteins` (default 3) observed.
    """
    site_records: list[tuple[str, float]] = []
    for raw_key, raw_val in phospho_sites.items():
        if raw_val is None:
            continue
        try:
            v = float(raw_val)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(v):
            continue
        gene = _extract_phospho_gene_symbol(str(raw_key), vocab.ensembl_to_symbol)
        if not gene:
            continue
        site_records.append((gene, v))

    if not site_records:
        return {"pathway_scalar": {}, "driver_scalar": {}, "protein_summary": {}, "globals": {}}

    vals = np.array([v for _, v in site_records], dtype=np.float64)
    if center_mode == "median":
        center = float(np.median(vals))
    elif center_mode == "zero":
        center = 0.0
    else:
        raise ValueError(f"Unsupported phospho center_mode: '{center_mode}'")

    mad = float(np.median(np.abs(vals - center))) * 1.4826
    scale = mad if mad > 1e-6 else float(np.std(vals))
    if scale <= 1e-6:
        scale = 1.0

    by_gene: dict[str, list[float]] = defaultdict(list)
    for gene, v in site_records:
        z_site = float(np.clip((v - center) / scale, -_RANK_GAUSS_CLIP, _RANK_GAUSS_CLIP))
        by_gene[gene].append(z_site)

    protein_summary: dict[str, tuple[float, float]] = {}
    for gene, zs in by_gene.items():
        arr = np.array(zs, dtype=np.float64)
        # Signed max-abs strictly preserves polarity of the dominant phosphosite
        idx_max = int(np.argmax(np.abs(arr)))
        signed_max_abs = float(arr[idx_max])
        dispersion = float(np.std(arr)) if len(arr) >= 2 else 0.0
        protein_summary[gene] = (signed_max_abs, dispersion)

    pathway_scalar: dict[int, np.ndarray] = {}
    for p_idx, p_genes in enumerate(vocab.pathway_genes):
        obs = [protein_summary[g] for g in p_genes if g in protein_summary]
        if len(obs) < min_pathway_proteins:
            continue
        signed_vals = np.array([x[0] for x in obs], dtype=np.float64)
        site_disps = np.array([x[1] for x in obs], dtype=np.float64)
        # Signed pathway mean preserves activation vs inhibition polarity
        p_signed = float(np.mean(signed_vals))
        p_disp = float(np.mean(site_disps) + 0.5 * np.std(signed_vals))
        eid = PATHWAY_ENTITY_OFFSET + p_idx
        pathway_scalar[eid] = np.array([p_signed, p_disp], dtype=np.float32)

    driver_scalar: dict[int, np.ndarray] = {}
    for gene, eid in vocab.driver_to_id.items():
        if gene in protein_summary:
            s_val, d_val = protein_summary[gene]
            driver_scalar[eid] = np.array([s_val, d_val], dtype=np.float32)

    return {
        "pathway_scalar": pathway_scalar,
        "driver_scalar": driver_scalar,
        "protein_summary": protein_summary,
        "globals": {"PHOSPHO_DISPERSION": float(scale)},
        "n_observed_proteins": len(protein_summary),
    }


def encode_dna_single_sample(
    vocab: EntityVocabulary,
    assayed_genes: frozenset[str] | set[str],
    mutations: Optional[Sequence[Mapping[str, Any]] | pd.DataFrame] = None,
    cna: Optional[Mapping[str, float] | pd.Series] = None,
    cna_is_continuous: bool = False,
) -> dict[str, Any]:
    """6-channel masked DNA panel encoder enforcing exact panel coverage mask A_{i,g}.

    Channels (`DNA_CHANNEL_DIM = 6`):
      0: truncating_lof      (1.0 if nonsense/frameshift/splice else 0.0)
      1: missense_nonsyn     (1.0 if missense/in-frame indel else 0.0)
      2: oncokb_proxy        (pathogenicity proxy in [0, 1])
      3: gistic_cna_norm     (normalized CNA in [-1, +1])
      4: is_homdel           (1.0 if deep deletion else 0.0)
      5: is_high_amp         (1.0 if high-level amplification else 0.0)

    CRITICAL: Genes NOT in `assayed_genes` are OMITTED COMPLETELY (never zero-filled!).
    Pathway DNA summaries average strictly over `G_p ∩ assayed_genes`.
    """
    assayed = frozenset(str(g).strip() for g in assayed_genes if str(g).strip())
    if not assayed:
        return {"pathway_dna": {}, "driver_dna": {}, "globals": {}}

    # Parse mutations strictly restricted to assayed genes
    gene_mut_state: dict[str, list[float]] = {}
    mut_rows: Sequence[Mapping[str, Any]]
    if mutations is None:
        mut_rows = ()
    elif isinstance(mutations, pd.DataFrame):
        mut_rows = mutations.to_dict(orient="records")
    else:
        mut_rows = mutations

    for row in mut_rows:
        gene = str(row.get("Hugo_Symbol") or row.get("gene") or "").strip()
        if not gene or gene not in assayed:
            continue
        vcls = str(row.get("Variant_Classification") or row.get("variant_class") or "").strip()
        is_trunc = 1.0 if vcls in TRUNCATING_LOF_CLASSES else 0.0
        is_miss = 1.0 if vcls in MISSENSE_NONSYN_CLASSES else 0.0
        if is_trunc == 0.0 and is_miss == 0.0:
            continue
        # OncoKB / pathogenicity proxy in [0, 1]
        if "oncokb_proxy" in row and row["oncokb_proxy"] is not None:
            proxy = float(np.clip(float(row["oncokb_proxy"]), 0.0, 1.0))
        elif str(row.get("oncokb_oncogenic", "")).lower() in ("oncogenic", "likely oncogenic"):
            proxy = 1.0
        elif bool(row.get("is_hotspot", False)):
            proxy = 1.0
        elif is_trunc > 0.0:
            proxy = 0.9
        else:
            proxy = 0.6

        prev = gene_mut_state.get(gene)
        if prev is None:
            gene_mut_state[gene] = [is_trunc, is_miss, proxy]
        else:
            prev[0] = max(prev[0], is_trunc)
            prev[1] = max(prev[1], is_miss)
            prev[2] = max(prev[2], proxy)

    # Parse CNA strictly restricted to assayed genes
    gene_cna: dict[str, float] = {}
    if cna is not None:
        for raw_g, raw_v in cna.items():
            g = str(raw_g).strip()
            if g not in assayed or raw_v is None:
                continue
            try:
                v = float(raw_v)
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                gene_cna[g] = v

    # Build 6-channel vectors ONLY for assayed genes
    def _gene_vec(gene: str) -> np.ndarray:
        vec = np.zeros(DNA_CHANNEL_DIM, dtype=np.float32)
        m = gene_mut_state.get(gene)
        if m is not None:
            vec[0], vec[1], vec[2] = m[0], m[1], m[2]
        if gene in gene_cna:
            cv = gene_cna[gene]
            if cna_is_continuous:
                vec[3] = float(np.clip(cv / 1.5, -1.0, 1.0))
                vec[4] = 1.0 if cv <= -0.8 else 0.0
                vec[5] = 1.0 if cv >= 0.8 else 0.0
            else:
                vec[3] = float(np.clip(cv / 2.0, -1.0, 1.0))
                vec[4] = 1.0 if cv <= -2.0 else 0.0
                vec[5] = 1.0 if cv >= 2.0 else 0.0
        return vec

    assayed_gene_vecs: dict[str, np.ndarray] = {}
    driver_dna: dict[int, np.ndarray] = {}
    n_assayed_drivers = 0
    n_mutated_drivers = 0
    for gene, eid in vocab.driver_to_id.items():
        if gene not in assayed:
            continue
        vec = _gene_vec(gene)
        assayed_gene_vecs[gene] = vec
        driver_dna[eid] = vec
        n_assayed_drivers += 1
        if vec[0] > 0.0 or vec[1] > 0.0:
            n_mutated_drivers += 1

    # Pathway DNA summary averaged STRICTLY over assayed genes in pathway
    pathway_dna: dict[int, np.ndarray] = {}
    for p_idx, p_genes in enumerate(vocab.pathway_genes):
        assayed_in_p = [g for g in p_genes if g in assayed]
        if not assayed_in_p:
            continue
        mats = []
        for g in assayed_in_p:
            gv = assayed_gene_vecs.get(g)
            if gv is None:
                gv = _gene_vec(g)
                assayed_gene_vecs[g] = gv
            mats.append(gv)
        eid = PATHWAY_ENTITY_OFFSET + p_idx
        pathway_dna[eid] = np.mean(np.stack(mats, axis=0), axis=0).astype(np.float32)

    globals_out = {
        "DNA_PANEL_COVERAGE_FRAC": float(n_assayed_drivers) / float(N_DRIVER_ENTITIES),
        "MUTATION_DRIVER_BURDEN": (
            float(n_mutated_drivers) / float(n_assayed_drivers) if n_assayed_drivers > 0 else 0.0
        ),
    }
    return {
        "pathway_dna": pathway_dna,
        "driver_dna": driver_dna,
        "globals": globals_out,
        "n_assayed_drivers": n_assayed_drivers,
    }


# ---------------------------------------------------------------------------
# Sample Input / Tokenized Output Contracts & Tokenizer
# ---------------------------------------------------------------------------
@dataclass
class SampleInput:
    """Single-sample multimodal input container passed to `SingleSampleTokenizer`."""

    sample_id: str
    cohort_name: str = ""
    rna: Optional[Mapping[str, float] | pd.Series] = None
    proteomics: Optional[Mapping[str, float] | pd.Series] = None
    phospho: Optional[Mapping[str, float] | pd.Series] = None
    dna_mutations: Optional[Sequence[Mapping[str, Any]] | pd.DataFrame] = None
    dna_cna: Optional[Mapping[str, float] | pd.Series] = None
    dna_assayed_genes: Optional[frozenset[str] | set[str]] = None
    dna_cna_is_continuous: bool = False
    globals_dict: Mapping[str, float] = field(default_factory=dict)
    clinical_dict: Mapping[str, Any] = field(default_factory=dict)
    lineage_id: int = -1
    lineage_prior_logits: Optional[Sequence[float]] = None


@dataclass
class SingleSampleTokens:
    """Packed variable-length observed entity sequence for ONE sample (zero [MISSING] tokens)."""

    sample_id: str
    cohort_name: str
    entity_ids: np.ndarray                 # int64 [L_obs]
    modality_mask: np.ndarray              # bool [L_obs, 6]
    observed_modality_flags: np.ndarray    # bool [6]
    rna_pathway_subfactors: np.ndarray     # float32 [L_obs, 8]
    rna_scalar: np.ndarray                 # float32 [L_obs, 2]
    prot_pathway_subfactors: np.ndarray    # float32 [L_obs, 8]
    prot_scalar: np.ndarray                # float32 [L_obs, 2]
    phospho_scalar: np.ndarray             # float32 [L_obs, 2]
    dna_features: np.ndarray               # float32 [L_obs, 6]
    global_scalar: np.ndarray              # float32 [L_obs, 1]
    clinical_scalar: np.ndarray            # float32 [L_obs, 1]
    clinical_cat_ids: np.ndarray           # int64 [L_obs] (-1 if non-cat)
    lineage_id: int = -1
    lineage_prior_logits: Optional[np.ndarray] = None  # float32 [6]


class SingleSampleTokenizer:
    """Strictly N=1 multimodal tokenizer producing packed zero-[MISSING] entity sequences."""

    def __init__(
        self,
        vocab: Optional[EntityVocabulary] = None,
        repo_root: Optional[Path | str] = None,
        min_rna_coverage: float = _DEFAULT_RNA_MIN_COVERAGE,
        min_prot_observed: int = _DEFAULT_PROT_MIN_OBSERVED,
        min_phospho_observed: int = _DEFAULT_PHOSPHO_MIN_OBSERVED,
        restrict_rna_protein_coding: bool = True,
    ) -> None:
        self.vocab = vocab if vocab is not None else EntityVocabulary.from_files(repo_root=repo_root)
        self.min_rna_coverage = float(min_rna_coverage)
        self.min_prot_observed = int(min_prot_observed)
        self.min_phospho_observed = int(min_phospho_observed)
        self.restrict_rna_protein_coding = bool(restrict_rna_protein_coding)

    def tokenize_sample(
        self,
        sample: SampleInput,
        *,
        training: bool = False,
        drop_cancer_type_prob: float = 0.50,
        force_drop_cancer_type: bool = False,
        allowed_modalities: Optional[set[Modality] | frozenset[Modality]] = None,
        downgrade_panel: Optional[str | set[str] | frozenset[str]] = None,
        rna_gene_drop_rate: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> SingleSampleTokens:
        """Tokenize a single sample strictly N=1 with zero [MISSING] sentinel tokens.

        Raises `ValueError` immediately if any banned covariate (`cohort_id`,
        `assay_platform`, `GENE_PANEL`, `treatment_era`, `pathologic_response_pcr_rd`)
        is present in `clinical_dict` or `globals_dict`.
        """
        assert_no_banned_covariates(sample.clinical_dict.keys())
        assert_no_banned_covariates(sample.globals_dict.keys())

        local_rng = rng if rng is not None else np.random.default_rng(0)
        allow = allowed_modalities if allowed_modalities is not None else frozenset(Modality)

        # Accumulators keyed by entity_id (ONLY entities with >=1 observed modality enter!)
        mod_flags_per_entity: dict[int, np.ndarray] = {}
        rna_sub_map: dict[int, np.ndarray] = {}
        rna_sca_map: dict[int, np.ndarray] = {}
        prot_sub_map: dict[int, np.ndarray] = {}
        prot_sca_map: dict[int, np.ndarray] = {}
        phos_sca_map: dict[int, np.ndarray] = {}
        dna_feat_map: dict[int, np.ndarray] = {}
        glob_sca_map: dict[int, np.ndarray] = {}
        clin_sca_map: dict[int, np.ndarray] = {}
        clin_cat_map: dict[int, int] = {}

        def _mark(eid: int, mod: Modality) -> None:
            arr = mod_flags_per_entity.get(eid)
            if arr is None:
                arr = np.zeros(N_MODALITIES, dtype=bool)
                mod_flags_per_entity[eid] = arr
            arr[int(mod)] = True

        derived_globals: dict[str, float] = {}

        # 1. RNA modality
        if Modality.RNA in allow and sample.rna is not None:
            rna_in = sample.rna
            if rna_gene_drop_rate > 0.0:
                keys = sorted(rna_in.keys())
                keep_mask = local_rng.random(len(keys)) >= rna_gene_drop_rate
                rna_in = {k: rna_in[k] for k, keep in zip(keys, keep_mask) if keep}
            rna_enc = encode_rna_single_sample(
                rna_in,
                self.vocab,
                min_pathway_coverage=self.min_rna_coverage,
                restrict_protein_coding=self.restrict_rna_protein_coding,
            )
            for eid, vec in rna_enc["pathway_scalar"].items():
                rna_sca_map[eid] = vec
                rna_sub_map[eid] = rna_enc["pathway_subfactors"][eid]
                _mark(eid, Modality.RNA)
            for eid, vec in rna_enc["driver_scalar"].items():
                rna_sca_map[eid] = vec
                _mark(eid, Modality.RNA)
            derived_globals.update(rna_enc["globals"])

        # 2. Proteomics modality (distinct TMT relative-rank modality)
        if Modality.PROTEOMICS in allow and sample.proteomics is not None:
            prot_enc = encode_proteomics_single_sample(
                sample.proteomics,
                self.vocab,
                min_pathway_proteins=self.min_prot_observed,
            )
            for eid, vec in prot_enc["pathway_scalar"].items():
                prot_sca_map[eid] = vec
                prot_sub_map[eid] = prot_enc["pathway_subfactors"][eid]
                _mark(eid, Modality.PROTEOMICS)
            for eid, vec in prot_enc["driver_scalar"].items():
                prot_sca_map[eid] = vec
                _mark(eid, Modality.PROTEOMICS)
            derived_globals.update(prot_enc["globals"])

        # 3. Phosphoproteomics modality (W-V1-1 signed-magnitude + dispersion)
        if Modality.PHOSPHO in allow and sample.phospho is not None:
            phos_enc = encode_phospho_single_sample(
                sample.phospho,
                self.vocab,
                min_pathway_proteins=self.min_phospho_observed,
            )
            for eid, vec in phos_enc["pathway_scalar"].items():
                phos_sca_map[eid] = vec
                _mark(eid, Modality.PHOSPHO)
            for eid, vec in phos_enc["driver_scalar"].items():
                phos_sca_map[eid] = vec
                _mark(eid, Modality.PHOSPHO)
            derived_globals.update(phos_enc["globals"])

        # 4. DNA panel modality (exact assay-coverage mask + optional panel downgrade)
        if Modality.DNA in allow and sample.dna_assayed_genes is not None:
            assayed = frozenset(sample.dna_assayed_genes)
            if downgrade_panel is not None:
                if isinstance(downgrade_panel, str):
                    panel_genes = self.vocab.get_panel_gene_set(downgrade_panel)
                else:
                    panel_genes = frozenset(downgrade_panel)
                assayed = assayed & panel_genes
            dna_enc = encode_dna_single_sample(
                vocab=self.vocab,
                assayed_genes=assayed,
                mutations=sample.dna_mutations,
                cna=sample.dna_cna,
                cna_is_continuous=sample.dna_cna_is_continuous,
            )
            for eid, vec in dna_enc["pathway_dna"].items():
                dna_feat_map[eid] = vec
                _mark(eid, Modality.DNA)
            for eid, vec in dna_enc["driver_dna"].items():
                dna_feat_map[eid] = vec
                _mark(eid, Modality.DNA)
            derived_globals.update(dna_enc["globals"])

        # 5. Global entities (explicit user globals override derived diagnostics)
        if Modality.GLOBAL in allow:
            merged_globals = dict(derived_globals)
            for k, v in sample.globals_dict.items():
                if v is not None:
                    fv = float(v)
                    if math.isfinite(fv):
                        merged_globals[str(k)] = fv
            for gname, fv in merged_globals.items():
                eid = self.vocab.global_to_id.get(gname)
                if eid is not None and math.isfinite(fv):
                    glob_sca_map[eid] = np.array([fv], dtype=np.float32)
                    _mark(eid, Modality.GLOBAL)

        # 6. Clinical entities + stochastic/forced CANCER_TYPE drop (p=0.50 in train; forced in LOCO/MetMap)
        drop_ct = force_drop_cancer_type or (training and float(local_rng.random()) < drop_cancer_type_prob)
        effective_lineage_id = -1 if drop_ct else int(sample.lineage_id)
        if sample.lineage_prior_logits is not None:
            if drop_ct:
                effective_prior = np.zeros(N_TROPISM_TARGETS, dtype=np.float32)
            else:
                effective_prior = np.asarray(sample.lineage_prior_logits, dtype=np.float32)
        else:
            effective_prior = None

        if Modality.CLINICAL in allow:
            for cname, raw_val in sample.clinical_dict.items():
                if raw_val is None:
                    continue
                if cname == "CANCER_TYPE" and drop_ct:
                    continue
                eid = self.vocab.clinical_to_id.get(cname)
                if eid is None:
                    continue
                if cname == "CANCER_TYPE":
                    cat_id = int(raw_val)
                    if cat_id < 0:
                        continue
                    clin_cat_map[eid] = cat_id
                    clin_sca_map[eid] = np.array([0.0], dtype=np.float32)
                    _mark(eid, Modality.CLINICAL)
                else:
                    try:
                        fv = float(raw_val)
                    except (TypeError, ValueError):
                        continue
                    if not math.isfinite(fv):
                        continue
                    clin_sca_map[eid] = np.array([fv], dtype=np.float32)
                    clin_cat_map[eid] = -1
                    _mark(eid, Modality.CLINICAL)

        # Pack ONLY observed entities in deterministic ascending entity_id order (ZERO [MISSING] tokens!)
        observed_eids = sorted(mod_flags_per_entity.keys())
        l_obs = len(observed_eids)

        entity_ids = np.array(observed_eids, dtype=np.int64)
        modality_mask = np.zeros((l_obs, N_MODALITIES), dtype=bool)
        rna_pathway_subfactors = np.zeros((l_obs, PATHWAY_BOTTLENECK_K), dtype=np.float32)
        rna_scalar = np.zeros((l_obs, RNA_SCALAR_DIM), dtype=np.float32)
        prot_pathway_subfactors = np.zeros((l_obs, PATHWAY_BOTTLENECK_K), dtype=np.float32)
        prot_scalar = np.zeros((l_obs, PROT_SCALAR_DIM), dtype=np.float32)
        phospho_scalar = np.zeros((l_obs, PHOSPHO_SCALAR_DIM), dtype=np.float32)
        dna_features = np.zeros((l_obs, DNA_CHANNEL_DIM), dtype=np.float32)
        global_scalar = np.zeros((l_obs, GLOBAL_SCALAR_DIM), dtype=np.float32)
        clinical_scalar = np.zeros((l_obs, CLINICAL_SCALAR_DIM), dtype=np.float32)
        clinical_cat_ids = np.full((l_obs,), -1, dtype=np.int64)

        for pos, eid in enumerate(observed_eids):
            modality_mask[pos] = mod_flags_per_entity[eid]
            if eid in rna_sub_map:
                rna_pathway_subfactors[pos] = rna_sub_map[eid]
            if eid in rna_sca_map:
                rna_scalar[pos] = rna_sca_map[eid]
            if eid in prot_sub_map:
                prot_pathway_subfactors[pos] = prot_sub_map[eid]
            if eid in prot_sca_map:
                prot_scalar[pos] = prot_sca_map[eid]
            if eid in phos_sca_map:
                phospho_scalar[pos] = phos_sca_map[eid]
            if eid in dna_feat_map:
                dna_features[pos] = dna_feat_map[eid]
            if eid in glob_sca_map:
                global_scalar[pos] = glob_sca_map[eid]
            if eid in clin_sca_map:
                clinical_scalar[pos] = clin_sca_map[eid]
            if eid in clin_cat_map:
                clinical_cat_ids[pos] = clin_cat_map[eid]

        observed_modality_flags = (
            modality_mask.any(axis=0) if l_obs > 0 else np.zeros(N_MODALITIES, dtype=bool)
        )

        return SingleSampleTokens(
            sample_id=sample.sample_id,
            cohort_name=sample.cohort_name,
            entity_ids=entity_ids,
            modality_mask=modality_mask,
            observed_modality_flags=observed_modality_flags,
            rna_pathway_subfactors=rna_pathway_subfactors,
            rna_scalar=rna_scalar,
            prot_pathway_subfactors=prot_pathway_subfactors,
            prot_scalar=prot_scalar,
            phospho_scalar=phospho_scalar,
            dna_features=dna_features,
            global_scalar=global_scalar,
            clinical_scalar=clinical_scalar,
            clinical_cat_ids=clinical_cat_ids,
            lineage_id=effective_lineage_id,
            lineage_prior_logits=effective_prior,
        )


def collate_token_batches(
    samples: Sequence[SingleSampleTokens],
    pad_to_multiple: Optional[int] = None,
) -> TokenBatch:
    """Collate packed `SingleSampleTokens` into a `src.contracts.TokenBatch`.

    Unobserved entities remain completely absent; right-padding positions are
    strictly masked out with `attn_mask[b, t] == False` and `modality_mask[b, t, :] == False`.
    """
    if not samples:
        raise ValueError("Cannot collate an empty sequence of SingleSampleTokens.")

    bsz = len(samples)
    max_len = max(len(s.entity_ids) for s in samples)
    max_len = max(max_len, 1)
    if pad_to_multiple is not None and pad_to_multiple > 1:
        rem = max_len % pad_to_multiple
        if rem != 0:
            max_len += pad_to_multiple - rem
    max_len = min(max_len, N_PADDED_ENTITIES)

    entity_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    modality_mask = torch.zeros((bsz, max_len, N_MODALITIES), dtype=torch.bool)
    observed_modality_flags = torch.zeros((bsz, N_MODALITIES), dtype=torch.bool)

    rna_pathway_subfactors = torch.zeros((bsz, max_len, PATHWAY_BOTTLENECK_K), dtype=torch.float32)
    rna_scalar = torch.zeros((bsz, max_len, RNA_SCALAR_DIM), dtype=torch.float32)
    prot_pathway_subfactors = torch.zeros((bsz, max_len, PATHWAY_BOTTLENECK_K), dtype=torch.float32)
    prot_scalar = torch.zeros((bsz, max_len, PROT_SCALAR_DIM), dtype=torch.float32)
    phospho_scalar = torch.zeros((bsz, max_len, PHOSPHO_SCALAR_DIM), dtype=torch.float32)
    dna_features = torch.zeros((bsz, max_len, DNA_CHANNEL_DIM), dtype=torch.float32)
    global_scalar = torch.zeros((bsz, max_len, GLOBAL_SCALAR_DIM), dtype=torch.float32)
    clinical_scalar = torch.zeros((bsz, max_len, CLINICAL_SCALAR_DIM), dtype=torch.float32)
    clinical_cat_ids = torch.full((bsz, max_len), -1, dtype=torch.long)

    lineage_ids = torch.full((bsz,), -1, dtype=torch.long)
    has_any_prior = any(s.lineage_prior_logits is not None for s in samples)
    lineage_prior_logits = (
        torch.zeros((bsz, N_TROPISM_TARGETS), dtype=torch.float32) if has_any_prior else None
    )

    for b, s in enumerate(samples):
        n = len(s.entity_ids)
        observed_modality_flags[b] = torch.from_numpy(s.observed_modality_flags)
        lineage_ids[b] = int(s.lineage_id)
        if lineage_prior_logits is not None and s.lineage_prior_logits is not None:
            lineage_prior_logits[b] = torch.from_numpy(s.lineage_prior_logits)
        if n == 0:
            continue
        entity_ids[b, :n] = torch.from_numpy(s.entity_ids)
        attn_mask[b, :n] = True
        modality_mask[b, :n] = torch.from_numpy(s.modality_mask)
        rna_pathway_subfactors[b, :n] = torch.from_numpy(s.rna_pathway_subfactors)
        rna_scalar[b, :n] = torch.from_numpy(s.rna_scalar)
        prot_pathway_subfactors[b, :n] = torch.from_numpy(s.prot_pathway_subfactors)
        prot_scalar[b, :n] = torch.from_numpy(s.prot_scalar)
        phospho_scalar[b, :n] = torch.from_numpy(s.phospho_scalar)
        dna_features[b, :n] = torch.from_numpy(s.dna_features)
        global_scalar[b, :n] = torch.from_numpy(s.global_scalar)
        clinical_scalar[b, :n] = torch.from_numpy(s.clinical_scalar)
        clinical_cat_ids[b, :n] = torch.from_numpy(s.clinical_cat_ids)

    return TokenBatch(
        entity_ids=entity_ids,
        attn_mask=attn_mask,
        modality_mask=modality_mask,
        observed_modality_flags=observed_modality_flags,
        rna_pathway_subfactors=rna_pathway_subfactors,
        rna_scalar=rna_scalar,
        prot_pathway_subfactors=prot_pathway_subfactors,
        prot_scalar=prot_scalar,
        phospho_scalar=phospho_scalar,
        dna_features=dna_features,
        global_scalar=global_scalar,
        clinical_scalar=clinical_scalar,
        clinical_cat_ids=clinical_cat_ids,
        lineage_ids=lineage_ids,
        lineage_prior_logits=lineage_prior_logits,
        sample_ids=tuple(s.sample_id for s in samples),
        cohort_names=tuple(s.cohort_name for s in samples),
    )


__all__ = [
    "EXTRA_METASTASIS_DRIVERS_36",
    "EntityVocabulary",
    "MISSENSE_NONSYN_CLASSES",
    "SampleInput",
    "SingleSampleTokenizer",
    "SingleSampleTokens",
    "TRUNCATING_LOF_CLASSES",
    "collate_token_batches",
    "compute_pathway_subfactors",
    "compute_rank_gauss_single_sample",
    "compute_single_sample_singscore",
    "encode_dna_single_sample",
    "encode_phospho_single_sample",
    "encode_proteomics_single_sample",
    "encode_rna_single_sample",
]
