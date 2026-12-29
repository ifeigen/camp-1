"""Canonical shared contracts, constants, enums, and dataclasses for CaMP-1.

Grounded strictly on:
- Gate V1 GO plan.md (commit 417b9fd2bc9074e4c145c419917d850f7acc3c98)
- Sealed Stage 4 data/dataset_manifest.json (commit 99e9e09cdb452a72955254f1ca383695f2cc445d)

All Stage 5 modules (S5.1-S5.8) MUST import shared dimensions, knot vectors,
modality IDs, quarantine lists, banned covariates, and batch/output contracts
from this module so there is zero drift across waves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Project provenance & license metadata
# ---------------------------------------------------------------------------
CAMP1_VERSION: str = "1.0.0"
CODE_LICENSE: str = "GNU AGPLv3"
PLAN_COMMIT_SHA: str = "417b9fd2bc9074e4c145c419917d850f7acc3c98"
STAGE4_COMMIT_SHA: str = "99e9e09cdb452a72955254f1ca383695f2cc445d"

# ---------------------------------------------------------------------------
# Competing-risk Piecewise-Constant Cause-Specific Hazard (PC-CSH) knots
# Exact knots land cleanly on tau in {1, 2, 5, 10} yr for CPTAC-3 & mature cohorts.
# Intervals: [0, 0.5], (0.5, 1.0], ..., (10.0, 15.0], (15.0, +inf) -> 11 bins.
# ---------------------------------------------------------------------------
PC_CSH_KNOTS_YEARS: tuple[float, ...] = (
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    5.0,
    7.5,
    10.0,
    15.0,
)
PC_CSH_NUM_BINS: int = len(PC_CSH_KNOTS_YEARS) + 1  # 10 bounded + 1 open tail bin
PC_CSH_EPS: float = 1e-7

MATURE_EVAL_HORIZONS_YEARS: tuple[float, ...] = (5.0, 10.0)
CPTAC3_EVAL_HORIZONS_YEARS: tuple[float, ...] = (1.0, 2.0)

# IPCW stability & calibration gates (plan.md §3.1, §6.4)
IPCW_MIN_G_TAU: float = 0.05
IPCW_MIN_N_AT_RISK: int = 20
ECE_MIN_EVENTS_10BIN: int = 50

# ---------------------------------------------------------------------------
# Canonical Shared Biological Entity Vocabulary (L_max = 877, padded = 896)
# Zero [MISSING] sentinel tokens: unobserved entities are packed out.
# ---------------------------------------------------------------------------
N_PATHWAY_ENTITIES: int = 350
N_DRIVER_ENTITIES: int = 505
N_GLOBAL_ENTITIES: int = 12
N_CLINICAL_ENTITIES: int = 10
N_TOTAL_ENTITIES: int = (
    N_PATHWAY_ENTITIES + N_DRIVER_ENTITIES + N_GLOBAL_ENTITIES + N_CLINICAL_ENTITIES
)  # 877
N_PADDED_ENTITIES: int = 896

PATHWAY_ENTITY_OFFSET: int = 0
DRIVER_ENTITY_OFFSET: int = N_PATHWAY_ENTITIES  # 350
GLOBAL_ENTITY_OFFSET: int = DRIVER_ENTITY_OFFSET + N_DRIVER_ENTITIES  # 855
CLINICAL_ENTITY_OFFSET: int = GLOBAL_ENTITY_OFFSET + N_GLOBAL_ENTITIES  # 867

GLOBAL_ENTITY_NAMES: tuple[str, ...] = (
    "FGA_CIN",
    "LOG1P_TMB",
    "MSI_SCORE",
    "WGD_PLOIDY",
    "ANEUPLOIDY",
    "TUMOR_PURITY",
    "RNA_DISPERSION",
    "RNA_MEDIAN_IQR",
    "PROT_DISPERSION",
    "PHOSPHO_DISPERSION",
    "DNA_PANEL_COVERAGE_FRAC",
    "MUTATION_DRIVER_BURDEN",
)

CLINICAL_ENTITY_NAMES: tuple[str, ...] = (
    "CANCER_TYPE",
    "AGE",
    "SEX",
    "AJCC_T",
    "AJCC_N",
    "AJCC_STAGE",
    "GRADE",
    "TUMOR_SIZE_CM",
    "ER_STATUS",
    "HER2_PR_STATUS",
)

CANCER_TYPE_ENTITY_ID: int = CLINICAL_ENTITY_OFFSET  # 867 (dropped at p=0.50 in train; masked in LOCO/MetMap)

# Per-modality feature channel dimensions
PATHWAY_BOTTLENECK_K: int = 8
RNA_SCALAR_DIM: int = 2       # (singscore, within-sample rank-gauss / IQR)
PROT_SCALAR_DIM: int = 2      # (TMT relative-rank singscore, dispersion / rank-gauss)
PHOSPHO_SCALAR_DIM: int = 2   # (signed_max_abs, active_site_dispersion) [W-V1-1]
DNA_CHANNEL_DIM: int = 6      # [truncating_lof, missense_nonsyn, oncokb_proxy, gistic_cna_norm, is_homdel, is_high_amp]
GLOBAL_SCALAR_DIM: int = 1
CLINICAL_SCALAR_DIM: int = 1

# ---------------------------------------------------------------------------
# CaMP-1 Architecture Hyperparameters (~24.1M survival inference params)
# ---------------------------------------------------------------------------
CAMP1_D_MODEL: int = 384
CAMP1_N_HEADS: int = 6
CAMP1_N_LAYERS: int = 8
CAMP1_D_FF: int = 1024
CAMP1_N_LATENTS: int = 64
CAMP1_PERCEIVER_SELF_LAYERS: int = 2
CAMP1_DROPOUT: float = 0.1
CAMP1_DROP_PATH: float = 0.15
CAMP1_MAX_CANCER_TYPES: int = 64

# ---------------------------------------------------------------------------
# Enums: Modalities, Tracks, Heads, Endpoints, Treatment Eras, Verdicts
# ---------------------------------------------------------------------------
class Modality(IntEnum):
    RNA = 0
    DNA = 1
    PROTEOMICS = 2
    PHOSPHO = 3
    GLOBAL = 4
    CLINICAL = 5


N_MODALITIES: int = len(Modality)


class ModelTrack(str, Enum):
    """Internal two-track training checkpoint roles for the single public CaMP-1 model (HB-V1-1)."""

    CAMP1_CORE = "camp1_core"
    CAMP1_TROPISM_FROZEN = "camp1_tropism_frozen"
    CAMP1_TROPISM_FORKED = "camp1_tropism_forked"


class HeadName(str, Enum):
    HEAD1_DMFS = "head1_dmfs"
    HEAD2_RFS_PFI = "head2_rfs_pfi"
    HEAD3_TROPISM = "head3_tropism"
    HEAD4_METMAP_ZEROSHOT = "head4_metmap_zeroshot"


class SplitRole(str, Enum):
    TRANSDUCTIVE_SSL_OOF = "transductive_ssl_oof"
    SSL_ONLY_PERMISSIVE = "ssl_only_permissive"
    STRICT_INDUCTIVE_EXTERNAL = "strict_inductive_external"
    HEAD3_ISOLATED = "head3_isolated"


class TreatmentEra(str, Enum):
    UNTREATED_HISTORICAL = "untreated_historical"
    MODERN_TREATED = "modern_treated"
    MIXED_TREATED = "mixed_treated"
    NEOADJUVANT_TREATED = "neoadjuvant_treated"
    PRECLINICAL_IN_VIVO = "preclinical_in_vivo"


class Verdict(str, Enum):
    """Pre-registered 3-tier verdict rule (HB-V1-7; zero unassigned gray zones)."""

    CONFIRMED = "CONFIRMED"
    PARTIAL_INCONCLUSIVE = "PARTIAL-INCONCLUSIVE"
    FALSIFIED = "FALSIFIED"


# ---------------------------------------------------------------------------
# Organotropism & Clinical Thresholds (Core 4 + Exploratory Kidney)
# ---------------------------------------------------------------------------
CORE_ORGANS: tuple[str, ...] = ("brain", "bone", "liver", "lung")
EXPLORATORY_ORGANS: tuple[str, ...] = ("kidney",)
ALL_TROPISM_TARGETS: tuple[str, ...] = ("p_met", "brain", "bone", "liver", "lung", "kidney")
N_TROPISM_TARGETS: int = len(ALL_TROPISM_TARGETS)  # 6

MSK_MET_ORGAN_COLUMNS: dict[str, str] = {
    "brain": "DMETS_DX_CNS_BRAIN",
    "bone": "DMETS_DX_BONE",
    "liver": "DMETS_DX_LIVER",
    "lung": "DMETS_DX_LUNG",
    "kidney": "DMETS_DX_KIDNEY",
}

DCA_THRESHOLD_RANGES: dict[str, tuple[float, float]] = {
    "adjuvant_head1": (0.05, 0.25),
    "brain": (0.05, 0.20),
    "bone": (0.10, 0.35),
    "liver": (0.10, 0.35),
    "lung": (0.10, 0.35),
}

# ---------------------------------------------------------------------------
# Non-Negotiable Gate V1 & Stage 4 Hygiene / Zero-Leakage Locks
# ---------------------------------------------------------------------------
QUARANTINED_CPTAC2_CASES: frozenset[str] = frozenset(
    {"604", "604_T", "CPT000814", "CPT000814-0004"}
)
QUARANTINED_CPTAC2_MATCHED_TCGA: str = "TCGA-A2-A0CM"
CPTAC_TCGA_JACCARD_THRESHOLD: float = 0.15

BANNED_ENCODER_COVARIATES: frozenset[str] = frozenset(
    {
        "cohort_id",
        "assay_platform",
        "GENE_PANEL",
        "treatment_era",
        "pathologic_response_pcr_rd",
    }
)

BANNED_CPTAC_PDC_STUDIES: frozenset[str] = frozenset(
    {
        "PDC000111",
        "PDC000113",
        "PDC000114",
        "PDC000115",
        "PDC000173",
        "PDC000174",
    }
)

TRACK1_CORE_SSL_COHORTS: frozenset[str] = frozenset(
    {"SCANB.9206", "TCGA", "METABRIC", "CPTAC-2"}
)

STRICT_INDUCTIVE_EXTERNAL_COHORTS: frozenset[str] = frozenset(
    {
        "GSE2034",
        "GSE7390",
        "GSE25066",
        "GSE31210",
        "GSE50081",
        "GSE39582",
        "GSE14333",
        "GSE17536",
        "GSE30219",
        "GSE65858",
        "GSE116918",
        "GSE46691",
        "CPTAC-3",
        "MetMap500",
        "DepMap24Q4",
    }
)

CPTAC2_CANCERS: tuple[str, ...] = ("BRCA", "COAD", "OV")
CPTAC3_CANCERS: tuple[str, ...] = (
    "CCRCC",
    "GBM",
    "HNSCC",
    "LSCC",
    "LUAD",
    "PDAC",
    "UCEC",
)

TCGA_EXCLUDED_CANCERS: frozenset[str] = frozenset({"LAML", "PCPG"})
TCGA_DFI_EXCLUDED_CANCERS: frozenset[str] = frozenset(
    {"DLBC", "GBM", "OV", "SKCM", "TGCT", "THYM", "UVM"}
)
TCGA_DSS_EXCLUDED_CANCERS: frozenset[str] = frozenset(
    {"PRAD", "TGCT", "THCA", "THYM"}
)

TOP10_STRICT_LOCO_LINEAGES: tuple[str, ...] = (
    "Non-Small Cell Lung Cancer",
    "Colorectal Cancer",
    "Breast Cancer",
    "Prostate Cancer",
    "Pancreatic Cancer",
    "Endometrial Cancer",
    "Bladder Cancer",
    "Hepatobiliary Cancer",
    "Esophagogastric Cancer",
    "Ovarian Cancer",
)

# Circuit breaker & tripwire thresholds (plan.md §6)
GRAD_CONFLICT_COS_THRESHOLD: float = -0.10
SHORTCUT_PROBE_MAX_AUROC: float = 0.60
ERANK_DNA_RNA_MIN_RATIO: float = 0.50
RNA_ONLY_DEGRADATION_MAX_NLL: float = 0.01

# ---------------------------------------------------------------------------
# Shared Data / Model / Runner Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class TokenBatch:
    """Packed variable-length biological entity batch (zero [MISSING] tokens).

    Every non-padded position (attn_mask[b, t] == True) corresponds to an
    entity observed in at least one modality. Unobserved entities are omitted
    before batching; right-padding is strictly masked out of attention and
    pooling via `attn_mask`.
    """

    entity_ids: Any  # LongTensor [B, L_obs] in [0, N_TOTAL_ENTITIES)
    attn_mask: Any  # BoolTensor [B, L_obs]; True = observed entity, False = pad
    modality_mask: Any  # BoolTensor [B, L_obs, N_MODALITIES]
    observed_modality_flags: Any  # BoolTensor [B, N_MODALITIES] (routing/probe only)

    rna_pathway_subfactors: Optional[Any] = None  # FloatTensor [B, L_obs, 8]
    rna_scalar: Optional[Any] = None              # FloatTensor [B, L_obs, 2]
    prot_pathway_subfactors: Optional[Any] = None # FloatTensor [B, L_obs, 8]
    prot_scalar: Optional[Any] = None             # FloatTensor [B, L_obs, 2]
    phospho_scalar: Optional[Any] = None          # FloatTensor [B, L_obs, 2]
    dna_features: Optional[Any] = None            # FloatTensor [B, L_obs, 6]
    global_scalar: Optional[Any] = None           # FloatTensor [B, L_obs, 1]
    clinical_scalar: Optional[Any] = None         # FloatTensor [B, L_obs, 1]
    clinical_cat_ids: Optional[Any] = None        # LongTensor [B, L_obs] (-1 if non-cat/masked)

    # Head 3 factorized lineage-prior metadata (NEVER concatenated into encoder input)
    lineage_ids: Optional[Any] = None             # LongTensor [B] (-1 when masked/LOCO/MetMap)
    lineage_prior_logits: Optional[Any] = None    # FloatTensor [B, N_TROPISM_TARGETS]

    # Sample provenance (routing, splitting, and raw prediction archival ONLY)
    sample_ids: tuple[str, ...] = field(default_factory=tuple)
    cohort_names: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class ModelOutputs:
    """Standardized forward-pass output contract across all CaMP-1 tracks."""

    latents: Any                                  # FloatTensor [B, M=64, D=384]
    pooled_z: Any                                 # FloatTensor [B, D=384]
    head1_log_hazards: Optional[Any] = None       # FloatTensor [B, K=2, J=11] (fp32 raw eta)
    head1_hazards: Optional[Any] = None           # FloatTensor [B, K=2, J=11] (fp32 positive)
    head1_cif: Optional[Any] = None               # FloatTensor [B, K=2, len(knots)] (fp32)
    head2_log_hazards: Optional[Any] = None       # FloatTensor [B, K=2, J=11] (fp32 raw eta)
    head2_hazards: Optional[Any] = None           # FloatTensor [B, K=2, J=11] (fp32 positive)
    head2_cif: Optional[Any] = None               # FloatTensor [B, K=2, len(knots)] (fp32)
    head3_logits: Optional[Any] = None            # FloatTensor [B, 6] (prior + delta)
    head3_probs: Optional[Any] = None             # FloatTensor [B, 6] (sigmoid(logits))
    head3_delta: Optional[Any] = None             # FloatTensor [B, 6] (prior-free residual)
    ssl_proj: Optional[Any] = None                # FloatTensor [B, D_proj] (L2-normalized)
    ssl_recon_rna: Optional[Any] = None           # FloatTensor [B, L_obs, 2]
    ssl_recon_dna: Optional[Any] = None           # FloatTensor [B, L_obs, 6]
    ssl_recon_prot: Optional[Any] = None          # FloatTensor [B, L_obs, 2]
    mod_adv_logits: Optional[Any] = None          # FloatTensor [B, N_MODALITIES] (Paired-View GRL)


@dataclass
class ShardConfig:
    """Configuration for a <90 min SIGTERM-safe Qualia Max A100 shard (S5.8)."""

    shard_id: str
    stage: str  # e.g. "6A", "6B-core", "6B-tropism-frozen", "6B-tropism-forked", "6C-loco", "6C-moddrop", "6D"
    track: ModelTrack = ModelTrack.CAMP1_CORE
    seed: int = 42
    fold: int = 0
    epochs: int = 50
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-2
    max_wall_minutes: float = 85.0
    checkpoint_dir: str = "stage_cache"
    output_dir: str = "results"
    init_checkpoint: Optional[str] = None
    strict_loco_lineage: Optional[str] = None
    device: str = "auto"
    use_amp_bf16: bool = True
    synthetic_smoke: bool = False
