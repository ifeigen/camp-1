"""CaMP-1 Stage 5 Slice S5.1: Manifest verification, zero-leakage split guards,
and low-RAM, hygiene-enforced multi-tier cohort loaders.

Ground-truth contracts are imported strictly from `src.contracts` so there is
zero drift across Stage 5 waves (S5.1-S5.8).

All cohort loaders default to fast clinical/metadata loading with optional
bounded/chunked omics loading so unit tests and CPU workflows stay well within
local WSL RAM (< 3.85 GiB).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import re
import tarfile
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import openpyxl
import pandas as pd

from src.contracts import (
    BANNED_CPTAC_PDC_STUDIES,
    BANNED_ENCODER_COVARIATES,
    CORE_ORGANS,
    CPTAC2_CANCERS,
    CPTAC3_CANCERS,
    CPTAC_TCGA_JACCARD_THRESHOLD,
    EXPLORATORY_ORGANS,
    HeadName,
    MSK_MET_ORGAN_COLUMNS,
    PLAN_COMMIT_SHA,
    QUARANTINED_CPTAC2_CASES,
    QUARANTINED_CPTAC2_MATCHED_TCGA,
    STRICT_INDUCTIVE_EXTERNAL_COHORTS,
    SplitRole,
    TCGA_DFI_EXCLUDED_CANCERS,
    TCGA_DSS_EXCLUDED_CANCERS,
    TCGA_EXCLUDED_CANCERS,
    TOP10_STRICT_LOCO_LINEAGES,
    TRACK1_CORE_SSL_COHORTS,
    TreatmentEra,
)

# ---------------------------------------------------------------------------
# Repository Root & Canonical Cohort Role Registry
# ---------------------------------------------------------------------------
DEFAULT_REPO_ROOT: Path = Path(__file__).resolve().parents[2]

SCANB_NA_VALUES: tuple[str, ...] = ("", "NA", "N/A", "#N/A")

# Canonical cohort name aliases -> canonical registry key
_COHORT_ALIASES: dict[str, str] = {
    "scan-b": "SCANB.9206",
    "scanb": "SCANB.9206",
    "scanb.9206": "SCANB.9206",
    "scanb_9206": "SCANB.9206",
    "tcga": "TCGA",
    "tcga_pancan": "TCGA",
    "tcga pancanatlas": "TCGA",
    "tcga_pancan_m0_pfi_cr": "TCGA",
    "metabric": "METABRIC",
    "brca_metabric": "METABRIC",
    "cptac-2": "CPTAC-2",
    "cptac2": "CPTAC-2",
    "cptac-3": "CPTAC-3",
    "cptac3": "CPTAC-3",
    "msk-met": "MSK-MET",
    "msk_met": "MSK-MET",
    "msk_met_2021": "MSK-MET",
    "metmap": "MetMap500",
    "metmap500": "MetMap500",
    "metmap 500": "MetMap500",
    "depmap": "DepMap24Q4",
    "depmap24q4": "DepMap24Q4",
    "depmap 24q4": "DepMap24Q4",
    "ccle": "DepMap24Q4",
}

COHORT_ROLE_MAP: dict[str, SplitRole] = {
    "SCANB.9206": SplitRole.TRANSDUCTIVE_SSL_OOF,
    "TCGA": SplitRole.TRANSDUCTIVE_SSL_OOF,
    "METABRIC": SplitRole.TRANSDUCTIVE_SSL_OOF,
    "CPTAC-2": SplitRole.SSL_ONLY_PERMISSIVE,
    "MSK-MET": SplitRole.HEAD3_ISOLATED,
    **{c: SplitRole.STRICT_INDUCTIVE_EXTERNAL for c in sorted(STRICT_INDUCTIVE_EXTERNAL_COHORTS)},
}

# Mapping between MSK-MET TOP10 Strict-LOCO lineages and TCGA/CPTAC/breast cohorts
LOCO_LINEAGE_TO_TCGA_TYPES: dict[str, frozenset[str]] = {
    "Non-Small Cell Lung Cancer": frozenset({"LUAD", "LUSC"}),
    "Colorectal Cancer": frozenset({"COAD", "READ"}),
    "Breast Cancer": frozenset({"BRCA"}),
    "Prostate Cancer": frozenset({"PRAD"}),
    "Pancreatic Cancer": frozenset({"PAAD"}),
    "Endometrial Cancer": frozenset({"UCEC", "UCS"}),
    "Bladder Cancer": frozenset({"BLCA"}),
    "Hepatobiliary Cancer": frozenset({"LIHC", "CHOL"}),
    "Esophagogastric Cancer": frozenset({"ESCA", "STAD"}),
    "Ovarian Cancer": frozenset({"OV"}),
}

LOCO_LINEAGE_TO_SSL_COHORTS_EXCLUDED: dict[str, frozenset[str]] = {
    "Breast Cancer": frozenset({"SCANB.9206", "METABRIC", "CPTAC-2:BRCA"}),
    "Colorectal Cancer": frozenset({"CPTAC-2:COAD"}),
    "Ovarian Cancer": frozenset({"CPTAC-2:OV"}),
}

# Additional Liu et al. Table 3 DFI sensitivity exclusions used in Stage 4
TCGA_DFI_STRICT_EXCLUDED_CANCERS: frozenset[str] = TCGA_DFI_EXCLUDED_CANCERS | frozenset(
    {"KICH", "MESO", "READ"}
)

_BANNED_COVARIATES_LOWER: frozenset[str] = frozenset(c.lower() for c in BANNED_ENCODER_COVARIATES)
_TCGA_BARCODE_RE = re.compile(r"^TCGA-", re.IGNORECASE)
_CPTAC_LEADING_X_RE = re.compile(r"^X(?=\d)", re.IGNORECASE)

# GEO cohort clinical metadata specification
NONBREAST_GEO_SPECS: dict[str, dict[str, Any]] = {
    "GSE39582": {
        "cancer_type": "Colorectal Cancer",
        "head": HeadName.HEAD2_RFS_PFI,
        "treatment_era": TreatmentEra.MIXED_TREATED,
        "endpoint": "RFS",
        "deferred_expr": False,
    },
    "GSE14333": {
        "cancer_type": "Colorectal Cancer",
        "head": HeadName.HEAD2_RFS_PFI,
        "treatment_era": TreatmentEra.MIXED_TREATED,
        "endpoint": "DFS",
        "deferred_expr": False,
    },
    "GSE17536": {
        "cancer_type": "Colorectal Cancer",
        "head": HeadName.HEAD2_RFS_PFI,
        "treatment_era": TreatmentEra.MIXED_TREATED,
        "endpoint": "DFS",
        "deferred_expr": False,
    },
    "GSE31210": {
        "cancer_type": "Non-Small Cell Lung Cancer",
        "head": HeadName.HEAD2_RFS_PFI,
        "treatment_era": TreatmentEra.UNTREATED_HISTORICAL,
        "endpoint": "RFS",
        "deferred_expr": False,
    },
    "GSE30219": {
        "cancer_type": "Non-Small Cell Lung Cancer",
        "head": HeadName.HEAD2_RFS_PFI,
        "treatment_era": TreatmentEra.MIXED_TREATED,
        "endpoint": "RFS",
        "deferred_expr": False,
    },
    "GSE50081": {
        "cancer_type": "Non-Small Cell Lung Cancer",
        "head": HeadName.HEAD2_RFS_PFI,
        "treatment_era": TreatmentEra.UNTREATED_HISTORICAL,
        "endpoint": "DFS",
        "deferred_expr": False,
    },
    "GSE65858": {
        "cancer_type": "Head and Neck Cancer",
        "head": HeadName.HEAD2_RFS_PFI,
        "treatment_era": TreatmentEra.MIXED_TREATED,
        "endpoint": "PFS",
        "deferred_expr": False,
    },
    "GSE116918": {
        "cancer_type": "Prostate Cancer",
        "head": HeadName.HEAD1_DMFS,
        "treatment_era": TreatmentEra.MODERN_TREATED,
        "endpoint": "MFS",
        "deferred_expr": False,
    },
    "GSE46691": {
        "cancer_type": "Prostate Cancer",
        "head": HeadName.HEAD3_TROPISM,
        "treatment_era": TreatmentEra.MIXED_TREATED,
        "endpoint": "BINARY_DM_DEFERRED_PSR",
        "deferred_expr": True,
    },
}


# Mapping of active GEO series to official NCBI GEO platform ID (HB-V2-3)
GEO_COHORT_TO_GPL: dict[str, str] = {
    "GSE2034": "GPL96",
    "GSE7390": "GPL96",
    "GSE25066": "GPL96",
    "GSE14333": "GPL570",
    "GSE17536": "GPL570",
    "GSE30219": "GPL570",
    "GSE31210": "GPL570",
    "GSE39582": "GPL570",
    "GSE50081": "GPL570",
    "GSE65858": "GPL10558",
    "GSE116918": "GPL25318",
}

_GPL_CACHE: dict[tuple[str, str], dict[str, str]] = {}
_HG19_COORDS_CACHE: dict[str, pd.DataFrame] = {}
_CPTAC_NORMAL_SUFFIX_RE = re.compile(r"[_-][AN]$", re.IGNORECASE)
_CPTAC_TUMOR_SUFFIX_RE = re.compile(r"_T$", re.IGNORECASE)


def load_metabric_173_panel(repo_root: Optional[Path | str] = None) -> list[str]:
    """Load exact 173-gene METABRIC targeted DNA sequencing panel (`panel_METABRIC_173.json`)."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    pfile = root / "data/raw/cbioportal/panel_METABRIC_173.json"
    if not pfile.exists():
        raise FileNotFoundError(
            f"Missing METABRIC 173-gene panel file at {pfile}. Run scripts/fetch_metabric_omics.py."
        )
    data = json.loads(pfile.read_text(encoding="utf-8"))
    return sorted({str(g["hugoGeneSymbol"]).strip() for g in data.get("genes", []) if g.get("hugoGeneSymbol")})


def load_gpl_probe_to_hgnc_map(
    gpl_id: str,
    repo_root: Optional[Path | str] = None,
) -> dict[str, str]:
    """Parse version-pinned NCBI GEO GPL table -> unambiguous probe_id -> HGNC protein-coding symbol.

    Uses strictly deterministic annotation lookup (zero sample expression statistics):
    - Splits multi-annotated entries (`///`, `;`, `,`).
    - Filters candidates to canonical HGNC protein-coding symbols (with Ensembl fallback when present).
    - Emits a mapping ONLY when a probe maps unambiguously to a single protein-coding gene.
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    gpl = gpl_id.strip().upper()
    cache_key = (gpl, str(root.resolve()))
    if cache_key in _GPL_CACHE:
        return _GPL_CACHE[cache_key]

    gpl_dir = root / "data/raw/geo_platforms"
    candidates = [
        gpl_dir / f"{gpl}.soft.txt.gz",
        gpl_dir / f"{gpl}.annot.gz",
        gpl_dir / f"{gpl}_family.soft.gz",
        gpl_dir / f"{gpl}.soft.txt",
    ]
    gpl_path = next((p for p in candidates if p.exists() and p.stat().st_size > 1000), None)
    if gpl_path is None:
        raise FileNotFoundError(
            f"Missing NCBI GEO platform annotation table for {gpl} under {gpl_dir}."
        )

    pc_genes, ens_map = load_hgnc_protein_coding(repo_root=root)
    opener = gzip.open if gpl_path.name.endswith(".gz") else open

    probe_map: dict[str, str] = {}
    with opener(gpl_path, "rt", encoding="utf-8", errors="replace") as f:
        in_table = False
        header: list[str] = []
        id_idx = -1
        sym_idx = -1
        ens_idx = -1
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if not in_table:
                continue
            if not header:
                header = line.split("\t")
                low_hdr = [h.strip().lower() for h in header]
                id_idx = low_hdr.index("id") if "id" in low_hdr else 0
                for cand in ("gene symbol", "symbol", "gene_symbol", "ilmn_gene"):
                    if cand in low_hdr:
                        sym_idx = low_hdr.index(cand)
                        break
                for cand in ("ensembl gene id", "ensembl_gene_id", "ensembl"):
                    if cand in low_hdr:
                        ens_idx = low_hdr.index(cand)
                        break
                if sym_idx < 0 and ens_idx < 0:
                    raise ValueError(f"Could not find Gene Symbol or Ensembl column in {gpl_path}: {header}")
                continue

            parts = line.split("\t")
            if id_idx >= len(parts):
                continue
            probe_id = parts[id_idx].strip().strip('"')
            if not probe_id:
                continue

            matched_syms: set[str] = set()
            if sym_idx >= 0 and sym_idx < len(parts):
                raw_sym = parts[sym_idx].strip().strip('"')
                if raw_sym and raw_sym not in ("---", "NA", "null", "None"):
                    for tok in re.split(r"\s*///\s*|;|,", raw_sym):
                        s = tok.strip()
                        if s in pc_genes:
                            matched_syms.add(s)
            if not matched_syms and ens_idx >= 0 and ens_idx < len(parts):
                raw_ens = parts[ens_idx].strip().strip('"')
                if raw_ens and raw_ens not in ("---", "NA"):
                    for tok in re.split(r"\s*///\s*|;|,", raw_ens):
                        ebase = tok.strip().split(".")[0]
                        sym = ens_map.get(ebase)
                        if sym and sym in pc_genes:
                            matched_syms.add(sym)

            if len(matched_syms) == 1:
                probe_map[probe_id] = next(iter(matched_syms))

    _GPL_CACHE[cache_key] = probe_map
    return probe_map


def collapse_probes_to_hgnc_n1(
    expr_df: pd.DataFrame,
    probe_to_symbol: Mapping[str, str],
) -> pd.DataFrame:
    """Strictly N=1 probe-to-HGNC collapse via deterministic per-sample median.

    Every column (sample) is collapsed completely independently of every other
    sample (zero cross-sample variance, IQR, or mean selection).
    """
    if expr_df is None or expr_df.empty:
        return expr_df
    mapped_syms = [probe_to_symbol.get(str(pid).strip(), "") for pid in expr_df.index]
    keep_mask = [bool(s) for s in mapped_syms]
    if not any(keep_mask):
        return pd.DataFrame(index=pd.Index([], name="Hugo_Symbol"), columns=expr_df.columns, dtype=np.float32)
    sub = expr_df.loc[keep_mask].copy()
    sub.index = pd.Index([s for s in mapped_syms if s], name="Hugo_Symbol")
    # groupby(level=0).median() computes median strictly within each sample column independently (N=1!)
    collapsed = sub.groupby(level=0, sort=False).median()
    return collapsed.astype(np.float32)


@dataclass
class CohortData:
    """Standardized return container for all CaMP-1 cohort loaders."""

    name: str
    role: SplitRole
    head: HeadName
    treatment_era: TreatmentEra
    endpoint: str
    clinical: pd.DataFrame
    omics: dict[str, Any] = field(default_factory=dict)
    assay_masks: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Strict Policy, Boundary & Hygiene Assertions
# ---------------------------------------------------------------------------
def normalize_cohort_name(cohort_name: str) -> str:
    """Resolve cohort name variants to canonical registry keys."""
    raw = str(cohort_name).strip()
    if not raw:
        raise ValueError("Empty cohort name is not allowed.")
    # Handle phase:cancer specs like CPTAC-2:BRCA or CPTAC-3:LUAD
    if ":" in raw:
        prefix, sub = raw.split(":", 1)
        norm_prefix = _COHORT_ALIASES.get(prefix.strip().lower(), prefix.strip())
        if norm_prefix in ("CPTAC-2", "CPTAC-3"):
            return norm_prefix
        if norm_prefix == "TCGA":
            return "TCGA"
        return f"{norm_prefix}:{sub.strip()}"
    low = raw.lower()
    if low in _COHORT_ALIASES:
        return _COHORT_ALIASES[low]
    # Check exact GEO match case-insensitively
    upper = raw.upper()
    if upper in COHORT_ROLE_MAP:
        return upper
    if raw in COHORT_ROLE_MAP:
        return raw
    # Substring canonical labels from manifest descriptions
    if raw.startswith("TCGA"):
        return "TCGA"
    if raw.startswith("CPTAC-2"):
        return "CPTAC-2"
    if raw.startswith("CPTAC-3"):
        return "CPTAC-3"
    if raw.startswith("MSK-MET"):
        return "MSK-MET"
    return raw


def get_cohort_role(cohort_name: str) -> SplitRole:
    """Return the locked SplitRole for a cohort name (raises KeyError if unknown)."""
    canon = normalize_cohort_name(cohort_name)
    if canon not in COHORT_ROLE_MAP:
        raise KeyError(f"Unknown cohort '{cohort_name}' (normalized '{canon}').")
    return COHORT_ROLE_MAP[canon]


def assert_ssl_boundary(
    cohort_names: Iterable[str],
    held_out_loco_lineage: Optional[str] = None,
    sample_lineages: Optional[Iterable[str]] = None,
) -> None:
    """Enforce zero-leakage Stage 6A SSL boundary (HB-V1-1, HB-V1-2, HB-V1-3).

    Only permissive Track 1 cohorts (`SCANB.9206`, `TCGA`, `METABRIC`, `CPTAC-2`)
    may enter SSL pretraining. Any strict external cohort (12 GEO, 7 CPTAC-3,
    MetMap500, DepMap24Q4), MSK-MET (`HEAD3_ISOLATED`), or unknown cohort raises
    `ValueError`. If `held_out_loco_lineage` is supplied, also enforces zero
    Strict-LOCO lineage contamination in both cohort names and sample lineages.
    """
    violations: list[str] = []
    seen_canonical: list[str] = []
    for raw_name in cohort_names:
        canon = normalize_cohort_name(raw_name)
        seen_canonical.append(canon)
        role = COHORT_ROLE_MAP.get(canon)
        if role not in (SplitRole.TRANSDUCTIVE_SSL_OOF, SplitRole.SSL_ONLY_PERMISSIVE):
            violations.append(f"{raw_name} (role={role.value if role else 'UNKNOWN'})")
        elif canon not in TRACK1_CORE_SSL_COHORTS:
            violations.append(f"{raw_name} (not in TRACK1_CORE_SSL_COHORTS)")

    if violations:
        raise ValueError(
            "SSL zero-leakage boundary violation! Forbidden cohort(s) in SSL pool: "
            + ", ".join(violations)
        )

    if held_out_loco_lineage is not None:
        excluded_cohorts = LOCO_LINEAGE_TO_SSL_COHORTS_EXCLUDED.get(
            held_out_loco_lineage, frozenset()
        )
        loco_cohort_hits = [
            c for c in cohort_names
            if normalize_cohort_name(c) in excluded_cohorts or str(c).strip() in excluded_cohorts
        ]
        if loco_cohort_hits:
            raise ValueError(
                f"Strict-LOCO SSL leakage for held-out lineage '{held_out_loco_lineage}': "
                f"cohort(s) {loco_cohort_hits} must be excluded from 6A SSL."
            )
        if sample_lineages is not None:
            tcga_banned = LOCO_LINEAGE_TO_TCGA_TYPES.get(held_out_loco_lineage, frozenset())
            leaked = {
                str(lin)
                for lin in sample_lineages
                if str(lin) == held_out_loco_lineage or str(lin).upper() in tcga_banned
            }
            if leaked:
                raise ValueError(
                    f"Strict-LOCO SSL leakage for held-out lineage '{held_out_loco_lineage}': "
                    f"found forbidden sample lineage(s) {sorted(leaked)} in SSL pool."
                )


def assert_no_banned_covariates(columns: Iterable[str]) -> None:
    """Reject banned encoder covariates (case-insensitive) to prevent shortcuts."""
    offending = [
        str(col)
        for col in columns
        if str(col).strip().lower() in _BANNED_COVARIATES_LOWER
    ]
    if offending:
        raise ValueError(
            "Banned encoder covariate(s) detected (plan.md §1/§3.2): "
            + ", ".join(sorted(set(offending)))
        )


def normalize_cptac_case_id(case_id: str) -> str:
    """Strip quotes/whitespace and synthetic cBioPortal leading 'X' before digits."""
    cleaned = str(case_id).strip().strip('"').strip("'")
    cleaned = _CPTAC_LEADING_X_RE.sub("", cleaned)
    return cleaned


def is_banned_cptac_pdc_study(study_id: str) -> bool:
    """Return True if study_id is one of the 6 retrospective CPTAC-TCGA PDC studies."""
    return str(study_id).strip().upper() in BANNED_CPTAC_PDC_STUDIES


def is_quarantined_cptac_id(case_id: str) -> bool:
    """Return True if a CPTAC identifier matches quarantined case 604 / TCGA / banned PDC.

    Hard-excludes CPTAC-2 BRCA case `604` (`604`, `604_T`, `CPT000814`,
    `CPT000814-0004` == `TCGA-A2-A0CM`), synthetic leading-`X` variants (`X604`),
    any `^TCGA-` barcode, and any blocklisted retrospective PDC study ID.
    """
    norm = normalize_cptac_case_id(case_id)
    if not norm:
        return False
    if _TCGA_BARCODE_RE.match(norm):
        return True
    if is_banned_cptac_pdc_study(norm):
        return True
    candidates = {
        norm,
        norm.split("_")[0],
        norm.split("-")[0],
    }
    return any(tok in QUARANTINED_CPTAC2_CASES for tok in candidates)


def check_cptac_tcga_maf_jaccard(
    cptac_variants: Mapping[str, set[str]],
    tcga_variants: Mapping[str, set[str]],
    threshold: float = CPTAC_TCGA_JACCARD_THRESHOLD,
    min_variants: int = 10,
) -> list[dict[str, Any]]:
    """Genome-build-invariant (Hugo_Symbol:HGVSp_Short:Variant_Classification) Jaccard audit.

    Detects biological patient duplicates across CPTAC (hg38) and TCGA MC3 (hg19)
    at Jaccard >= `threshold` (default 0.15) across samples with >= `min_variants`.
    """
    filtered_tcga = {tid: vset for tid, vset in tcga_variants.items() if len(vset) >= min_variants}
    var_to_tcga: dict[str, list[str]] = defaultdict(list)
    for tid, vset in filtered_tcga.items():
        for var in vset:
            var_to_tcga[var].append(tid)

    flagged: list[dict[str, Any]] = []
    for cid, cset in cptac_variants.items():
        if len(cset) < min_variants:
            continue
        cand_counts: Counter[str] = Counter()
        for var in cset:
            for tid in var_to_tcga.get(var, ()):
                cand_counts[tid] += 1
        for tid, approx_inter in cand_counts.items():
            if approx_inter < 1:
                continue
            tset = filtered_tcga[tid]
            shared = sorted(cset & tset)
            inter = len(shared)
            union = len(cset) + len(tset) - inter
            jac = inter / union if union > 0 else 0.0
            if jac >= threshold:
                flagged.append(
                    {
                        "cptac_id": cid,
                        "cptac_normalized_id": normalize_cptac_case_id(cid),
                        "tcga_id": tid,
                        "cptac_n_vars": len(cset),
                        "tcga_n_vars": len(tset),
                        "shared_n": inter,
                        "jaccard": round(float(jac), 6),
                        "is_known_quarantined_case": is_quarantined_cptac_id(cid),
                        "shared_variants": shared,
                    }
                )
    flagged.sort(key=lambda r: (-r["jaccard"], r["cptac_id"], r["tcga_id"]))
    return flagged


# ---------------------------------------------------------------------------
# Manifest Loader & Split Integrity Verification
# ---------------------------------------------------------------------------
def compute_file_hashes(path: Path) -> dict[str, Any]:
    """Stream SHA-256 and MD5 checksums for a file without loading into RAM."""
    h_sha = hashlib.sha256()
    h_md5 = hashlib.md5()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h_sha.update(chunk)
            h_md5.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": h_sha.hexdigest(), "md5": h_md5.hexdigest()}


class ManifestLoader:
    """Reader and validator for sealed Stage 4 `dataset_manifest.json` & `data/splits/*.json`."""

    SPLIT_FILES: dict[str, str] = {
        "SCANB.9206": "scanb_splits.json",
        "TCGA": "tcga_splits.json",
        "METABRIC": "metabric_splits.json",
        "MSK-MET": "msk_met_splits.json",
    }

    def __init__(self, repo_root: Optional[Path | str] = None) -> None:
        self.repo_root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
        self.data_dir = self.repo_root / "data"
        self.manifest_path = self.data_dir / "dataset_manifest.json"
        self.splits_dir = self.data_dir / "splits"
        self._manifest: Optional[dict[str, Any]] = None
        self._splits_cache: dict[str, dict[str, Any]] = {}

    @property
    def manifest(self) -> dict[str, Any]:
        if self._manifest is None:
            if not self.manifest_path.exists():
                raise FileNotFoundError(f"Missing sealed manifest: {self.manifest_path}")
            self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return self._manifest

    def get_role(self, cohort_name: str) -> SplitRole:
        return get_cohort_role(cohort_name)

    def list_cohorts_by_role(self, role: SplitRole) -> list[str]:
        return sorted(name for name, r in COHORT_ROLE_MAP.items() if r == role)

    def get_split_payload(self, cohort_name: str) -> dict[str, Any]:
        canon = normalize_cohort_name(cohort_name)
        if canon not in self.SPLIT_FILES:
            raise KeyError(
                f"No internal CV split file for cohort '{cohort_name}' "
                f"(role={COHORT_ROLE_MAP.get(canon)})."
            )
        if canon not in self._splits_cache:
            sp = self.splits_dir / self.SPLIT_FILES[canon]
            if not sp.exists():
                raise FileNotFoundError(f"Missing split file: {sp}")
            self._splits_cache[canon] = json.loads(sp.read_text(encoding="utf-8"))
        return self._splits_cache[canon]

    def get_split_map(self, cohort_name: str) -> dict[str, int]:
        payload = self.get_split_payload(cohort_name)
        return {str(k): int(v) for k, v in payload["fold_map"].items()}

    def get_moffitt_dedup(self) -> dict[str, Any]:
        p = self.splits_dir / "geo_moffitt_dedup.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing Moffitt dedup artifact: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    def get_gse46691_disposition(self) -> dict[str, Any]:
        checks = self.manifest.get("btw_stage4_manifest_checks", {})
        disp = checks.get("gse46691_expr_shape_audit")
        if not disp:
            raise ValueError("Missing gse46691_expr_shape_audit disposition in dataset_manifest.json")
        return dict(disp)

    def get_quarantined_cptac2_cases(self) -> frozenset[str]:
        checks = self.manifest.get("btw_stage4_manifest_checks", {})
        audit = checks.get("cptac_tcga_max_jaccard_0_2941_audit", {})
        manifest_cases = set(audit.get("quarantined_cptac2_duplicates_of_tcga", []))
        return QUARANTINED_CPTAC2_CASES | frozenset(manifest_cases)

    def verify_manifest_integrity(self, check_split_hashes: bool = True) -> dict[str, Any]:
        """Validate schema, plan provenance, quarantine locks, staged archives, and split files."""
        m = self.manifest
        if m.get("schema_version") != "camp1_dataset_manifest_v1":
            raise ValueError(f"Unexpected manifest schema_version: {m.get('schema_version')}")
        if m.get("grounded_on_plan_commit") != PLAN_COMMIT_SHA:
            raise ValueError(
                f"Manifest plan commit mismatch: {m.get('grounded_on_plan_commit')} != {PLAN_COMMIT_SHA}"
            )

        # Verify mandatory staged archives reported verified in manifest
        staged = m.get("mandatory_user_staged_archives", {})
        for key in ("scanb_9206", "depmap_24q4"):
            st = staged.get(key, {}).get("status")
            if st != "verified":
                raise ValueError(f"Mandatory staged archive '{key}' status is '{st}', expected 'verified'.")

        # Verify CPTAC-2 case 604 quarantine recorded in manifest
        cptac_audit = m.get("btw_stage4_manifest_checks", {}).get("cptac_tcga_max_jaccard_0_2941_audit", {})
        if "604" not in cptac_audit.get("quarantined_cptac2_duplicates_of_tcga", []):
            raise ValueError("Manifest missing CPTAC-2 BRCA case '604' quarantine entry.")
        if not cptac_audit.get("zero_overlap_cptac3_locked_external_verified", False):
            raise ValueError("Manifest does not certify zero CPTAC-3 <-> TCGA overlap.")

        # Verify GSE46691 deferred disposition present
        g46 = self.get_gse46691_disposition()
        if g46.get("series_matrix_expr_shape") != [0, 545]:
            raise ValueError(f"Unexpected GSE46691 series_matrix_expr_shape: {g46.get('series_matrix_expr_shape')}")

        # Verify all 4 split JSONs + Moffitt dedup JSON
        split_summary: dict[str, Any] = {}
        phase_hash_refs = {
            "SCANB.9206": m.get("phases", {}).get("tier1", {}).get("scanb", {}).get("splits_file"),
            "METABRIC": m.get("phases", {}).get("tier1", {}).get("metabric", {}).get("splits_file"),
            "TCGA": m.get("phases", {}).get("tier2_tcga", {}).get("splits_file"),
            "MSK-MET": m.get("phases", {}).get("msk", {}).get("splits_file"),
        }
        for cohort, fname in self.SPLIT_FILES.items():
            sp = self.splits_dir / fname
            payload = self.get_split_payload(cohort)
            fmap = payload.get("fold_map", {})
            if not fmap:
                raise ValueError(f"Empty fold_map in {sp}")
            folds = set(int(v) for v in fmap.values())
            if folds != {0, 1, 2, 3, 4}:
                raise ValueError(f"Invalid fold indices in {sp}: {sorted(folds)}")
            if check_split_hashes and phase_hash_refs.get(cohort):
                obs = compute_file_hashes(sp)
                exp_sha = phase_hash_refs[cohort].get("sha256")
                if exp_sha and obs["sha256"] != exp_sha:
                    raise ValueError(f"Split file SHA-256 mismatch for {cohort}: {obs['sha256']} != {exp_sha}")
            split_summary[cohort] = {
                "n_patients": len(fmap),
                "fold_counts": dict(sorted(Counter(int(v) for v in fmap.values()).items())),
            }

        moffitt = self.get_moffitt_dedup()
        return {
            "status": "verified",
            "schema_version": m["schema_version"],
            "plan_commit": m["grounded_on_plan_commit"],
            "splits": split_summary,
            "moffitt_dedup_pairs": int(moffitt.get("n_duplicate_pairs_detected", 0)),
            "quarantined_cptac2_cases": sorted(self.get_quarantined_cptac2_cases()),
            "gse46691_deferred": True,
        }


def verify_manifest_integrity(
    repo_root: Optional[Path | str] = None,
    check_split_hashes: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper verifying sealed Stage 4 manifest & splits."""
    return ManifestLoader(repo_root=repo_root).verify_manifest_integrity(
        check_split_hashes=check_split_hashes
    )


def validate_zero_leakage_splits(
    repo_root: Optional[Path | str] = None,
    ssl_cohorts: Optional[Iterable[str]] = None,
    held_out_loco_lineage: Optional[str] = None,
    ssl_sample_lineages: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Audit zero patient overlap across CV folds and zero external/LOCO leakage into SSL.

    Checks:
    1. Manifest & split file integrity.
    2. Within each CV split file (`SCANB.9206`, `TCGA`, `METABRIC`, `MSK-MET`),
       every patient maps uniquely to exactly one fold in `{0..4}` (zero cross-fold overlap).
    3. Zero raw patient-ID intersection across distinct split cohorts.
    4. `assert_ssl_boundary` passes for `ssl_cohorts` (defaults to `TRACK1_CORE_SSL_COHORTS`
       minus any cohort excluded for `held_out_loco_lineage`).
    5. CPTAC-2 BRCA case `604` is quarantined and `TCGA-A2-A0CM` stays exclusively in TCGA.
    """
    loader = ManifestLoader(repo_root=repo_root)
    integrity = loader.verify_manifest_integrity(check_split_hashes=True)

    # 1. Cross-fold disjointness within each cohort + cross-cohort ID disjointness
    cohort_id_sets: dict[str, set[str]] = {}
    fold_disjoint_ok: dict[str, bool] = {}
    for cohort in loader.SPLIT_FILES:
        fmap = loader.get_split_map(cohort)
        by_fold: dict[int, set[str]] = defaultdict(set)
        for pid, fidx in fmap.items():
            by_fold[int(fidx)].add(str(pid))
        total_union = set().union(*by_fold.values())
        sum_sizes = sum(len(s) for s in by_fold.values())
        if len(total_union) != sum_sizes or len(total_union) != len(fmap):
            raise ValueError(f"Cross-fold patient overlap detected in {cohort}!")
        fold_disjoint_ok[cohort] = True
        cohort_id_sets[cohort] = total_union

    cross_cohort_overlaps: dict[str, int] = {}
    cohort_keys = sorted(cohort_id_sets.keys())
    for i in range(len(cohort_keys)):
        for j in range(i + 1, len(cohort_keys)):
            c1, c2 = cohort_keys[i], cohort_keys[j]
            inter = cohort_id_sets[c1] & cohort_id_sets[c2]
            cross_cohort_overlaps[f"{c1}__x__{c2}"] = len(inter)
            if inter:
                raise ValueError(f"Cross-cohort patient ID overlap between {c1} and {c2}: {len(inter)}")

    # 2. SSL boundary validation (including optional Strict-LOCO check)
    if ssl_cohorts is None:
        default_ssl = set(TRACK1_CORE_SSL_COHORTS)
        if held_out_loco_lineage is not None:
            excl = LOCO_LINEAGE_TO_SSL_COHORTS_EXCLUDED.get(held_out_loco_lineage, frozenset())
            default_ssl = {c for c in default_ssl if c not in excl}
        ssl_list = sorted(default_ssl)
    else:
        ssl_list = list(ssl_cohorts)
    assert_ssl_boundary(
        ssl_list,
        held_out_loco_lineage=held_out_loco_lineage,
        sample_lineages=ssl_sample_lineages,
    )

    # 3. Verify quarantined CPTAC-2 case 604 cannot slip past helper
    for qid in QUARANTINED_CPTAC2_CASES:
        if not is_quarantined_cptac_id(qid):
            raise ValueError(f"Quarantine helper failed to flag {qid}")

    return {
        "status": "passed",
        "manifest_integrity": integrity["status"],
        "fold_disjoint_verified": fold_disjoint_ok,
        "cross_cohort_overlaps": cross_cohort_overlaps,
        "ssl_cohorts_validated": ssl_list,
        "held_out_loco_lineage": held_out_loco_lineage,
        "quarantined_cptac2_verified": True,
        "quarantined_matched_tcga": QUARANTINED_CPTAC2_MATCHED_TCGA,
    }


# ---------------------------------------------------------------------------
# Reference Helpers (HGNC Protein-Coding & MSK-IMPACT Panel Definitions)
# ---------------------------------------------------------------------------
def load_hgnc_protein_coding(
    repo_root: Optional[Path | str] = None,
) -> tuple[set[str], dict[str, str]]:
    """Load HGNC protein-coding symbols and base Ensembl-ID -> HGNC symbol map."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    hgnc_path = root / "data/raw/refs/hgnc_protein_coding_gene.txt"
    df = pd.read_csv(
        hgnc_path,
        sep="\t",
        usecols=["symbol", "ensembl_gene_id"],
        low_memory=False,
    )
    symbols = set(df["symbol"].dropna().astype(str).str.strip())
    ens_map: dict[str, str] = {}
    for sym, ens in zip(df["symbol"], df["ensembl_gene_id"]):
        if pd.notna(sym) and pd.notna(ens):
            ens_base = str(ens).strip().split(".")[0]
            if ens_base:
                ens_map[ens_base] = str(sym).strip()
    return symbols, ens_map


def load_impact_panels(repo_root: Optional[Path | str] = None) -> dict[str, list[str]]:
    """Load sorted HGNC gene lists for IMPACT341 (341), IMPACT410 (410), IMPACT468 (469)."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    cbio_dir = root / "data/raw/cbioportal"
    panels: dict[str, list[str]] = {}
    for panel in ("IMPACT341", "IMPACT410", "IMPACT468"):
        pfile = cbio_dir / f"panel_{panel}.json"
        data = json.loads(pfile.read_text(encoding="utf-8"))
        genes = sorted({str(g["hugoGeneSymbol"]).strip() for g in data.get("genes", []) if g.get("hugoGeneSymbol")})
        panels[panel] = genes
    return panels


def get_msk_panel_gene_mask(
    panel_name: str,
    target_genes: Sequence[str],
    panels: Optional[Mapping[str, Sequence[str]]] = None,
    repo_root: Optional[Path | str] = None,
) -> np.ndarray:
    """Return exact binary assay-coverage mask A_{i,g} in {0, 1} for `target_genes`.

    NEVER zero-fills unassayed genes: `False` means the gene was NOT on the assay
    panel and MUST be omitted from tokenization rather than imputed as wild-type.
    """
    panel_map = panels if panels is not None else load_impact_panels(repo_root=repo_root)
    key = str(panel_name).strip().upper()
    if key in ("IM3", "IMPACT341"):
        assayed = set(panel_map["IMPACT341"])
    elif key in ("IM5", "IMPACT410"):
        assayed = set(panel_map["IMPACT410"])
    elif key in ("IM6", "IMPACT468"):
        assayed = set(panel_map["IMPACT468"])
    elif key == "WES":
        return np.ones(len(target_genes), dtype=bool)
    else:
        raise ValueError(f"Unsupported DNA panel name: '{panel_name}'")
    return np.array([g in assayed for g in target_genes], dtype=bool)


# ---------------------------------------------------------------------------
# Streaming GEO Series Matrix Parser (Strict key: value Prefix, Bounded RAM)
# ---------------------------------------------------------------------------
def parse_geo_series_matrix(
    gz_path: Path,
    load_expr: bool = False,
    max_genes: Optional[int] = None,
    sample_subset: Optional[Sequence[str]] = None,
) -> tuple[pd.DataFrame, Optional[pd.DataFrame], tuple[int, int]]:
    """Parse GEO `series_matrix.txt.gz` strictly by `key: value` prefix per sample.

    When `load_expr=False`, streams header metadata and counts matrix dimensions
    with negligible RAM. When `load_expr=True`, optionally bounds rows (`max_genes`)
    and columns (`sample_subset`).
    """
    sample_ids: list[str] = []
    titles: list[str] = []
    sources: list[str] = []
    char_rows: list[list[str]] = []

    in_table = False
    n_expr_rows = 0
    n_expr_cols = 0
    header_cols: list[str] = []
    keep_col_indices: Optional[list[int]] = None
    expr_rows_data: list[list[str]] = []
    expr_index: list[str] = []
    subset_set = set(sample_subset) if sample_subset is not None else None

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith("!Sample_geo_accession\t"):
                sample_ids = [x.strip('"') for x in line.split("\t")[1:]]
            elif line.startswith("!Sample_title\t"):
                titles = [x.strip('"') for x in line.split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1\t"):
                sources = [x.strip('"') for x in line.split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1\t"):
                char_rows.append([x.strip('"') for x in line.split("\t")[1:]])
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
                continue
            elif line.startswith("!series_matrix_table_end"):
                in_table = False
                break
            elif in_table:
                if n_expr_cols == 0:
                    parts = [p.strip('"') for p in line.split("\t")]
                    header_cols = parts[1:]
                    n_expr_cols = len(header_cols)
                    if load_expr:
                        if subset_set is not None:
                            keep_col_indices = [i for i, c in enumerate(header_cols) if c in subset_set]
                        else:
                            keep_col_indices = list(range(len(header_cols)))
                else:
                    n_expr_rows += 1
                    if load_expr and (max_genes is None or len(expr_index) < max_genes):
                        parts = line.split("\t")
                        if not parts:
                            continue
                        expr_index.append(parts[0].strip('"'))
                        vals = parts[1:]
                        assert keep_col_indices is not None
                        expr_rows_data.append([vals[i] if i < len(vals) else "" for i in keep_col_indices])

    records: list[dict[str, Any]] = []
    for i, gsm in enumerate(sample_ids):
        rec: dict[str, Any] = {
            "gsm": gsm,
            "title": titles[i] if i < len(titles) else "",
            "source": sources[i] if i < len(sources) else "",
        }
        for r_idx, row in enumerate(char_rows):
            if i >= len(row):
                continue
            val = row[i].strip()
            if not val:
                continue
            if ":" in val:
                k, v = val.split(":", 1)
                key = k.strip().lower()
                if key in rec and rec[key] != v.strip():
                    rec[f"{key}_{r_idx}"] = v.strip()
                else:
                    rec[key] = v.strip()
            else:
                rec[f"raw_char_{r_idx}"] = val
        records.append(rec)

    meta_df = pd.DataFrame(records)
    expr_df: Optional[pd.DataFrame] = None
    if load_expr and keep_col_indices is not None and expr_index:
        kept_names = [header_cols[i] for i in keep_col_indices]
        expr_df = pd.DataFrame(expr_rows_data, index=expr_index, columns=kept_names)
        expr_df = expr_df.apply(pd.to_numeric, errors="coerce")
    return meta_df, expr_df, (n_expr_rows, n_expr_cols)


# ---------------------------------------------------------------------------
# Fast Low-RAM Streaming Excel Reader (`read_only=True` openpyxl)
# ---------------------------------------------------------------------------
_DEFAULT_EXCEL_NA: frozenset[str] = frozenset(
    {"", "NA", "N/A", "#N/A", "NaN", "nan", "NULL", "None", "#N/A N/A", "-NaN", "-nan"}
)


def _read_xlsx_fast(
    path: Path,
    sheet_names: str | Sequence[str],
    *,
    keep_default_na: bool = True,
    na_values: Optional[Iterable[str]] = None,
) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """Low-RAM streaming Excel reader preserving exact `keep_default_na` semantics."""
    single = isinstance(sheet_names, str)
    names = [sheet_names] if single else list(sheet_names)
    na_set = set(na_values) if na_values is not None else set()
    if keep_default_na:
        na_set |= _DEFAULT_EXCEL_NA

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unknown extension is not supported", category=UserWarning)
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        out: dict[str, pd.DataFrame] = {}
        for sn in names:
            ws = wb[sn]
            it = ws.iter_rows(values_only=True)
            raw_hdr = next(it)
            header = [str(c) if c is not None else f"Unnamed: {i}" for i, c in enumerate(raw_hdr)]
            ncols = len(header)
            rows: list[list[Any]] = []
            for r in it:
                row = [
                    np.nan if (v is None or (isinstance(v, str) and v in na_set)) else v
                    for v in r[:ncols]
                ]
                if len(row) < ncols:
                    row.extend([np.nan] * (ncols - len(row)))
                rows.append(row)
            out[sn] = pd.DataFrame(rows, columns=header)
    finally:
        wb.close()
    return out[names[0]] if single else out


# ---------------------------------------------------------------------------
# Tier 1: SCAN-B (`SCANB.9206`, Mendeley v4 2023-01-13)
# ---------------------------------------------------------------------------
def load_scanb_expression_chunked(
    repo_root: Optional[Path | str] = None,
    sample_ids: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
    map_to_hgnc: bool = True,
) -> pd.DataFrame:
    """Low-RAM streaming loader for `SCANB.9206.genematrix_noNeg.txt` (2.4 GB on disk).

    Reads only the requested `GEX.assay` columns line-by-line (never loads full matrix).
    Optionally maps Ensembl `Gene.ID` to HGNC symbols via `Gene.ID.ann.txt`.
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    sdir = root / "data/staged/scanb_9206"
    gex_path = sdir / "SCANB.9206.genematrix_noNeg.txt"

    ann_map: dict[str, str] = {}
    if map_to_hgnc:
        ann = pd.read_csv(
            sdir / "Gene.ID.ann.txt",
            sep="\t",
            usecols=["Gene.ID", "HGNC", "Gene.Name"],
            low_memory=False,
        )
        for gid, hgnc, gname in zip(ann["Gene.ID"], ann["HGNC"], ann["Gene.Name"]):
            sym = str(hgnc).strip() if pd.notna(hgnc) and str(hgnc).strip() else str(gname).strip()
            if pd.notna(gid) and sym and sym != "nan":
                ann_map[str(gid).strip()] = sym

    req_set = set(sample_ids) if sample_ids is not None else None
    gene_ids: list[str] = []
    rows: list[list[float]] = []

    with gex_path.open("r", encoding="utf-8", errors="replace") as f:
        raw_header = f.readline().rstrip("\r\n").split("\t")
        # First column in header is empty string for gene index
        has_leading_blank = raw_header[0].strip().strip('"') == ""
        col_offset = 1 if has_leading_blank else 0
        header_samples = [t.strip().strip('"') for t in raw_header[col_offset:]]

    if req_set is not None:
        col_indices = [i for i, s in enumerate(header_samples) if s in req_set]
    else:
        col_indices = list(range(len(header_samples)))
    kept_samples = [header_samples[i] for i in col_indices]
    if not kept_samples:
        return pd.DataFrame(columns=kept_samples, dtype=np.float32)

    # Chunked C-engine column-subsetted read: fast AND strictly bounded RAM (< 150 MiB on 2.4 GB file!)
    use_data_cols = [0] + [i + 1 for i in col_indices]
    chunks: list[pd.DataFrame] = []
    n_read = 0
    for chunk in pd.read_csv(
        gex_path,
        sep="\t",
        header=None,
        skiprows=1,
        usecols=use_data_cols,
        chunksize=1000,
        na_values=["", "NA", "NaN"],
        low_memory=False,
    ):
        if max_genes is not None:
            rem = max_genes - n_read
            if rem <= 0:
                break
            chunk = chunk.iloc[:rem]
        chunks.append(chunk)
        n_read += len(chunk)
        if max_genes is not None and n_read >= max_genes:
            break
    df_raw = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    if df_raw.empty:
        return pd.DataFrame(columns=kept_samples, dtype=np.float32)
    raw_genes = df_raw.iloc[:, 0].astype(str).str.strip().str.strip('"')
    gene_index = [ann_map.get(g, g) for g in raw_genes] if map_to_hgnc else raw_genes.tolist()
    val_df = df_raw.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    val_df.index = pd.Index(gene_index, name="Hugo_Symbol")
    val_df.columns = pd.Index(kept_samples)
    if map_to_hgnc and val_df.index.has_duplicates:
        val_df = val_df.groupby(level=0, sort=False).mean()
    return val_df


def load_scanb_cohort(
    repo_root: Optional[Path | str] = None,
    drfi_only: bool = False,
    load_omics: bool = False,
    sample_subset: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
) -> CohortData:
    """Load Tier 1 SCAN-B (`SCANB.9206`) from authoritative Mendeley v4 2023-01-13 Excel.

    Enforces `keep_default_na=False, na_values=["", "NA", "N/A", "#N/A"]` so literal
    `"None"` in `TreatGroup` is preserved (yielding exact 700 Follow-up / 524 DRFi
    untreated patients required by HB-V1-6).
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    xlsx_path = root / "data/staged/scanb_9206/Supplementary Data Table 1 - 2023-01-13.xlsx"
    df_raw = _read_xlsx_fast(
        xlsx_path,
        "SCANB.9206",
        keep_default_na=False,
        na_values=SCANB_NA_VALUES,
    )
    assert isinstance(df_raw, pd.DataFrame)

    fu = df_raw[df_raw["Follow.up.cohort"].astype(str).str.upper() == "TRUE"].copy()
    drfi_ev = pd.to_numeric(fu["DRFi_event"], errors="coerce")
    drfi_days = pd.to_numeric(fu["DRFi_days"], errors="coerce")
    os_ev = pd.to_numeric(fu["OS_event"], errors="coerce")

    fu["has_valid_drfi"] = drfi_ev.notna() & drfi_days.notna()
    fu["time_years"] = drfi_days / 365.25
    # Competing-risk event: 1 = pure DM, 2 = competing death without DM, 0 = censored
    fu["event_cr"] = np.where(
        ~fu["has_valid_drfi"],
        np.nan,
        np.where(drfi_ev == 1, 1.0, np.where((drfi_ev == 0) & (os_ev == 1), 2.0, 0.0)),
    )
    fu["is_untreated_none"] = fu["TreatGroup"].astype(str) == "None"

    split_map = ManifestLoader(root).get_split_map("SCANB.9206")
    fu["fold"] = fu["Patient"].astype(str).map(split_map)

    n_fu_total = int(len(fu))
    n_none_fu = int(fu["is_untreated_none"].sum())
    drfi_df = fu[fu["has_valid_drfi"]].copy()
    n_drfi_total = int(len(drfi_df))
    n_none_drfi = int(drfi_df["is_untreated_none"].sum())
    n_drfi_dm = int((drfi_df["event_cr"] == 1.0).sum())
    n_drfi_comp = int((drfi_df["event_cr"] == 2.0).sum())

    clin = drfi_df if drfi_only else fu
    if sample_subset is not None:
        ss = set(sample_subset)
        clin = clin[clin["GEX.assay"].isin(ss) | clin["Patient"].astype(str).isin(ss)].copy()

    omics: dict[str, Any] = {}
    if load_omics:
        assays = clin["GEX.assay"].dropna().astype(str).tolist()
        omics["rna"] = load_scanb_expression_chunked(
            repo_root=root,
            sample_ids=assays,
            max_genes=max_genes,
            map_to_hgnc=True,
        )

    return CohortData(
        name="SCANB.9206",
        role=SplitRole.TRANSDUCTIVE_SSL_OOF,
        head=HeadName.HEAD1_DMFS,
        treatment_era=TreatmentEra.MODERN_TREATED,
        endpoint="DRFi",
        clinical=clin.reset_index(drop=True),
        omics=omics,
        metadata={
            "n_followup_unique_primary": n_fu_total,
            "n_drfi_valid": n_drfi_total,
            "n_drfi_dm_events": n_drfi_dm,
            "n_drfi_competing_deaths": n_drfi_comp,
            "n_treatgroup_none_followup": n_none_fu,
            "n_treatgroup_none_drfi": n_none_drfi,
        },
    )


# ---------------------------------------------------------------------------
# Tier 1 Locked External Breast GEO: GSE2034/VDX, GSE7390, GSE25066
# ---------------------------------------------------------------------------
def load_gse2034_cohort(
    repo_root: Optional[Path | str] = None,
    load_omics: bool = False,
    sample_subset: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
    map_probes_to_hgnc: bool = True,
) -> CohortData:
    """Load GSE2034 (Wang 2005) joined with Bioconductor `breastCancerVDX`, dropping 58 GSE5327."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    t1_dir = root / "data/raw/tier1_breast"
    meta_df, expr_df, expr_shape = parse_geo_series_matrix(
        t1_dir / "GSE2034_series_matrix.txt.gz",
        load_expr=load_omics,
        max_genes=None if (load_omics and map_probes_to_hgnc) else max_genes,
        sample_subset=sample_subset,
    )
    if load_omics and expr_df is not None and map_probes_to_hgnc:
        pmap = load_gpl_probe_to_hgnc_map("GPL96", repo_root=root)
        expr_df = collapse_probes_to_hgnc_n1(expr_df, pmap)
        if max_genes is not None:
            expr_df = expr_df.iloc[:max_genes]

    # Extract/read vdx.rda and strictly keep ONLY the 286 GSE2034 GSMs (drop 58 GSE5327!)
    vdx_rda = t1_dir / "vdx.rda"
    if not vdx_rda.exists():
        with tarfile.open(t1_dir / "breastCancerVDX_1.52.0.tar.gz", "r:gz") as tf:
            member = next(m for m in tf.getmembers() if m.name.endswith("data/vdx.rda"))
            raw_bytes = tf.extractfile(member).read()
        import rdata

        parsed = rdata.parser.parse_data(raw_bytes)
    else:
        import rdata

        parsed = rdata.parser.parse_file(vdx_rda)

    conv = rdata.conversion.convert(parsed)
    vdx_pheno = conv["vdx"].phenoData.data.copy()
    fn_col = "filename" if "filename" in vdx_pheno.columns else vdx_pheno.columns[0]
    vdx_pheno["gsm"] = vdx_pheno[fn_col].astype(str).str.extract(r"(GSM\d+)")[0]

    gse2034_gsms = set(meta_df["gsm"].astype(str))
    vdx_286 = vdx_pheno[vdx_pheno["gsm"].isin(gse2034_gsms)].copy()
    n_excluded_gse5327 = int(len(vdx_pheno) - len(vdx_286))

    clin = meta_df.merge(
        vdx_286[["gsm", "t.dmfs", "e.dmfs", "er"]],
        on="gsm",
        how="inner",
    )
    clin["time_years"] = pd.to_numeric(clin["t.dmfs"], errors="coerce") / 365.25
    clin["event_cr"] = pd.to_numeric(clin["e.dmfs"], errors="coerce").astype(float)
    bone_col = "bone relapses (1=yes, 0=no)"
    if bone_col in clin.columns:
        clin["bone_relapse"] = pd.to_numeric(clin[bone_col], errors="coerce")

    if sample_subset is not None:
        ss = set(sample_subset)
        clin = clin[clin["gsm"].isin(ss)].copy()

    omics = {"rna": expr_df} if (load_omics and expr_df is not None) else {}
    return CohortData(
        name="GSE2034",
        role=SplitRole.STRICT_INDUCTIVE_EXTERNAL,
        head=HeadName.HEAD1_DMFS,
        treatment_era=TreatmentEra.UNTREATED_HISTORICAL,
        endpoint="DMFS",
        clinical=clin.reset_index(drop=True),
        omics=omics,
        metadata={
            "vdx_total_rows": int(len(vdx_pheno)),
            "gse2034_matched_rows": int(len(vdx_286)),
            "excluded_gse5327_rows": n_excluded_gse5327,
            "dmfs_events": int((clin["event_cr"] == 1.0).sum()),
            "expr_shape": expr_shape,
        },
    )


def load_gse7390_cohort(
    repo_root: Optional[Path | str] = None,
    load_omics: bool = False,
    sample_subset: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
    map_probes_to_hgnc: bool = True,
) -> CohortData:
    """Load GSE7390 (TRANSBIG, n=198 LN-neg untreated), fixing README e.os & size typos.

    Verified against primary data:
    - `e.os == 1` is death (NOT 0 as erroneously written in GSE7390 README).
    - `size` is tumor diameter in cm (NOT mm).
    - Competing-risk Head 1: `event_cr = 1` if `e.tdm == 1` (51 pure DM),
      `2` if `e.tdm == 0 & e.os == 1` (11 competing deaths), `0` otherwise (136 censored).
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    t1_dir = root / "data/raw/tier1_breast"
    demo = pd.read_csv(t1_dir / "GSE7390_transbig2006affy_demo.txt.gz", sep="\t")

    e_tdm = pd.to_numeric(demo["e.tdm"], errors="coerce")
    t_tdm = pd.to_numeric(demo["t.tdm"], errors="coerce")
    e_os = pd.to_numeric(demo["e.os"], errors="coerce")
    t_os = pd.to_numeric(demo["t.os"], errors="coerce")

    # Sanity-assert README typo fix: deaths (e.os==1) have shorter mean follow-up than survivors
    mean_tos_dead = float(t_os[e_os == 1].mean())
    mean_tos_alive = float(t_os[e_os == 0].mean())
    if not (mean_tos_dead < mean_tos_alive):
        raise ValueError("GSE7390 e.os polarity check failed!")

    demo["gsm"] = demo["geo_accn"].astype(str)
    demo["os_death_fixed"] = (e_os == 1).astype(int)
    demo["tumor_size_cm"] = pd.to_numeric(demo["size"], errors="coerce")
    demo["time_years"] = t_tdm / 365.25
    demo["event_cr"] = np.where(
        e_tdm == 1,
        1.0,
        np.where((e_tdm == 0) & (e_os == 1), 2.0, 0.0),
    )

    omics: dict[str, Any] = {}
    expr_shape: tuple[int, int] = (0, 0)
    if load_omics:
        _, expr_df, expr_shape = parse_geo_series_matrix(
            t1_dir / "GSE7390_series_matrix.txt.gz",
            load_expr=True,
            max_genes=None if map_probes_to_hgnc else max_genes,
            sample_subset=sample_subset,
        )
        if expr_df is not None:
            if map_probes_to_hgnc:
                pmap = load_gpl_probe_to_hgnc_map("GPL96", repo_root=root)
                expr_df = collapse_probes_to_hgnc_n1(expr_df, pmap)
                if max_genes is not None:
                    expr_df = expr_df.iloc[:max_genes]
            omics["rna"] = expr_df

    if sample_subset is not None:
        ss = set(sample_subset)
        demo = demo[demo["gsm"].isin(ss)].copy()

    return CohortData(
        name="GSE7390",
        role=SplitRole.STRICT_INDUCTIVE_EXTERNAL,
        head=HeadName.HEAD1_DMFS,
        treatment_era=TreatmentEra.UNTREATED_HISTORICAL,
        endpoint="TDM_CR",
        clinical=demo.reset_index(drop=True),
        omics=omics,
        metadata={
            "n_samples": int(len(demo)),
            "all_node_zero": bool((pd.to_numeric(demo["node"], errors="coerce") == 0).all()),
            "pure_dm_events": int((demo["event_cr"] == 1.0).sum()),
            "competing_deaths": int((demo["event_cr"] == 2.0).sum()),
            "readme_eos_fixed_mean_tos_dead_lt_alive": True,
            "size_unit": "cm",
            "expr_shape": expr_shape,
        },
    )


def load_gse25066_cohort(
    repo_root: Optional[Path | str] = None,
    load_omics: bool = False,
    sample_subset: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
    requested_feature_cols: Optional[Sequence[str]] = None,
    map_probes_to_hgnc: bool = True,
) -> CohortData:
    """Load GSE25066 (Hatzis 2011 neoadjuvant breast, n=508).

    - Uses exact typo column `drfs_even_time_years` for time-to-event.
    - HARD-BANS and drops `pathologic_response_pcr_rd` (post-treatment leakage!).
    - Locks scoring flag `endpoint="DRFS_F1_PLUS_F2"` so evaluation scores composite
      `1 - S(tau) = F1(tau) + F2(tau)` rather than `F1(tau)` alone.
    """
    if requested_feature_cols is not None:
        assert_no_banned_covariates(requested_feature_cols)

    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    t1_dir = root / "data/raw/tier1_breast"
    meta_df, expr_df, expr_shape = parse_geo_series_matrix(
        t1_dir / "GSE25066_series_matrix.txt.gz",
        load_expr=load_omics,
        max_genes=None if (load_omics and map_probes_to_hgnc) else max_genes,
        sample_subset=sample_subset,
    )
    if load_omics and expr_df is not None and map_probes_to_hgnc:
        pmap = load_gpl_probe_to_hgnc_map("GPL96", repo_root=root)
        expr_df = collapse_probes_to_hgnc_n1(expr_df, pmap)
        if max_genes is not None:
            expr_df = expr_df.iloc[:max_genes]
    if "drfs_even_time_years" not in meta_df.columns:
        raise ValueError("Expected column 'drfs_even_time_years' missing in GSE25066.")

    # Hard-drop post-treatment pCR leakage column from returned clinical feature table
    banned_present = [c for c in meta_df.columns if c.lower() in _BANNED_COVARIATES_LOWER]
    clin = meta_df.drop(columns=banned_present, errors="ignore").copy()
    assert_no_banned_covariates(clin.columns)

    clin["time_years"] = pd.to_numeric(clin["drfs_even_time_years"], errors="coerce")
    clin["event_cr"] = pd.to_numeric(clin["drfs_1_event_0_censored"], errors="coerce").astype(float)

    if sample_subset is not None:
        ss = set(sample_subset)
        clin = clin[clin["gsm"].isin(ss)].copy()

    omics = {"rna": expr_df} if (load_omics and expr_df is not None) else {}
    return CohortData(
        name="GSE25066",
        role=SplitRole.STRICT_INDUCTIVE_EXTERNAL,
        head=HeadName.HEAD1_DMFS,
        treatment_era=TreatmentEra.NEOADJUVANT_TREATED,
        endpoint="DRFS_F1_PLUS_F2",
        clinical=clin.reset_index(drop=True),
        omics=omics,
        metadata={
            "n_samples": int(len(clin)),
            "drfs_events": int((clin["event_cr"] == 1.0).sum()),
            "drfs_censored": int((clin["event_cr"] == 0.0).sum()),
            "time_column_source": "drfs_even_time_years",
            "dropped_banned_columns": banned_present,
            "scoring_formula": "1 - S(tau) = F1(tau) + F2(tau)",
            "expr_shape": expr_shape,
        },
    )


# ---------------------------------------------------------------------------
# Tier 1/2: METABRIC (`brca_metabric`, strictly Head 2 RFS)
# ---------------------------------------------------------------------------
def load_metabric_cohort(
    repo_root: Optional[Path | str] = None,
    load_omics: bool = False,
    sample_subset: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
) -> CohortData:
    """Load METABRIC clean primary cohort (Stage < 4, RFS_MONTHS > 0, strictly Head 2 RFS).

    Attaches the exact 173-gene `METABRIC_173` targeted DNA sequencing panel mask
    (`assay_masks["dna_assayed_genes"]`) and optionally loads `brca_metabric_mrna`,
    `brca_metabric_mutations`, and `brca_metabric_cna` fetched via cBioPortal REST API.
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    cbio_dir = root / "data/raw/cbioportal"

    pt_rows = json.loads((cbio_dir / "brca_metabric_clin_patient.json").read_text(encoding="utf-8"))
    sm_rows = json.loads((cbio_dir / "brca_metabric_clin_sample.json").read_text(encoding="utf-8"))

    m_pt = pd.DataFrame(pt_rows).pivot(index="patientId", columns="clinicalAttributeId", values="value").reset_index()
    sm_df = pd.DataFrame(sm_rows)
    m_sm = sm_df.pivot(index="sampleId", columns="clinicalAttributeId", values="value").reset_index()
    sm_map = sm_df[["sampleId", "patientId"]].drop_duplicates()

    df = m_sm.merge(sm_map, on="sampleId", how="inner").merge(m_pt, on="patientId", how="inner")

    stage_num = pd.to_numeric(df.get("TUMOR_STAGE"), errors="coerce")
    rfs_m = pd.to_numeric(df.get("RFS_MONTHS"), errors="coerce")
    bad_hist = df.get("CANCER_TYPE_DETAILED", pd.Series("", index=df.index)).astype(str).str.contains(
        "Angiosarcoma|Phyllodes|Benign", case=False, na=False
    )
    clean = df[
        (df["SAMPLE_TYPE"] == "Primary")
        & (~(stage_num == 4))
        & (~bad_hist)
        & (rfs_m > 0)
    ].copy()

    rfs_rec = clean["RFS_STATUS"].astype(str).str.startswith("1")
    other_death = clean.get("VITAL_STATUS", pd.Series("", index=clean.index)).astype(str).str.contains(
        "Died of Other Causes", case=False, na=False
    )
    clean["time_years"] = pd.to_numeric(clean["RFS_MONTHS"], errors="coerce") / 12.0
    clean["event_cr"] = np.where(rfs_rec, 1.0, np.where(other_death, 2.0, 0.0))

    split_map = ManifestLoader(root).get_split_map("METABRIC")
    clean["fold"] = clean["patientId"].astype(str).map(split_map)

    if sample_subset is not None:
        ss = set(sample_subset)
        clean = clean[clean["patientId"].isin(ss) | clean["sampleId"].isin(ss)].copy()

    panel_173: list[str] = []
    if (cbio_dir / "panel_METABRIC_173.json").exists():
        panel_173 = load_metabric_173_panel(repo_root=root)

    omics: dict[str, Any] = {}
    if load_omics:
        kept_sids = set(clean["sampleId"].astype(str))
        mrna_path = cbio_dir / "brca_metabric_mrna.parquet"
        cna_path = cbio_dir / "brca_metabric_cna.parquet"
        mut_path = cbio_dir / "brca_metabric_mutations.tsv.gz"

        if mrna_path.exists():
            import pyarrow.parquet as pq
            avail = set(pq.ParquetFile(mrna_path).schema.names)
            cols = [c for c in sorted(kept_sids) if c in avail]
            if cols:
                mrna_df = pd.read_parquet(mrna_path, columns=cols).astype(np.float32)
                if max_genes is not None:
                    mrna_df = mrna_df.iloc[:max_genes]
                omics["rna"] = mrna_df
        if cna_path.exists():
            import pyarrow.parquet as pq
            avail = set(pq.ParquetFile(cna_path).schema.names)
            cols = [c for c in sorted(kept_sids) if c in avail]
            if cols:
                cna_df = pd.read_parquet(cna_path, columns=cols).astype(np.float32)
                if max_genes is not None:
                    cna_df = cna_df.iloc[:max_genes]
                omics["cna"] = cna_df
        if mut_path.exists():
            mut_df = pd.read_csv(mut_path, sep="\t", low_memory=False)
            mut_df = mut_df[mut_df["Tumor_Sample_Barcode"].astype(str).isin(kept_sids)].copy()
            omics["mutations"] = mut_df.reset_index(drop=True)

    return CohortData(
        name="METABRIC",
        role=SplitRole.TRANSDUCTIVE_SSL_OOF,
        head=HeadName.HEAD2_RFS_PFI,
        treatment_era=TreatmentEra.MIXED_TREATED,
        endpoint="RFS_CR",
        clinical=clean.reset_index(drop=True),
        omics=omics,
        assay_masks={
            "panel_gene_sets": {"METABRIC_173": panel_173},
            "dna_assayed_genes": panel_173,
            "cna_assayed_scope": "WES_SNP6",
        },
        metadata={
            "raw_samples": int(len(df)),
            "clean_primary_stage_lt4_rfs_gt0": int(len(clean)),
            "rfs_events": int((clean["event_cr"] == 1.0).sum()),
            "competing_other_deaths": int((clean["event_cr"] == 2.0).sum()),
            "assigned_head": HeadName.HEAD2_RFS_PFI.value,
            "n_panel_173_genes": len(panel_173),
        },
    )


# ---------------------------------------------------------------------------
# Tier 2: TCGA PanCanAtlas (`-01` primary, M0/non-Stage-IV, Liu Table 3)
# ---------------------------------------------------------------------------
def filter_tcga_liu_table3(
    df: pd.DataFrame,
    endpoint: str = "DFI",
    strict_dfi: bool = False,
    cancer_col: str = "type",
) -> pd.DataFrame:
    """Apply Liu et al. (Cell 2018) Table 3 cancer-type exclusions for DFI or DSS."""
    ep = endpoint.strip().upper()
    if ep == "DFI":
        excl = TCGA_DFI_STRICT_EXCLUDED_CANCERS if strict_dfi else TCGA_DFI_EXCLUDED_CANCERS
    elif ep == "DSS":
        excl = TCGA_DSS_EXCLUDED_CANCERS
    elif ep == "PFI":
        excl = TCGA_EXCLUDED_CANCERS
    else:
        raise ValueError(f"Unsupported TCGA endpoint for Liu Table 3 filter: '{endpoint}'")
    return df[~df[cancer_col].astype(str).isin(excl)].copy()


def load_tcga_ebpp_rna_subset(
    repo_root: Optional[Path | str] = None,
    patient_barcodes: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
    primary_01_only: bool = True,
) -> pd.DataFrame:
    """Streaming loader for TCGA EB++ RNA-seq stripping literal quotes from headers."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    rna_path = root / "data/raw/tcga_pancan/EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv"
    req_pts = set(patient_barcodes) if patient_barcodes is not None else None

    genes: list[str] = []
    rows: list[list[float]] = []

    with rna_path.open("r", encoding="utf-8", errors="replace") as f:
        raw_cols = [c.strip().strip('"') for c in f.readline().rstrip("\r\n").split("\t")]
    sample_cols = raw_cols[1:]
    keep_indices: list[int] = []
    kept_barcodes: list[str] = []
    seen_pts: set[str] = set()
    for idx, barcode in enumerate(sample_cols):
        if primary_01_only and (len(barcode) < 15 or barcode[13:15] != "01"):
            continue
        pt = barcode[:12]
        if req_pts is not None and pt not in req_pts and barcode not in req_pts:
            continue
        if pt in seen_pts:
            continue
        seen_pts.add(pt)
        keep_indices.append(idx)
        kept_barcodes.append(pt)

    if not kept_barcodes:
        return pd.DataFrame(columns=kept_barcodes, dtype=np.float32)

    # Chunked C-engine column-subsetted read: fast AND strictly bounded RAM (< 150 MiB on 1.8 GB file!)
    use_data_cols = [0] + [i + 1 for i in keep_indices]
    chunks_t: list[pd.DataFrame] = []
    n_read = 0
    for chunk in pd.read_csv(
        rna_path,
        sep="\t",
        header=None,
        skiprows=1,
        usecols=use_data_cols,
        chunksize=1000,
        na_values=["", "NA", "NaN"],
        low_memory=False,
    ):
        if max_genes is not None:
            rem = max_genes - n_read
            if rem <= 0:
                break
            chunk = chunk.iloc[:rem]
        chunks_t.append(chunk)
        n_read += len(chunk)
        if max_genes is not None and n_read >= max_genes:
            break
    df_raw = pd.concat(chunks_t, ignore_index=True) if chunks_t else pd.DataFrame()
    if df_raw.empty:
        return pd.DataFrame(columns=kept_barcodes, dtype=np.float32)
    raw_g = df_raw.iloc[:, 0].astype(str).str.strip().str.strip('"').str.split("|", n=1).str[0]
    valid_g = raw_g.ne("") & raw_g.ne("?")
    df_raw = df_raw.loc[valid_g]
    val_df = df_raw.iloc[:, 1:].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    val_df.index = pd.Index(raw_g.loc[valid_g].tolist(), name="Hugo_Symbol")
    val_df.columns = pd.Index(kept_barcodes)
    if val_df.index.has_duplicates:
        val_df = val_df.groupby(level=0, sort=False).mean()
    return val_df


def load_tcga_mc3_mutations(
    repo_root: Optional[Path | str] = None,
    patient_barcodes: Optional[Sequence[str]] = None,
    primary_01_only: bool = True,
) -> pd.DataFrame:
    """Streaming loader for TCGA PanCanAtlas MC3 somatic mutations (`-01` primary only)."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    maf_path = root / "data/raw/tcga_pancan/mc3.v0.2.8.PUBLIC.maf.gz"
    req_pts = {str(b)[:12] for b in patient_barcodes} if patient_barcodes is not None else None
    use_cols = ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode", "HGVSp_Short"]

    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        maf_path,
        sep="\t",
        comment="#",
        usecols=lambda c: c in use_cols,
        chunksize=100_000,
        low_memory=False,
    ):
        bc = chunk["Tumor_Sample_Barcode"].astype(str)
        mask = pd.Series(True, index=chunk.index)
        if primary_01_only:
            mask &= bc.str.len().ge(15) & bc.str.slice(13, 15).eq("01")
        pts = bc.str.slice(0, 12)
        if req_pts is not None:
            mask &= pts.isin(req_pts)
        sub = chunk.loc[mask].copy()
        if len(sub) > 0:
            sub["Tumor_Sample_Barcode"] = pts.loc[mask].values
            chunks.append(sub)

    if not chunks:
        return pd.DataFrame(columns=use_cols)
    return pd.concat(chunks, ignore_index=True)


def _load_hg19_gene_coords(repo_root: Path) -> pd.DataFrame:
    """Load canonical hg19 gene midpoint/span coordinates from UCSC `hg19_ncbiRefSeqCurated.txt.gz`."""
    key = str(repo_root.resolve())
    if key in _HG19_COORDS_CACHE:
        return _HG19_COORDS_CACHE[key]
    coord_path = repo_root / "data/raw/refs/hg19_ncbiRefSeqCurated.txt.gz"
    if not coord_path.exists():
        raise FileNotFoundError(
            f"Missing hg19 gene coordinates file {coord_path} needed for TCGA segment-to-gene CNA."
        )
    pc_genes, _ = load_hgnc_protein_coding(repo_root=repo_root)
    # UCSC refGene columns: 2=chrom, 4=txStart, 5=txEnd, 12=name2 (Hugo_Symbol)
    df = pd.read_csv(
        coord_path,
        sep="\t",
        header=None,
        usecols=[2, 4, 5, 12],
        names=["chrom", "start", "end", "symbol"],
        low_memory=False,
    )
    df["chrom"] = df["chrom"].astype(str).str.replace("^chr", "", regex=True)
    valid_chroms = {str(i) for i in range(1, 23)} | {"X", "Y"}
    df = df[df["chrom"].isin(valid_chroms) & df["symbol"].isin(pc_genes)].copy()
    df["start"] = pd.to_numeric(df["start"], errors="coerce")
    df["end"] = pd.to_numeric(df["end"], errors="coerce")
    df = df.dropna(subset=["start", "end"])
    agg = (
        df.groupby("symbol", sort=False)
        .agg(chrom=("chrom", "first"), start=("start", "min"), end=("end", "max"))
        .reset_index()
    )
    agg["mid"] = 0.5 * (agg["start"] + agg["end"])
    _HG19_COORDS_CACHE[key] = agg
    return agg


def load_tcga_gene_cna(
    repo_root: Optional[Path | str] = None,
    patient_barcodes: Optional[Sequence[str]] = None,
    target_genes: Optional[Sequence[str]] = None,
    primary_01_only: bool = True,
) -> pd.DataFrame:
    """Compute gene-level log2 CNA matrix (`genes x patients`) from TCGA SNP6 whitelisted `.seg`."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    seg_path = root / "data/raw/tcga_pancan/broad.mit.edu_PANCAN_Genome_Wide_SNP_6_whitelisted.seg"
    req_pts = {str(b)[:12] for b in patient_barcodes} if patient_barcodes is not None else None

    coords = _load_hg19_gene_coords(root)
    if target_genes is not None:
        tg = set(target_genes)
        coords = coords[coords["symbol"].isin(tg)].copy()
    coords = coords.sort_values(["chrom", "mid"]).reset_index(drop=True)
    genes = coords["symbol"].tolist()
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    by_chrom_genes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for chrom, grp in coords.groupby("chrom", sort=False):
        g_idx = np.array([gene_to_idx[s] for s in grp["symbol"]], dtype=np.int64)
        g_mid = grp["mid"].to_numpy(dtype=np.float64)
        by_chrom_genes[str(chrom)] = (g_idx, g_mid)

    # Stream segment file filtered strictly to requested primary -01 patients
    seg_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(seg_path, sep="\t", chunksize=200_000, low_memory=False):
        bc = chunk["Sample"].astype(str)
        mask = pd.Series(True, index=chunk.index)
        if primary_01_only:
            mask &= bc.str.len().ge(15) & bc.str.slice(13, 15).eq("01")
        pts = bc.str.slice(0, 12)
        if req_pts is not None:
            mask &= pts.isin(req_pts)
        sub = chunk.loc[mask].copy()
        if len(sub) > 0:
            sub["patient_id"] = pts.loc[mask].values
            seg_chunks.append(sub)

    if not seg_chunks:
        return pd.DataFrame(index=pd.Index(genes, name="Hugo_Symbol"), dtype=np.float32)

    seg_df = pd.concat(seg_chunks, ignore_index=True)
    seg_df["Chromosome"] = seg_df["Chromosome"].astype(str).str.replace("^chr", "", regex=True)
    seg_df["Start"] = pd.to_numeric(seg_df["Start"], errors="coerce")
    seg_df["End"] = pd.to_numeric(seg_df["End"], errors="coerce")
    seg_df["Segment_Mean"] = pd.to_numeric(seg_df["Segment_Mean"], errors="coerce")
    seg_df = seg_df.dropna(subset=["Start", "End", "Segment_Mean"])

    # Keep first primary aliquot barcode per patient deterministically
    first_sample = seg_df.groupby("patient_id")["Sample"].first().to_dict()
    seg_df = seg_df[seg_df["Sample"] == seg_df["patient_id"].map(first_sample)]

    patients = sorted(seg_df["patient_id"].unique().tolist())
    pt_to_col = {p: i for i, p in enumerate(patients)}
    mat = np.full((len(genes), len(patients)), np.nan, dtype=np.float32)

    for (pt, chrom), grp in seg_df.groupby(["patient_id", "Chromosome"], sort=False):
        cinfo = by_chrom_genes.get(str(chrom))
        if cinfo is None:
            continue
        g_idx, g_mid = cinfo
        col_i = pt_to_col[str(pt)]
        starts = grp["Start"].to_numpy(dtype=np.float64)
        ends = grp["End"].to_numpy(dtype=np.float64)
        means = grp["Segment_Mean"].to_numpy(dtype=np.float32)
        # Vectorized interval lookup via searchsorted on sorted gene midpoints
        left = np.searchsorted(g_mid, starts, side="left")
        right = np.searchsorted(g_mid, ends, side="right")
        for l_i, r_i, val in zip(left, right, means):
            if r_i > l_i:
                mat[g_idx[l_i:r_i], col_i] = val

    return pd.DataFrame(mat, index=pd.Index(genes, name="Hugo_Symbol"), columns=patients, dtype=np.float32)


def load_tcga_cohort(
    repo_root: Optional[Path | str] = None,
    endpoint: str = "PFI",
    m0_only: bool = True,
    load_omics: bool = False,
    omics_modalities: Sequence[str] = ("rna", "mutations", "cna"),
    sample_subset: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
    cna_target_genes: Optional[Sequence[str]] = None,
) -> CohortData:
    """Load Tier 2 TCGA PanCanAtlas (`-01` primary, unredacted, non-LAML/PCPG, M0/non-Stage-IV)."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    tcga_dir = root / "data/raw/tcga_pancan"

    # Strip literal surrounding quotes from EB++ RNA header (only line 1 read!)
    with (tcga_dir / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv").open(
        "r", encoding="utf-8", errors="replace"
    ) as f:
        rna_cols = [c.strip().strip('"') for c in f.readline().rstrip("\r\n").split("\t")[1:]]
    primary_01_pts = {c[:12] for c in rna_cols if len(c) >= 15 and c[13:15] == "01"}

    sheets = _read_xlsx_fast(
        tcga_dir / "TCGA-CDR-SupplementalTableS1.xlsx",
        ["TCGA-CDR", "ExtraEndpoints"],
        keep_default_na=True,
    )
    assert isinstance(sheets, dict)
    cdr = sheets["TCGA-CDR"]
    extra = sheets["ExtraEndpoints"]
    cdr = cdr.merge(
        extra[["bcr_patient_barcode", "PFI.cr", "PFI.time.cr", "DFI.cr", "DFI.time.cr", "DSS_cr", "DSS.time.cr"]],
        on="bcr_patient_barcode",
        how="left",
    )

    # Pathologic/clinical M1 gate from clinical_PANCAN_patient_with_followup.tsv
    fu_df = pd.read_csv(
        tcga_dir / "clinical_PANCAN_patient_with_followup.tsv",
        sep="\t",
        usecols=lambda c: c == "bcr_patient_barcode" or c.lower() in ("pathologic_m", "clinical_m"),
        low_memory=False,
        encoding="latin1",
    )
    m_cols = [c for c in fu_df.columns if c.lower() in ("pathologic_m", "clinical_m")]
    m1_pts: set[str] = set()
    if m_cols:
        sub = fu_df.drop_duplicates("bcr_patient_barcode")
        for _, row in sub.iterrows():
            if any(pd.notna(row[c]) and str(row[c]).upper().startswith("M1") for c in m_cols):
                m1_pts.add(str(row["bcr_patient_barcode"]))
    cdr["is_m1_followup"] = cdr["bcr_patient_barcode"].astype(str).isin(m1_pts)

    not_redacted = cdr["Redaction"].fillna("").astype(str) != "Redacted"
    solid_31 = ~cdr["type"].astype(str).isin(TCGA_EXCLUDED_CANCERS)
    in_rna01 = cdr["bcr_patient_barcode"].astype(str).isin(primary_01_pts)

    stage_str = (
        cdr["ajcc_pathologic_tumor_stage"].fillna("").astype(str)
        + " "
        + cdr["clinical_stage"].fillna("").astype(str)
    ).str.upper()
    is_stage4_or_m1 = stage_str.str.contains(r"\bSTAGE\s*IV", regex=True) | cdr["is_m1_followup"]

    filtered = cdr[not_redacted & solid_31 & in_rna01].copy()
    if m0_only:
        filtered = filtered[~is_stage4_or_m1[filtered.index]].copy()

    ep = endpoint.strip().upper()
    if ep == "PFI":
        ev_col, t_col = "PFI.cr", "PFI.time.cr"
    elif ep == "DFI":
        filtered = filter_tcga_liu_table3(filtered, endpoint="DFI", strict_dfi=True)
        ev_col, t_col = "DFI.cr", "DFI.time.cr"
    elif ep == "DSS":
        filtered = filter_tcga_liu_table3(filtered, endpoint="DSS")
        ev_col, t_col = "DSS_cr", "DSS.time.cr"
    else:
        raise ValueError(f"Unsupported TCGA endpoint: '{endpoint}'")

    ev_num = pd.to_numeric(filtered[ev_col], errors="coerce")
    t_num = pd.to_numeric(filtered[t_col], errors="coerce")
    valid = filtered[ev_num.notna() & (t_num > 0)].copy()
    valid["event_cr"] = pd.to_numeric(valid[ev_col], errors="coerce").astype(float)
    valid["time_years"] = pd.to_numeric(valid[t_col], errors="coerce") / 365.25

    split_map = ManifestLoader(root).get_split_map("TCGA")
    valid["fold"] = valid["bcr_patient_barcode"].astype(str).map(split_map)

    if sample_subset is not None:
        ss = set(sample_subset)
        valid = valid[valid["bcr_patient_barcode"].astype(str).isin(ss)].copy()

    omics: dict[str, Any] = {}
    if load_omics:
        pts = valid["bcr_patient_barcode"].astype(str).tolist()
        mod_set = {m.lower() for m in omics_modalities}
        if "rna" in mod_set:
            omics["rna"] = load_tcga_ebpp_rna_subset(
                repo_root=root,
                patient_barcodes=pts,
                max_genes=max_genes,
                primary_01_only=True,
            )
        if "mutations" in mod_set:
            omics["mutations"] = load_tcga_mc3_mutations(
                repo_root=root,
                patient_barcodes=pts,
                primary_01_only=True,
            )
        if "cna" in mod_set:
            omics["cna"] = load_tcga_gene_cna(
                repo_root=root,
                patient_barcodes=pts,
                target_genes=cna_target_genes,
                primary_01_only=True,
            )

    return CohortData(
        name="TCGA",
        role=SplitRole.TRANSDUCTIVE_SSL_OOF,
        head=HeadName.HEAD2_RFS_PFI,
        treatment_era=TreatmentEra.MIXED_TREATED,
        endpoint=f"{ep}.cr",
        clinical=valid.reset_index(drop=True),
        omics=omics,
        metadata={
            "n_rna01_primary_patients": len(primary_01_pts),
            "n_valid_patients": int(len(valid)),
            "n_events": int((valid["event_cr"] == 1.0).sum()),
            "n_competing_deaths": int((valid["event_cr"] == 2.0).sum()),
            "m0_only": m0_only,
            "excluded_cancers": sorted(TCGA_EXCLUDED_CANCERS),
        },
    )


# ---------------------------------------------------------------------------
# Tier 2 Non-Breast Locked External GEO (9 Series + Moffitt Dedup + GSE46691)
# ---------------------------------------------------------------------------
def _parse_nonbreast_geo_endpoints(gse: str, clin: pd.DataFrame, primary_m0_only: bool) -> pd.DataFrame:
    """Standardize `time_years`, `event_cr`, `has_valid_survival`, and cohort strata for Tier 2 GEO."""
    df = clin.copy()
    df["is_primary_m0"] = True

    if gse == "GSE39582":
        if "dataset" in df.columns:
            is_normal = df["dataset"].astype(str).str.lower().str.contains("non tumoral|normal", na=False)
            df.loc[is_normal, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_normal].copy()
        if "tnm.m" in df.columns:
            is_m1 = df["tnm.m"].astype(str).str.upper().str.contains("M1", na=False)
            df.loc[is_m1, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_m1].copy()
        if "tnm.stage" in df.columns:
            is_s4 = df["tnm.stage"].astype(str).str.strip() == "4"
            df.loc[is_s4, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_s4].copy()

        rfs_m = pd.to_numeric(df.get("rfs.delay"), errors="coerce")
        rfs_e = pd.to_numeric(df.get("rfs.event"), errors="coerce")
        os_e = pd.to_numeric(df.get("os.event"), errors="coerce")
        df["time_years"] = rfs_m / 12.0
        df["event_cr"] = np.where(
            rfs_e.isna(),
            np.nan,
            np.where(rfs_e == 1, 1.0, np.where((rfs_e == 0) & (os_e == 1), 2.0, 0.0)),
        )
        raw_ctx = df.get("chemotherapy.adjuvant", pd.Series("NA", index=df.index)).astype(str).str.strip().str.upper()
        df["adj_ctx"] = np.where(raw_ctx.isin(["Y", "YES"]), "Y", np.where(raw_ctx.isin(["N", "NO"]), "N", "NA"))

    elif gse == "GSE31210":
        if "tissue" in df.columns:
            is_norm = df["tissue"].astype(str).str.lower().str.contains("normal", na=False)
            df.loc[is_norm, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_norm].copy()
        exc_col = next((c for c in df.columns if "exclude" in c.lower()), None)
        if exc_col is not None:
            is_exc = df[exc_col].astype(str).str.lower().str.strip() == "exclude"
            df["exclude_incomplete_or_adj"] = is_exc.values
            df.loc[is_exc, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_exc].copy()
        else:
            df["exclude_incomplete_or_adj"] = False

        days = pd.to_numeric(df.get("days before relapse/censor"), errors="coerce")
        rel_str = df.get("relapse", pd.Series("", index=df.index)).astype(str).str.lower().str.strip()
        death_str = df.get("death", pd.Series("", index=df.index)).astype(str).str.lower().str.strip()
        is_rel = rel_str == "relapsed"
        is_not_rel = rel_str == "not relapsed"
        is_dead = death_str == "dead"
        df["time_years"] = days / 365.25
        df["event_cr"] = np.where(
            is_rel,
            1.0,
            np.where(is_not_rel & is_dead, 2.0, np.where(is_not_rel, 0.0, np.nan)),
        )

    elif gse == "GSE50081":
        dfs_yr = pd.to_numeric(df.get("disease-free survival time"), errors="coerce")
        rec_str = df.get("recurrence", pd.Series("", index=df.index)).astype(str).str.upper().str.strip()
        stat_str = df.get("status", pd.Series("", index=df.index)).astype(str).str.lower().str.strip()
        df["time_years"] = dfs_yr
        df["event_cr"] = np.where(
            rec_str == "Y",
            1.0,
            np.where((rec_str == "N") & (stat_str == "dead"), 2.0, np.where(rec_str == "N", 0.0, np.nan)),
        )

    elif gse == "GSE116918":
        met_m = pd.to_numeric(df.get("follow-up time (met, months)"), errors="coerce")
        met_e = pd.to_numeric(df.get("met event (1=yes, 0=no)"), errors="coerce")
        df["time_years"] = met_m / 12.0
        df["event_cr"] = np.where(met_e.isna(), np.nan, np.where(met_e == 1, 1.0, 0.0))
        if "follow-up time (bcr, months)" in df.columns:
            df["bcr_time_years"] = pd.to_numeric(df["follow-up time (bcr, months)"], errors="coerce") / 12.0
        if "bcr event (1=yes, 0=no)" in df.columns:
            df["bcr_event"] = pd.to_numeric(df["bcr event (1=yes, 0=no)"], errors="coerce")

    elif gse == "GSE30219":
        if "pm stage" in df.columns:
            is_m1 = df["pm stage"].astype(str).str.upper().str.contains("M1|NTL", na=False)
            df.loc[is_m1, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_m1].copy()
        if "histology" in df.columns:
            is_ntl = df["histology"].astype(str).str.upper().str.contains("NTL|NORMAL", na=False)
            df.loc[is_ntl, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_ntl].copy()

        dfs_m = pd.to_numeric(df.get("disease free survival in months"), errors="coerce")
        rel_e = pd.to_numeric(df.get("relapse (event=1; no event=0)"), errors="coerce")
        stat_str = df.get("status", pd.Series("", index=df.index)).astype(str).str.upper().str.strip()
        df["time_years"] = dfs_m / 12.0
        df["event_cr"] = np.where(
            rel_e.isna(),
            np.nan,
            np.where(rel_e == 1, 1.0, np.where((rel_e == 0) & (stat_str == "DEAD"), 2.0, 0.0)),
        )

    elif gse == "GSE65858":
        if "tumor_type" in df.columns:
            is_non_prim = df["tumor_type"].astype(str).str.lower().str.strip() != "primary"
            df.loc[is_non_prim, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_non_prim].copy()
        if "distant_metastasis" in df.columns:
            is_m1 = df["distant_metastasis"].astype(str).str.strip() == "1"
            df.loc[is_m1, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_m1].copy()
        if "uicc_stage" in df.columns:
            is_ivc = df["uicc_stage"].astype(str).str.upper().str.strip() == "IVC"
            df.loc[is_ivc, "is_primary_m0"] = False
            if primary_m0_only:
                df = df[~is_ivc].copy()

        pfs_d = pd.to_numeric(df.get("pfs"), errors="coerce")
        pfs_e = df.get("pfs_event", pd.Series("", index=df.index)).astype(str).str.upper().str.strip()
        os_e = df.get("os_event", pd.Series("", index=df.index)).astype(str).str.upper().str.strip()
        df["time_years"] = pfs_d / 365.25
        df["event_cr"] = np.where(
            pfs_e == "TRUE",
            1.0,
            np.where((pfs_e == "FALSE") & (os_e == "TRUE"), 2.0, np.where(pfs_e == "FALSE", 0.0, np.nan)),
        )

    elif gse == "GSE14333":
        # Parse semicolon-delimited fields packed into `location` characteristic
        parsed_rows: list[dict[str, str]] = []
        for raw in df.get("location", pd.Series("", index=df.index)).astype(str):
            rec: dict[str, str] = {}
            for part in raw.split(";"):
                if ":" in part:
                    k, v = part.split(":", 1)
                    rec[k.strip()] = v.strip()
                elif part.strip():
                    rec["Location"] = part.strip()
            parsed_rows.append(rec)
        p_df = pd.DataFrame(parsed_rows, index=df.index)
        for col in ("DukesStage", "Age_Diag", "Gender", "AdjXRT", "AdjCTX"):
            if col in p_df.columns:
                df[col] = p_df[col]
        df["adj_ctx"] = p_df.get("AdjCTX", pd.Series("NA", index=df.index)).astype(str).str.upper().str.strip()
        dfs_m = pd.to_numeric(p_df.get("DFS_Time"), errors="coerce")
        dfs_cens = pd.to_numeric(p_df.get("DFS_Cens"), errors="coerce")
        # Verified Jorissen 2009 polarity: DFS_Cens == 1 is censored (mean 49.1m), 0 is recurrence event (mean 23.9m)!
        df["time_years"] = dfs_m / 12.0
        df["event_cr"] = np.where(dfs_cens.isna(), np.nan, 1.0 - dfs_cens)
        if "DukesStage" in df.columns:
            is_d = df["DukesStage"].astype(str).str.upper().str.strip() == "D"
            df.loc[is_d, "is_primary_m0"] = False

    elif gse == "GSE17536":
        dfs_m = pd.to_numeric(df.get("dfs_time"), errors="coerce")
        ev_col = next((c for c in df.columns if c.startswith("dfs_event")), None)
        os_col = next((c for c in df.columns if c.startswith("overall_event")), None)
        ev_str = df[ev_col].astype(str).str.lower().str.strip() if ev_col else pd.Series("", index=df.index)
        os_str = df[os_col].astype(str).str.lower().str.strip() if os_col else pd.Series("", index=df.index)
        df["time_years"] = dfs_m / 12.0
        df["event_cr"] = np.where(
            ev_str == "recurrence",
            1.0,
            np.where((ev_str == "no recurrence") & (os_str == "death"), 2.0, np.where(ev_str == "no recurrence", 0.0, np.nan)),
        )
        if "ajcc_stage" in df.columns:
            is_s4 = df["ajcc_stage"].astype(str).str.strip() == "4"
            df.loc[is_s4, "is_primary_m0"] = False

    df["has_valid_survival"] = (
        df["is_primary_m0"].astype(bool)
        & pd.to_numeric(df["time_years"], errors="coerce").gt(0)
        & pd.to_numeric(df["event_cr"], errors="coerce").notna()
    )
    return df


def load_nonbreast_geo_cohort(
    gse_id: str,
    repo_root: Optional[Path | str] = None,
    load_omics: bool = False,
    sample_subset: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
    primary_m0_only: bool = True,
    map_probes_to_hgnc: bool = True,
) -> CohortData:
    """Load any of the 9 non-breast locked external GEO cohorts with hygiene filters,
    standardized `time_years`/`event_cr` parsing, and strictly N=1 GPL probe-to-HGNC collapse.

    Explicitly respects `GSE46691`'s CEL/PSR deferred disposition in `dataset_manifest.json`
    (series_matrix expression table is intentionally `(0, 545)`).
    """
    gse = gse_id.strip().upper()
    if gse not in NONBREAST_GEO_SPECS:
        raise ValueError(f"Unsupported non-breast GEO cohort '{gse_id}'. Expected one of {sorted(NONBREAST_GEO_SPECS)}")

    spec = NONBREAST_GEO_SPECS[gse]
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    gz_path = root / "data/raw/tier2_geo" / f"{gse}_series_matrix.txt.gz"

    if gse == "GSE46691":
        disposition = ManifestLoader(root).get_gse46691_disposition()
        if load_omics:
            raise ValueError(
                "GSE46691 series_matrix has shape (0, 545) and is deferred pending "
                "GPL5188 PSR-to-HGNC collapse (see dataset_manifest.json gse46691_expr_shape_audit)."
            )
        meta_df, _, expr_shape = parse_geo_series_matrix(gz_path, load_expr=False)
        if sample_subset is not None:
            meta_df = meta_df[meta_df["gsm"].isin(set(sample_subset))].copy()
        return CohortData(
            name=gse,
            role=SplitRole.STRICT_INDUCTIVE_EXTERNAL,
            head=spec["head"],
            treatment_era=spec["treatment_era"],
            endpoint=spec["endpoint"],
            clinical=meta_df.reset_index(drop=True),
            omics={},
            metadata={
                "cancer_type": spec["cancer_type"],
                "n_samples": int(len(meta_df)),
                "expr_shape": expr_shape,
                "expr_deferred": True,
                "disposition": disposition,
            },
        )

    meta_df, expr_df, expr_shape = parse_geo_series_matrix(
        gz_path,
        load_expr=load_omics,
        max_genes=None if (load_omics and map_probes_to_hgnc) else max_genes,
        sample_subset=sample_subset,
    )
    clin = _parse_nonbreast_geo_endpoints(gse, meta_df, primary_m0_only=primary_m0_only)

    if sample_subset is not None:
        ss = set(sample_subset)
        clin = clin[clin["gsm"].isin(ss)].copy()

    if load_omics and expr_df is not None:
        keep_cols = [c for c in expr_df.columns if c in set(clin["gsm"])]
        expr_df = expr_df[keep_cols]
        if map_probes_to_hgnc:
            gpl_id = GEO_COHORT_TO_GPL[gse]
            pmap = load_gpl_probe_to_hgnc_map(gpl_id, repo_root=root)
            expr_df = collapse_probes_to_hgnc_n1(expr_df, pmap)
            if max_genes is not None:
                expr_df = expr_df.iloc[:max_genes]

    omics = {"rna": expr_df} if (load_omics and expr_df is not None) else {}
    valid_surv = clin[clin["has_valid_survival"]]
    return CohortData(
        name=gse,
        role=SplitRole.STRICT_INDUCTIVE_EXTERNAL,
        head=spec["head"],
        treatment_era=spec["treatment_era"],
        endpoint=spec["endpoint"],
        clinical=clin.reset_index(drop=True),
        omics=omics,
        metadata={
            "cancer_type": spec["cancer_type"],
            "gpl_platform": GEO_COHORT_TO_GPL.get(gse),
            "n_samples": int(len(clin)),
            "n_valid_survival": int(len(valid_surv)),
            "n_events": int((valid_surv["event_cr"] == 1.0).sum()),
            "n_competing_deaths": int((valid_surv["event_cr"] == 2.0).sum()),
            "raw_n": int(len(meta_df)),
            "expr_shape": expr_shape,
            "expr_deferred": False,
        },
    )


def load_moffitt_crc_deduplicated(
    repo_root: Optional[Path | str] = None,
    load_omics: bool = False,
    max_genes: Optional[int] = None,
) -> CohortData:
    """Pool GSE14333 + GSE17536 applying `data/splits/geo_moffitt_dedup.json` drops."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    dedup = ManifestLoader(root).get_moffitt_dedup()
    drop_17536 = set(dedup.get("gse17536_duplicates_to_drop_when_pooling", []))

    c14 = load_nonbreast_geo_cohort("GSE14333", repo_root=root, load_omics=load_omics, max_genes=max_genes)
    c17 = load_nonbreast_geo_cohort("GSE17536", repo_root=root, load_omics=load_omics, max_genes=max_genes)

    df14 = c14.clinical.assign(source_gse="GSE14333")
    df17 = c17.clinical[~c17.clinical["gsm"].isin(drop_17536)].assign(source_gse="GSE17536")
    pooled = pd.concat([df14, df17], ignore_index=True, sort=False)

    omics: dict[str, Any] = {}
    if load_omics and "rna" in c14.omics and "rna" in c17.omics:
        e17 = c17.omics["rna"].drop(columns=[c for c in drop_17536 if c in c17.omics["rna"].columns])
        common = c14.omics["rna"].index.intersection(e17.index)
        omics["rna"] = pd.concat([c14.omics["rna"].loc[common], e17.loc[common]], axis=1)

    return CohortData(
        name="GSE14333+GSE17536",
        role=SplitRole.STRICT_INDUCTIVE_EXTERNAL,
        head=HeadName.HEAD2_RFS_PFI,
        treatment_era=TreatmentEra.MIXED_TREATED,
        endpoint="DFS",
        clinical=pooled,
        omics=omics,
        metadata={
            "n_gse14333": int(len(df14)),
            "n_gse17536_kept": int(len(df17)),
            "n_gse17536_dropped_duplicates": int(len(c17.clinical) - len(df17)),
            "dedup_audit": dedup,
        },
    )


# ---------------------------------------------------------------------------
# Tier 3: MSK-MET (`Zenodo 5801902`, Primary n=15,632 / Marginal 13,085 / Cond 9,580)
# ---------------------------------------------------------------------------
def load_msk_dna_subset(
    repo_root: Optional[Path | str] = None,
    sample_ids: Optional[Sequence[str]] = None,
) -> dict[str, Any]:
    """Bounded low-RAM loader for MSK-MET somatic mutations & discrete CNA for `sample_ids`."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    msk_dir = root / "data/raw/msk_met_2021"
    req = set(sample_ids) if sample_ids is not None else None

    # Stream mutations in chunks
    mut_chunks = []
    use_mut_cols = ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode", "HGVSp_Short"]
    for chunk in pd.read_csv(
        msk_dir / "data_mutations.txt",
        sep="\t",
        comment="#",
        usecols=lambda c: c in use_mut_cols,
        chunksize=50_000,
        low_memory=False,
    ):
        if req is not None:
            chunk = chunk[chunk["Tumor_Sample_Barcode"].isin(req)]
        if len(chunk) > 0:
            mut_chunks.append(chunk)
    mut_df = pd.concat(mut_chunks, ignore_index=True) if mut_chunks else pd.DataFrame(columns=use_mut_cols)

    # Read only requested columns from data_cna.txt
    with (msk_dir / "data_cna.txt").open("r", encoding="utf-8", errors="replace") as f:
        cna_header = f.readline().rstrip("\r\n").split("\t")
    if req is not None:
        use_cna = ["Hugo_Symbol"] + [c for c in cna_header[1:] if c in req]
    else:
        use_cna = cna_header
    cna_df = pd.read_csv(msk_dir / "data_cna.txt", sep="\t", usecols=use_cna, low_memory=False)
    cna_df = cna_df.set_index("Hugo_Symbol")
    cna_df = cna_df.apply(pd.to_numeric, errors="coerce")
    return {"mutations": mut_df, "cna": cna_df}


def load_msk_met_cohort(
    repo_root: Optional[Path | str] = None,
    subset: str = "primary",
    load_omics: bool = False,
    sample_subset: Optional[Sequence[str]] = None,
) -> CohortData:
    """Load Tier 3 MSK-MET (`Zenodo 5801902`, Head 3 isolated, Primary-Only).

    - `subset="primary"` -> all `SAMPLE_TYPE == "Primary"` (`n = 15,632`)
    - `subset="marginal"` -> clean marginal primaries (`n = 13,085`, excluding 2,161
      `UNSPECIFIED`-only & 386 anomalous `FALSE`-with-met-age)
    - `subset="conditional"` -> named-organ metastatic primaries (`n = 9,580`)
    - Drops duplicate `FRACTION_GENOME_ALTERED` column in favor of canonical `FGA`.
    - Handles exact `MSI_TYPE == "Instable"` spelling cleanly.
    - Computes `is_post_surgery_metachronous` (>0.25y) & `is_post_sequencing_metachronous` (>0y).
    - Attaches exact `IMPACT341`/`IMPACT410`/`IMPACT468` assay-coverage gene sets.
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    msk_dir = root / "data/raw/msk_met_2021"

    pt_df = pd.read_csv(msk_dir / "data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    sm_df = pd.read_csv(msk_dir / "data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    df = sm_df.merge(pt_df, on="PATIENT_ID", how="inner")

    # Drop duplicate FGA column per hygiene lock (keep canonical `FGA`)
    if "FRACTION_GENOME_ALTERED" in df.columns and "FGA" in df.columns:
        df = df.drop(columns=["FRACTION_GENOME_ALTERED"])

    prim = df[df["SAMPLE_TYPE"] == "Primary"].copy()

    named_organ_cols = [c for c in prim.columns if c.startswith("DMETS_DX_") and c != "DMETS_DX_UNSPECIFIED"]
    has_named = (prim[named_organ_cols] == "Yes").any(axis=1)
    is_mapped = prim["IS_DIST_MET_MAPPED"].astype(str).str.upper() == "TRUE"
    unspec_only = is_mapped & (~has_named) & (prim["DMETS_DX_UNSPECIFIED"] == "Yes")

    age_met = pd.to_numeric(prim["AGE_AT_EVIDENCE_OF_METS"], errors="coerce")
    age_surg = pd.to_numeric(prim["AGE_AT_SURGERY"], errors="coerce") if "AGE_AT_SURGERY" in prim.columns else pd.Series(np.nan, index=prim.index)
    age_seq_col = next((c for c in ("AGE_AT_SEQUENCING", "AGE_AT_SEQ_REPORT") if c in prim.columns), None)
    age_seq = pd.to_numeric(prim[age_seq_col], errors="coerce") if age_seq_col else pd.Series(np.nan, index=prim.index)

    anomalous_false = (~is_mapped) & age_met.notna()
    marginal_mask = ~(unspec_only | anomalous_false)

    prim["is_anomalous_false"] = anomalous_false.values
    prim["is_unspecified_only"] = unspec_only.values
    prim["is_marginal_clean"] = marginal_mask.values
    prim["is_conditional_named"] = has_named.values
    prim["is_post_surgery_metachronous"] = ((age_met - age_surg) > 0.25).fillna(False).values
    prim["is_post_sequencing_metachronous"] = ((age_met - age_seq) > 0.0).fillna(False).values
    prim["is_msi_instable"] = (prim["MSI_TYPE"].astype(str).str.strip() == "Instable").values

    # Standardized numeric target columns (0/1) for Head 3
    prim["y_p_met"] = is_mapped.astype(int).values
    for organ, col in MSK_MET_ORGAN_COLUMNS.items():
        if col in prim.columns:
            prim[f"y_{organ}"] = (prim[col] == "Yes").astype(int).values

    # Attach 5-fold split assignments from sealed msk_met_splits.json
    split_map = ManifestLoader(root).get_split_map("MSK-MET")
    prim["fold"] = prim["PATIENT_ID"].astype(str).map(split_map)

    counts = {
        "total_patients": int(len(df)),
        "primary_only": int(len(prim)),
        "anomalous_false_excluded": int(anomalous_false.sum()),
        "unspecified_only_excluded": int(unspec_only.sum()),
        "marginal_clean": int(marginal_mask.sum()),
        "conditional_named": int(has_named.sum()),
        "post_surgery_metachronous": int(prim["is_post_surgery_metachronous"].sum()),
        "post_sequencing_metachronous": int(prim["is_post_sequencing_metachronous"].sum()),
        "msi_instable_primary": int(prim["is_msi_instable"].sum()),
        "core_organs": {o: int(prim[f"y_{o}"].sum()) for o in CORE_ORGANS if f"y_{o}" in prim.columns},
        "exploratory_organs": {o: int(prim[f"y_{o}"].sum()) for o in EXPLORATORY_ORGANS if f"y_{o}" in prim.columns},
    }

    sub_key = subset.strip().lower()
    if sub_key == "primary":
        out_df = prim
    elif sub_key == "marginal":
        out_df = prim[prim["is_marginal_clean"]].copy()
    elif sub_key == "conditional":
        out_df = prim[prim["is_conditional_named"]].copy()
    else:
        raise ValueError(f"Unknown MSK-MET subset '{subset}'. Expected 'primary', 'marginal', or 'conditional'.")

    if sample_subset is not None:
        ss = set(sample_subset)
        out_df = out_df[out_df["SAMPLE_ID"].isin(ss) | out_df["PATIENT_ID"].isin(ss)].copy()

    panels = load_impact_panels(repo_root=root)
    omics: dict[str, Any] = {}
    if load_omics:
        omics = load_msk_dna_subset(repo_root=root, sample_ids=out_df["SAMPLE_ID"].tolist())

    return CohortData(
        name="MSK-MET",
        role=SplitRole.HEAD3_ISOLATED,
        head=HeadName.HEAD3_TROPISM,
        treatment_era=TreatmentEra.MIXED_TREATED,
        endpoint="ORGANOTROPISM_6TARGET",
        clinical=out_df.reset_index(drop=True),
        omics=omics,
        assay_masks={
            "panel_gene_sets": panels,
            "sample_panels": dict(zip(out_df["SAMPLE_ID"].astype(str), out_df["GENE_PANEL"].astype(str))),
        },
        metadata={
            "subset": sub_key,
            "counts": counts,
            "top10_strict_loco_lineages": list(TOP10_STRICT_LOCO_LINEAGES),
            "note_gene_panel_banned_from_encoder": True,
        },
    )


# ---------------------------------------------------------------------------
# Tier 4: CPTAC-2 (SSL-Only) & CPTAC-3 (7 Locked External Cohorts)
# ---------------------------------------------------------------------------
def _filter_cptac_omics_matrix(
    df: pd.DataFrame,
    cancer: str,
    sample_subset: Optional[set[str]] = None,
) -> pd.DataFrame:
    """Normalize CPTAC column IDs: hard-drop `*_A`/`*_N` adjacent normals, strip `_T`,
    strip leading `X`, deduplicate tumor aliquots, and hard-exclude quarantined IDs (HB-V2-2).
    """
    keep_raw_cols: list[Any] = []
    norm_names: list[str] = []
    for raw_c in df.columns:
        raw_s = str(raw_c).strip()
        # Hard-drop adjacent normal (_A / _N) columns BEFORE stripping suffixes
        if _CPTAC_NORMAL_SUFFIX_RE.search(raw_s):
            continue
        # Check quarantine on raw ID (catches 604_T, X604_T, CPT000814, TCGA-*)
        if is_quarantined_cptac_id(raw_s):
            continue
        stripped = _CPTAC_TUMOR_SUFFIX_RE.sub("", raw_s)
        norm = normalize_cptac_case_id(stripped)
        if is_quarantined_cptac_id(norm):
            continue
        if sample_subset is not None and norm not in sample_subset:
            continue
        keep_raw_cols.append(raw_c)
        norm_names.append(norm)

    if not keep_raw_cols:
        return pd.DataFrame(index=df.index, columns=[], dtype=np.float32)

    sub = df.loc[:, keep_raw_cols].copy()
    sub.columns = pd.Index(norm_names)
    # Deterministic collapse if duplicate tumor aliquots map to the same normalized case_id
    if sub.columns.has_duplicates:
        sub = sub.apply(pd.to_numeric, errors="coerce")
        sub = sub.T.groupby(level=0, sort=False).mean().T

    # Explicit post-filter assertions: ZERO quarantined IDs and ZERO _A/_N normals survive
    leaked_q = [c for c in sub.columns if is_quarantined_cptac_id(str(c))]
    if leaked_q:
        raise AssertionError(f"Quarantined CPTAC ID(s) leaked into {cancer} omics: {leaked_q}")
    leaked_n = [c for c in sub.columns if _CPTAC_NORMAL_SUFFIX_RE.search(str(c))]
    if leaked_n:
        raise AssertionError(f"Adjacent normal column(s) leaked into {cancer} omics: {leaked_n}")
    return sub


def load_cptac_maf_mutations(
    repo_root: Optional[Path | str] = None,
    case_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Load CPTAC PanCan Union MAF (`_T` stripped, `_A`/`_N` dropped, `604` quarantined)."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    maf_path = (
        root
        / "data/raw/cptac_pancan/zenodo_8394329"
        / "harmonized-all_cancers-somatic_mutation-PanCan_Union_Maf_Broad_WashU_v1.1.maf.gz"
    )
    req_ids = {normalize_cptac_case_id(_CPTAC_TUMOR_SUFFIX_RE.sub("", str(c))) for c in case_ids} if case_ids is not None else None
    keep_cols = ["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode", "Protein_Change", "COHORT"]

    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        maf_path,
        sep="\t",
        comment="#",
        usecols=lambda c: c in keep_cols,
        chunksize=100_000,
        low_memory=False,
    ):
        raw_bc = chunk["Tumor_Sample_Barcode"].astype(str).str.strip()
        is_norm = raw_bc.str.contains(_CPTAC_NORMAL_SUFFIX_RE)
        raw_q = raw_bc.map(is_quarantined_cptac_id)
        stripped = raw_bc.str.replace(_CPTAC_TUMOR_SUFFIX_RE, "", regex=True).map(normalize_cptac_case_id)
        norm_q = stripped.map(is_quarantined_cptac_id)
        mask = (~is_norm) & (~raw_q) & (~norm_q)
        if req_ids is not None:
            mask &= stripped.isin(req_ids)
        sub = chunk.loc[mask].copy()
        if len(sub) > 0:
            sub["Tumor_Sample_Barcode"] = stripped.loc[mask].values
            if "Protein_Change" in sub.columns:
                sub = sub.rename(columns={"Protein_Change": "HGVSp_Short"})
            chunks.append(sub)

    if not chunks:
        return pd.DataFrame(columns=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode", "HGVSp_Short", "COHORT"])
    out = pd.concat(chunks, ignore_index=True)
    if out["Tumor_Sample_Barcode"].map(is_quarantined_cptac_id).any():
        raise AssertionError("Quarantined CPTAC case leaked into MAF mutations!")
    return out


def _map_cptac_index_to_hgnc(df: pd.DataFrame, ens_map: Mapping[str, str]) -> pd.DataFrame:
    """Map Ensembl gene IDs (`ENSG...`) in CPTAC CNV/omics rows to HGNC symbols if present."""
    if df.empty:
        return df
    sample_idx = [str(x).strip() for x in df.index[:10]]
    if not any(s.startswith("ENSG") for s in sample_idx):
        return df
    mapped = [ens_map.get(str(x).strip().split(".", 1)[0], "") for x in df.index]
    keep = [bool(s) for s in mapped]
    if not any(keep):
        return df
    sub = df.loc[keep].copy()
    sub.index = pd.Index([s for s in mapped if s], name="Hugo_Symbol")
    sub = sub.apply(pd.to_numeric, errors="coerce")
    if sub.index.has_duplicates:
        sub = sub.groupby(level=0, sort=False).mean()
    return sub.astype(np.float32)


def load_cptac_cohort(
    phase_or_cancer: str = "cptac3",
    repo_root: Optional[Path | str] = None,
    load_omics: bool = False,
    omics_modalities: Sequence[str] = ("proteomics", "phospho", "rna", "mutations", "cna"),
    sample_subset: Optional[Sequence[str]] = None,
    max_features: Optional[int] = None,
    pdc_study_id: Optional[str] = None,
) -> CohortData:
    """Load Tier 4 CPTAC-2 (BRCA/COAD/OV, SSL-only) or CPTAC-3 (7 locked external cohorts).

    - Rejects blocklisted retrospective CPTAC-TCGA PDC studies (`PDC000111/113/114/115/173/174`).
    - Normalizes synthetic leading `X` prefixes (`X01BR001` -> `01BR001`).
    - HARD-EXCLUDES quarantined CPTAC-2 BRCA case `604` (`604`, `604_T`, `CPT000814`,
      `CPT000814-0004` == `TCGA-A2-A0CM`) and any `^TCGA-` barcodes with an explicit
      post-filter assertion.
    - Reads authoritative LinkedOmicsKB S3 BCM `<C>_survival.txt` & `<C>_meta.txt`.
    """
    if pdc_study_id is not None and is_banned_cptac_pdc_study(pdc_study_id):
        raise ValueError(
            f"Blocklisted retrospective CPTAC-TCGA PDC study '{pdc_study_id}' is hard-excluded."
        )

    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    cp_dir = root / "data/raw/cptac_pancan"
    s3_dir = cp_dir / "s3_bcm"
    z_dir = cp_dir / "zenodo_8394329"

    key = phase_or_cancer.strip().upper()
    if key in ("CPTAC2", "CPTAC-2"):
        cancers = list(CPTAC2_CANCERS)
        role = SplitRole.SSL_ONLY_PERMISSIVE
        cohort_name = "CPTAC-2"
    elif key in ("CPTAC3", "CPTAC-3"):
        cancers = list(CPTAC3_CANCERS)
        role = SplitRole.STRICT_INDUCTIVE_EXTERNAL
        cohort_name = "CPTAC-3"
    elif key in CPTAC2_CANCERS:
        cancers = [key]
        role = SplitRole.SSL_ONLY_PERMISSIVE
        cohort_name = f"CPTAC-2:{key}"
    elif key in CPTAC3_CANCERS:
        cancers = [key]
        role = SplitRole.STRICT_INDUCTIVE_EXTERNAL
        cohort_name = f"CPTAC-3:{key}"
    else:
        raise ValueError(
            f"Unknown CPTAC target '{phase_or_cancer}'. Expected 'cptac2', 'cptac3', "
            f"or one of {CPTAC2_CANCERS + CPTAC3_CANCERS}."
        )

    clin_frames: list[pd.DataFrame] = []
    quarantined_dropped: list[str] = []

    for cancer in cancers:
        sdf = pd.read_csv(s3_dir / f"{cancer}_survival.txt", sep="\t")
        mdf = pd.read_csv(s3_dir / f"{cancer}_meta.txt", sep="\t")
        id_col_s = sdf.columns[0]
        id_col_m = mdf.columns[0]
        sdf = sdf.rename(columns={id_col_s: "case_id"})
        mdf = mdf.rename(columns={id_col_m: "case_id"})
        sdf["case_id"] = sdf["case_id"].astype(str).map(normalize_cptac_case_id)
        mdf["case_id"] = mdf["case_id"].astype(str).map(normalize_cptac_case_id)

        merged = sdf.merge(mdf, on="case_id", how="left", suffixes=("", "_meta"))
        merged["cancer_type"] = cancer
        merged["cptac_phase"] = "CPTAC-2" if cancer in CPTAC2_CANCERS else "CPTAC-3"

        q_mask = merged["case_id"].map(is_quarantined_cptac_id)
        if q_mask.any():
            quarantined_dropped.extend(merged.loc[q_mask, "case_id"].tolist())
        merged = merged[~q_mask].copy()

        # Hard post-filter invariant assertion
        if merged["case_id"].map(is_quarantined_cptac_id).any():
            raise AssertionError(f"Quarantined CPTAC case survived filter in {cancer}!")

        pfs_d = pd.to_numeric(merged["PFS_days"], errors="coerce")
        pfs_e = pd.to_numeric(merged["PFS_event"], errors="coerce")
        os_e = pd.to_numeric(merged["OS_event"], errors="coerce")
        merged["has_valid_pfs"] = (pfs_d > 0) & pfs_e.notna()
        merged["time_years"] = pfs_d / 365.25
        merged["event_cr"] = np.where(
            ~merged["has_valid_pfs"],
            np.nan,
            np.where(pfs_e == 1, 1.0, np.where((pfs_e == 0) & (os_e == 1), 2.0, 0.0)),
        )
        clin_frames.append(merged)

    clin = pd.concat(clin_frames, ignore_index=True, sort=False)
    if sample_subset is not None:
        norm_ss = {normalize_cptac_case_id(s) for s in sample_subset}
        clin = clin[clin["case_id"].isin(norm_ss)].copy()

    omics: dict[str, dict[str, Any]] = {}
    if load_omics:
        ss_set = set(clin["case_id"].tolist())
        mod_set = {m.lower() for m in omics_modalities}
        _, ens_map = load_hgnc_protein_coding(repo_root=root) if "cna" in mod_set else (set(), {})
        maf_all: Optional[pd.DataFrame] = None
        if "mutations" in mod_set:
            maf_all = load_cptac_maf_mutations(repo_root=root, case_ids=sorted(ss_set))

        for cancer in cancers:
            clow = cancer.lower()
            cancer_cases = set(clin.loc[clin["cancer_type"] == cancer, "case_id"].tolist())
            c_omics: dict[str, Any] = {}
            if "proteomics" in mod_set:
                matches = sorted(z_dir.glob(f"bcm-{clow}-proteomics-*Tumor*.txt.gz"))
                if matches:
                    pdf = pd.read_csv(matches[0], sep="\t", index_col=0, nrows=max_features, low_memory=False)
                    c_omics["proteomics"] = _filter_cptac_omics_matrix(pdf, cancer, cancer_cases)
            if "rna" in mod_set:
                matches = sorted(z_dir.glob(f"bcm-{clow}-transcriptomics-*.txt.gz"))
                if matches:
                    rdf = pd.read_csv(matches[0], sep="\t", index_col=0, nrows=max_features, low_memory=False)
                    c_omics["rna"] = _filter_cptac_omics_matrix(rdf, cancer, cancer_cases)
            if "phospho" in mod_set:
                pfile = s3_dir / f"{cancer}_phospho_tumor.txt"
                if pfile.exists():
                    phdf = pd.read_csv(pfile, sep="\t", index_col=0, nrows=max_features, low_memory=False)
                    c_omics["phospho"] = _filter_cptac_omics_matrix(phdf, cancer, cancer_cases)
            if "cna" in mod_set:
                cnv_matches = sorted(z_dir.glob(f"bcm-{clow}-CNV-*.txt.gz")) + sorted(
                    z_dir.glob(f"washu-{clow}-CNV-*.tsv.gz")
                )
                if cnv_matches:
                    cdf = pd.read_csv(cnv_matches[0], sep="\t", index_col=0, nrows=max_features, low_memory=False)
                    cdf = _filter_cptac_omics_matrix(cdf, cancer, cancer_cases)
                    c_omics["cna"] = _map_cptac_index_to_hgnc(cdf, ens_map)
            if "mutations" in mod_set and maf_all is not None:
                c_omics["mutations"] = maf_all[
                    maf_all["Tumor_Sample_Barcode"].isin(cancer_cases)
                ].reset_index(drop=True)
            omics[cancer] = c_omics

    valid_pfs = clin[clin["has_valid_pfs"]]
    return CohortData(
        name=cohort_name,
        role=role,
        head=HeadName.HEAD2_RFS_PFI,
        treatment_era=TreatmentEra.MODERN_TREATED,
        endpoint="PFS_CR",
        clinical=clin.reset_index(drop=True),
        omics=omics,
        metadata={
            "cancers": cancers,
            "n_total": int(len(clin)),
            "n_valid_pfs": int(len(valid_pfs)),
            "n_pfs_events": int((valid_pfs["event_cr"] == 1.0).sum()),
            "n_competing_deaths": int((valid_pfs["event_cr"] == 2.0).sum()),
            "quarantined_cases_dropped": sorted(set(quarantined_dropped)),
            "eval_horizons_years": [1.0, 2.0] if role == SplitRole.STRICT_INDUCTIVE_EXTERNAL else [],
        },
    )


# ---------------------------------------------------------------------------
# Tier 5: MetMap 500 + DepMap 24Q4 + Gygi CCLE Proteomics
# ---------------------------------------------------------------------------
def _load_depmap_matrix_subset(
    csv_path: Path,
    model_ids: Optional[set[str]] = None,
    max_genes: Optional[int] = None,
) -> pd.DataFrame:
    """Fast low-RAM subset loader for wide DepMap 24Q4 CSV matrices (handles blank index header)."""
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        header = [c.strip().strip('"') for c in f.readline().rstrip("\r\n").split(",")]
        feat_cols = header[1 : (1 + max_genes)] if max_genes is not None else header[1:]
        clean_cols = [c.split(" (", 1)[0].strip() for c in feat_cols]
        n_feat = len(feat_cols)

        # Fast line-prefix scan when filtering to a small subset of cell lines (~50x faster!)
        if model_ids is not None:
            row_ids: list[str] = []
            row_vals: list[list[float]] = []
            for line in f:
                comma = line.find(",")
                if comma < 0:
                    continue
                mid = line[:comma].strip().strip('"')
                if mid not in model_ids:
                    continue
                parts = line.rstrip("\r\n").split(",", n_feat + 1)[1 : 1 + n_feat]
                row_ids.append(mid)
                row_vals.append([float(x) if x not in ("", "NA", "NaN") else np.nan for x in parts])
            if not row_ids:
                return pd.DataFrame(columns=clean_cols, dtype=np.float32)
            return pd.DataFrame(row_vals, index=pd.Index(row_ids, name="ModelID"), columns=clean_cols, dtype=np.float32)

    # Full-matrix path using integer column indices (avoids pandas `['']` empty-header ValueError!)
    use_idx = list(range(0, 1 + n_feat))
    df = pd.read_csv(csv_path, usecols=use_idx, low_memory=False)
    id_col_actual = df.columns[0]
    df = df.rename(columns={id_col_actual: "ModelID"})
    df["ModelID"] = df["ModelID"].astype(str)
    df = df.set_index("ModelID")
    df.columns = clean_cols
    return df.astype(np.float32)


def load_gygi_proteomics_subset(
    repo_root: Optional[Path | str] = None,
    ccle_names: Optional[Sequence[str]] = None,
    max_proteins: Optional[int] = None,
) -> pd.DataFrame:
    """Load Gygi CCLE proteomics stripping CSV header quotes and collapsing replicate plexes."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    gpath = root / "data/raw/metmap_depmap/protein_quant_current_normalized.csv.gz"

    with gzip.open(gpath, "rt", encoding="utf-8", errors="replace") as f:
        raw_header = [c.strip().strip('"') for c in f.readline().rstrip("\r\n").split(",")]

    req = set(ccle_names) if ccle_names is not None else None
    plex_cols: list[str] = []
    for col in raw_header:
        if "_TenPx" in col and not col.endswith("_Peptides"):
            line_name = re.sub(r"_TenPx\d+$", "", col)
            if req is None or line_name in req:
                plex_cols.append(col)

    usecols = ["Gene_Symbol"] + plex_cols
    df = pd.read_csv(gpath, usecols=usecols, nrows=max_proteins, low_memory=False)
    df.columns = [c.strip().strip('"') for c in df.columns]
    df = df[df["Gene_Symbol"].notna()].copy()
    df["Gene_Symbol"] = df["Gene_Symbol"].astype(str).str.strip()
    val_df = df.set_index("Gene_Symbol")[plex_cols].apply(pd.to_numeric, errors="coerce")

    # Collapse replicate _TenPx## columns per cell line via mean, then duplicate gene symbols
    col_to_line = {c: re.sub(r"_TenPx\d+$", "", c) for c in val_df.columns}
    val_df = val_df.T.groupby(col_to_line).mean().T
    if val_df.index.has_duplicates:
        val_df = val_df.groupby(level=0, sort=False).mean()
    return val_df.astype(np.float32)


def _map_depmap_variant_info(vinfo: str, likely_lof: Any) -> str:
    """Map DepMap 24Q4 `VariantInfo` / `LikelyLoF` to MAF-compatible `Variant_Classification`."""
    low = str(vinfo).lower()
    if "stop_gained" in low or "nonsense" in low:
        return "Nonsense_Mutation"
    if "frameshift" in low:
        return "Frame_Shift_Del"
    if "splice_donor" in low or "splice_acceptor" in low or "splice_site" in low:
        return "Splice_Site"
    if "start_lost" in low:
        return "Translation_Start_Site"
    if "stop_lost" in low:
        return "Nonstop_Mutation"
    if "missense" in low:
        return "Missense_Mutation"
    if "inframe_deletion" in low:
        return "In_Frame_Del"
    if "inframe_insertion" in low:
        return "In_Frame_Ins"
    if str(likely_lof).strip().lower() in ("true", "1"):
        return "Nonsense_Mutation"
    return "Silent"


def load_depmap_somatic_mutations(
    repo_root: Optional[Path | str] = None,
    model_ids: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Streaming loader for DepMap 24Q4 `OmicsSomaticMutations.csv` mapped to MAF columns."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    mpath = root / "data/staged/depmap_24q4/OmicsSomaticMutations.csv"
    req = set(model_ids) if model_ids is not None else None
    use_cols = ["ModelID", "HugoSymbol", "VariantInfo", "ProteinChange", "LikelyLoF", "Hotspot"]

    chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(mpath, usecols=lambda c: c in use_cols, chunksize=100_000, low_memory=False):
        if req is not None:
            chunk = chunk[chunk["ModelID"].astype(str).isin(req)]
        if len(chunk) > 0:
            chunks.append(chunk)

    if not chunks:
        return pd.DataFrame(columns=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode", "HGVSp_Short", "is_hotspot"])
    raw = pd.concat(chunks, ignore_index=True)
    out = pd.DataFrame(
        {
            "Hugo_Symbol": raw["HugoSymbol"].astype(str).str.strip(),
            "Variant_Classification": [
                _map_depmap_variant_info(v, lof)
                for v, lof in zip(
                    raw.get("VariantInfo", ""),
                    raw.get("LikelyLoF", False),
                )
            ],
            "Tumor_Sample_Barcode": raw["ModelID"].astype(str).str.strip(),
            "HGVSp_Short": raw.get("ProteinChange", pd.Series("", index=raw.index)).fillna("").astype(str),
            "is_hotspot": raw.get("Hotspot", pd.Series(False, index=raw.index)).astype(str).str.lower().isin(["true", "1"]),
        }
    )
    return out


def load_depmap_common_essentials(repo_root: Optional[Path | str] = None) -> list[str]:
    """Load DepMap 24Q4 `CRISPRInferredCommonEssentials.csv` stripping ` (ENTREZ)` suffix."""
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    epath = root / "data/staged/depmap_24q4/CRISPRInferredCommonEssentials.csv"
    df = pd.read_csv(epath)
    col = df.columns[0]
    return sorted({str(x).split(" (", 1)[0].strip() for x in df[col].dropna() if str(x).strip()})


def load_metmap_depmap_cohort(
    repo_root: Optional[Path | str] = None,
    stratum: str = "all",
    load_omics: bool = False,
    sample_subset: Optional[Sequence[str]] = None,
    max_genes: Optional[int] = None,
) -> CohortData:
    """Load Tier 5 MetMap 500 + DepMap 24Q4 + Gygi proteomics (`depmap_id == ModelID`).

    - Strips 402 trailing blank rows & `Unnamed:*` columns from Jin Table 03.
    - Exposes Jin `corrected_site_of_origin == 'primary'` (`n=300`) and
      `primary_met_3category == 'primary'` (`n=264`) alongside DepMap `Model.csv`
      `PrimaryOrMetastasis` and `CRISPRInferredModelGrowthRate.csv`.
    - Supports `stratum` in `{"all", "primary_origin", "pure_primary", "metastasis"}`.
    """
    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    mm_dir = root / "data/raw/metmap_depmap"
    dm_dir = root / "data/staged/depmap_24q4"

    mm500 = pd.read_csv(mm_dir / "MetMap500.csv")
    t03_raw = pd.read_csv(mm_dir / "Supplementary_Table_03_MetMap_cell_line_annotation.csv")
    t03 = t03_raw.dropna(how="all").loc[:, lambda d: ~d.columns.str.startswith("Unnamed")].copy()
    t03 = t03[t03["CCLE_name"].notna()].copy()

    mm_ids = set(mm500["id"].unique())
    t03_mm = t03[t03["CCLE_name"].isin(mm_ids)].copy()
    t03_mm["ModelID"] = t03_mm["depmap_id"].astype(str).str.strip()

    # Pivot MetMap 500 organ targets (All 5, Brain, Lung, Liver, Bone, Kidney) per line
    piv_mean = mm500.pivot(index="id", columns="target", values="mean").add_prefix("metmap_mean_")
    piv_pen = mm500.pivot(index="id", columns="target", values="penetrance").add_prefix("metmap_pen_")
    mm_wide = piv_mean.join(piv_pen).reset_index().rename(columns={"id": "CCLE_name"})

    clin = t03_mm.merge(mm_wide, on="CCLE_name", how="inner")

    # Join DepMap 24Q4 Model.csv & CRISPRInferredModelGrowthRate.csv via depmap_id == ModelID
    mod_df = pd.read_csv(dm_dir / "Model.csv", low_memory=False)
    mod_cols = [c for c in ("ModelID", "OncotreeLineage", "OncotreePrimaryDisease", "PrimaryOrMetastasis", "Sex", "Age") if c in mod_df.columns]
    clin = clin.merge(mod_df[mod_cols], on="ModelID", how="left")

    gr_df = pd.read_csv(dm_dir / "CRISPRInferredModelGrowthRate.csv", low_memory=False)
    gr_id_col = "ModelID" if "ModelID" in gr_df.columns else gr_df.columns[0]
    gr_val_cols = [c for c in gr_df.columns if c != gr_id_col]
    gr_df = gr_df.rename(columns={gr_id_col: "ModelID"})
    gr_df["growth_rate_mean"] = gr_df[gr_val_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    clin = clin.merge(gr_df[["ModelID", "growth_rate_mean"] + gr_val_cols], on="ModelID", how="left")

    # Jin primary-origin strata & DepMap consensus flags
    clin["is_jin_primary_origin"] = clin["corrected_site_of_origin"].astype(str).str.lower() == "primary"
    clin["is_jin_pure_primary"] = clin["primary_met_3category"].astype(str).str.lower() == "primary"
    clin["is_depmap_primary"] = clin["PrimaryOrMetastasis"].astype(str).str.lower() == "primary"
    clin["is_consensus_primary"] = clin["is_jin_primary_origin"] & clin["is_depmap_primary"]

    # Gygi proteomics header presence check (strip literal quotes!)
    with gzip.open(mm_dir / "protein_quant_current_normalized.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        gygi_header = [c.strip().strip('"') for c in f.readline().rstrip("\r\n").split(",")]
    gygi_lines = {re.sub(r"_TenPx\d+$", "", c) for c in gygi_header if "_TenPx" in c and not c.endswith("_Peptides")}
    clin["has_gygi_proteomics"] = clin["CCLE_name"].isin(gygi_lines)

    counts = {
        "n_all_lines": int(len(clin)),
        "n_jin_primary_origin": int(clin["is_jin_primary_origin"].sum()),
        "n_jin_pure_primary": int(clin["is_jin_pure_primary"].sum()),
        "n_depmap_primary": int(clin["is_depmap_primary"].sum()),
        "n_gygi_overlap": int(clin["has_gygi_proteomics"].sum()),
        "n_growth_rate_non_null": int(clin["growth_rate_mean"].notna().sum()),
    }

    st = stratum.strip().lower()
    if st == "all":
        out_df = clin
    elif st == "primary_origin":
        out_df = clin[clin["is_jin_primary_origin"]].copy()
    elif st == "pure_primary":
        out_df = clin[clin["is_jin_pure_primary"]].copy()
    elif st == "metastasis":
        out_df = clin[~clin["is_jin_primary_origin"]].copy()
    else:
        raise ValueError(f"Unknown MetMap stratum '{stratum}'.")

    if sample_subset is not None:
        ss = set(sample_subset)
        out_df = out_df[out_df["ModelID"].isin(ss) | out_df["CCLE_name"].isin(ss)].copy()

    omics: dict[str, Any] = {}
    if load_omics:
        mids = set(out_df["ModelID"].tolist())
        omics["rna"] = _load_depmap_matrix_subset(
            dm_dir / "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
            model_ids=mids,
            max_genes=max_genes,
        )
        omics["cn_log2"] = _load_depmap_matrix_subset(
            dm_dir / "PortalOmicsCNGeneLog2.csv",
            model_ids=mids,
            max_genes=max_genes,
        )
        omics["mutations"] = load_depmap_somatic_mutations(
            repo_root=root,
            model_ids=sorted(mids),
        )
        omics["crispr_chronos"] = _load_depmap_matrix_subset(
            dm_dir / "CRISPRGeneEffect.csv",
            model_ids=mids,
            max_genes=max_genes,
        )
        omics["common_essentials"] = load_depmap_common_essentials(repo_root=root)
        omics["gygi_proteomics"] = load_gygi_proteomics_subset(
            repo_root=root,
            ccle_names=out_df["CCLE_name"].tolist(),
            max_proteins=max_genes,
        )

    return CohortData(
        name="MetMap500",
        role=SplitRole.STRICT_INDUCTIVE_EXTERNAL,
        head=HeadName.HEAD4_METMAP_ZEROSHOT,
        treatment_era=TreatmentEra.PRECLINICAL_IN_VIVO,
        endpoint="METMAP_5ORGAN_POTENTIAL",
        clinical=out_df.reset_index(drop=True),
        omics=omics,
        metadata={
            "stratum": st,
            "counts": counts,
            "kidney_role": "physical_arterial_perfusion_divergence_control",
        },
    )


__all__ = [
    "COHORT_ROLE_MAP",
    "CohortData",
    "DEFAULT_REPO_ROOT",
    "GEO_COHORT_TO_GPL",
    "LOCO_LINEAGE_TO_SSL_COHORTS_EXCLUDED",
    "LOCO_LINEAGE_TO_TCGA_TYPES",
    "ManifestLoader",
    "NONBREAST_GEO_SPECS",
    "SCANB_NA_VALUES",
    "TCGA_DFI_STRICT_EXCLUDED_CANCERS",
    "assert_no_banned_covariates",
    "assert_ssl_boundary",
    "check_cptac_tcga_maf_jaccard",
    "collapse_probes_to_hgnc_n1",
    "compute_file_hashes",
    "filter_tcga_liu_table3",
    "get_cohort_role",
    "get_msk_panel_gene_mask",
    "is_banned_cptac_pdc_study",
    "is_quarantined_cptac_id",
    "load_cptac_cohort",
    "load_cptac_maf_mutations",
    "load_depmap_common_essentials",
    "load_depmap_somatic_mutations",
    "load_gpl_probe_to_hgnc_map",
    "load_gse2034_cohort",
    "load_gse7390_cohort",
    "load_gse25066_cohort",
    "load_gygi_proteomics_subset",
    "load_hgnc_protein_coding",
    "load_impact_panels",
    "load_metabric_173_panel",
    "load_metabric_cohort",
    "load_metmap_depmap_cohort",
    "load_moffitt_crc_deduplicated",
    "load_msk_dna_subset",
    "load_msk_met_cohort",
    "load_nonbreast_geo_cohort",
    "load_scanb_cohort",
    "load_scanb_expression_chunked",
    "load_tcga_cohort",
    "load_tcga_ebpp_rna_subset",
    "load_tcga_gene_cna",
    "load_tcga_mc3_mutations",
    "normalize_cohort_name",
    "normalize_cptac_case_id",
    "parse_geo_series_matrix",
    "validate_zero_leakage_splits",
    "verify_manifest_integrity",
]
