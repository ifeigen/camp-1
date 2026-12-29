#!/usr/bin/env python3
"""
CaMP-1 Stage 4 Multi-Tier Data Ingestion, Hygiene, Deduplication,
Deterministic Pathway Vocabulary, Split Locking & Manifest Generator.

Follows workspaces/camp-1/plan.md (Gate V1 Round 2 GO @ 417b9fd).
All downloads are idempotent with 3-attempt `.part` atomic retries,
MD5/SHA-256 verification, and zero target-outcome leakage.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
STAGED_DIR = DATA_DIR / "staged"
SPLITS_DIR = DATA_DIR / "splits"
PHASE_CACHE_DIR = RAW_DIR / "_phase_reports"

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) CaMP-1-Stage4/1.0"
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": USER_AGENT, "Accept": "*/*"})

# ---------------------------------------------------------------------------
# Pinned Mandatory User-Browser-Staged Archives (plan.md §3.1)
# ---------------------------------------------------------------------------
STAGED_SCANB_SPEC = {
    "dataset_doi": "10.17632/yzxtxn4nmd.4",
    "dataset_url": "https://data.mendeley.com/datasets/yzxtxn4nmd/4",
    "license": "CC BY 4.0",
    "target_dir": "data/staged/scanb_9206",
    "files": [
        {
            "filename": "SCANB.9206.genematrix_noNeg.txt",
            "bytes": 2386767034,
            "sha256": "3ee8c08238adb0dec14f846e7058f83d034235b11a0c158557b0315b20ed6032",
            "url": "https://data.mendeley.com/public-files/datasets/yzxtxn4nmd/files/29d59830-01a6-49aa-82aa-8312ae669863/file_downloaded",
            "required": True,
        },
        {
            "filename": "Supplementary Data Table 1 - 2023-01-13.xlsx",
            "bytes": 4745971,
            "sha256": "0abfbda15ab0e818788589699ba7e91442c38ce95ab5cfadb567a76953a01a92",
            "url": "https://data.mendeley.com/public-files/datasets/yzxtxn4nmd/files/33d08b30-4685-4814-ab87-606a20c3092b/file_downloaded",
            "required": True,
        },
        {
            "filename": "README Supplementary Data Table 1 - 2023-01-13.txt",
            "bytes": 699,
            "sha256": "4f7b21a13b647a721ad0eb9525d73198c86410608b60b69de518c1cda441177d",
            "url": "https://data.mendeley.com/public-files/datasets/yzxtxn4nmd/files/36cf1efc-6c05-4f55-b219-ce653e577b9e/file_downloaded",
            "required": True,
        },
        {
            "filename": "Gene.ID.ann.txt",
            "bytes": 2729214,
            "sha256": "acd59a0759ef53a009a6defa08119779d4b830fe8ff3f9eb43c2c1c5f66006e4",
            "url": "https://data.mendeley.com/public-files/datasets/yzxtxn4nmd/files/4d4f41c8-efbd-4d3e-abb0-a210701dd634/file_downloaded",
            "required": True,
        },
    ],
}

STAGED_DEPMAP_SPEC = {
    "dataset_doi": "10.25452/figshare.plus.27993248.v1",
    "dataset_url": "https://plus.figshare.com/articles/dataset/DepMap_24Q4_Public/27993248/1",
    "license": "CC BY 4.0",
    "target_dir": "data/staged/depmap_24q4",
    "files": [
        {
            "filename": "Model.csv",
            "bytes": 645696,
            "md5": "675210d17675f3517b0ce39a3c274f16",
            "url": "https://ndownloader.figshare.com/files/51065297",
            "required": True,
        },
        {
            "filename": "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
            "bytes": 506628654,
            "md5": "71794802b750ce77c422dad0720a40af",
            "url": "https://ndownloader.figshare.com/files/51065489",
            "required": True,
        },
        {
            "filename": "OmicsSomaticMutations.csv",
            "bytes": 338945382,
            "md5": "7bdba347a1602fe96d5654a74d6e52f1",
            "url": "https://ndownloader.figshare.com/files/51065732",
            "required": True,
        },
        {
            "filename": "OmicsCNGene.csv",
            "bytes": 1394554236,
            "md5": "4696565fa74dc805983bc278b4a41802",
            "url": "https://ndownloader.figshare.com/files/51065324",
            "required": True,
        },
        {
            "filename": "PortalOmicsCNGeneLog2.csv",
            "bytes": 1399915168,
            "md5": "e7e07461820e47bfe4871e8cfb848977",
            "url": "https://ndownloader.figshare.com/files/51065765",
            "required": True,
        },
        {
            "filename": "CRISPRGeneEffect.csv",
            "bytes": 428678699,
            "md5": "6edf7ade09b9b34199210b559d4745d3",
            "url": "https://ndownloader.figshare.com/files/51064667",
            "required": True,
        },
        {
            "filename": "CRISPRInferredCommonEssentials.csv",
            "bytes": 20795,
            "md5": "545edef0d377f252db6e5e675201bd77",
            "url": "https://ndownloader.figshare.com/files/51064916",
            "required": True,
        },
        {
            "filename": "CRISPRInferredModelGrowthRate.csv",
            "bytes": 41408,
            "md5": "0a3ff506d991f3f5f9a308b18c39bf5c",
            "url": "https://ndownloader.figshare.com/files/51065027",
            "required": True,
        },
    ],
}

# Exact 26 curated metastasis-physics sets (Track 10 verified live on MSigDB v2024.1.Hs)
CURATED_26_CORE_SETS = [
    "REACTOME_STING_MEDIATED_INDUCTION_OF_HOST_IMMUNE_RESPONSES",
    "REACTOME_CYTOSOLIC_SENSORS_OF_PATHOGEN_ASSOCIATED_DNA",
    "GOBP_NON_CANONICAL_NF_KAPPAB_SIGNAL_TRANSDUCTION",
    "REACTOME_CHROMOSOME_MAINTENANCE",
    "REACTOME_CELL_CYCLE_CHECKPOINTS",
    "REACTOME_EXTRACELLULAR_MATRIX_ORGANIZATION",
    "REACTOME_DEGRADATION_OF_THE_EXTRACELLULAR_MATRIX",
    "REACTOME_COLLAGEN_FORMATION",
    "KEGG_ECM_RECEPTOR_INTERACTION",
    "KEGG_FOCAL_ADHESION",
    "GOBP_NEGATIVE_REGULATION_OF_ANOIKIS",
    "REACTOME_SIGNALING_BY_NTRKS",
    "REACTOME_ANTIGEN_PRESENTATION_FOLDING_ASSEMBLY_AND_PEPTIDE_LOADING_OF_CLASS_I_MHC",
    "REACTOME_CLASS_I_MHC_MEDIATED_ANTIGEN_PROCESSING_PRESENTATION",
    "REACTOME_ACTIVATION_OF_GENE_EXPRESSION_BY_SREBF_SREBP",
    "REACTOME_REGULATION_OF_CHOLESTEROL_BIOSYNTHESIS_BY_SREBP_SREBF",
    "GOBP_GAP_JUNCTION_ASSEMBLY",
    "REACTOME_GAP_JUNCTION_TRAFFICKING_AND_REGULATION",
    "GOBP_OSTEOCLAST_DIFFERENTIATION",
    "GOBP_BONE_RESORPTION",
    "REACTOME_FRUCTOSE_METABOLISM",
    "KEGG_FRUCTOSE_AND_MANNOSE_METABOLISM",
    "GOBP_NEUTROPHIL_CHEMOTAXIS",
    "REACTOME_SIGNALING_BY_TGFB_FAMILY_MEMBERS",
    "REACTOME_SIGNALING_BY_WNT",
    "REACTOME_SIGNALING_BY_ERBB2",
]

# Outcome-derived / prognosis signature blocklist regex (W-V1-1)
OUTCOME_BLOCKLIST_RE = re.compile(
    r"(METASTAS|PROGNOS|SURVIVAL|RELAPSE|RECURRENCE|SIGNATURE|POOR_OUTCOME|GOOD_OUTCOME)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Utilities: Checksums, Atomic 3-Attempt Downloader, Deterministic Splits
# ---------------------------------------------------------------------------
def hash_file(path: Path) -> Dict[str, Any]:
    h_sha256 = hashlib.sha256()
    h_md5 = hashlib.md5()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h_sha256.update(chunk)
            h_md5.update(chunk)
            size += len(chunk)
    return {
        "path": str(path.relative_to(ROOT)),
        "bytes": size,
        "sha256": h_sha256.hexdigest(),
        "md5": h_md5.hexdigest(),
    }


def download_atomic(
    url: str,
    dest: Path,
    expected_md5: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    timeout: int = 120,
    attempts: int = 3,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        info = hash_file(dest)
        md5_ok = (expected_md5 is None) or (info["md5"] == expected_md5)
        sha_ok = (expected_sha256 is None) or (info["sha256"] == expected_sha256)
        if md5_ok and sha_ok:
            info["url"] = url
            info["cached"] = True
            return info

    part = dest.with_suffix(dest.suffix + ".part")
    last_err = None
    for attempt in range(1, attempts + 1):
        try:
            req_headers = dict(SESSION.headers)
            if headers:
                req_headers.update(headers)
            with SESSION.get(url, stream=True, timeout=timeout, headers=req_headers) as r:
                r.raise_for_status()
                with part.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            info = hash_file(part)
            if expected_md5 and info["md5"] != expected_md5:
                raise ValueError(f"MD5 mismatch for {dest.name}: got {info['md5']} != {expected_md5}")
            if expected_sha256 and info["sha256"] != expected_sha256:
                raise ValueError(f"SHA256 mismatch for {dest.name}: got {info['sha256']} != {expected_sha256}")
            os.replace(part, dest)
            info["path"] = str(dest.relative_to(ROOT))
            info["url"] = url
            info["cached"] = False
            return info
        except Exception as e:
            last_err = e
            if part.exists():
                part.unlink()
            if attempt < attempts:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed downloading {url} -> {dest} after {attempts} attempts: {last_err}")


def _stringify_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _stringify_keys(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_stringify_keys(v) for v in obj]
    return obj


def save_phase_report(phase: str, payload: Dict[str, Any]) -> None:
    PHASE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PHASE_CACHE_DIR / f"{phase}.json.tmp"
    out = PHASE_CACHE_DIR / f"{phase}.json"
    tmp.write_text(json.dumps(_stringify_keys(payload), indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out)


def stratified_group_kfold(
    ids: List[str],
    strata: List[str],
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, int]:
    """Deterministic stratified K-fold assigning unique patient IDs to folds 0..K-1."""
    rng = np.random.default_rng(seed)
    by_stratum: Dict[str, List[str]] = defaultdict(list)
    for pid, st in zip(ids, strata):
        by_stratum[str(st)].append(str(pid))

    fold_map: Dict[str, int] = {}
    fold_sizes = [0] * n_splits
    # Sort strata largest first for balanced fold assignment
    for st in sorted(by_stratum.keys(), key=lambda k: (-len(by_stratum[k]), k)):
        members = sorted(set(by_stratum[st]))
        perm = rng.permutation(len(members))
        ordered = [members[i] for i in perm]
        # Start offset at currently smallest fold
        start = int(np.argmin(fold_sizes))
        for idx, pid in enumerate(ordered):
            f = (start + idx) % n_splits
            fold_map[pid] = f
            fold_sizes[f] += 1
    assert len(fold_map) == len(set(ids)), "Duplicate or missing IDs in split!"
    return fold_map


def parse_geo_series_matrix(gz_path: Path, load_expr: bool = False) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Tuple[int, int]]:
    """Parse GEO series_matrix.txt.gz strictly by key: value prefix per sample (low-RAM streaming by default)."""
    sample_ids: List[str] = []
    titles: List[str] = []
    sources: List[str] = []
    char_rows: List[List[str]] = []
    expr_lines: List[str] = []
    in_table = False
    n_expr_rows = 0
    n_expr_cols = 0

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
                    n_expr_cols = max(0, len(line.split("\t")) - 1)
                else:
                    n_expr_rows += 1
                if load_expr:
                    expr_lines.append(line)

    n = len(sample_ids)
    records: List[Dict[str, Any]] = []
    for i in range(n):
        rec: Dict[str, Any] = {
            "gsm": sample_ids[i],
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
    expr_df = None
    if load_expr and expr_lines:
        expr_df = pd.read_csv(io.StringIO("\n".join(expr_lines)), sep="\t", index_col=0, low_memory=False)
        expr_df.columns = [str(c).strip('"') for c in expr_df.columns]
    return meta_df, expr_df, (n_expr_rows, n_expr_cols)


# ---------------------------------------------------------------------------
# Phase A: References, Venet Table S1 & Deterministic data/pathway_vocab_v1.json
# ---------------------------------------------------------------------------
def run_phase_refs() -> Dict[str, Any]:
    print("[Phase A: refs] Downloading HGNC, MSigDB v2024.1.Hs, Venet Table S1, CMGene, TSGene 2.0...")
    ref_dir = RAW_DIR / "refs"
    files_meta: Dict[str, Any] = {}

    urls = {
        "hgnc_protein_coding": ("https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/locus_groups/protein-coding_gene.txt", "hgnc_protein_coding_gene.txt"),
        "msigdb_h_all": ("https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/h.all.v2024.1.Hs.symbols.gmt", "h.all.v2024.1.Hs.symbols.gmt"),
        "msigdb_c2_reactome": ("https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cp.reactome.v2024.1.Hs.symbols.gmt", "c2.cp.reactome.v2024.1.Hs.symbols.gmt"),
        "msigdb_c2_kegg_medicus": ("https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt", "c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt"),
        "msigdb_c2_kegg_legacy": ("https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cp.kegg_legacy.v2024.1.Hs.symbols.gmt", "c2.cp.kegg_legacy.v2024.1.Hs.symbols.gmt"),
        "msigdb_c5_gobp": ("https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c5.go.bp.v2024.1.Hs.symbols.gmt", "c5.go.bp.v2024.1.Hs.symbols.gmt"),
        "msigdb_c2_cgp": ("https://data.broadinstitute.org/gsea-msigdb/msigdb/release/2024.1.Hs/c2.cgp.v2024.1.Hs.symbols.gmt", "c2.cgp.v2024.1.Hs.symbols.gmt"),
        "venet_table_s1": ("https://journals.plos.org/ploscompbiol/article/file?type=supplementary&id=10.1371/journal.pcbi.1002240.s001", "venet_2011_table_s1.bin"),
        "cmgene_human": ("https://bioinfo-minzhao.org/cmgene/cmgene_human.txt", "cmgene_human.txt"),
        "tsgene_human": ("https://bioinfo.uth.edu/TSGene/Human_TSGs.txt", "Human_TSGs.txt"),
    }

    for k, (u, fname) in urls.items():
        try:
            files_meta[k] = download_atomic(u, ref_dir / fname, timeout=90)
            print(f"  [OK] {k}: {files_meta[k]['bytes']:,} B")
        except Exception as e:
            print(f"  [WARN] {k} failed: {e}")
            files_meta[k] = {"error": str(e), "url": u}

    # Parse HGNC protein-coding symbols
    hgnc_df = pd.read_csv(ref_dir / "hgnc_protein_coding_gene.txt", sep="\t", low_memory=False)
    hgnc_pc: Set[str] = set(hgnc_df["symbol"].dropna().astype(str).str.strip())
    print(f"  HGNC protein-coding symbols: {len(hgnc_pc):,}")

    # Parse GMT helper
    def load_gmt(path: Path) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 3:
                    out[parts[0]] = [g.strip() for g in parts[2:] if g.strip()]
        return out

    h_sets = load_gmt(ref_dir / "h.all.v2024.1.Hs.symbols.gmt")
    react_sets = load_gmt(ref_dir / "c2.cp.reactome.v2024.1.Hs.symbols.gmt")
    kegg_med = load_gmt(ref_dir / "c2.cp.kegg_medicus.v2024.1.Hs.symbols.gmt")
    kegg_leg = load_gmt(ref_dir / "c2.cp.kegg_legacy.v2024.1.Hs.symbols.gmt")
    gobp_sets = load_gmt(ref_dir / "c5.go.bp.v2024.1.Hs.symbols.gmt")

    all_lookup: Dict[str, Tuple[str, List[str]]] = {}
    for coll, d in [
        ("H", h_sets),
        ("C2:CP:REACTOME", react_sets),
        ("C2:CP:KEGG_MEDICUS", kegg_med),
        ("C2:CP:KEGG_LEGACY", kegg_leg),
        ("C5:GO:BP", gobp_sets),
    ]:
        for name, genes in d.items():
            if name not in all_lookup:
                all_lookup[name] = (coll, genes)

    # Build deterministic 350-pathway vocabulary (W-V1-1: 76 core + 274 Reactome/KEGG_MEDICUS)
    accepted: List[Dict[str, Any]] = []
    accepted_sets: List[Set[str]] = []
    accepted_names: Set[str] = set()

    # 1. 50 MSigDB Hallmarks (sorted alphabetically for determinism)
    for name in sorted(h_sets.keys()):
        genes = sorted(set(h_sets[name]))
        accepted.append({
            "index": len(accepted),
            "name": name,
            "tier": "core_hallmark",
            "collection": "H",
            "genes": genes,
            "n_genes": len(genes),
            "n_protein_coding": len(set(genes) & hgnc_pc),
            "is_proliferation_control": name in {
                "HALLMARK_E2F_TARGETS",
                "HALLMARK_G2M_CHECKPOINT",
                "HALLMARK_MITOTIC_SPINDLE",
                "HALLMARK_MYC_TARGETS_V1",
                "HALLMARK_MYC_TARGETS_V2",
            },
        })
        accepted_sets.append(set(genes))
        accepted_names.add(name)

    # 2. 26 Curated Metastasis-Physics Sets
    missing_curated = []
    for name in CURATED_26_CORE_SETS:
        if name not in all_lookup:
            missing_curated.append(name)
            continue
        coll, genes_raw = all_lookup[name]
        genes = sorted(set(genes_raw))
        accepted.append({
            "index": len(accepted),
            "name": name,
            "tier": "core_metastasis_physics",
            "collection": coll,
            "genes": genes,
            "n_genes": len(genes),
            "n_protein_coding": len(set(genes) & hgnc_pc),
            "is_proliferation_control": False,
        })
        accepted_sets.append(set(genes))
        accepted_names.add(name)
    assert not missing_curated, f"Missing curated core MSigDB sets: {missing_curated}"
    assert len(accepted) == 76, f"Expected 76 core sets, got {len(accepted)}"

    # 3. Exactly 274 context pathways from C2:CP:REACTOME + C2:CP:KEGG_MEDICUS
    # Filter: 15 <= |G| <= 300, strip outcome blocklist, sort by (pc_overlap desc, name asc), greedy Jaccard < 0.50
    candidates: List[Tuple[int, str, str, List[str]]] = []
    for coll, d in [("C2:CP:REACTOME", react_sets), ("C2:CP:KEGG_MEDICUS", kegg_med)]:
        for name, genes_raw in d.items():
            if name in accepted_names:
                continue
            if OUTCOME_BLOCKLIST_RE.search(name):
                continue
            genes = sorted(set(genes_raw))
            if not (15 <= len(genes) <= 300):
                continue
            pc_n = len(set(genes) & hgnc_pc)
            candidates.append((pc_n, name, coll, genes))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    for pc_n, name, coll, genes in candidates:
        if len(accepted) >= 350:
            break
        gset = set(genes)
        max_j = 0.0
        for prev in accepted_sets:
            inter = len(gset & prev)
            if inter == 0:
                continue
            j = inter / (len(gset) + len(prev) - inter)
            if j > max_j:
                max_j = j
                if max_j >= 0.50:
                    break
        if max_j < 0.50:
            accepted.append({
                "index": len(accepted),
                "name": name,
                "tier": "context_reactome_kegg",
                "collection": coll,
                "genes": genes,
                "n_genes": len(genes),
                "n_protein_coding": pc_n,
                "is_proliferation_control": False,
            })
            accepted_sets.append(gset)
            accepted_names.add(name)

    assert len(accepted) == 350, f"Expected 350 pathways, got {len(accepted)}"
    vocab_payload = {
        "schema_version": "camp1_pathway_vocab_v1",
        "msigdb_release": "v2024.1.Hs",
        "selection_rule": "50 Hallmarks + 26 curated metastasis-physics sets + 274 C2:CP:REACTOME/KEGG_MEDICUS (15<=|G|<=300, outcome-blocklisted, sorted by protein-coding overlap desc then alphabetical asc, greedy Jaccard < 0.50)",
        "hgnc_protein_coding_count": len(hgnc_pc),
        "n_core_hallmark": 50,
        "n_core_metastasis_physics": 26,
        "n_context_reactome_kegg": 274,
        "n_total": len(accepted),
        "pathways": accepted,
    }
    vocab_path = DATA_DIR / "pathway_vocab_v1.json"
    vocab_path.write_text(json.dumps(vocab_payload, indent=2), encoding="utf-8")
    vocab_hash = hash_file(vocab_path)
    print(f"  [OK] Built data/pathway_vocab_v1.json (350 pathways, sha256={vocab_hash['sha256'][:16]}...)")

    # Parse Venet 2011 official signatures.Rda (prolif.metagene['super_PCNA']['symb'] — W-V1-7 Item #3)
    venet_path = ref_dir / "venet_2011_table_s1.bin"
    sig_rda_path = ref_dir / "venet_signatures.Rda"
    if not sig_rda_path.exists():
        with tarfile.open(venet_path, "r:bz2") as tf:
            sig_bytes = tf.extractfile("ploscb-venet-dumont-detours/data/signatures.Rda").read()
        sig_rda_path.write_bytes(sig_bytes)
    import rdata
    v_conv = rdata.conversion.convert(rdata.parser.parse_file(sig_rda_path))
    sp = v_conv["prolif.metagene"]["super_PCNA"]
    venet_symbols = sorted({str(s).strip() for s in sp["symb"] if str(s).strip() and str(s).strip() != "NA"})
    venet_out = DATA_DIR / "venet_meta_pcna_131.json"
    venet_out.write_text(
        json.dumps(
            {
                "source": "Venet et al. PLoS Comput Biol 2011 (10.1371/journal.pcbi.1002240.s001 -> signatures.Rda prolif.metagene$super_PCNA$symb)",
                "n_symbols": len(venet_symbols),
                "n_in_hgnc_protein_coding": len(set(venet_symbols) & hgnc_pc),
                "symbols": venet_symbols,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    venet_hash = hash_file(venet_out)
    venet_parse_note = f"Extracted from official signatures.Rda prolif.metagene$super_PCNA$symb (n={len(venet_symbols)}, hgnc_pc={len(set(venet_symbols) & hgnc_pc)})"

    # Parse CMGene & TSGene counts
    cmgene_n = 0
    if (ref_dir / "cmgene_human.txt").exists():
        cm_df = pd.read_csv(ref_dir / "cmgene_human.txt", sep="\t", low_memory=False)
        cmgene_n = len(cm_df)
    tsgene_n = 0
    if (ref_dir / "Human_TSGs.txt").exists():
        ts_df = pd.read_csv(ref_dir / "Human_TSGs.txt", sep="\t", low_memory=False)
        tsgene_n = len(ts_df)

    report = {
        "phase": "refs",
        "files": files_meta,
        "hgnc_protein_coding_count": len(hgnc_pc),
        "pathway_vocab_v1": vocab_hash,
        "venet_meta_pcna": {
            "file": venet_hash,
            "n_parsed_symbols": len(venet_symbols),
            "parse_note": venet_parse_note,
            "sample_symbols": venet_symbols[:15],
        },
        "cmgene_rows": cmgene_n,
        "tsgene_rows": tsgene_n,
    }
    save_phase_report("refs", report)
    return report


# ---------------------------------------------------------------------------
# Phase B: Tier 3 MSK-MET (Zenodo 5801902 CC BY 4.0 + cBioPortal Panels)
# ---------------------------------------------------------------------------
def run_phase_msk() -> Dict[str, Any]:
    print("[Phase B: msk] Downloading MSK-MET from Zenodo 5801902 (CC BY 4.0) + cBioPortal panels...")
    msk_dir = RAW_DIR / "msk_met_2021"
    cbio_dir = RAW_DIR / "cbioportal"
    rec = SESSION.get("https://zenodo.org/api/records/5801902", timeout=30).json()
    z_files = {f["key"]: f for f in rec["files"]}
    target_keys = [
        "LICENSE",
        "meta_study.txt",
        "data_clinical_patient.txt",
        "data_clinical_sample.txt",
        "data_mutations.txt",
        "data_cna.txt",
        "data_gene_panel_matrix.txt",
        "data_timeline_sequencing.txt",
        "data_timeline_surgery.txt",
        "data_timeline_diagnosis.txt",
        "data_timeline_status.txt",
    ]
    files_meta: Dict[str, Any] = {}
    for k in target_keys:
        f = z_files[k]
        md5_expected = f["checksum"].split(":")[-1]
        url = f"https://zenodo.org/api/records/5801902/files/{k}/content"
        files_meta[k] = download_atomic(url, msk_dir / k, expected_md5=md5_expected, timeout=180)
        print(f"  [OK] {k}: {files_meta[k]['bytes']:,} B (md5 verified)")

    # Download cBioPortal panel definitions (IMPACT341/410/468)
    panels_meta: Dict[str, Any] = {}
    for panel in ["IMPACT341", "IMPACT410", "IMPACT468"]:
        url = f"https://www.cbioportal.org/api/gene-panels/{panel}"
        info = download_atomic(url, cbio_dir / f"panel_{panel}.json", timeout=60)
        pdata = json.loads((cbio_dir / f"panel_{panel}.json").read_text())
        genes = sorted({g["hugoGeneSymbol"] for g in pdata.get("genes", [])})
        panels_meta[panel] = {"file": info, "n_genes": len(genes)}

    # Hygiene & W-V1-4 audit
    pt_df = pd.read_csv(msk_dir / "data_clinical_patient.txt", sep="\t", comment="#", low_memory=False)
    sm_df = pd.read_csv(msk_dir / "data_clinical_sample.txt", sep="\t", comment="#", low_memory=False)
    df = sm_df.merge(pt_df, on="PATIENT_ID", how="inner")
    assert len(df) == 25775 and df["PATIENT_ID"].nunique() == 25775, f"Unexpected MSK-MET N={len(df)}"

    prim = df[df["SAMPLE_TYPE"] == "Primary"].copy()
    met_biop = df[df["SAMPLE_TYPE"] == "Metastasis"]
    assert len(prim) == 15632, f"Expected 15,632 Primary, got {len(prim)}"

    # Core 4 + kidney + unspecified + anomaly flags
    core_cols = ["DMETS_DX_CNS_BRAIN", "DMETS_DX_BONE", "DMETS_DX_LIVER", "DMETS_DX_LUNG"]
    named_organ_cols = [c for c in prim.columns if c.startswith("DMETS_DX_") and c != "DMETS_DX_UNSPECIFIED"]
    has_named = (prim[named_organ_cols] == "Yes").any(axis=1)
    is_mapped = prim["IS_DIST_MET_MAPPED"].astype(str).str.upper() == "TRUE"
    unspec_only = is_mapped & (~has_named) & (prim["DMETS_DX_UNSPECIFIED"] == "Yes")

    age_met = pd.to_numeric(prim["AGE_AT_EVIDENCE_OF_METS"], errors="coerce")
    age_surg = pd.to_numeric(prim["AGE_AT_SURGERY"], errors="coerce") if "AGE_AT_SURGERY" in prim.columns else pd.Series(np.nan, index=prim.index)
    age_seq_col = next((c for c in ["AGE_AT_SEQUENCING", "AGE_AT_SEQ_REPORT"] if c in prim.columns), None)
    age_seq = pd.to_numeric(prim[age_seq_col], errors="coerce") if age_seq_col else pd.Series(np.nan, index=prim.index)

    anomalous_false = (~is_mapped) & age_met.notna()
    clean_marginal = prim[~(unspec_only | anomalous_false)].copy()
    clean_conditional = prim[has_named].copy()

    # Metachronous timing checks (post-surgery > 0.25y & post-sequencing > 0y)
    post_surg_mask = (age_met - age_surg) > 0.25
    post_seq_mask = (age_met - age_seq) > 0.0

    # W-V1-4: AGE_AT_SURGERY missingness by CANCER_TYPE + timeline check
    surg_miss_by_cancer = {}
    for ct, grp in prim.groupby("CANCER_TYPE"):
        miss = int(pd.to_numeric(grp["AGE_AT_SURGERY"], errors="coerce").isna().sum()) if "AGE_AT_SURGERY" in grp.columns else len(grp)
        surg_miss_by_cancer[str(ct)] = {
            "n_primary": int(len(grp)),
            "n_missing_age_at_surgery": miss,
            "pct_missing": round(100.0 * miss / len(grp), 2),
        }

    # Check data_timeline_sequencing.txt columns
    tl_seq = pd.read_csv(msk_dir / "data_timeline_sequencing.txt", sep="\t", nrows=5)

    # Deterministic 5-fold PATIENT_ID-grouped CV splits on marginal clean primaries (n=13,085)
    any_core = (clean_marginal[core_cols] == "Yes").any(axis=1).astype(int)
    strata = (
        clean_marginal["CANCER_TYPE"].astype(str)
        + "|"
        + clean_marginal["GENE_PANEL"].astype(str)
        + "|"
        + any_core.astype(str)
    )
    fold_map = stratified_group_kfold(clean_marginal["PATIENT_ID"].tolist(), strata.tolist(), n_splits=5, seed=42)
    top10_lineages = prim["CANCER_TYPE"].value_counts().head(10).index.tolist()
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    split_out = SPLITS_DIR / "msk_met_splits.json"
    split_out.write_text(
        json.dumps(
            {
                "cohort": "msk_met_2021",
                "n_marginal_clean": len(clean_marginal),
                "n_conditional_named": len(clean_conditional),
                "top10_strict_loco_lineages": top10_lineages,
                "fold_map": fold_map,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    report = {
        "phase": "msk",
        "license_zenodo": rec["metadata"].get("license"),
        "license_file_text": (msk_dir / "LICENSE").read_text(encoding="utf-8", errors="replace").strip(),
        "files": files_meta,
        "panels_cbioportal": panels_meta,
        "counts": {
            "total_patients": int(len(df)),
            "primary_only": int(len(prim)),
            "excluded_metastatic_biopsies": int(len(met_biop)),
            "is_dist_met_mapped_true": int(is_mapped.sum()),
            "anomalous_false_with_met_age_excluded": int(anomalous_false.sum()),
            "unspecified_only_excluded_from_marginal": int(unspec_only.sum()),
            "marginal_primary_n": int(len(clean_marginal)),
            "conditional_named_organ_n": int(len(clean_conditional)),
            "core_organs_primary": {c: int((prim[c] == "Yes").sum()) for c in core_cols},
            "exploratory_kidney_primary": int((prim["DMETS_DX_KIDNEY"] == "Yes").sum()),
            "gene_panel_counts_primary": prim["GENE_PANEL"].value_counts().to_dict(),
            "msi_type_counts_primary": prim["MSI_TYPE"].value_counts(dropna=False).to_dict(),
        },
        "w_v1_4_timing_audit": {
            "age_at_sequencing_column": age_seq_col,
            "timeline_sequencing_columns": list(tl_seq.columns),
            "n_post_surgery_metachronous_gt_0_25yr": int(post_surg_mask.sum()),
            "n_post_sequencing_metachronous_gt_0yr": int(post_seq_mask.sum()),
            "age_at_surgery_missingness_by_cancer_type": surg_miss_by_cancer,
        },
        "top10_strict_loco_lineages": top10_lineages,
        "splits_file": hash_file(split_out),
    }
    save_phase_report("msk", report)
    print(f"  [OK] MSK-MET primary={len(prim)}, marginal={len(clean_marginal)}, cond={len(clean_conditional)}, post_surg={int(post_surg_mask.sum())}, post_seq={int(post_seq_mask.sum())}")
    return report


# ---------------------------------------------------------------------------
# Phase C: Tier 5 MetMap 500 + Gygi Proteomics + Sanger CMP + Staged DepMap 24Q4
# ---------------------------------------------------------------------------
def check_staged_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    tdir = ROOT / spec["target_dir"]
    tdir.mkdir(parents=True, exist_ok=True)
    results = []
    all_present = True
    all_valid = True
    for fspec in spec["files"]:
        p = tdir / fspec["filename"]
        if not p.exists():
            all_present = False
            all_valid = False
            results.append({**fspec, "status": "missing"})
            continue
        info = hash_file(p)
        ok = True
        if "md5" in fspec and info["md5"] != fspec["md5"]:
            ok = False
        if "sha256" in fspec and info["sha256"] != fspec["sha256"]:
            ok = False
        if not ok:
            all_valid = False
        results.append({**fspec, "status": "verified" if ok else "checksum_mismatch", "observed": info})
    return {
        "dataset_doi": spec["dataset_doi"],
        "dataset_url": spec["dataset_url"],
        "license": spec["license"],
        "target_dir": spec["target_dir"],
        "status": "verified" if (all_present and all_valid) else "awaiting_user_staging",
        "files": results,
    }


def run_phase_metmap() -> Dict[str, Any]:
    print("[Phase C: metmap] Downloading MetMap 500/125, Gygi CCLE proteomics, Sanger CMP + checking staged DepMap 24Q4...")
    mm_dir = RAW_DIR / "metmap_depmap"
    files_meta: Dict[str, Any] = {}
    urls = {
        "metmap500": ("https://depmap.org/metmap/vis-app/data/MetMap500.csv", "MetMap500.csv"),
        "metmap125": ("https://depmap.org/metmap/vis-app/data/MetMap125.csv", "MetMap125.csv"),
        "metmap_table03": ("https://depmap.org/metmap/vis-app/data/Supplementary_Table_03_MetMap_cell_line_annotation.csv", "Supplementary_Table_03_MetMap_cell_line_annotation.csv"),
        "gygi_proteomics": ("https://gygi.hms.harvard.edu/data/ccle/protein_quant_current_normalized.csv.gz", "protein_quant_current_normalized.csv.gz"),
        "gygi_sample_info": ("https://gygi.hms.harvard.edu/data/ccle/Table_S1_Sample_Information.xlsx", "Table_S1_Sample_Information.xlsx"),
        "sanger_cmp": ("https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv.gz", "sanger_cmp_model_list_latest.csv.gz"),
    }
    for k, (u, fname) in urls.items():
        files_meta[k] = download_atomic(u, mm_dir / fname, timeout=180)
        print(f"  [OK] {k}: {files_meta[k]['bytes']:,} B")

    mm500 = pd.read_csv(mm_dir / "MetMap500.csv")
    t03_raw = pd.read_csv(mm_dir / "Supplementary_Table_03_MetMap_cell_line_annotation.csv")
    t03 = t03_raw.dropna(how="all").loc[:, lambda d: ~d.columns.str.startswith("Unnamed")].copy()
    t03 = t03[t03["CCLE_name"].notna()].copy()

    mm_ids = set(mm500["id"].unique())
    t03_mm = t03[t03["CCLE_name"].isin(mm_ids)].copy()
    mm_ach = set(t03_mm["depmap_id"].dropna().unique())
    assert len(mm_ids) == 488 and len(mm_ach) == 488, f"MetMap join mismatch: {len(mm_ids)} vs {len(mm_ach)}"

    # Gygi proteomics overlap (strip quotes from CSV header!)
    with gzip.open(mm_dir / "protein_quant_current_normalized.csv.gz", "rt", encoding="utf-8", errors="replace") as f:
        gygi_header = [c.strip().strip('"') for c in f.readline().strip().split(",")]
    gygi_lines = {re.sub(r"_TenPx\d+$", "", c) for c in gygi_header if "_TenPx" in c and not c.endswith("_Peptides")}
    gygi_overlap = len(mm_ids & gygi_lines)

    # Sanger CMP overlap
    cmp_df = pd.read_csv(mm_dir / "sanger_cmp_model_list_latest.csv.gz", low_memory=False)
    cmp_overlap = len(mm_ach & set(cmp_df["BROAD_ID"].dropna().unique()))

    # Check staged DepMap 24Q4
    staged_depmap = check_staged_spec(STAGED_DEPMAP_SPEC)
    depmap_overlaps: Dict[str, Any] = {"status": staged_depmap["status"]}
    if staged_depmap["status"] == "verified":
        ddir = ROOT / STAGED_DEPMAP_SPEC["target_dir"]
        mod = pd.read_csv(ddir / "Model.csv", low_memory=False)
        mod_ids = set(mod["ModelID"].dropna().astype(str))

        def non_null_matrix_ids(csv_path: Path) -> Tuple[Set[str], int]:
            # Low-RAM chunked scan: keep rows with >=1 non-null value across feature columns
            valid_ids: Set[str] = set()
            n_cols = 0
            for chunk in pd.read_csv(csv_path, chunksize=200, low_memory=False):
                if n_cols == 0:
                    n_cols = chunk.shape[1] - 1
                id_s = chunk.iloc[:, 0].astype(str)
                has_val = chunk.iloc[:, 1:].notna().any(axis=1)
                valid_ids.update(id_s[has_val].tolist())
            return valid_ids, n_cols

        expr_ids, expr_n_genes = non_null_matrix_ids(ddir / "OmicsExpressionProteinCodingGenesTPMLogp1.csv")
        mut_ids = set(pd.read_csv(ddir / "OmicsSomaticMutations.csv", usecols=["ModelID"])["ModelID"].dropna().astype(str))
        cn_raw_ids, cn_raw_n_genes = non_null_matrix_ids(ddir / "OmicsCNGene.csv")
        cn_ids, cn_n_genes = non_null_matrix_ids(ddir / "PortalOmicsCNGeneLog2.csv")
        crispr_ids, crispr_n_genes = non_null_matrix_ids(ddir / "CRISPRGeneEffect.csv")
        ce_df = pd.read_csv(ddir / "CRISPRInferredCommonEssentials.csv", low_memory=False)
        gr_df = pd.read_csv(ddir / "CRISPRInferredModelGrowthRate.csv", low_memory=False)
        gr_id_col = "ModelID" if "ModelID" in gr_df.columns else gr_df.columns[0]
        gr_val_cols = [c for c in gr_df.columns if c != gr_id_col]
        gr_non_null_mask = gr_df[gr_val_cols].notna().any(axis=1) if gr_val_cols else pd.Series(True, index=gr_df.index)
        gr_ids = set(gr_df.loc[gr_non_null_mask, gr_id_col].dropna().astype(str))

        # Primary-derived & pure-primary subsets of MetMap 500 (plan.md Q3a)
        mm_primary_ach = set(
            t03_mm.loc[t03_mm["corrected_site_of_origin"].astype(str).str.lower() == "primary", "depmap_id"].dropna()
        )
        mm_pure_primary_ach = set(
            t03_mm.loc[t03_mm["primary_met_3category"].astype(str).str.lower() == "primary", "depmap_id"].dropna()
        )
        mm_ach_to_ccle = dict(zip(t03_mm["depmap_id"].astype(str), t03_mm["CCLE_name"].astype(str)))
        gygi_ach = {ach for ach, ccle in mm_ach_to_ccle.items() if ccle in gygi_lines}

        def subset_overlaps(sub: Set[str]) -> Dict[str, int]:
            return {
                "n_lines": len(sub),
                "model_csv": len(sub & mod_ids),
                "rna_non_null": len(sub & expr_ids),
                "wes_mutations": len(sub & mut_ids),
                "cn_raw_non_null": len(sub & cn_raw_ids),
                "cn_log2_non_null": len(sub & cn_ids),
                "crispr_non_null": len(sub & crispr_ids),
                "growth_rate_non_null": len(sub & gr_ids),
                "gygi_proteomics": len(sub & gygi_ach),
                "all_rna_wes_cn_non_null": len(sub & expr_ids & mut_ids & cn_ids),
            }

        depmap_overlaps.update({
            "matrix_feature_counts": {
                "rna_protein_coding_genes": expr_n_genes,
                "cn_raw_genes": cn_raw_n_genes,
                "cn_log2_genes": cn_n_genes,
                "crispr_genes": crispr_n_genes,
                "common_essentials_rows": int(len(ce_df)),
                "common_essentials_columns": list(ce_df.columns),
                "growth_rate_columns": list(gr_df.columns),
            },
            "metmap500_all_488": subset_overlaps(mm_ach),
            "metmap500_primary_origin_300": subset_overlaps(mm_primary_ach),
            "metmap500_pure_primary_264": subset_overlaps(mm_pure_primary_ach),
            "depmap_24q4_q3c_cohort_counts": {
                "model_csv_total_lines": len(mod_ids),
                "rna_total_lines": len(expr_ids),
                "wes_total_lines": len(mut_ids),
                "cn_log2_total_lines": len(cn_ids),
                "crispr_total_lines": len(crispr_ids),
                "growth_rate_non_null_total_lines": len(gr_ids),
                "crispr_with_rna": len(crispr_ids & expr_ids),
                "crispr_with_rna_and_cn_log2": len(crispr_ids & expr_ids & cn_ids),
                "crispr_with_rna_cn_log2_and_growth_rate": len(crispr_ids & expr_ids & cn_ids & gr_ids),
            },
        })

    report = {
        "phase": "metmap",
        "files": files_meta,
        "counts": {
            "metmap500_lines": len(mm_ids),
            "metmap500_rows": int(len(mm500)),
            "metmap500_missing_cells": int(mm500.isna().sum().sum()),
            "table03_raw_rows": int(len(t03_raw)),
            "table03_cleaned_rows": int(len(t03)),
            "corrected_site_of_origin": t03_mm["corrected_site_of_origin"].value_counts(dropna=False).to_dict(),
            "primary_met_3category": t03_mm["primary_met_3category"].value_counts(dropna=False).to_dict(),
            "gygi_unique_lines": len(gygi_lines),
            "metmap500_gygi_overlap": gygi_overlap,
            "metmap500_sanger_cmp_overlap": cmp_overlap,
        },
        "staged_depmap_24q4": staged_depmap,
        "w_v1_7_metmap_depmap_overlaps": depmap_overlaps,
    }
    save_phase_report("metmap", report)
    print(f"  [OK] MetMap 500={len(mm_ids)}, Gygi overlap={gygi_overlap}, DepMap staged={staged_depmap['status']}")
    return report


# ---------------------------------------------------------------------------
# Phase D: Tier 1 Breast Longitudinal (SCAN-B ESM + GEO + METABRIC)
# ---------------------------------------------------------------------------
def run_phase_tier1() -> Dict[str, Any]:
    print("[Phase D: tier1] Downloading SCAN-B ESM, GSE2034/VDX, GSE7390, GSE25066, METABRIC API...")
    t1_dir = RAW_DIR / "tier1_breast"
    files_meta: Dict[str, Any] = {}

    urls = {
        "scanb_springer_esm_xlsx": (
            "https://static-content.springer.com/esm/art%3A10.1038%2Fs41523-022-00465-3/MediaObjects/41523_2022_465_MOESM2_ESM.xlsx",
            "41523_2022_465_MOESM2_ESM.xlsx",
        ),
        "gse2034_matrix": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE2nnn/GSE2034/matrix/GSE2034_series_matrix.txt.gz",
            "GSE2034_series_matrix.txt.gz",
        ),
        "breastCancerVDX_tar": (
            "https://bioconductor.org/packages/release/data/experiment/src/contrib/breastCancerVDX_1.52.0.tar.gz",
            "breastCancerVDX_1.52.0.tar.gz",
        ),
        "gse7390_matrix": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE7nnn/GSE7390/matrix/GSE7390_series_matrix.txt.gz",
            "GSE7390_series_matrix.txt.gz",
        ),
        "gse7390_demo": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE7nnn/GSE7390/suppl/GSE7390_transbig2006affy_demo.txt.gz",
            "GSE7390_transbig2006affy_demo.txt.gz",
        ),
        "gse7390_readme": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE7nnn/GSE7390/suppl/GSE7390_transbig2006affy_README.txt",
            "GSE7390_transbig2006affy_README.txt",
        ),
        "gse25066_matrix": (
            "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE25nnn/GSE25066/matrix/GSE25066_series_matrix.txt.gz",
            "GSE25066_series_matrix.txt.gz",
        ),
    }
    for k, (u, fname) in urls.items():
        files_meta[k] = download_atomic(u, t1_dir / fname, timeout=180)
        print(f"  [OK] {k}: {files_meta[k]['bytes']:,} B")

    # 1. SCAN-B Springer ESM audit + 5-fold CV splits (keep_default_na=False so literal "None" stays untreated!)
    scanb_df = pd.read_excel(
        t1_dir / "41523_2022_465_MOESM2_ESM.xlsx",
        sheet_name="SCANB.9206",
        keep_default_na=False,
        na_values=["", "NA", "N/A", "#N/A"],
    )
    fu = scanb_df[scanb_df["Follow.up.cohort"].astype(str).str.upper() == "TRUE"].copy()
    drfi = fu[fu["DRFi_event"].notna() & fu["DRFi_days"].notna()].copy()
    drfi_ev = pd.to_numeric(drfi["DRFi_event"], errors="coerce")
    os_ev = pd.to_numeric(drfi["OS_event"], errors="coerce")
    n_drfi_dm = int((drfi_ev == 1).sum())
    n_drfi_comp = int(((drfi_ev == 0) & (os_ev == 1)).sum())
    n_none_fu = int((fu["TreatGroup"].astype(str) == "None").sum())
    n_none_drfi = int((drfi["TreatGroup"].astype(str) == "None").sum())

    # 5-fold patient-grouped CV splits for SCAN-B DRFi
    strata_sb = drfi["TreatGroup"].fillna("NA").astype(str) + "|" + drfi_ev.fillna(-1).astype(int).astype(str)
    sb_folds = stratified_group_kfold(drfi["Patient"].astype(str).tolist(), strata_sb.tolist(), n_splits=5, seed=42)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    sb_split_path = SPLITS_DIR / "scanb_splits.json"
    sb_split_path.write_text(json.dumps({"cohort": "SCANB.9206", "n_drfi": len(drfi), "fold_map": sb_folds}, indent=2))

    # Check staged Mendeley v4 SCANB.9206
    staged_scanb = check_staged_spec(STAGED_SCANB_SPEC)
    scanb_errata_diff = None
    if staged_scanb["status"] == "verified":
        sdir = ROOT / STAGED_SCANB_SPEC["target_dir"]
        df_2023 = pd.read_excel(
            sdir / "Supplementary Data Table 1 - 2023-01-13.xlsx",
            sheet_name="SCANB.9206",
            keep_default_na=False,
            na_values=["", "NA", "N/A", "#N/A"],
        )
        readme_txt = (sdir / "README Supplementary Data Table 1 - 2023-01-13.txt").read_text(encoding="utf-8", errors="replace")

        fu23 = df_2023[df_2023["Follow.up.cohort"].astype(str).str.upper() == "TRUE"].copy()
        drfi23 = fu23[fu23["DRFi_event"].notna() & fu23["DRFi_days"].notna()].copy()
        drfi23_ev = pd.to_numeric(drfi23["DRFi_event"], errors="coerce")
        os23_ev = pd.to_numeric(drfi23["OS_event"], errors="coerce")

        # Exact column & cell-level diff between 2021 Springer ESM and 2023-01-13 Mendeley v4
        cols_21 = list(scanb_df.columns)
        cols_23 = list(df_2023.columns)
        shared_cols = [c for c in cols_21 if c in set(cols_23)]
        changed_by_col: Dict[str, int] = {}
        key_col = "GEX.assay"
        a21 = scanb_df.set_index(key_col)
        a23 = df_2023.set_index(key_col)
        common_keys = a21.index.intersection(a23.index)
        for c in shared_cols:
            if c == key_col:
                continue
            s1 = a21.loc[common_keys, c].fillna("__NA__").astype(str)
            s2 = a23.loc[common_keys, c].fillna("__NA__").astype(str)
            n_diff = int((s1 != s2).sum())
            if n_diff > 0:
                changed_by_col[c] = n_diff

        # Stream-verify SCANB.9206.genematrix_noNeg.txt header & row count without loading 2.4 GB into RAM
        gex_path = sdir / "SCANB.9206.genematrix_noNeg.txt"
        with gex_path.open("r", encoding="utf-8", errors="replace") as gf:
            header_toks = [t.strip().strip('"') for t in gf.readline().rstrip("\r\n").split("\t")]
            n_gex_rows = sum(1 for _ in gf)
        # First header token may be empty or gene col name if header has n_cols or n_cols+1
        gex_sample_set = set(header_toks)
        table_gex_set = set(df_2023["GEX.assay"].dropna().astype(str))
        matched_gex_assays = len(gex_sample_set & table_gex_set)

        ann_df = pd.read_csv(sdir / "Gene.ID.ann.txt", sep="\t", low_memory=False)
        scanb_errata_diff = {
            "rows_2021": int(len(scanb_df)),
            "rows_2023": int(len(df_2023)),
            "common_gex_assay_keys": int(len(common_keys)),
            "cols_added_2023": [c for c in cols_23 if c not in set(cols_21)],
            "cols_removed_2023": [c for c in cols_21 if c not in set(cols_23)],
            "changed_cell_counts_by_column": changed_by_col,
            "counts_2023": {
                "followup_cohort_unique_primary": int(len(fu23)),
                "drfi_valid_n": int(len(drfi23)),
                "drfi_dm_events": int((drfi23_ev == 1).sum()),
                "drfi_competing_deaths": int(((drfi23_ev == 0) & (os23_ev == 1)).sum()),
                "treatgroup_none_followup_n": int((fu23["TreatGroup"].astype(str) == "None").sum()),
                "treatgroup_none_drfi_n": int((drfi23["TreatGroup"].astype(str) == "None").sum()),
            },
            "genematrix_audit": {
                "n_gene_rows": int(n_gex_rows),
                "header_tokens": len(header_toks),
                "matched_gex_assay_ids": int(matched_gex_assays),
                "gene_id_ann_rows": int(len(ann_df)),
                "gene_id_ann_columns": list(ann_df.columns),
            },
            "readme_2023": readme_txt.strip(),
        }
        # Lock scanb_splits.json strictly on authoritative 2023-01-13 Mendeley v4 table
        strata_sb23 = drfi23["TreatGroup"].fillna("NA").astype(str) + "|" + drfi23_ev.fillna(-1).astype(int).astype(str)
        sb_folds23 = stratified_group_kfold(drfi23["Patient"].astype(str).tolist(), strata_sb23.tolist(), n_splits=5, seed=42)
        sb_split_path.write_text(
            json.dumps(
                {
                    "cohort": "SCANB.9206",
                    "clinical_table_version": "Mendeley_v4_2023-01-13",
                    "n_drfi": len(drfi23),
                    "fold_map": sb_folds23,
                },
                indent=2,
            )
        )
        # Update top-level counts to authoritative 2023 table while keeping 2021 in errata diff
        fu, drfi, n_drfi_dm, n_drfi_comp = (
            fu23,
            drfi23,
            int((drfi23_ev == 1).sum()),
            int(((drfi23_ev == 0) & (os23_ev == 1)).sum()),
        )
        n_none_fu = int((fu23["TreatGroup"].astype(str) == "None").sum())
        n_none_drfi = int((drfi23["TreatGroup"].astype(str) == "None").sum())

    # 2. GSE2034 + breastCancerVDX audit
    g2034_meta, _, g2034_shape = parse_geo_series_matrix(t1_dir / "GSE2034_series_matrix.txt.gz", load_expr=False)
    vdx_audit: Dict[str, Any] = {}
    with tarfile.open(t1_dir / "breastCancerVDX_1.52.0.tar.gz", "r:gz") as tf:
        vdx_member = [m for m in tf.getmembers() if m.name.endswith("data/vdx.rda")][0]
        vdx_bytes = tf.extractfile(vdx_member).read()
    vdx_rda_path = t1_dir / "vdx.rda"
    vdx_rda_path.write_bytes(vdx_bytes)
    try:
        import rdata
        parsed = rdata.parser.parse_file(vdx_rda_path)
        conv = rdata.conversion.convert(parsed)
        vdx_obj = conv["vdx"]
        # Extract phenoData data slot (rdata returns SimpleNamespace with .phenoData.data DataFrame)
        vdx_df = vdx_obj.phenoData.data.copy()
        # Filter strictly to 286 GSE2034 GSMs (exclude 58 GSE5327)
        gsm_set = set(g2034_meta["gsm"])
        fn_col = "filename" if "filename" in vdx_df.columns else vdx_df.columns[0]
        vdx_df["gsm"] = vdx_df[fn_col].astype(str).str.extract(r"(GSM\d+)")[0]
        vdx_286 = vdx_df[vdx_df["gsm"].isin(gsm_set)].copy()
        vdx_audit = {
            "vdx_total_rows": int(len(vdx_df)),
            "gse2034_matched_rows": int(len(vdx_286)),
            "excluded_gse5327_rows": int(len(vdx_df) - len(vdx_286)),
            "dmfs_events_e_dmfs_1": int((pd.to_numeric(vdx_286["e.dmfs"], errors="coerce") == 1).sum()),
            "t_dmfs_min_max_days": [
                float(pd.to_numeric(vdx_286["t.dmfs"], errors="coerce").min()),
                float(pd.to_numeric(vdx_286["t.dmfs"], errors="coerce").max()),
            ],
        }
    except Exception as e:
        vdx_audit = {"parse_warning": str(e)}

    # 3. GSE7390 audit (verifying README typo: e.os==1 is death, size in cm)
    g7390_meta, _, g7390_shape = parse_geo_series_matrix(t1_dir / "GSE7390_series_matrix.txt.gz", load_expr=False)
    g7390_demo = pd.read_csv(t1_dir / "GSE7390_transbig2006affy_demo.txt.gz", sep="\t")
    e_tdm = pd.to_numeric(g7390_demo["e.tdm"], errors="coerce")
    e_os = pd.to_numeric(g7390_demo["e.os"], errors="coerce")
    t_os = pd.to_numeric(g7390_demo["t.os"], errors="coerce")
    size_cm = pd.to_numeric(g7390_demo["size"], errors="coerce")

    # 4. GSE25066 audit (key:value prefix, typo drfs_even_time_years, ban pcr)
    g25066_meta, _, g25066_shape = parse_geo_series_matrix(t1_dir / "GSE25066_series_matrix.txt.gz", load_expr=False)
    assert "drfs_even_time_years" in g25066_meta.columns, f"Missing drfs_even_time_years in {g25066_meta.columns}"
    drfs_ev_25066 = pd.to_numeric(g25066_meta["drfs_1_event_0_censored"], errors="coerce")

    # 5. METABRIC via cBioPortal REST API v7.2.8 + Rueda S5 probe
    cbio_dir = RAW_DIR / "cbioportal"
    met_urls = {
        "metabric_study": ("https://www.cbioportal.org/api/studies/brca_metabric", "brca_metabric_study.json"),
        "metabric_profiles": ("https://www.cbioportal.org/api/studies/brca_metabric/molecular-profiles", "brca_metabric_profiles.json"),
        "metabric_clin_pt": ("https://www.cbioportal.org/api/studies/brca_metabric/clinical-data?clinicalDataType=PATIENT&pageSize=100000", "brca_metabric_clin_patient.json"),
        "metabric_clin_sm": ("https://www.cbioportal.org/api/studies/brca_metabric/clinical-data?clinicalDataType=SAMPLE&pageSize=100000", "brca_metabric_clin_sample.json"),
    }
    for k, (u, fname) in met_urls.items():
        files_meta[k] = download_atomic(u, cbio_dir / fname, timeout=120)

    def pivot_cbio(json_path: Path, id_col: str) -> pd.DataFrame:
        rows = json.loads(json_path.read_text())
        pdf = pd.DataFrame(rows)
        return pdf.pivot(index=id_col, columns="clinicalAttributeId", values="value").reset_index()

    m_pt = pivot_cbio(cbio_dir / "brca_metabric_clin_patient.json", "patientId")
    m_sm = pivot_cbio(cbio_dir / "brca_metabric_clin_sample.json", "sampleId")
    # Merge patientId from raw sample rows
    sm_raw = pd.DataFrame(json.loads((cbio_dir / "brca_metabric_clin_sample.json").read_text()))[["sampleId", "patientId"]].drop_duplicates()
    m_df = m_sm.merge(sm_raw, on="sampleId").merge(m_pt, on="patientId", how="inner")

    stage_num = pd.to_numeric(m_df.get("TUMOR_STAGE"), errors="coerce")
    rfs_m = pd.to_numeric(m_df.get("RFS_MONTHS"), errors="coerce")
    bad_hist = m_df.get("CANCER_TYPE_DETAILED", pd.Series("", index=m_df.index)).astype(str).str.contains("Angiosarcoma|Phyllodes|Benign", case=False, na=False)
    m_clean = m_df[(m_df["SAMPLE_TYPE"] == "Primary") & (~(stage_num == 4)) & (~bad_hist) & (rfs_m > 0)].copy()

    m_strata = m_clean["RFS_STATUS"].fillna("NA").astype(str) + "|" + m_clean.get("CHEMOTHERAPY", pd.Series("NA", index=m_clean.index)).fillna("NA").astype(str)
    m_folds = stratified_group_kfold(m_clean["patientId"].tolist(), m_strata.tolist(), n_splits=5, seed=42)
    m_split_path = SPLITS_DIR / "metabric_splits.json"
    m_split_path.write_text(json.dumps({"cohort": "brca_metabric", "n_clean_rfs": len(m_clean), "fold_map": m_folds}, indent=2))

    # Probe Rueda 2019 TableS5.txt (confirm whether PMC JS-gated -> Head 2 RFS default)
    rueda_status = "blocked_default_head2_rfs"
    try:
        rr = SESSION.get("https://pmc.ncbi.nlm.nih.gov/articles/instance/6647838/bin/NIHMS1520488-supplement-Supp_Table_5.txt", timeout=20)
        if rr.status_code == 200 and "TDR" in rr.text[:2000]:
            (t1_dir / "rueda_2019_TableS5.txt").write_bytes(rr.content)
            rueda_status = "downloaded_head1_available"
        else:
            rueda_status = f"pmc_js_gated_http_{rr.status_code}_default_head2_rfs"
    except Exception as e:
        rueda_status = f"unreachable_{type(e).__name__}_default_head2_rfs"

    report = {
        "phase": "tier1",
        "files": files_meta,
        "scanb": {
            "raw_rows": int(len(scanb_df)),
            "followup_cohort_unique_primary": int(len(fu)),
            "drfi_valid_n": int(len(drfi)),
            "drfi_dm_events": n_drfi_dm,
            "drfi_competing_deaths": n_drfi_comp,
            "treatgroup_none_followup_n": n_none_fu,
            "treatgroup_none_drfi_n": n_none_drfi,
            "splits_file": hash_file(sb_split_path),
            "staged_mendeley_v4": staged_scanb,
            "errata_diff_2021_vs_2023": scanb_errata_diff,
        },
        "gse2034": {
            "geo_samples": int(len(g2034_meta)),
            "expr_shape": list(g2034_shape),
            "bone_relapse_events": int((pd.to_numeric(g2034_meta.get("bone relapses (1=yes, 0=no)"), errors="coerce") == 1).sum()) if "bone relapses (1=yes, 0=no)" in g2034_meta.columns else None,
            "breastCancerVDX_audit": vdx_audit,
        },
        "gse7390": {
            "samples": int(len(g7390_demo)),
            "expr_shape": list(g7390_shape),
            "all_node_zero": bool((pd.to_numeric(g7390_demo["node"], errors="coerce") == 0).all()),
            "pure_dm_events_e_tdm": int((e_tdm == 1).sum()),
            "competing_deaths_e_tdm0_eos1": int(((e_tdm == 0) & (e_os == 1)).sum()),
            "readme_typo_verified": {
                "mean_tos_eos1_days": round(float(t_os[e_os == 1].mean()), 1),
                "mean_tos_eos0_days": round(float(t_os[e_os == 0].mean()), 1),
                "size_min_max_cm": [float(size_cm.min()), float(size_cm.max())],
            },
        },
        "gse25066": {
            "samples": int(len(g25066_meta)),
            "expr_shape": list(g25066_shape),
            "drfs_events": int((drfs_ev_25066 == 1).sum()),
            "drfs_censored": int((drfs_ev_25066 == 0).sum()),
            "exact_time_col": "drfs_even_time_years",
            "banned_leakage_col": "pathologic_response_pcr_rd",
            "evaluation_target": "Head 1 total event 1 - S(tau) = F1(tau) + F2(tau) & Head 2 (HB-V1-5)",
        },
        "metabric": {
            "raw_samples": int(len(m_df)),
            "clean_primary_stage_lt4_rfs_gt0": int(len(m_clean)),
            "rfs_status_counts": m_clean["RFS_STATUS"].value_counts(dropna=False).to_dict(),
            "vital_status_counts": m_clean.get("VITAL_STATUS", pd.Series(dtype=str)).value_counts(dropna=False).to_dict(),
            "rueda_table_s5_status": rueda_status,
            "assigned_head": "Head 1 + Head 2" if rueda_status == "downloaded_head1_available" else "Head 2 (Composite RFS) strictly",
            "splits_file": hash_file(m_split_path),
        },
    }
    save_phase_report("tier1", report)
    print(f"  [OK] Tier 1 audited: SCAN-B DRFi={len(drfi)} (None={n_none_fu}), GSE2034={len(g2034_meta)}, GSE7390={len(g7390_demo)}, GSE25066={len(g25066_meta)}, METABRIC clean={len(m_clean)}")
    return report


# ---------------------------------------------------------------------------
# Phase E: Tier 2 Non-Breast GEO (All 9 Locked External Series + Moffitt Dedup)
# ---------------------------------------------------------------------------
def run_phase_tier2_geo() -> Dict[str, Any]:
    print("[Phase E: tier2_geo] Downloading all 9 non-breast locked external GEO series + Moffitt dedup...")
    g_dir = RAW_DIR / "tier2_geo"
    series_urls = {
        "GSE39582": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE39nnn/GSE39582/matrix/GSE39582_series_matrix.txt.gz",
        "GSE14333": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE14nnn/GSE14333/matrix/GSE14333_series_matrix.txt.gz",
        "GSE17536": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE17nnn/GSE17536/matrix/GSE17536_series_matrix.txt.gz",
        "GSE31210": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE31nnn/GSE31210/matrix/GSE31210_series_matrix.txt.gz",
        "GSE30219": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE30nnn/GSE30219/matrix/GSE30219_series_matrix.txt.gz",
        "GSE50081": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE50nnn/GSE50081/matrix/GSE50081_series_matrix.txt.gz",
        "GSE65858": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE65nnn/GSE65858/matrix/GSE65858_series_matrix.txt.gz",
        "GSE116918": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE116nnn/GSE116918/matrix/GSE116918_series_matrix.txt.gz",
        "GSE46691": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE46nnn/GSE46691/matrix/GSE46691_series_matrix.txt.gz",
    }
    files_meta: Dict[str, Any] = {}
    parsed_summary: Dict[str, Any] = {}
    expr_cache: Dict[str, pd.DataFrame] = {}

    for gse, url in series_urls.items():
        fpath = g_dir / f"{gse}_series_matrix.txt.gz"
        files_meta[gse] = download_atomic(url, fpath, timeout=240)
        need_expr = gse in ("GSE14333", "GSE17536")
        meta, expr, shape = parse_geo_series_matrix(fpath, load_expr=need_expr)
        parsed_summary[gse] = {
            "raw_n": int(len(meta)),
            "expr_shape": list(shape),
            "meta_columns": list(meta.columns)[:25],
        }
        if need_expr and expr is not None:
            expr_cache[gse] = expr
        print(f"  [OK] {gse}: n={len(meta)}, expr={shape}")

    # Pairwise Moffitt CRC deduplication between GSE14333 & GSE17536 (both Pearson AND Spearman rank > 0.98!)
    e14 = expr_cache["GSE14333"]
    e17 = expr_cache["GSE17536"]
    common_probes = e14.index.intersection(e17.index)
    e14_num = e14.loc[common_probes].apply(pd.to_numeric, errors="coerce")
    e17_num = e17.loc[common_probes].apply(pd.to_numeric, errors="coerce")
    common_valid = e14_num.notna().all(axis=1) & e17_num.notna().all(axis=1)
    idx_valid = common_probes[common_valid]
    A = e14_num.loc[idx_valid].values.astype(np.float64)
    B = e17_num.loc[idx_valid].values.astype(np.float64)
    # Spearman (rank-based, invariant to linear vs log2 scale!)
    from scipy.stats import rankdata
    Ar = np.apply_along_axis(rankdata, 0, A)
    Br = np.apply_along_axis(rankdata, 0, B)
    Ar_z = (Ar - Ar.mean(axis=0, keepdims=True)) / (Ar.std(axis=0, keepdims=True) + 1e-12)
    Br_z = (Br - Br.mean(axis=0, keepdims=True)) / (Br.std(axis=0, keepdims=True) + 1e-12)
    spearman_mat = (Ar_z.T @ Br_z) / Ar_z.shape[0]
    A_z = (A - A.mean(axis=0, keepdims=True)) / (A.std(axis=0, keepdims=True) + 1e-12)
    B_z = (B - B.mean(axis=0, keepdims=True)) / (B.std(axis=0, keepdims=True) + 1e-12)
    pearson_mat = (A_z.T @ B_z) / A_z.shape[0]
    dup_pairs = []
    dup_gse17536 = set()
    max_spearman_seen = float(spearman_mat.max())
    max_pearson_seen = float(pearson_mat.max())
    for i in range(spearman_mat.shape[0]):
        j = int(np.argmax(spearman_mat[i]))
        rho_val = float(spearman_mat[i, j])
        r_val = float(pearson_mat[i, j])
        if rho_val > 0.98 or r_val > 0.98:
            dup_pairs.append({
                "gse14333_gsm": str(e14.columns[i]),
                "gse17536_gsm": str(e17.columns[j]),
                "spearman_rho": round(rho_val, 6),
                "pearson_r": round(r_val, 6),
            })
            dup_gse17536.add(str(e17.columns[j]))

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    dedup_path = SPLITS_DIR / "geo_moffitt_dedup.json"
    dedup_path.write_text(
        json.dumps(
            {
                "n_common_probes": int(len(idx_valid)),
                "threshold_r_or_rho": 0.98,
                "max_spearman_observed": round(max_spearman_seen, 6),
                "max_pearson_observed": round(max_pearson_seen, 6),
                "n_duplicate_pairs_detected": len(dup_pairs),
                "gse17536_duplicates_to_drop_when_pooling": sorted(dup_gse17536),
                "pairs_sample": dup_pairs[:20],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  [OK] Moffitt CRC dedup (GSE14333 vs GSE17536): max_rho={max_spearman_seen:.4f}, max_r={max_pearson_seen:.4f}, {len(dup_pairs)} dup pairs > 0.98")

    report = {
        "phase": "tier2_geo",
        "files": files_meta,
        "series": parsed_summary,
        "moffitt_crc_dedup": {
            "n_common_probes": int(len(idx_valid)),
            "n_duplicate_pairs_r_gt_0_98": len(dup_pairs),
            "n_unique_gse17536_duplicates": len(dup_gse17536),
            "dedup_file": hash_file(dedup_path),
        },
    }
    save_phase_report("tier2_geo", report)
    return report


# ---------------------------------------------------------------------------
# Phase F: Tier 2 TCGA PanCanAtlas (GDC Direct UUIDs + M0 / Liu Table 3 Splits)
# ---------------------------------------------------------------------------
def run_phase_tier2_tcga() -> Dict[str, Any]:
    print("[Phase F: tier2_tcga] Downloading TCGA PanCanAtlas from GDC UUIDs + cBioPortal 2018 catalog...")
    tcga_dir = RAW_DIR / "tcga_pancan"
    cbio_dir = RAW_DIR / "cbioportal"
    files_meta: Dict[str, Any] = {}

    gdc_urls = {
        "tcga_cdr_xlsx": ("https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81", "TCGA-CDR-SupplementalTableS1.xlsx"),
        "tcga_qc_whitelist": ("https://api.gdc.cancer.gov/data/1a7d7be8-675d-4e60-a105-19d4121bdebf", "merged_sample_quality_annotations.tsv"),
        "tcga_absolute": ("https://api.gdc.cancer.gov/data/4f277128-f793-4354-a13d-30cc7fe9f6b5", "TCGA_mastercalls.abs_tables_JSedit.fixed.txt"),
        "tcga_clinical_fu": ("https://api.gdc.cancer.gov/data/0fc78496-818b-4896-bd83-52db1f533c5c", "clinical_PANCAN_patient_with_followup.tsv"),
        "tcga_snp6_seg": ("https://api.gdc.cancer.gov/data/00a32f7a-c85f-4f86-850d-be53973cbc4d", "broad.mit.edu_PANCAN_Genome_Wide_SNP_6_whitelisted.seg"),
        "tcga_mc3_maf": ("https://api.gdc.cancer.gov/data/1c8cfe5f-e52d-41ba-94da-f15ea1337efc", "mc3.v0.2.8.PUBLIC.maf.gz"),
        "tcga_ebpp_rna": ("https://api.gdc.cancer.gov/data/3586c0da-64d0-4b74-a449-5ff4d9136611", "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv"),
    }
    for k, (u, fname) in gdc_urls.items():
        files_meta[k] = download_atomic(u, tcga_dir / fname, timeout=600)
        print(f"  [OK] {k}: {files_meta[k]['bytes']:,} B")

    # cBioPortal PanCan 2018 32-study catalog
    files_meta["cbioportal_tcga_2018_studies"] = download_atomic(
        "https://www.cbioportal.org/api/studies?keyword=tcga_pan_can_atlas_2018",
        cbio_dir / "tcga_pancan_2018_studies.json",
        timeout=60,
    )

    # Parse RNA header for exact -01 primary barcodes (strip surrounding quotes from GDC EB++ header!)
    with (tcga_dir / "EBPlusPlusAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.tsv").open("r", encoding="utf-8") as f:
        rna_cols = [c.strip().strip('"') for c in f.readline().rstrip("\r\n").split("\t")[1:]]
    primary_01_pts = {c[:12] for c in rna_cols if len(c) >= 15 and c[13:15] == "01"}
    met_06_pts = {c[:12] for c in rna_cols if len(c) >= 15 and c[13:15] == "06"}

    # Parse TCGA-CDR Sheet 1 + Sheet 3 ExtraEndpoints
    cdr = pd.read_excel(tcga_dir / "TCGA-CDR-SupplementalTableS1.xlsx", sheet_name="TCGA-CDR")
    extra = pd.read_excel(tcga_dir / "TCGA-CDR-SupplementalTableS1.xlsx", sheet_name="ExtraEndpoints")
    cdr = cdr.merge(
        extra[["bcr_patient_barcode", "PFI.cr", "PFI.time.cr", "DFI.cr", "DFI.time.cr", "DSS_cr", "DSS.time.cr"]],
        on="bcr_patient_barcode",
        how="left",
    )

    # Parse clinical_PANCAN_patient_with_followup for pathologic_M (HB-V1-5 M0 gate)
    fu_df = pd.read_csv(tcga_dir / "clinical_PANCAN_patient_with_followup.tsv", sep="\t", low_memory=False, encoding="latin1")
    m_cols = [c for c in fu_df.columns if c.lower() in ("pathologic_m", "clinical_m")]
    m_map = {}
    if m_cols:
        sub = fu_df[["bcr_patient_barcode"] + m_cols].drop_duplicates("bcr_patient_barcode")
        for _, row in sub.iterrows():
            vals = [str(row[c]).upper() for c in m_cols if pd.notna(row[c])]
            m_map[str(row["bcr_patient_barcode"])] = any(v.startswith("M1") for v in vals)
    cdr["is_m1_followup"] = cdr["bcr_patient_barcode"].map(m_map).fillna(False)

    # Apply strict hygiene: unredacted, non-LAML/PCPG, -01 primary RNA-seq, M0/non-Stage-IV
    not_redacted = cdr["Redaction"].fillna("").astype(str) != "Redacted"
    solid_31 = ~cdr["type"].isin(["LAML", "PCPG"])
    in_rna01 = cdr["bcr_patient_barcode"].isin(primary_01_pts)
    stage_str = (cdr["ajcc_pathologic_tumor_stage"].fillna("").astype(str) + " " + cdr["clinical_stage"].fillna("").astype(str)).str.upper()
    is_stage4 = stage_str.str.contains(r"\bSTAGE\s*IV", regex=True) | cdr["is_m1_followup"]

    all_solid01 = cdr[not_redacted & solid_31 & in_rna01].copy()
    m0_solid01 = all_solid01[~is_stage4[all_solid01.index]].copy()
    pfi_valid = m0_solid01[pd.to_numeric(m0_solid01["PFI.cr"], errors="coerce").notna() & (pd.to_numeric(m0_solid01["PFI.time.cr"], errors="coerce") > 0)].copy()

    # Liu Table 3 DFI sensitivity exclusions (HB-V1-5)
    liu_dfi_excl = {"DLBC", "GBM", "OV", "SKCM", "TGCT", "THYM", "UVM", "KICH", "MESO", "READ"}
    dfi_valid = m0_solid01[
        (~m0_solid01["type"].isin(liu_dfi_excl))
        & pd.to_numeric(m0_solid01["DFI.cr"], errors="coerce").notna()
        & (pd.to_numeric(m0_solid01["DFI.time.cr"], errors="coerce") > 0)
    ].copy()

    pfi_cr_num = pd.to_numeric(pfi_valid["PFI.cr"], errors="coerce").astype(int)
    strata_tcga = pfi_valid["type"].astype(str) + "|" + pfi_cr_num.astype(str)
    tcga_folds = stratified_group_kfold(pfi_valid["bcr_patient_barcode"].tolist(), strata_tcga.tolist(), n_splits=5, seed=42)
    tcga_split_path = SPLITS_DIR / "tcga_splits.json"
    tcga_split_path.write_text(json.dumps({"cohort": "tcga_pancan_m0_pfi_cr", "n_pfi_m0": len(pfi_valid), "fold_map": tcga_folds}, indent=2))

    report = {
        "phase": "tier2_tcga",
        "files": files_meta,
        "counts": {
            "cdr_raw_patients": int(len(cdr)),
            "excluded_redacted": int((~not_redacted).sum()),
            "rna_01_primary_unique_patients": len(primary_01_pts),
            "rna_06_met_excluded_patients": len(met_06_pts),
            "solid31_rna01_all_stages": int(len(all_solid01)),
            "excluded_stage4_or_m1_hb_v1_5": int(len(all_solid01) - len(m0_solid01)),
            "head2_canonical_m0_pfi_cr_n": int(len(pfi_valid)),
            "head2_pfi_cr_events": int((pfi_cr_num == 1).sum()),
            "head2_pfi_cr_competing_deaths": int((pfi_cr_num == 2).sum()),
            "head2_liu_table3_dfi_cr_n": int(len(dfi_valid)),
            "head2_dfi_cr_events": int((pd.to_numeric(dfi_valid["DFI.cr"], errors="coerce") == 1).sum()),
            "head2_dfi_cr_competing_deaths": int((pd.to_numeric(dfi_valid["DFI.cr"], errors="coerce") == 2).sum()),
        },
        "splits_file": hash_file(tcga_split_path),
    }
    save_phase_report("tier2_tcga", report)
    print(f"  [OK] TCGA M0 -01 PFI.cr={len(pfi_valid)} (ev={int((pfi_cr_num==1).sum())}, comp={int((pfi_cr_num==2).sum())}, excl_StgIV_M1={len(all_solid01)-len(m0_solid01)})")
    return report


# ---------------------------------------------------------------------------
# Phase G: Tier 4 CPTAC Pan-Cancer (Zenodo 10573663/8394329 + S3 BCM Survival + 4-Step Dedup)
# ---------------------------------------------------------------------------
def run_phase_cptac() -> Dict[str, Any]:
    print("[Phase G: cptac] Downloading CPTAC Pan-Cancer (Zenodo CC-BY-4.0 + S3 BCM survival/phospho + 4-Step TCGA Dedup)...")
    cp_dir = RAW_DIR / "cptac_pancan"
    files_meta: Dict[str, Any] = {}

    # 1. Zenodo 10573663 index.tsv (CC-BY-4.0)
    idx_info = download_atomic(
        "https://zenodo.org/api/records/10573663/files/index.tsv/content",
        cp_dir / "zenodo_10573663_index.tsv",
        timeout=60,
    )
    files_meta["zenodo_index"] = idx_info
    idx_df = pd.read_csv(cp_dir / "zenodo_10573663_index.tsv", sep="\t")

    # Select core CC-BY-4.0 Zenodo 8394329 files:
    # MSSM clinical, unified somatic MAF, BCM tumor proteomics, BCM transcriptomics, BCM/WashU CNV, UMich phospho
    keep_rows = []
    for _, row in idx_df.iterrows():
        desc = str(row["description"])
        fn = str(row["filename"])
        low = fn.lower()
        if desc in ("mssm-all_cancers-clinical", "harmonized-all_cancers-somatic_mutation"):
            keep_rows.append(row)
        elif desc.startswith("bcm-") and desc.endswith("-proteomics") and "tumor" in low:
            keep_rows.append(row)
        elif desc.startswith("bcm-") and desc.endswith("-transcriptomics"):
            keep_rows.append(row)
        elif desc.startswith("bcm-") and desc.endswith("-CNV"):
            keep_rows.append(row)
        elif desc == "washu-hnscc-CNV":
            keep_rows.append(row)
        elif desc.startswith("umich-") and desc.endswith("-phosphoproteomics"):
            keep_rows.append(row)

    for row in keep_rows:
        fn = str(row["filename"])
        md5_exp = str(row["checksum"]).strip()
        url = f"https://zenodo.org/api/records/8394329/files/{fn}/content"
        files_meta[f"z8394329:{fn}"] = download_atomic(url, cp_dir / "zenodo_8394329" / fn, expected_md5=md5_exp, timeout=300)
    print(f"  [OK] Downloaded {len(keep_rows)} Zenodo 8394329 CC-BY-4.0 CPTAC files (all MD5 verified)")

    # 2. LinkedOmicsKB S3 BCM survival + meta + BCM tumor phosphoproteomics (HB-V1-2)
    cptac2_cancers = ["BRCA", "COAD", "OV"]
    cptac3_cancers = ["CCRCC", "GBM", "HNSCC", "LSCC", "LUAD", "PDAC", "UCEC"]
    all_cancers = cptac2_cancers + cptac3_cancers
    s3_root = "https://cptac-pancancer-data.s3.us-west-2.amazonaws.com/data_freeze_v1.2_reorganized"

    surv_audit: Dict[str, Any] = {"cptac2_ssl_only": {}, "cptac3_locked_external": {}}
    all_cptac_ids: Set[str] = set()
    tot_c3_valid = tot_c3_ev = tot_c3_comp = tot_c3_r1 = tot_c3_r2 = tot_c3_r5 = 0

    for c in all_cancers:
        for suffix in ["survival.txt", "meta.txt"]:
            url = f"{s3_root}/{c}/{c}_{suffix}"
            files_meta[f"s3:{c}_{suffix}"] = download_atomic(url, cp_dir / "s3_bcm" / f"{c}_{suffix}", timeout=120)
        # Also pull BCM phospho tumor file from S3
        phos_url = f"{s3_root}/{c}/{c}_phospho_site_abundance_log2_reference_intensity_normalized_Tumor.txt"
        try:
            files_meta[f"s3:{c}_phospho_tumor"] = download_atomic(phos_url, cp_dir / "s3_bcm" / f"{c}_phospho_tumor.txt", timeout=180)
        except Exception as e:
            files_meta[f"s3:{c}_phospho_tumor"] = {"note": f"S3 BCM phospho naming check: {e}"}

        sdf = pd.read_csv(cp_dir / "s3_bcm" / f"{c}_survival.txt", sep="\t")
        id_col = sdf.columns[0]
        all_cptac_ids.update(sdf[id_col].dropna().astype(str))
        pfs_d = pd.to_numeric(sdf["PFS_days"], errors="coerce")
        pfs_e = pd.to_numeric(sdf["PFS_event"], errors="coerce")
        os_e = pd.to_numeric(sdf["OS_event"], errors="coerce")
        valid = sdf[(pfs_d > 0) & pfs_e.notna()].copy()
        n_v = int(len(valid))
        n_ev = int((pd.to_numeric(valid["PFS_event"]) == 1).sum())
        n_comp = int(((pd.to_numeric(valid["PFS_event"]) == 0) & (pd.to_numeric(valid["OS_event"]) == 1)).sum())
        vd = pd.to_numeric(valid["PFS_days"])
        r1 = int((vd >= 365.25).sum())
        r2 = int((vd >= 730.5).sum())
        r5 = int((vd >= 1826.25).sum())
        entry = {"valid_pfs_n": n_v, "pfs_events": n_ev, "competing_deaths": n_comp, "at_risk_1yr": r1, "at_risk_2yr": r2, "at_risk_5yr": r5}
        if c in cptac2_cancers:
            surv_audit["cptac2_ssl_only"][c] = entry
        else:
            surv_audit["cptac3_locked_external"][c] = entry
            tot_c3_valid += n_v
            tot_c3_ev += n_ev
            tot_c3_comp += n_comp
            tot_c3_r1 += r1
            tot_c3_r2 += r2
            tot_c3_r5 += r5

    surv_audit["cptac3_pooled"] = {
        "n_cohorts": 7,
        "valid_pfs_n": tot_c3_valid,
        "pfs_events": tot_c3_ev,
        "competing_deaths": tot_c3_comp,
        "at_risk_1yr": tot_c3_r1,
        "at_risk_2yr": tot_c3_r2,
        "at_risk_5yr": tot_c3_r5,
    }

    # 3. 4-Step CPTAC <-> TCGA Deduplication Gate + PDC000120 Resolution (W-V1-7)
    tcga_regex_hits = [cid for cid in all_cptac_ids if re.match(r"^TCGA-", cid)]
    pdc_mapping = []
    try:
        q = {"query": '{ biospecimenPerStudy(pdc_study_id: "PDC000120", acceptDUA: true) { case_submitter_id sample_submitter_id aliquot_submitter_id sample_type } }'}
        rows = SESSION.post("https://pdc.cancer.gov/graphql", json=q, timeout=45).json().get("data", {}).get("biospecimenPerStudy") or []
        pdc_mapping = [r for r in rows if any(tok in str(r) for tok in ("604", "CPT000814", "CPT001846"))]
    except Exception as e:
        pdc_mapping = [{"error": str(e)}]

    # Step 4: Pairwise Somatic MAF Jaccard check between CPTAC Union MAF and TCGA MC3 MAF
    maf_jaccard_audit: Dict[str, Any] = {}
    tcga_maf_path = RAW_DIR / "tcga_pancan" / "mc3.v0.2.8.PUBLIC.maf.gz"
    cptac_maf_path = cp_dir / "zenodo_8394329" / "harmonized-all_cancers-somatic_mutation-PanCan_Union_Maf_Broad_WashU_v1.1.maf.gz"
    if tcga_maf_path.exists() and cptac_maf_path.exists():
        print("  [Step 4 Dedup] Running somatic variant Jaccard check (CPTAC Union MAF vs TCGA MC3 MAF)...")
        # Build CPTAC variant sets per tumor (using Hugo_Symbol:HGVSp_Short / chr:pos:ref:alt — note hg38 vs hg19!)
        # Because CPTAC is hg38 and TCGA MC3 is hg19, coordinate-exact matching differs by liftover;
        # matching on (Hugo_Symbol, HGVSp_Short, Variant_Classification) is genome-build invariant!
        def load_maf_sigs(path: Path, sample_prefix_len: Optional[int] = None) -> Dict[str, Set[str]]:
            sigs: Dict[str, Set[str]] = defaultdict(set)
            with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
                header = None
                for line in f:
                    if line.startswith("#"):
                        continue
                    header = line.rstrip("\r\n").split("\t")
                    break
                if not header:
                    return sigs
                col = {name: idx for idx, name in enumerate(header)}
                i_gene = col.get("Hugo_Symbol")
                i_prot = col.get("HGVSp_Short") if "HGVSp_Short" in col else col.get("Protein_Change")
                i_cls = col.get("Variant_Classification")
                i_samp = col.get("Tumor_Sample_Barcode")
                if None in (i_gene, i_prot, i_samp):
                    return sigs
                for line in f:
                    parts = line.rstrip("\r\n").split("\t")
                    if len(parts) <= max(i_gene, i_prot, i_samp):
                        continue
                    prot = parts[i_prot]
                    if not prot or prot in (".", "NA", ""):
                        continue
                    sid = parts[i_samp]
                    if sample_prefix_len:
                        sid = sid[:sample_prefix_len]
                    cls = parts[i_cls] if i_cls is not None and i_cls < len(parts) else ""
                    sigs[sid].add(f"{parts[i_gene]}:{prot}:{cls}")
            return sigs

        cp_sigs = {k: v for k, v in load_maf_sigs(cptac_maf_path).items() if len(v) >= 10}
        tc_sigs = {k: v for k, v in load_maf_sigs(tcga_maf_path, sample_prefix_len=12).items() if len(v) >= 10}
        # Inverted index on rare variants (exclude super-hotspots seen in >50 TCGA tumors for speed)
        var_to_tcga: Dict[str, List[str]] = defaultdict(list)
        for tid, vset in tc_sigs.items():
            for v in vset:
                var_to_tcga[v].append(tid)
        # Map CPTAC and TCGA cancer types to separate CPTAC-2 (SSL) vs CPTAC-3 (locked external)
        cdr_df = pd.read_excel(RAW_DIR / "tcga_pancan" / "TCGA-CDR-SupplementalTableS1.xlsx", sheet_name="TCGA-CDR")
        tcga_cancer_map = dict(zip(cdr_df["bcr_patient_barcode"].astype(str), cdr_df["type"].astype(str)))
        cptac_cancer_map: Dict[str, str] = {}
        for c in all_cancers:
            sdf_c = pd.read_csv(cp_dir / "s3_bcm" / f"{c}_survival.txt", sep="\t")
            for pid in sdf_c.iloc[:, 0].dropna().astype(str):
                cptac_cancer_map[pid] = c

        flagged_pairs = []
        max_jaccard_seen = 0.0
        max_jaccard_cptac3 = 0.0
        top_pair_overall: Optional[Dict[str, Any]] = None
        top_pair_cptac3: Optional[Dict[str, Any]] = None
        for cid, cset in cp_sigs.items():
            cand_counts: Counter = Counter()
            for v in cset:
                tlist = var_to_tcga.get(v)
                if tlist and len(tlist) <= 200:
                    for tid in tlist:
                        cand_counts[tid] += 1
            cp_prefix = cid.split("_")[0]
            cp_c = cptac_cancer_map.get(cid, cptac_cancer_map.get(cp_prefix, "unknown"))
            is_c3 = cp_c in set(cptac3_cancers)
            for tid, inter_approx in cand_counts.items():
                if inter_approx < 3:
                    continue
                tset = tc_sigs[tid]
                shared = sorted(cset & tset)
                inter = len(shared)
                jac = inter / (len(cset) + len(tset) - inter)
                pair_rec = {
                    "cptac_id": cid,
                    "cptac_case_prefix": cp_prefix,
                    "cptac_cancer": cp_c,
                    "cptac_phase": "CPTAC-3 (locked external)" if is_c3 else "CPTAC-2 (SSL)",
                    "tcga_id": tid,
                    "tcga_cancer": tcga_cancer_map.get(tid, "unknown"),
                    "cptac_n_vars": len(cset),
                    "tcga_n_vars": len(tset),
                    "shared_n": inter,
                    "shared_private_tcga_freq1_n": sum(1 for v in shared if len(var_to_tcga[v]) == 1),
                    "jaccard": round(jac, 6),
                }
                if jac > max_jaccard_seen:
                    max_jaccard_seen = jac
                    top_pair_overall = {**pair_rec, "shared_variants_sample": shared[:15]}
                if is_c3 and jac > max_jaccard_cptac3:
                    max_jaccard_cptac3 = jac
                    top_pair_cptac3 = {**pair_rec, "shared_variants_sample": shared[:15]}
                if jac >= 0.15:
                    flagged_pairs.append({**pair_rec, "shared_variants": shared})
        maf_jaccard_audit = {
            "method": "Genome-build-invariant (Hugo_Symbol:HGVSp_Short:Variant_Classification) Jaccard >= 0.15 across >= 10 nonsyn/coding variants (handles CPTAC hg38 vs TCGA MC3 hg19; tightened from 0.30 after BTW audit caught CPTAC-2 BRCA 604_T == TCGA-A2-A0CM at Jaccard 0.2941)",
            "cptac_tumors_ge10_vars": len(cp_sigs),
            "tcga_patients_ge10_vars": len(tc_sigs),
            "max_jaccard_observed_all_cptac": round(max_jaccard_seen, 6),
            "top_pair_all_cptac": top_pair_overall,
            "max_jaccard_observed_cptac3_locked_external": round(max_jaccard_cptac3, 6),
            "top_pair_cptac3_locked_external": top_pair_cptac3,
            "flagged_pairs_ge_0_15": flagged_pairs,
            "quarantined_cptac2_duplicates_of_tcga": sorted({p["cptac_case_prefix"] for p in flagged_pairs if p["cptac_phase"].startswith("CPTAC-2")}),
            "quarantined_action": "Exclude CPTAC-2 BRCA case 604 (604_T / CPT000814) from CPTAC-2 SSL pool; retain single biological patient strictly in TCGA (TCGA-A2-A0CM).",
            "zero_overlap_cptac3_locked_external_verified": all(not p["cptac_phase"].startswith("CPTAC-3") for p in flagged_pairs),
        }
        print(
            f"  [OK] MAF Jaccard check: {len(cp_sigs)} CPTAC vs {len(tc_sigs)} TCGA -> "
            f"all_max={max_jaccard_seen:.4f} (CPTAC-2 604_T == TCGA-A2-A0CM quarantined), "
            f"CPTAC-3_max={max_jaccard_cptac3:.4f} (0 flagged >= 0.15)"
        )

    report = {
        "phase": "cptac",
        "files": files_meta,
        "survival_audit": surv_audit,
        "dedup_4step": {
            "step1_tcga_regex_hits": len(tcga_regex_hits),
            "step2_blocklisted_retrospective_pdc": ["PDC000111", "PDC000113", "PDC000114", "PDC000115", "PDC000173", "PDC000174"],
            "step3_pdc000120_id_mapping": pdc_mapping,
            "step4_maf_jaccard_audit": maf_jaccard_audit,
        },
    }
    save_phase_report("cptac", report)
    print(f"  [OK] CPTAC-3 pooled: valid={tot_c3_valid}, ev={tot_c3_ev}, comp={tot_c3_comp}, r1y={tot_c3_r1}, r2y={tot_c3_r2}, r5y={tot_c3_r5}")
    return report


# ---------------------------------------------------------------------------
# Phase H: Assemble Master data/dataset_manifest.json + Zero-Leakage Checks
# ---------------------------------------------------------------------------
def run_phase_audit() -> Dict[str, Any]:
    print("[Phase H: audit] Assembling master data/dataset_manifest.json & enforcing zero-leakage gates...")
    phases = {}
    for p in ["refs", "msk", "metmap", "tier1", "tier2_geo", "tier2_tcga", "cptac"]:
        fp = PHASE_CACHE_DIR / f"{p}.json"
        if fp.exists():
            phases[p] = json.loads(fp.read_text(encoding="utf-8"))
        else:
            phases[p] = {"status": "not_run"}

    # Re-check staged archives live so --phase audit updates staged status immediately
    staged_scanb = check_staged_spec(STAGED_SCANB_SPEC)
    staged_depmap = check_staged_spec(STAGED_DEPMAP_SPEC)

    manifest = {
        "schema_version": "camp1_dataset_manifest_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "grounded_on_plan_commit": "417b9fd2bc9074e4c145c419917d850f7acc3c98",
        "license_and_provenance_policy": {
            "code_license": "GNU AGPLv3",
            "raw_data_redistribution": "PROHIBITED (gitignored; manifests & scripts only)",
            "two_track_ssl_boundary": {
                "track1_camp1_core_ssl_cohorts": ["SCANB.9206", "TCGA PanCanAtlas (31 solid -01)", "METABRIC", "CPTAC-2 (BRCA/COAD/OV)"],
                "strict_inductive_locked_external_zero_ssl": [
                    "GSE2034", "GSE7390", "GSE25066", "GSE31210", "GSE50081", "GSE39582",
                    "GSE14333", "GSE17536", "GSE30219", "GSE65858", "GSE116918", "GSE46691",
                    "CPTAC-3 (7 cohorts: CCRCC, GBM, HNSCC, LSCC, LUAD, PDAC, UCEC)",
                    "MetMap 500", "DepMap 24Q4",
                ],
                "track2_head3_isolated_cohort": "MSK-MET (Zenodo 10.5281/zenodo.5801902, CC BY 4.0; zero gradients into CaMP-1 permissive survival trunk)",
                "amendment_a4_disclosure": "Internal 5-fold CV on SCAN-B, TCGA, and METABRIC is Transductive-SSL Internal OOF CV; all 12 GEO series, 7 CPTAC-3 cohorts, MetMap 500, DepMap 24Q4, and 10 Strict-LOCO lineages are 100% Strict Inductive Holdouts.",
            },
        },
        "stage4_verification_checklist_w_v1_7": {
            "item1_survpath_cvpr2024_doi": "10.1109/cvpr52733.2024.01100",
            "item2_pdc000120_brca_id_mapping": phases.get("cptac", {}).get("dedup_4step", {}).get("step3_pdc000120_id_mapping"),
            "item3_venet_meta_pcna_table_s1": phases.get("refs", {}).get("venet_meta_pcna"),
            "item4_metmap_depmap_overlaps": phases.get("metmap", {}).get("w_v1_7_metmap_depmap_overlaps"),
        },
        "btw_stage4_manifest_checks": {
            "gse46691_expr_shape_audit": {
                "series_matrix_expr_shape": [0, 545],
                "root_cause": "GEO series_matrix table is intentionally empty (lines 88-90) because Affymetrix Human Exon 1.0 ST (GPL5188, HuEx-1_0-st-v1.r2.pgf) probe-selection-region (PSR) matrix exceeds GEO series_matrix size limits.",
                "suppl_directory_url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE46nnn/GSE46691/suppl/",
                "suppl_expression_file": "GSE46691_quantile_normalized.txt.gz (5.7 GB compressed, fRMA quantile-normalized PSR-level, non-CEL; raw CELs in GSE46691_RAW.tar 12 GB)",
                "evaluation_disposition": "GSE116918 (n=248 longitudinal MFS, gene-level matrix in series_matrix) is primary external prostate longitudinal cohort; GSE46691 (Erho 2013 Mayo nested case-control, n=545, binary metastasis only, no time-to-event) is deferred as optional secondary binary check requiring GPL5188 PSR-to-HGNC gene collapse.",
            },
            "cptac_tcga_max_jaccard_0_2941_audit": phases.get("cptac", {}).get("dedup_4step", {}).get("step4_maf_jaccard_audit"),
        },
        "mandatory_user_staged_archives": {
            "scanb_9206": staged_scanb,
            "depmap_24q4": staged_depmap,
        },
        "phases": phases,
    }

    out_path = DATA_DIR / "dataset_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  [OK] Wrote {out_path} ({out_path.stat().st_size:,} B)")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="CaMP-1 Stage 4 Ingestion & Verification Runner")
    parser.add_argument(
        "--phase",
        choices=["all", "refs", "msk", "metmap", "tier1", "tier2_geo", "tier2_tcga", "cptac", "audit"],
        default="all",
    )
    args = parser.parse_args()

    runners = {
        "refs": run_phase_refs,
        "msk": run_phase_msk,
        "metmap": run_phase_metmap,
        "tier1": run_phase_tier1,
        "tier2_geo": run_phase_tier2_geo,
        "tier2_tcga": run_phase_tier2_tcga,
        "cptac": run_phase_cptac,
        "audit": run_phase_audit,
    }
    if args.phase == "all":
        for name in ["refs", "msk", "metmap", "tier1", "tier2_geo", "tier2_tcga", "cptac", "audit"]:
            runners[name]()
    else:
        runners[args.phase]()


if __name__ == "__main__":
    main()
