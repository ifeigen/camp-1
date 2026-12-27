#!/usr/bin/env python3
"""Fetch METABRIC omics (`brca_metabric_mrna`, `brca_metabric_mutations`, `brca_metabric_cna`)
and the exact `METABRIC_173` gene panel via cBioPortal REST API into `data/raw/cbioportal/`.

Strictly atomic writes (`.part` -> `os.replace`) with 3-attempt retry and gzip wire compression.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
CBIO_DIR = REPO_ROOT / "data/raw/cbioportal"
HGNC_PATH = REPO_ROOT / "data/raw/refs/hgnc_protein_coding_gene.txt"
BASE_URL = "https://www.cbioportal.org/api"


def _http_json(url: str, payload: Any | None = None, timeout: int = 90) -> Any:
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "User-Agent": "CaMP1-Stage4-V2/1.0",
    }
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"

    last_err: Exception | None = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed after 3 attempts: {url}: {last_err}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_entrez_to_symbol() -> dict[int, str]:
    df = pd.read_csv(HGNC_PATH, sep="\t", usecols=["symbol", "entrez_id"], low_memory=False)
    df = df.dropna(subset=["symbol", "entrez_id"])
    out: dict[int, str] = {}
    for sym, eid in zip(df["symbol"], df["entrez_id"]):
        try:
            out[int(float(eid))] = str(sym).strip()
        except (ValueError, TypeError):
            continue
    return out


def fetch_panel() -> Path:
    out_path = CBIO_DIR / "panel_METABRIC_173.json"
    if not out_path.exists() or out_path.stat().st_size < 100:
        panel = _http_json(f"{BASE_URL}/gene-panels/METABRIC_173")
        tmp = out_path.with_suffix(".json.part")
        tmp.write_text(json.dumps(panel, indent=2), encoding="utf-8")
        os.replace(tmp, out_path)
    return out_path


def fetch_mutations() -> Path:
    out_path = CBIO_DIR / "brca_metabric_mutations.tsv.gz"
    if out_path.exists() and out_path.stat().st_size > 10_000:
        print(f"[skip] {out_path.name} already exists ({out_path.stat().st_size:,} B)")
        return out_path
    t0 = time.time()
    rows = _http_json(
        f"{BASE_URL}/molecular-profiles/brca_metabric_mutations/mutations/fetch?projection=DETAILED",
        payload={"sampleListId": "brca_metabric_sequenced"},
        timeout=180,
    )
    recs = []
    for r in rows:
        gene_obj = r.get("gene") or {}
        recs.append(
            {
                "Hugo_Symbol": str(gene_obj.get("hugoGeneSymbol") or "").strip(),
                "Entrez_Gene_Id": r.get("entrezGeneId"),
                "Tumor_Sample_Barcode": str(r.get("sampleId") or "").strip(),
                "Patient_ID": str(r.get("patientId") or "").strip(),
                "Variant_Classification": str(r.get("mutationType") or "").strip(),
                "Variant_Type": str(r.get("variantType") or "").strip(),
                "HGVSp_Short": str(r.get("proteinChange") or "").strip(),
                "Chromosome": str(r.get("chr") or "").strip(),
                "Start_Position": r.get("startPosition"),
                "End_Position": r.get("endPosition"),
                "Reference_Allele": str(r.get("referenceAllele") or "").strip(),
                "Tumor_Seq_Allele2": str(r.get("variantAllele") or "").strip(),
            }
        )
    df = pd.DataFrame(recs)
    tmp = out_path.with_name(out_path.name + ".part")
    df.to_csv(tmp, sep="\t", index=False, compression="gzip")
    os.replace(tmp, out_path)
    print(f"[done] {out_path.name}: {len(df):,} mutations in {time.time()-t0:.1f}s")
    return out_path


def fetch_matrix_profile(
    profile_id: str,
    sample_list_id: str,
    endpoint: str,
    out_path: Path,
    entrez_to_sym: dict[int, str],
    batch_size: int = 200,
    max_workers: int = 6,
) -> Path:
    if out_path.exists() and out_path.stat().st_size > 100_000:
        print(f"[skip] {out_path.name} already exists ({out_path.stat().st_size:,} B)")
        return out_path

    t0 = time.time()
    all_eids = sorted(entrez_to_sym.keys())
    batches = [all_eids[i : i + batch_size] for i in range(0, len(all_eids), batch_size)]
    url = f"{BASE_URL}/molecular-profiles/{profile_id}/{endpoint}"

    # Fetch exact sample list first so columns are deterministic
    sl_obj = _http_json(f"{BASE_URL}/sample-lists/{sample_list_id}")
    sample_ids = sorted(set(sl_obj["sampleIds"]))
    sample_to_col = {s: idx for idx, s in enumerate(sample_ids)}
    n_samples = len(sample_ids)

    gene_rows: dict[str, np.ndarray] = {}

    def _fetch_batch(batch_eids: list[int]) -> list[tuple[str, np.ndarray]]:
        data = _http_json(
            url,
            payload={"sampleListId": sample_list_id, "entrezGeneIds": batch_eids},
            timeout=120,
        )
        by_eid: dict[int, np.ndarray] = {}
        for item in data:
            eid = item.get("entrezGeneId")
            sid = item.get("sampleId")
            val = item.get("value")
            if val is None:
                val = item.get("alteration")
            if eid is None or sid not in sample_to_col or val is None:
                continue
            arr = by_eid.get(eid)
            if arr is None:
                arr = np.full(n_samples, np.nan, dtype=np.float32)
                by_eid[eid] = arr
            arr[sample_to_col[sid]] = float(val)
        out_list = []
        for eid, arr in by_eid.items():
            sym = entrez_to_sym.get(int(eid))
            if sym:
                out_list.append((sym, arr))
        return out_list

    done_batches = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_batch, b) for b in batches]
        for fut in as_completed(futs):
            res = fut.result()
            for sym, arr in res:
                if sym not in gene_rows:
                    gene_rows[sym] = arr
            done_batches += 1
            if done_batches % 20 == 0 or done_batches == len(batches):
                print(
                    f"  [{profile_id}] {done_batches}/{len(batches)} batches "
                    f"({len(gene_rows)} genes) elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    syms = sorted(gene_rows.keys())
    mat = np.vstack([gene_rows[s] for s in syms]) if syms else np.empty((0, n_samples), dtype=np.float32)
    df = pd.DataFrame(mat, index=syms, columns=sample_ids)
    df.index.name = "Hugo_Symbol"
    tmp = out_path.with_name(out_path.name + ".part")
    df.to_parquet(tmp, engine="pyarrow", compression="zstd")
    os.replace(tmp, out_path)
    print(f"[done] {out_path.name}: shape={df.shape} ({out_path.stat().st_size:,} B) in {time.time()-t0:.1f}s")
    return out_path


def main() -> None:
    CBIO_DIR.mkdir(parents=True, exist_ok=True)
    e2s = load_entrez_to_symbol()
    # Also ensure METABRIC_173 panel Entrez IDs are included
    p_panel = fetch_panel()
    panel_data = json.loads(p_panel.read_text(encoding="utf-8"))
    for g in panel_data.get("genes", []):
        if g.get("entrezGeneId") and g.get("hugoGeneSymbol"):
            e2s.setdefault(int(g["entrezGeneId"]), str(g["hugoGeneSymbol"]).strip())

    p_mut = fetch_mutations()
    p_cna = fetch_matrix_profile(
        profile_id="brca_metabric_cna",
        sample_list_id="brca_metabric_cna",
        endpoint="discrete-copy-number/fetch?discreteCopyNumberEventType=ALL",
        out_path=CBIO_DIR / "brca_metabric_cna.parquet",
        entrez_to_sym=e2s,
        batch_size=250,
        max_workers=6,
    )
    p_mrna = fetch_matrix_profile(
        profile_id="brca_metabric_mrna",
        sample_list_id="brca_metabric_mrna",
        endpoint="molecular-data/fetch?projection=SUMMARY",
        out_path=CBIO_DIR / "brca_metabric_mrna.parquet",
        entrez_to_sym=e2s,
        batch_size=200,
        max_workers=6,
    )

    summary = {}
    for p in (p_panel, p_mut, p_cna, p_mrna):
        summary[p.name] = {
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
