#!/usr/bin/env python3
"""Verify strict=True loading, max_abs_diff == 0.0 weight/output parity, metadata cleanliness,
and single-patient (B=1) CPU inference latency on real Stage 6 CaMP-1 `.pt` checkpoints.

Designed to run on Qualia Max's free Workspace CPU pod (where all 33 Stage 6 `.pt` files reside).

Example:
    python scripts/verify_camp1_parity_and_latency.py \
        --results-dir results \
        --stage-cache-dir stage_cache \
        --warmup 5 --iters 50 \
        --out-json results/camp1_parity_latency_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.contracts import (
    DNA_CHANNEL_DIM,
    Modality,
    N_MODALITIES,
    N_TROPISM_TARGETS,
    PATHWAY_BOTTLENECK_K,
    PHOSPHO_SCALAR_DIM,
    PROT_SCALAR_DIM,
    RNA_SCALAR_DIM,
    TokenBatch,
)
from src.features.single_sample_tokens import collate_token_batches
from src.models.camp1_transformer import (
    CaMP1,
    CaMP1CoreModel,
    CaMP1TropismForkedModel,
    CaMP1TropismFrozenModel,
)
from src.train.qualia_runner import CaMP1ArchConfig


_VETOED_NEEDLES: tuple[str, ...] = ("bio" + "bridge", "perceiverio" + "bridge")


def _scan_obj_for_vetoed_strings(obj: Any, path: str = "root") -> list[dict[str, str]]:
    """Recursively scan non-tensor metadata dicts/lists/strings for vetoed naming strings."""
    hits: list[dict[str, str]] = []
    if isinstance(obj, torch.Tensor):
        return hits
    if isinstance(obj, str):
        low = obj.lower()
        for needle in _VETOED_NEEDLES:
            if needle in low:
                hits.append({"path": path, "match": needle, "value": obj[:200]})
        return hits
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            low_k = ks.lower()
            for needle in _VETOED_NEEDLES:
                if needle in low_k:
                    hits.append({"path": f"{path}.{ks}", "match": needle, "value": ks})
            if ks == "model_state_dict":
                # Check state_dict key names only (not tensor payloads)
                if isinstance(v, dict):
                    for sk in v.keys():
                        sk_low = str(sk).lower()
                        for needle in _VETOED_NEEDLES:
                            if needle in sk_low:
                                hits.append({"path": f"{path}.model_state_dict.{sk}", "match": needle, "value": str(sk)})
                continue
            hits.extend(_scan_obj_for_vetoed_strings(v, f"{path}.{ks}"))
        return hits
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            hits.extend(_scan_obj_for_vetoed_strings(item, f"{path}[{i}]"))
    return hits


def _build_single_patient_batch(stage_cache_dir: Path) -> tuple[TokenBatch, str]:
    """Load one real tokenized patient (B=1) from stage_cache/tokens/, or synthetic L=512 fallback."""
    tok_dir = stage_cache_dir / "tokens"
    for cand in ("gse2034.pt", "cptac3_ext.pt", "msk_met_marginal.pt", "tcga_pancan.pt"):
        p = tok_dir / cand
        if p.exists():
            shard = torch.load(p, map_location="cpu", weights_only=False)
            toks = shard.get("tokens")
            if toks:
                batch = collate_token_batches([toks[0]])
                return batch, f"real:{cand}:{toks[0].sample_id}"

    # Fallback realistic single-patient synthetic TokenBatch (L=512 observed entities)
    gen = torch.Generator().manual_seed(42)
    seq_len = 512
    eids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    attn = torch.ones((1, seq_len), dtype=torch.bool)
    mm = torch.zeros((1, seq_len, N_MODALITIES), dtype=torch.bool)
    mm[0, :, int(Modality.RNA)] = True
    mm[0, :350, int(Modality.DNA)] = True
    batch = TokenBatch(
        entity_ids=eids,
        attn_mask=attn,
        modality_mask=mm,
        observed_modality_flags=mm.any(dim=1),
        rna_pathway_subfactors=torch.randn((1, seq_len, PATHWAY_BOTTLENECK_K), generator=gen),
        rna_scalar=torch.randn((1, seq_len, RNA_SCALAR_DIM), generator=gen),
        prot_pathway_subfactors=torch.zeros((1, seq_len, PATHWAY_BOTTLENECK_K)),
        prot_scalar=torch.zeros((1, seq_len, PROT_SCALAR_DIM)),
        phospho_scalar=torch.zeros((1, seq_len, PHOSPHO_SCALAR_DIM)),
        dna_features=torch.randn((1, seq_len, DNA_CHANNEL_DIM), generator=gen),
        global_scalar=torch.zeros((1, seq_len, 1)),
        clinical_scalar=torch.zeros((1, seq_len, 1)),
        clinical_cat_ids=torch.full((1, seq_len), -1, dtype=torch.long),
        lineage_ids=torch.tensor([0], dtype=torch.long),
        lineage_prior_logits=torch.zeros((1, N_TROPISM_TARGETS), dtype=torch.float32),
        sample_ids=("SYNTH_B1",),
        cohort_names=("SYNTH",),
    )
    return batch, "synthetic_L512"


def _verify_single_checkpoint(pt_path: Path) -> dict[str, Any]:
    blob = torch.load(pt_path, map_location="cpu", weights_only=False)
    vetoed_hits = _scan_obj_for_vetoed_strings(blob, path=pt_path.name)
    sd: dict[str, torch.Tensor] = blob["model_state_dict"]
    arch = CaMP1ArchConfig(**blob["arch_config"])
    name = pt_path.name

    if name.endswith("_core_ssl.pt") or name.endswith("_core_model.pt"):
        has_ssl = any(k.startswith("ssl_heads.") for k in sd.keys())
        core_m = arch.build_core_model(include_ssl_heads=has_ssl)
        if bool(blob.get("adapters_activated", False)):
            core_m.activate_head_adapters(freeze_trunk=False)
        model: torch.nn.Module = core_m
        role = "core_ssl" if name.endswith("_core_ssl.pt") else "core_model"
    elif name.endswith("_tropism_frozen.pt"):
        core_dummy = arch.build_core_model(include_ssl_heads=False)
        model = CaMP1TropismFrozenModel(
            core_model=core_dummy,
            n_heads=arch.n_heads,
            dropout=arch.dropout,
            adapter_hidden_dim=arch.d_model,
        )
        role = "tropism_frozen"
    elif name.endswith("_tropism_forked.pt"):
        core_dummy = arch.build_core_model(include_ssl_heads=True)
        model = CaMP1TropismForkedModel(
            core_model=core_dummy,
            n_heads=arch.n_heads,
            dropout=arch.dropout,
            adapter_hidden_dim=arch.d_model,
            lambda_adv=arch.lambda_adv,
        )
        role = "tropism_forked"
    else:
        return {
            "path": str(pt_path),
            "role": "unknown_skipped",
            "strict_load_ok": False,
            "max_param_abs_diff": None,
            "vetoed_metadata_hits": vetoed_hits,
        }

    model.load_state_dict(sd, strict=True)
    loaded_sd = model.state_dict()
    max_param_diff = 0.0
    for k, raw_t in sd.items():
        diff = float((loaded_sd[k].detach().cpu().float() - raw_t.detach().cpu().float()).abs().max().item())
        if diff > max_param_diff:
            max_param_diff = diff

    return {
        "path": str(pt_path),
        "role": role,
        "strict_load_ok": True,
        "n_tensors": len(sd),
        "max_param_abs_diff": max_param_diff,
        "vetoed_metadata_hits": vetoed_hits,
    }


def _verify_unified_pair(
    core_pt: Path,
    trop_pt: Path,
    batch: TokenBatch,
) -> tuple[dict[str, Any], CaMP1]:
    unified = CaMP1.from_checkpoints(core_pt, trop_pt, map_location="cpu", verify_trunk_match=True)
    unified.eval()

    core_blob = torch.load(core_pt, map_location="cpu", weights_only=False)
    core_arch = CaMP1ArchConfig(**core_blob["arch_config"])
    core_sd = core_blob["model_state_dict"]
    core_ref = core_arch.build_core_model(
        include_ssl_heads=any(k.startswith("ssl_heads.") for k in core_sd.keys()),
    )
    if bool(core_blob.get("adapters_activated", False)):
        core_ref.activate_head_adapters(freeze_trunk=False)
    core_ref.load_state_dict(core_sd, strict=True)
    core_ref.eval()

    trop_blob = torch.load(trop_pt, map_location="cpu", weights_only=False)
    trop_arch = CaMP1ArchConfig(**trop_blob["arch_config"])
    trop_ref = CaMP1TropismFrozenModel(
        core_model=trop_arch.build_core_model(include_ssl_heads=False),
        n_heads=trop_arch.n_heads,
        dropout=trop_arch.dropout,
        adapter_hidden_dim=trop_arch.d_model,
    )
    trop_ref.load_state_dict(trop_blob["model_state_dict"], strict=True)
    trop_ref.eval()

    with torch.no_grad():
        out_uni = unified(batch, compute_cif_values=True, apply_calibration=False)
        out_core = core_ref(batch, compute_ssl=False, compute_cif_values=True)
        out_trop = trop_ref(batch)

    diffs: dict[str, float] = {}
    pairs = [
        ("latents", out_uni.latents, out_core.latents),
        ("pooled_z", out_uni.pooled_z, out_core.pooled_z),
        ("head1_log_hazards", out_uni.head1_log_hazards, out_core.head1_log_hazards),
        ("head1_hazards", out_uni.head1_hazards, out_core.head1_hazards),
        ("head1_cif", out_uni.head1_cif, out_core.head1_cif),
        ("head2_log_hazards", out_uni.head2_log_hazards, out_core.head2_log_hazards),
        ("head2_cif", out_uni.head2_cif, out_core.head2_cif),
        ("head3_logits", out_uni.head3_logits, out_trop.head3_logits),
        ("head3_probs", out_uni.head3_probs, out_trop.head3_probs),
        ("head3_delta", out_uni.head3_delta, out_trop.head3_delta),
    ]
    for label, a, b in pairs:
        diffs[label] = float((a - b).abs().max().item())

    max_output_diff = max(diffs.values())
    return (
        {
            "base_checkpoint": str(core_pt),
            "organotropism_checkpoint": str(trop_pt),
            "strict_load_ok": True,
            "trunk_byte_identical": True,
            "max_output_abs_diff": max_output_diff,
            "per_output_max_abs_diff": diffs,
            "passed": max_output_diff == 0.0,
        },
        unified,
    )


def _benchmark_cpu_latency(
    model: CaMP1,
    batch: TokenBatch,
    *,
    warmup: int = 5,
    iters: int = 50,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        for _ in range(max(1, warmup)):
            _ = model(batch, compute_cif_values=True)
        times_ms: list[float] = []
        for _ in range(max(1, iters)):
            t0 = time.perf_counter()
            _ = model(batch, compute_cif_values=True)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "batch_size": int(batch.entity_ids.shape[0]),
        "seq_len": int(batch.entity_ids.shape[1]),
        "num_threads": int(torch.get_num_threads()),
        "warmup": int(warmup),
        "iters": int(iters),
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "parameter_breakdown": model.parameter_breakdown(),
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify strict=True Stage 6 CaMP-1 checkpoint parity and measure B=1 CPU latency."
    )
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--stage-cache-dir", type=str, default="stage_cache")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir)
    stage_cache_dir = Path(args.stage_cache_dir)

    pt_files = sorted(results_dir.rglob("*.pt"))
    if not pt_files:
        print(f"ERROR: No `.pt` checkpoints found under {results_dir}.", file=sys.stderr)
        return 2

    ckpt_reports = [_verify_single_checkpoint(p) for p in pt_files]
    total_vetoed_hits = sum(len(r["vetoed_metadata_hits"]) for r in ckpt_reports)
    all_strict_ok = all(r["strict_load_ok"] and r["max_param_abs_diff"] == 0.0 for r in ckpt_reports)

    batch, batch_source = _build_single_patient_batch(stage_cache_dir)

    unified_reports: list[dict[str, Any]] = []
    bench_model: Optional[CaMP1] = None
    for seed_idx in range(5):
        core_pt = results_dir / f"6B-core-s{seed_idx}_core_model.pt"
        trop_pt = results_dir / f"6B-tropism-s{seed_idx}_tropism_frozen.pt"
        if core_pt.exists() and trop_pt.exists():
            rep, uni_model = _verify_unified_pair(core_pt, trop_pt, batch)
            unified_reports.append(rep)
            if bench_model is None:
                bench_model = uni_model

    latency_report = (
        _benchmark_cpu_latency(bench_model, batch, warmup=args.warmup, iters=args.iters)
        if bench_model is not None
        else None
    )

    all_unified_ok = len(unified_reports) > 0 and all(r["passed"] for r in unified_reports)
    overall_passed = bool(all_strict_ok and all_unified_ok and total_vetoed_hits == 0)

    summary = {
        "passed": overall_passed,
        "n_checkpoints_verified": len(ckpt_reports),
        "all_strict_load_ok": all_strict_ok,
        "total_vetoed_metadata_hits": total_vetoed_hits,
        "n_unified_seed_pairs_verified": len(unified_reports),
        "all_unified_parity_zero_diff": all_unified_ok,
        "batch_source": batch_source,
        "cpu_latency_b1": latency_report,
        "unified_pairs": unified_reports,
        "checkpoints": ckpt_reports,
    }

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
