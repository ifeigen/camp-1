"""CaMP-1 Stage 5 Slice S5.8: Qualia Max A100 SIGTERM-hardened training/evaluation runner
and full end-to-end synthetic smoke pipeline.

Grounded strictly on:
- src/contracts.py (ShardConfig, TokenBatch, ModelOutputs, ModelTrack, PC-CSH knots, thresholds)
- plan.md (§1 two-track isolation & HB-V1-1..7, §4 S5.8, §5 <90 min shards, §6 circuit breakers)

Core guarantees:
1. Atomic SIGTERM-hardened checkpointing (`atomic_torch_save`, `atomic_json_write`,
   `SigtermGuard` with <85 min wall-clock safety margin), automatic epoch-level resume
   from `stage_cache/<shard_id>/ckpt_latest.pt`, and idempotent skip when
   `<output_dir>/<shard_id>.done.json` exists with verified SHA-256 digests.
2. Full Stage 6 shard orchestration:
   - 6A: Permissive CaMP-1 survival backbone SSL pretraining (`assert_ssl_boundary`, MultiMAE +
     symmetric InfoNCE + asymmetric stop-grad distillation + Paired-View GRL +
     `eRank` collapse telemetry + Modality-Mask shortcut probe).
   - 6B-core: Joint fp32 PC-CSH Head 1 + Head 2 (zero MSK-MET gradients), gradient-conflict
     `cos(g_H1, g_H2)` circuit breaker activating per-head residual adapters (`< -0.10`),
     OOF temperature scaling, and leak-free `SCAN-B None` untreated-stratum intercept (`HB-V1-6`).
   - 6B-tropism-frozen: 100% frozen eval-locked Core trunk (`assert_trunk_frozen()` +
     byte-identical SHA-256 & tensor equality verification), unweighted prevalence-initialized
     Head 3 BCE + factorized lineage-prior residual.
   - 6B-tropism-forked: Deep-copied Core fork (source Core untouched), co-regularized with
     paired TCGA+CPTAC-2 SSL batches, logging `cos(g_SSL_H1, g_H3)` & alignment retention.
   - 6C-loco: Strict-LOCO lineage isolation (`assert_strict_loco_isolation` across BOTH 6A SSL
     and Head 3), masked `CANCER_TYPE` (`lineage_prior_logits = 0`), zero-shot held-out eval.
   - 6C-moddrop: Zero-retraining 8-subset missing-modality inference matrix (zero [MISSING] tokens).
   - 6D: External evaluation (`score_gse25066_drfs` strictly using `F1+F2`, same-era vs cross-era
     calibration, IPCW `AUROC_error`/AURC, DCA, E3.1 MetMap 4-view, E3.3 DepMap Chronos), raw
     `.parquet` + `.jsonl.gz` archival, and SHA-256 `repro.json` + `verify_repro_manifest`.
3. End-to-end CPU synthetic smoke dry-run (`run_synthetic_smoke_pipeline`) executing the full
   `6A -> 6B-core -> 6B-tropism-frozen -> 6B-tropism-forked -> 6C-loco -> 6C-moddrop -> 6D`
   chain plus a 1-batch full 24.75M CaMP-1 production forward sanity check in < 20s.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import gzip
import hashlib
import json
import math
import os
import platform
import random
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import pyarrow
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import optimize
from sklearn.metrics import roc_auc_score

from src.contracts import (
    ALL_TROPISM_TARGETS,
    CAMP1_D_FF,
    CAMP1_D_MODEL,
    CAMP1_DROP_PATH,
    CAMP1_DROPOUT,
    CAMP1_N_HEADS,
    CAMP1_N_LATENTS,
    CAMP1_N_LAYERS,
    CAMP1_PERCEIVER_SELF_LAYERS,
    CAMP1_VERSION,
    CANCER_TYPE_ENTITY_ID,
    CORE_ORGANS,
    DCA_THRESHOLD_RANGES,
    ERANK_DNA_RNA_MIN_RATIO,
    GLOBAL_ENTITY_NAMES,
    GLOBAL_ENTITY_OFFSET,
    GRAD_CONFLICT_COS_THRESHOLD,
    HeadName,
    Modality,
    ModelTrack,
    N_MODALITIES,
    N_TROPISM_TARGETS,
    PC_CSH_KNOTS_YEARS,
    SHORTCUT_PROBE_MAX_AUROC,
    ShardConfig,
    TRACK1_CORE_SSL_COHORTS,
    TokenBatch,
)
from src.data.ingest_and_manifest import (
    LOCO_LINEAGE_TO_SSL_COHORTS_EXCLUDED,
    LOCO_LINEAGE_TO_TCGA_TYPES,
    assert_ssl_boundary,
    normalize_cohort_name,
)
from src.eval.controls_and_biology import (
    DEFAULT_METMAP_VIEWS,
    PROLIFERATION_PATHWAY_NAMES,
    _precompute_sample_ranks_n1,
    _singscore_from_ranks,
    aggregate_deep_ensemble,
    apply_meta_pcna_residualizer,
    apply_symmetric_depmap_universe_filter,
    build_direction_split_reference_sets,
    classify_experiment_verdict,
    dual_proliferation_ablation_audit,
    evaluate_metmap_zeroshot,
    fit_meta_pcna_residualizer,
    load_meta_pcna_genes,
    multivariable_meta_pcna_cox_check,
    run_depmap_chronos_regression,
    run_gene_panel_shortcut_probe,
    run_modality_mask_shortcut_probe,
    run_venet_random_signature_null,
    sample_4d_matched_nulls,
)
from src.features.single_sample_tokens import (
    EntityVocabulary,
    SampleInput,
    SingleSampleTokenizer,
    SingleSampleTokens,
    collate_token_batches,
)
from src.losses.competing_risk import (
    CrossModalSSLLoss,
    Head3OrganotropismBCELoss,
    PiecewiseConstantCSHLoss,
    compute_cif,
    compute_effective_rank,
    compute_gradient_cosine,
    compute_total_event_prob,
    log_hazards_to_hazards,
)
from src.metrics.competing_risk_metrics import (
    austin_competing_risk_calibration,
    binary_calibration_metrics,
    binary_dca,
    blanche_time_dependent_auc,
    check_ipcw_stability,
    competing_risk_dca,
    ipcw_auroc_error_and_aurc,
    ipcw_brier_score,
    ipcw_brier_skill_score,
    wolbers_truncated_c_index,
)
from src.models.camp1_transformer import (
    CaMP1CoreModel,
    CaMP1TropismForkedModel,
    CaMP1TropismFrozenModel,
)

# ---------------------------------------------------------------------------
# Pre-registered 8-Subset Missing-Modality Matrix (plan.md §2 E1.2)
# ---------------------------------------------------------------------------
MODDROP_SUBSETS: dict[str, frozenset[Modality]] = {
    "Clin-only": frozenset({Modality.CLINICAL}),
    "DNA-panel-only": frozenset({Modality.DNA, Modality.GLOBAL}),
    "RNA-only": frozenset({Modality.RNA, Modality.GLOBAL}),
    "Prot-only": frozenset({Modality.PROTEOMICS, Modality.GLOBAL}),
    "Prot+Phospho": frozenset({Modality.PROTEOMICS, Modality.PHOSPHO, Modality.GLOBAL}),
    "Clin+DNA": frozenset({Modality.CLINICAL, Modality.DNA, Modality.GLOBAL}),
    "Clin+RNA": frozenset({Modality.CLINICAL, Modality.RNA, Modality.GLOBAL}),
    "Full Multi-Omic": frozenset(Modality),
}


@dataclass(frozen=True)
class CaMP1ArchConfig:
    """Architecture hyperparameters for CaMP-1 (production 24.75M vs compact smoke)."""

    d_model: int = CAMP1_D_MODEL
    n_heads: int = CAMP1_N_HEADS
    n_layers: int = CAMP1_N_LAYERS
    d_ff: int = CAMP1_D_FF
    n_latents: int = CAMP1_N_LATENTS
    n_perceiver_self_layers: int = CAMP1_PERCEIVER_SELF_LAYERS
    dropout: float = CAMP1_DROPOUT
    drop_path: float = CAMP1_DROP_PATH
    lambda_adv: float = 0.05

    @classmethod
    def production(cls) -> "CaMP1ArchConfig":
        return cls()

    @classmethod
    def compact_smoke(cls) -> "CaMP1ArchConfig":
        return cls(
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            n_latents=4,
            n_perceiver_self_layers=1,
            dropout=0.05,
            drop_path=0.0,
            lambda_adv=0.05,
        )

    def build_core_model(self, *, include_ssl_heads: bool = True) -> CaMP1CoreModel:
        return CaMP1CoreModel(
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            d_ff=self.d_ff,
            n_latents=self.n_latents,
            n_perceiver_self_layers=self.n_perceiver_self_layers,
            dropout=self.dropout,
            drop_path=self.drop_path,
            include_ssl_heads=include_ssl_heads,
            lambda_adv=self.lambda_adv,
        )


# ---------------------------------------------------------------------------
# Determinism, Device, and Atomic SIGTERM-Hardened I/O Primitives
# ---------------------------------------------------------------------------
def resolve_device(device_spec: str = "auto") -> torch.device:
    spec = str(device_spec).strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.detach().cpu().to(dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if "torch_cuda" in state and torch.cuda.is_available():
        raw_cuda = state["torch_cuda"]
        cuda_states = [
            s.detach().cpu().to(dtype=torch.uint8) if isinstance(s, torch.Tensor) else s
            for s in raw_cuda
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            torch.cuda.set_rng_state(cuda_states[0])


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_state_dict(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Deterministic byte-level SHA-256 digest over all tensors in a state_dict."""
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        h.update(key.encode("utf-8"))
        t = state_dict[key].detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(str(x) for x in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if hasattr(obj, "value"):
        return obj.value
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def atomic_torch_save(obj: Any, path: Path | str) -> Path:
    """Atomically write a PyTorch artifact via `<path>.tmp.<pid>` + flush + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return target


def atomic_json_write(obj: Any, path: Path | str, *, indent: int = 2) -> Path:
    """Atomically write JSON via `<path>.tmp.<pid>` + flush + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.name}.tmp.{os.getpid()}"
    payload = json.dumps(obj, indent=indent, sort_keys=True, default=_json_default) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return target


def atomic_parquet_write(df: pd.DataFrame, path: Path | str) -> Path:
    """Atomically write Parquet via `<path>.tmp.<pid>` + flush + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("wb") as f:
            df.to_parquet(f, index=False, engine="pyarrow")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return target


def atomic_jsonl_gz_write(records: Iterable[Mapping[str, Any]], path: Path | str) -> Path:
    """Atomically write gzipped JSONL audit trail via `<path>.tmp.<pid>` + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.name}.tmp.{os.getpid()}"
    try:
        with tmp.open("wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz:
                for rec in records:
                    line = (json.dumps(rec, sort_keys=True, default=_json_default) + "\n").encode("utf-8")
                    gz.write(line)
            raw_f.flush()
            os.fsync(raw_f.fileno())
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    return target


class SigtermGuard:
    """SIGTERM and wall-clock safety margin guard for <90 min Qualia Max A100 shards.

    Registers `signal.SIGTERM` on context entry and monitors elapsed wall time
    against `max_wall_minutes` (default 85.0 min for <90 min Qualia shards).
    """

    def __init__(self, max_wall_minutes: float = 85.0) -> None:
        if max_wall_minutes <= 0.0:
            raise ValueError(f"max_wall_minutes must be > 0, got {max_wall_minutes}.")
        self.max_wall_minutes = float(max_wall_minutes)
        self.max_wall_seconds = self.max_wall_minutes * 60.0
        self._start_time = time.monotonic()
        self._sigterm_received = False
        self._manual_stop = False
        self._stop_reason: Optional[str] = None
        self._prev_handler: Any = None
        self._registered = False

    def _handle_sigterm(self, signum: int, frame: Any) -> None:
        self._sigterm_received = True
        self._stop_reason = "sigterm"

    def __enter__(self) -> "SigtermGuard":
        self._start_time = time.monotonic()
        if threading.current_thread() is threading.main_thread():
            try:
                self._prev_handler = signal.getsignal(signal.SIGTERM)
                signal.signal(signal.SIGTERM, self._handle_sigterm)
                self._registered = True
            except (ValueError, OSError):
                self._registered = False
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._registered and threading.current_thread() is threading.main_thread():
            try:
                signal.signal(signal.SIGTERM, self._prev_handler)
            except (ValueError, OSError):
                pass
            self._registered = False

    def elapsed_seconds(self) -> float:
        return time.monotonic() - self._start_time

    def request_stop(self, reason: str = "manual") -> None:
        self._manual_stop = True
        self._stop_reason = str(reason)

    @property
    def sigterm_received(self) -> bool:
        return self._sigterm_received

    @property
    def wall_clock_exceeded(self) -> bool:
        return self.elapsed_seconds() >= self.max_wall_seconds

    @property
    def should_stop(self) -> bool:
        if self._sigterm_received:
            self._stop_reason = "sigterm"
            return True
        if self._manual_stop:
            return True
        if self.wall_clock_exceeded:
            self._stop_reason = "wall_clock_limit"
            return True
        return False

    @property
    def stop_reason(self) -> Optional[str]:
        if self.should_stop:
            return self._stop_reason
        return None


def checkpoint_path_for(config: ShardConfig) -> Path:
    return Path(config.checkpoint_dir) / config.shard_id / "ckpt_latest.pt"


def done_path_for(config: ShardConfig) -> Path:
    return Path(config.output_dir) / f"{config.shard_id}.done.json"


def _make_grad_scaler(
    device: torch.device,
    use_amp_bf16: bool,
    use_amp_fp16: bool = False,
) -> torch.amp.GradScaler:
    """Create CUDA GradScaler strictly disabled when bf16 is active (HB-V2-5).

    `bfloat16` has the same exponent range as `float32` and does not use gradient
    scaling; enabling GradScaler with bf16 risks CUDA unscale errors on A100.
    """
    enabled = (device.type == "cuda") and bool(use_amp_fp16) and (not bool(use_amp_bf16))
    return torch.amp.GradScaler("cuda", enabled=enabled)


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.10,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup + cosine decay LR scheduler persisted across SIGTERM checkpoints (W-V2-1)."""
    t_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(t_steps * warmup_frac))) if t_steps > 2 else 0

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        denom = max(1, t_steps - warmup_steps)
        progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def save_atomic_checkpoint(
    path: Path | str,
    *,
    epoch: int,
    global_step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[Any],
    telemetry_history: list[dict[str, Any]],
    scheduler: Optional[Any] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "rng_state": capture_rng_state(),
        "telemetry_history": list(telemetry_history),
        "extra": dict(extra) if extra is not None else {},
    }
    return atomic_torch_save(payload, path)


def load_atomic_checkpoint(
    path: Path | str,
    *,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[Any] = None,
    scheduler: Optional[Any] = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    if restore_rng and ckpt.get("rng_state") is not None:
        restore_rng_state(ckpt["rng_state"])
    return ckpt


def check_shard_done(output_dir: Path | str, shard_id: str) -> Optional[dict[str, Any]]:
    """Return validated `.done.json` payload iff all declared outputs exist & SHA-256 match."""
    out_root = Path(output_dir)
    done_path = out_root / f"{shard_id}.done.json"
    if not done_path.exists():
        return None
    try:
        payload = json.loads(done_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    digests = payload.get("output_digests")
    if not isinstance(digests, dict) or not digests:
        return None
    for rel_path, meta in digests.items():
        fp = out_root / rel_path
        if not fp.exists() or not fp.is_file():
            return None
        expected_sha = meta.get("sha256")
        expected_bytes = meta.get("bytes")
        if fp.stat().st_size != expected_bytes:
            return None
        if sha256_file(fp) != expected_sha:
            return None
    return payload


def write_shard_done(
    output_dir: Path | str,
    shard_id: str,
    output_files: Sequence[Path | str],
    *,
    stage: str,
    metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Write `<output_dir>/<shard_id>.done.json` ONLY after all outputs exist & SHA-256 verify."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if not output_files:
        raise ValueError(f"write_shard_done requires at least one output file for shard {shard_id!r}.")

    digests: dict[str, dict[str, Any]] = {}
    for raw_f in output_files:
        fp = Path(raw_f).resolve()
        if not fp.exists() or not fp.is_file():
            raise FileNotFoundError(
                f"Cannot mark shard {shard_id!r} done: missing output file {fp}."
            )
        try:
            rel = fp.relative_to(out_root).as_posix()
        except ValueError:
            rel = fp.name
        sha_first = sha256_file(fp)
        n_bytes = int(fp.stat().st_size)
        # Re-verify digest stability before sealing .done.json
        if sha256_file(fp) != sha_first:
            raise RuntimeError(f"Unstable SHA-256 digest while sealing {fp}.")
        digests[rel] = {"sha256": sha_first, "bytes": n_bytes}

    payload = {
        "shard_id": shard_id,
        "stage": stage,
        "status": "completed",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_digests": digests,
        "metadata": metadata or {},
    }
    return atomic_json_write(payload, out_root / f"{shard_id}.done.json")


# ---------------------------------------------------------------------------
# Strict-LOCO Guard, Gradient-Conflict Monitor, Calibration, & GSE25066 Scorer
# ---------------------------------------------------------------------------
def assert_strict_loco_isolation(
    held_out_lineage: str,
    *,
    ssl_cohorts: Optional[Iterable[str]] = None,
    ssl_lineages: Optional[Iterable[str]] = None,
    head3_lineages: Optional[Iterable[str]] = None,
) -> None:
    """Hard-enforce zero leakage of `held_out_lineage` into BOTH 6A SSL and Head 3 training."""
    target = str(held_out_lineage).strip()
    if not target:
        raise ValueError("held_out_lineage must be a non-empty lineage string.")

    tcga_aliases = LOCO_LINEAGE_TO_TCGA_TYPES.get(target, frozenset())
    excluded_cohorts = LOCO_LINEAGE_TO_SSL_COHORTS_EXCLUDED.get(target, frozenset())

    if ssl_cohorts is not None:
        assert_ssl_boundary(
            ssl_cohorts,
            held_out_loco_lineage=target,
            sample_lineages=ssl_lineages,
        )
        # Also catch bare cohort matches like "CPTAC-2:BRCA" or "SCANB.9206"
        for c in ssl_cohorts:
            c_str = str(c).strip()
            if c_str in excluded_cohorts or normalize_cohort_name(c_str) in excluded_cohorts:
                raise ValueError(
                    f"Strict-LOCO violation: SSL cohort {c_str!r} is forbidden when holding out {target!r}."
                )
    elif ssl_lineages is not None:
        leaked_ssl = {
            str(lin)
            for lin in ssl_lineages
            if str(lin).strip() == target or str(lin).strip().upper() in tcga_aliases
        }
        if leaked_ssl:
            raise ValueError(
                f"Strict-LOCO SSL leakage for {target!r}: forbidden lineage(s) {sorted(leaked_ssl)}."
            )

    if head3_lineages is not None:
        leaked_h3 = {
            str(lin)
            for lin in head3_lineages
            if str(lin).strip() == target or str(lin).strip().upper() in tcga_aliases
        }
        if leaked_h3:
            raise ValueError(
                f"Strict-LOCO Head 3 leakage for {target!r}: forbidden lineage(s) {sorted(leaked_h3)}."
            )


class GradientConflictMonitor:
    """Stage 6B-core circuit breaker monitoring cos(g_H1, g_H2) < -0.10 (plan.md §6.1)."""

    def __init__(
        self,
        threshold: float = GRAD_CONFLICT_COS_THRESHOLD,
        patience: int = 2,
        freeze_trunk_on_trigger: bool = False,
    ) -> None:
        self.threshold = float(threshold)
        self.patience = max(1, int(patience))
        self.freeze_trunk_on_trigger = bool(freeze_trunk_on_trigger)
        self.history: list[dict[str, Any]] = []
        self.consecutive_conflicts: int = 0
        self.adapters_activated: bool = False
        self.activated_at_step: Optional[int] = None

    def record(
        self,
        cos_value: float,
        *,
        model: Optional[CaMP1CoreModel] = None,
        step: int = 0,
    ) -> dict[str, Any]:
        c = float(cos_value)
        is_conflict = math.isfinite(c) and (c < self.threshold)
        if is_conflict:
            self.consecutive_conflicts += 1
        else:
            self.consecutive_conflicts = 0

        triggered_now = False
        if (not self.adapters_activated) and (self.consecutive_conflicts >= self.patience):
            self.adapters_activated = True
            self.activated_at_step = int(step)
            triggered_now = True
            if model is not None:
                model.activate_head_adapters(freeze_trunk=self.freeze_trunk_on_trigger)

        entry = {
            "step": int(step),
            "cos_h1_h2": c,
            "is_conflict": is_conflict,
            "consecutive_conflicts": self.consecutive_conflicts,
            "adapters_activated": self.adapters_activated,
            "triggered_now": triggered_now,
        }
        self.history.append(entry)
        return entry


def fit_temperature_scaling(
    raw_log_hazards: torch.Tensor | np.ndarray,
    times: torch.Tensor | np.ndarray,
    events: torch.Tensor | np.ndarray,
    *,
    knots: Sequence[float] = PC_CSH_KNOTS_YEARS,
) -> dict[str, float]:
    """Fit OOF scalar temperature T > 0 on PC-CSH log-hazards minimizing exact PC-CSH NLL."""
    eta_t = torch.as_tensor(raw_log_hazards, dtype=torch.float32)
    t_t = torch.as_tensor(times, dtype=torch.float32)
    e_t = torch.as_tensor(events, dtype=torch.long)
    loss_fn = PiecewiseConstantCSHLoss(knots=knots)

    with torch.no_grad():
        nll_before = float(loss_fn(eta_t, t_t, e_t).item())

    def _obj(temp: float) -> float:
        with torch.no_grad():
            return float(loss_fn(eta_t / float(temp), t_t, e_t).item())

    res = optimize.minimize_scalar(_obj, bounds=(0.25, 4.0), method="bounded")
    best_t = float(res.x) if res.success and math.isfinite(float(res.x)) else 1.0
    nll_after = _obj(best_t)
    return {
        "temperature": best_t,
        "nll_before": nll_before,
        "nll_after": nll_after,
    }


def fit_scanb_none_untreated_intercept(
    raw_log_hazards: torch.Tensor | np.ndarray,
    times: torch.Tensor | np.ndarray,
    events: torch.Tensor | np.ndarray,
    is_train_mask: Sequence[bool] | np.ndarray,
    treat_groups: Sequence[str] | np.ndarray,
    *,
    knots: Sequence[float] = PC_CSH_KNOTS_YEARS,
) -> dict[str, Any]:
    """Fit leak-free SCAN-B `TreatGroup == 'None'` untreated-stratum baseline-hazard intercept (HB-V1-6).

    STRICTLY filters to `is_train_mask & (treat_group == 'None')` so zero validation
    or external test samples ever influence the untreated baseline-hazard shift.
    """
    eta_all = torch.as_tensor(raw_log_hazards, dtype=torch.float32)
    t_all = torch.as_tensor(times, dtype=torch.float32)
    e_all = torch.as_tensor(events, dtype=torch.long)
    tr_mask = np.asarray(is_train_mask, dtype=bool)
    tg_arr = np.asarray([str(x).strip() for x in treat_groups], dtype=object)

    if len(tr_mask) != eta_all.shape[0] or len(tg_arr) != eta_all.shape[0]:
        raise ValueError("Input length mismatch in fit_scanb_none_untreated_intercept.")

    none_train_mask = tr_mask & (tg_arr == "None")
    n_none = int(np.sum(none_train_mask))
    if n_none == 0:
        raise ValueError(
            "No training-fold TreatGroup == 'None' samples available for leak-free untreated intercept!"
        )

    idx = torch.as_tensor(np.flatnonzero(none_train_mask), dtype=torch.long)
    eta_sub = eta_all[idx]
    t_sub = t_all[idx]
    e_sub = e_all[idx]
    loss_fn = PiecewiseConstantCSHLoss(knots=knots)

    with torch.no_grad():
        nll_before = float(loss_fn(eta_sub, t_sub, e_sub).item())

    def _obj(delta_0: float) -> float:
        with torch.no_grad():
            return float(loss_fn(eta_sub + float(delta_0), t_sub, e_sub).item())

    res = optimize.minimize_scalar(_obj, bounds=(-5.0, 5.0), method="bounded")
    best_shift = float(res.x) if res.success and math.isfinite(float(res.x)) else 0.0
    nll_after = _obj(best_shift)
    return {
        "intercept_shift": best_shift,
        "n_train_none": n_none,
        "n_excluded_non_train": int(np.sum(~tr_mask)),
        "nll_before": nll_before,
        "nll_after": nll_after,
        "leak_free_train_only": True,
    }


def score_gse25066_drfs(
    head1_cif: torch.Tensor | np.ndarray,
    head2_cif: Optional[torch.Tensor | np.ndarray] = None,
) -> dict[str, Any]:
    """Score GSE25066 composite DRFS strictly via Head 1 total event `1 - S(tau) = F1 + F2` & Head 2.

    NEVER uses Head 1 `F1` (pure DM) alone because GSE25066 `drfs_1_event_0_censored`
    is a composite distant-recurrence-or-death endpoint (`plan.md` §2 E1.1).
    """
    h1_t = torch.as_tensor(head1_cif, dtype=torch.float32)
    if h1_t.ndim not in (2, 3) or h1_t.shape[1] < 2:
        raise ValueError(
            f"head1_cif must have shape [N, K>=2] or [N, K>=2, T], got {tuple(h1_t.shape)}."
        )
    total_h1 = compute_total_event_prob(h1_t).detach().cpu().numpy()
    f1_only = h1_t[:, 0].detach().cpu().numpy()
    f2_comp = h1_t[:, 1].detach().cpu().numpy()

    h2_total: Optional[np.ndarray] = None
    if head2_cif is not None:
        h2_t = torch.as_tensor(head2_cif, dtype=torch.float32)
        if h2_t.ndim not in (2, 3):
            raise ValueError(
                f"head2_cif must have shape [N, K] or [N, K, T], got {tuple(h2_t.shape)}."
            )
        h2_total = compute_total_event_prob(h2_t).detach().cpu().numpy()

    return {
        "drfs_pred_head1_total": total_h1,
        "head1_f1_only": f1_only,
        "head1_f2_competing": f2_comp,
        "drfs_pred_head2": h2_total,
        "scoring_formula": "1 - S(tau) = F1(tau) + F2(tau)",
        "uses_f1_plus_f2": True,
    }


def move_token_batch_to_device(batch: TokenBatch, device: torch.device) -> TokenBatch:
    def _mv(x: Any) -> Any:
        return x.to(device=device) if isinstance(x, torch.Tensor) else x

    return TokenBatch(
        entity_ids=_mv(batch.entity_ids),
        attn_mask=_mv(batch.attn_mask),
        modality_mask=_mv(batch.modality_mask),
        observed_modality_flags=_mv(batch.observed_modality_flags),
        rna_pathway_subfactors=_mv(batch.rna_pathway_subfactors),
        rna_scalar=_mv(batch.rna_scalar),
        prot_pathway_subfactors=_mv(batch.prot_pathway_subfactors),
        prot_scalar=_mv(batch.prot_scalar),
        phospho_scalar=_mv(batch.phospho_scalar),
        dna_features=_mv(batch.dna_features),
        global_scalar=_mv(batch.global_scalar),
        clinical_scalar=_mv(batch.clinical_scalar),
        clinical_cat_ids=_mv(batch.clinical_cat_ids),
        lineage_ids=_mv(batch.lineage_ids),
        lineage_prior_logits=_mv(batch.lineage_prior_logits),
        sample_ids=batch.sample_ids,
        cohort_names=batch.cohort_names,
    )


def _amp_context(device: torch.device, use_amp_bf16: bool):
    if use_amp_bf16 and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)
    return torch.amp.autocast(device_type="cpu", enabled=False)


# ---------------------------------------------------------------------------
# Reproducibility Ledger & SHA-256 Verifier (`repro.json`)
# ---------------------------------------------------------------------------
def _get_git_commit_sha(repo_root: Optional[Path] = None) -> str:
    cwd = str(repo_root or Path(__file__).resolve().parents[2])
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def write_repro_manifest(
    output_dir: Path | str,
    *,
    seed: int,
    shard_configs: Sequence[ShardConfig | Mapping[str, Any]],
    extra_metadata: Optional[dict[str, Any]] = None,
    repo_root: Optional[Path] = None,
) -> Path:
    """Write `<output_dir>/repro.json` with environment versions, configs, and SHA-256 of all outputs."""
    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    repro_path = out_root / "repro.json"

    tracked_suffixes = (".pt", ".parquet", ".jsonl.gz", ".done.json", ".json")
    files_index: dict[str, dict[str, Any]] = {}
    for fp in sorted(out_root.rglob("*")):
        if not fp.is_file():
            continue
        if fp.resolve() == repro_path.resolve():
            continue
        if ".tmp." in fp.name:
            continue
        if any(fp.name.endswith(suf) for suf in tracked_suffixes):
            rel = fp.relative_to(out_root).as_posix()
            files_index[rel] = {
                "sha256": sha256_file(fp),
                "bytes": int(fp.stat().st_size),
            }

    serialized_configs = [
        dataclasses.asdict(c) if dataclasses.is_dataclass(c) else dict(c)
        for c in shard_configs
    ]
    payload = {
        "schema_version": "camp1_repro_v1",
        "camp1_version": CAMP1_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_sha": _get_git_commit_sha(repo_root),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
        },
        "seed": int(seed),
        "shard_configs": serialized_configs,
        "files": files_index,
        "extra_metadata": extra_metadata or {},
    }
    return atomic_json_write(payload, repro_path)


def verify_repro_manifest(
    repro_path: Path | str,
    *,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Verify 100% SHA-256 and byte-size integrity of every output recorded in `repro.json`."""
    rp = Path(repro_path).resolve()
    if not rp.exists():
        res = {
            "passed": False,
            "verified_count": 0,
            "total_files": 0,
            "missing_files": [str(rp)],
            "mismatched_files": [],
        }
        if raise_on_error:
            raise FileNotFoundError(f"Missing repro manifest: {rp}")
        return res

    payload = json.loads(rp.read_text(encoding="utf-8"))
    out_root = rp.parent
    files_map = payload.get("files", {})
    missing: list[str] = []
    mismatched: list[dict[str, Any]] = []
    verified = 0

    for rel_path, expected in sorted(files_map.items()):
        fp = out_root / rel_path
        if not fp.exists() or not fp.is_file():
            missing.append(rel_path)
            continue
        actual_bytes = int(fp.stat().st_size)
        actual_sha = sha256_file(fp)
        if actual_bytes != int(expected["bytes"]) or actual_sha != str(expected["sha256"]):
            mismatched.append(
                {
                    "file": rel_path,
                    "expected_sha256": expected["sha256"],
                    "actual_sha256": actual_sha,
                    "expected_bytes": expected["bytes"],
                    "actual_bytes": actual_bytes,
                }
            )
        else:
            verified += 1

    passed = (len(missing) == 0) and (len(mismatched) == 0) and (verified == len(files_map)) and (len(files_map) > 0)
    result = {
        "passed": passed,
        "verified_count": verified,
        "total_files": len(files_map),
        "missing_files": missing,
        "mismatched_files": mismatched,
    }
    if raise_on_error and not passed:
        raise ValueError(
            f"repro.json SHA-256 verification FAILED: missing={missing}, mismatched={mismatched}"
        )
    return result


# Derived global entity IDs gated on their parent omics modality
_DERIVED_GLOBAL_PARENT_MODALITY: dict[int, Modality] = {
    GLOBAL_ENTITY_OFFSET + GLOBAL_ENTITY_NAMES.index("RNA_DISPERSION"): Modality.RNA,
    GLOBAL_ENTITY_OFFSET + GLOBAL_ENTITY_NAMES.index("RNA_MEDIAN_IQR"): Modality.RNA,
    GLOBAL_ENTITY_OFFSET + GLOBAL_ENTITY_NAMES.index("PROT_DISPERSION"): Modality.PROTEOMICS,
    GLOBAL_ENTITY_OFFSET + GLOBAL_ENTITY_NAMES.index("PHOSPHO_DISPERSION"): Modality.PHOSPHO,
    GLOBAL_ENTITY_OFFSET + GLOBAL_ENTITY_NAMES.index("DNA_PANEL_COVERAGE_FRAC"): Modality.DNA,
    GLOBAL_ENTITY_OFFSET + GLOBAL_ENTITY_NAMES.index("MUTATION_DRIVER_BURDEN"): Modality.DNA,
}


def slice_tokens_for_modalities(
    tok: SingleSampleTokens,
    *,
    allowed_modalities: Optional[frozenset[Modality] | set[Modality]] = None,
    drop_cancer_type: bool = False,
) -> SingleSampleTokens:
    """Fast zero-[MISSING] token-level view slicer preserving exact N=1 tokenization semantics."""
    allow = allowed_modalities if allowed_modalities is not None else frozenset(Modality)
    mod_mask = tok.modality_mask.copy()
    for m in Modality:
        if m not in allow:
            mod_mask[:, int(m)] = False

    # Drop derived modality globals whose parent modality was masked out
    if len(allow) < N_MODALITIES and len(tok.entity_ids) > 0:
        for pos, eid in enumerate(tok.entity_ids):
            parent = _DERIVED_GLOBAL_PARENT_MODALITY.get(int(eid))
            if parent is not None and parent not in allow:
                mod_mask[pos, int(Modality.GLOBAL)] = False

    keep = mod_mask.any(axis=1)
    if drop_cancer_type and len(tok.entity_ids) > 0:
        keep = keep & (tok.entity_ids != CANCER_TYPE_ENTITY_ID)

    new_eids = tok.entity_ids[keep]
    new_mm = mod_mask[keep]
    obs_flags = new_mm.any(axis=0) if len(new_eids) > 0 else np.zeros(N_MODALITIES, dtype=bool)

    eff_lineage_id = -1 if drop_cancer_type else int(tok.lineage_id)
    if tok.lineage_prior_logits is not None:
        eff_prior = (
            np.zeros(N_TROPISM_TARGETS, dtype=np.float32)
            if drop_cancer_type
            else tok.lineage_prior_logits.copy()
        )
    else:
        eff_prior = None

    return SingleSampleTokens(
        sample_id=tok.sample_id,
        cohort_name=tok.cohort_name,
        entity_ids=new_eids,
        modality_mask=new_mm,
        observed_modality_flags=obs_flags,
        rna_pathway_subfactors=tok.rna_pathway_subfactors[keep] if Modality.RNA in allow else np.zeros((len(new_eids), tok.rna_pathway_subfactors.shape[1]), dtype=np.float32),
        rna_scalar=tok.rna_scalar[keep] if Modality.RNA in allow else np.zeros((len(new_eids), tok.rna_scalar.shape[1]), dtype=np.float32),
        prot_pathway_subfactors=tok.prot_pathway_subfactors[keep] if Modality.PROTEOMICS in allow else np.zeros((len(new_eids), tok.prot_pathway_subfactors.shape[1]), dtype=np.float32),
        prot_scalar=tok.prot_scalar[keep] if Modality.PROTEOMICS in allow else np.zeros((len(new_eids), tok.prot_scalar.shape[1]), dtype=np.float32),
        phospho_scalar=tok.phospho_scalar[keep] if Modality.PHOSPHO in allow else np.zeros((len(new_eids), tok.phospho_scalar.shape[1]), dtype=np.float32),
        dna_features=tok.dna_features[keep] if Modality.DNA in allow else np.zeros((len(new_eids), tok.dna_features.shape[1]), dtype=np.float32),
        global_scalar=tok.global_scalar[keep] if Modality.GLOBAL in allow else np.zeros((len(new_eids), tok.global_scalar.shape[1]), dtype=np.float32),
        clinical_scalar=tok.clinical_scalar[keep] if Modality.CLINICAL in allow else np.zeros((len(new_eids), tok.clinical_scalar.shape[1]), dtype=np.float32),
        clinical_cat_ids=tok.clinical_cat_ids[keep] if Modality.CLINICAL in allow else np.full((len(new_eids),), -1, dtype=np.int64),
        lineage_id=eff_lineage_id,
        lineage_prior_logits=eff_prior,
    )


def _drop_entities_from_token(
    tok: SingleSampleTokens,
    drop_entity_ids: Iterable[int],
) -> SingleSampleTokens:
    """Counterfactually remove specified entity IDs from a SingleSampleTokens object (zero [MISSING] tokens)."""
    drop_set = {int(e) for e in drop_entity_ids}
    if not drop_set or len(tok.entity_ids) == 0:
        return tok
    keep = np.asarray([int(e) not in drop_set for e in tok.entity_ids], dtype=bool)
    if bool(np.all(keep)):
        return tok
    new_eids = tok.entity_ids[keep]
    new_mm = tok.modality_mask[keep]
    obs_flags = new_mm.any(axis=0) if len(new_eids) > 0 else np.zeros(N_MODALITIES, dtype=bool)
    return SingleSampleTokens(
        sample_id=tok.sample_id,
        cohort_name=tok.cohort_name,
        entity_ids=new_eids,
        modality_mask=new_mm,
        observed_modality_flags=obs_flags,
        rna_pathway_subfactors=tok.rna_pathway_subfactors[keep],
        rna_scalar=tok.rna_scalar[keep],
        prot_pathway_subfactors=tok.prot_pathway_subfactors[keep],
        prot_scalar=tok.prot_scalar[keep],
        phospho_scalar=tok.phospho_scalar[keep],
        dna_features=tok.dna_features[keep],
        global_scalar=tok.global_scalar[keep],
        clinical_scalar=tok.clinical_scalar[keep],
        clinical_cat_ids=tok.clinical_cat_ids[keep],
        lineage_id=int(tok.lineage_id),
        lineage_prior_logits=(
            tok.lineage_prior_logits.copy() if tok.lineage_prior_logits is not None else None
        ),
    )


def _load_core_model_from_checkpoint(
    ckpt_path: Path | str,
    *,
    device: torch.device,
    arch_config: Optional[CaMP1ArchConfig] = None,
) -> tuple[CaMP1CoreModel, dict[str, Any], CaMP1ArchConfig]:
    """Load a CaMP-1 survival checkpoint with exact adapter-activation & strict=True parity (HB-V3-1).

    Matches `CaMP1.from_checkpoints()` identically: checks `blob.get("adapters_activated", False)`,
    calls `activate_head_adapters(freeze_trunk=False)` when True, strips any `ssl_heads.*` keys,
    and loads `trunk.*`, `head1.*`, and `head2.*` with `strict=True`.
    """
    blob = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    arch = arch_config or CaMP1ArchConfig(**blob["arch_config"])
    model = arch.build_core_model(include_ssl_heads=False).to(device)
    if bool(blob.get("adapters_activated", False)):
        model.activate_head_adapters(freeze_trunk=False)
    raw_sd = blob["model_state_dict"]
    core_sd = {k: v for k, v in raw_sd.items() if not k.startswith("ssl_heads.")}
    model.load_state_dict(core_sd, strict=True)
    model.eval()
    return model, blob, arch


def _get_base_tokens(
    samples: Sequence[SampleInput | SingleSampleTokens],
    tokenizer: Optional[SingleSampleTokenizer] = None,
    cache: Optional[dict[str, SingleSampleTokens]] = None,
) -> list[SingleSampleTokens]:
    """Tokenize each SampleInput strictly N=1 once, or pass through pre-tokenized SingleSampleTokens."""
    out: list[SingleSampleTokens] = []
    for s in samples:
        if isinstance(s, SingleSampleTokens):
            out.append(s)
            continue
        if cache is not None and s.sample_id in cache:
            out.append(cache[s.sample_id])
        else:
            if tokenizer is None:
                raise ValueError("tokenizer is required when passing raw SampleInput instances.")
            tok = tokenizer.tokenize_sample(s, training=False)
            if cache is not None:
                cache[s.sample_id] = tok
            out.append(tok)
    return out


def _batched_core_forward(
    model: nn.Module,
    tokens: Sequence[SingleSampleTokens],
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp_bf16: bool = True,
    compute_cif_values: bool = True,
    eval_times: Optional[Sequence[float]] = None,
) -> dict[str, torch.Tensor]:
    """Mini-batched OOM-safe inference for CaMP1CoreModel returning fp32 CPU tensors (HB-V2-1)."""
    model.eval()
    bs = max(1, int(batch_size))
    h1_eta_list: list[torch.Tensor] = []
    h2_eta_list: list[torch.Tensor] = []
    h1_cif_list: list[torch.Tensor] = []
    h2_cif_list: list[torch.Tensor] = []
    z_list: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, len(tokens), bs):
            sub = tokens[start : start + bs]
            batch = move_token_batch_to_device(collate_token_batches(sub), device)
            with _amp_context(device, use_amp_bf16):
                out = model(
                    batch,
                    compute_ssl=False,
                    compute_cif_values=compute_cif_values,
                    eval_times=eval_times,
                )
            h1_eta_list.append(out.head1_log_hazards.detach().float().cpu())
            h2_eta_list.append(out.head2_log_hazards.detach().float().cpu())
            z_list.append(out.pooled_z.detach().float().cpu())
            if compute_cif_values and out.head1_cif is not None:
                h1_cif_list.append(out.head1_cif.detach().float().cpu())
            if compute_cif_values and out.head2_cif is not None:
                h2_cif_list.append(out.head2_cif.detach().float().cpu())

    result: dict[str, torch.Tensor] = {
        "head1_log_hazards": torch.cat(h1_eta_list, dim=0),
        "head2_log_hazards": torch.cat(h2_eta_list, dim=0),
        "pooled_z": torch.cat(z_list, dim=0),
    }
    if h1_cif_list:
        result["head1_cif"] = torch.cat(h1_cif_list, dim=0)
    if h2_cif_list:
        result["head2_cif"] = torch.cat(h2_cif_list, dim=0)
    return result


def _batched_tropism_forward(
    model: nn.Module,
    tokens: Sequence[SingleSampleTokens],
    *,
    device: torch.device,
    batch_size: int = 256,
    use_amp_bf16: bool = True,
) -> dict[str, torch.Tensor]:
    """Mini-batched OOM-safe inference for CaMP1Tropism* models returning fp32 CPU tensors (HB-V2-1)."""
    model.eval()
    bs = max(1, int(batch_size))
    logits_list: list[torch.Tensor] = []
    probs_list: list[torch.Tensor] = []
    deltas_list: list[torch.Tensor] = []
    z_list: list[torch.Tensor] = []

    with torch.no_grad():
        for start in range(0, len(tokens), bs):
            sub = tokens[start : start + bs]
            batch = move_token_batch_to_device(collate_token_batches(sub), device)
            with _amp_context(device, use_amp_bf16):
                out = model(batch)
            logits_list.append(out.head3_logits.detach().float().cpu())
            probs_list.append(out.head3_probs.detach().float().cpu())
            deltas_list.append(out.head3_delta.detach().float().cpu())
            z_list.append(out.pooled_z.detach().float().cpu())

    return {
        "head3_logits": torch.cat(logits_list, dim=0),
        "head3_probs": torch.cat(probs_list, dim=0),
        "head3_delta": torch.cat(deltas_list, dim=0),
        "pooled_z": torch.cat(z_list, dim=0),
    }


def _apply_multimae_token_mask(
    batch: TokenBatch,
    *,
    modalities_to_mask: Sequence[Modality],
    mask_ratio: float,
    rng: np.random.Generator,
) -> tuple[TokenBatch, torch.Tensor]:
    """Mask `mask_ratio` of visible entity tokens for genuine MultiMAE reconstruction (HB-V2-5).

    Keeps `entity_ids` & `attn_mask` intact so the model knows *which* entity to
    reconstruct from remaining context, while strictly zeroing observed input features
    and clearing `modality_mask` for the masked modalities at the selected token positions.
    Returns `(masked_batch, mae_mask)` where `mae_mask` is `[B, L]` bool True ONLY on
    strictly masked positions (zero unmasked identity leakage!).
    """
    bsz, seq_len = batch.entity_ids.shape
    eligible = torch.zeros((bsz, seq_len), dtype=torch.bool)
    for m in modalities_to_mask:
        eligible |= batch.attn_mask & batch.modality_mask[..., int(m)]

    mae_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    for b in range(bsz):
        pos = torch.nonzero(eligible[b], as_tuple=False).view(-1).numpy()
        if len(pos) < 2:
            continue
        k = max(1, int(round(len(pos) * float(mask_ratio))))
        k = min(k, len(pos) - 1)  # Always leave >= 1 visible context token
        chosen = rng.choice(pos, size=k, replace=False)
        mae_mask[b, torch.as_tensor(chosen, dtype=torch.long)] = True

    new_mm = batch.modality_mask.clone()
    new_rna_sub = batch.rna_pathway_subfactors.clone()
    new_rna_sca = batch.rna_scalar.clone()
    new_prot_sub = batch.prot_pathway_subfactors.clone()
    new_prot_sca = batch.prot_scalar.clone()
    new_phos_sca = batch.phospho_scalar.clone()
    new_dna_feat = batch.dna_features.clone()

    for m in modalities_to_mask:
        new_mm[..., int(m)] = new_mm[..., int(m)] & (~mae_mask)
        if m == Modality.RNA:
            new_rna_sub[mae_mask] = 0.0
            new_rna_sca[mae_mask] = 0.0
        elif m == Modality.PROTEOMICS:
            new_prot_sub[mae_mask] = 0.0
            new_prot_sca[mae_mask] = 0.0
        elif m == Modality.PHOSPHO:
            new_phos_sca[mae_mask] = 0.0
        elif m == Modality.DNA:
            new_dna_feat[mae_mask] = 0.0

    masked_batch = TokenBatch(
        entity_ids=batch.entity_ids,
        attn_mask=batch.attn_mask,
        modality_mask=new_mm,
        observed_modality_flags=new_mm.any(dim=1),
        rna_pathway_subfactors=new_rna_sub,
        rna_scalar=new_rna_sca,
        prot_pathway_subfactors=new_prot_sub,
        prot_scalar=new_prot_sca,
        phospho_scalar=new_phos_sca,
        dna_features=new_dna_feat,
        global_scalar=batch.global_scalar,
        clinical_scalar=batch.clinical_scalar,
        clinical_cat_ids=batch.clinical_cat_ids,
        lineage_ids=batch.lineage_ids,
        lineage_prior_logits=batch.lineage_prior_logits,
        sample_ids=batch.sample_ids,
        cohort_names=batch.cohort_names,
    )
    return masked_batch, mae_mask


def _align_cross_modal_targets(
    src_batch: TokenBatch,
    dst_batch: TokenBatch,
    *,
    paired_mask: torch.Tensor,
    modality: Modality,
    dst_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align `dst_batch` ground-truth features onto `src_batch` shared entity slots for paired patients."""
    device = dst_tensor.device
    bsz, l_src = src_batch.entity_ids.shape
    l_dst = dst_batch.entity_ids.shape[1]
    feat_dim = dst_tensor.shape[-1]

    if bsz == 0 or l_src == 0 or l_dst == 0:
        return (
            torch.zeros((bsz, l_src, feat_dim), dtype=dst_tensor.dtype, device=device),
            torch.zeros((bsz, l_src), dtype=torch.bool, device=device),
        )

    src_eids = src_batch.entity_ids.to(device=device)
    src_attn = src_batch.attn_mask.to(device=device, dtype=torch.bool)
    dst_eids = dst_batch.entity_ids.to(device=device)
    dst_valid = (
        dst_batch.attn_mask.to(device=device, dtype=torch.bool)
        & dst_batch.modality_mask[..., int(modality)].to(device=device, dtype=torch.bool)
    )
    paired_b = paired_mask.to(device=device, dtype=torch.bool)

    valid_matches = (src_eids.unsqueeze(2) == dst_eids.unsqueeze(1)) & dst_valid.unsqueeze(1)
    aligned_mask = paired_b.unsqueeze(1) & src_attn & valid_matches.any(dim=2)

    # Match reference dict-overwrite semantics: select the last valid `j` per `(b, i)`.
    j_pos = torch.arange(1, l_dst + 1, dtype=torch.int32, device=device).view(1, 1, l_dst)
    last_j = (valid_matches.to(torch.int32) * j_pos).argmax(dim=2)

    gather_idx = last_j.unsqueeze(-1).expand(-1, -1, feat_dim)
    gathered = torch.gather(dst_tensor, dim=1, index=gather_idx)
    zeros = torch.zeros((bsz, l_src, feat_dim), dtype=dst_tensor.dtype, device=device)
    aligned_target = torch.where(aligned_mask.unsqueeze(-1), gathered, zeros)
    return aligned_target, aligned_mask


# ---------------------------------------------------------------------------
# Stage 6A: Permissive CaMP-1 Backbone SSL Pretraining
# ---------------------------------------------------------------------------
def _make_paired_ssl_batches(
    base_tokens: Sequence[SingleSampleTokens],
    *,
    rng: np.random.Generator,
    training: bool = True,
    force_drop_cancer_type: bool = False,
    mask_ratio: float = 0.30,
) -> dict[str, Any]:
    """Create paired (View A = RNA/Multi teacher, View B = DNA student) batches with
    exact `paired_mask` (False for unpaired RNA-only cohorts like SCAN-B!) and
    strictly masked MultiMAE views (zero unmasked identity leakage, HB-V2-5).
    """
    view_a_tokens: list[SingleSampleTokens] = []
    view_b_tokens: list[SingleSampleTokens] = []
    paired_flags: list[bool] = []

    view_a_mods = frozenset({Modality.RNA, Modality.PROTEOMICS, Modality.PHOSPHO, Modality.GLOBAL, Modality.CLINICAL})
    view_b_mods = frozenset({Modality.DNA, Modality.GLOBAL, Modality.CLINICAL})
    fallback_b_mods = frozenset({Modality.RNA, Modality.GLOBAL, Modality.CLINICAL})

    for tok in base_tokens:
        has_rna_or_prot = bool(
            tok.observed_modality_flags[Modality.RNA] or tok.observed_modality_flags[Modality.PROTEOMICS]
        )
        has_dna = bool(tok.observed_modality_flags[Modality.DNA])
        is_genuinely_paired = bool(has_rna_or_prot and has_dna)
        paired_flags.append(is_genuinely_paired)

        mods_a = view_a_mods if has_rna_or_prot else frozenset(Modality)
        mods_b = view_b_mods if is_genuinely_paired else fallback_b_mods
        drop_ct_a = force_drop_cancer_type or (training and float(rng.random()) < 0.50)
        drop_ct_b = force_drop_cancer_type or (training and float(rng.random()) < 0.50)

        view_a_tokens.append(
            slice_tokens_for_modalities(tok, allowed_modalities=mods_a, drop_cancer_type=drop_ct_a)
        )
        view_b_tokens.append(
            slice_tokens_for_modalities(tok, allowed_modalities=mods_b, drop_cancer_type=drop_ct_b)
        )

    target_a = collate_token_batches(view_a_tokens)
    target_b = collate_token_batches(view_b_tokens)
    paired_mask = torch.as_tensor(paired_flags, dtype=torch.bool)

    if training and mask_ratio > 0.0:
        masked_a, mae_mask_a = _apply_multimae_token_mask(
            target_a,
            modalities_to_mask=(Modality.RNA, Modality.PROTEOMICS, Modality.PHOSPHO),
            mask_ratio=mask_ratio,
            rng=rng,
        )
        masked_b, mae_mask_b = _apply_multimae_token_mask(
            target_b,
            modalities_to_mask=(Modality.DNA, Modality.RNA),
            mask_ratio=mask_ratio,
            rng=rng,
        )
    else:
        masked_a = target_a
        masked_b = target_b
        mae_mask_a = torch.zeros_like(target_a.attn_mask)
        mae_mask_b = torch.zeros_like(target_b.attn_mask)

    return {
        "masked_a": masked_a,
        "target_a": target_a,
        "mae_mask_a": mae_mask_a,
        "masked_b": masked_b,
        "target_b": target_b,
        "mae_mask_b": mae_mask_b,
        "paired_mask": paired_mask,
    }


def run_stage_6a_ssl(
    config: ShardConfig,
    *,
    samples: Sequence[SampleInput | SingleSampleTokens],
    tokenizer: Optional[SingleSampleTokenizer] = None,
    arch_config: Optional[CaMP1ArchConfig] = None,
    sample_lineages: Optional[Sequence[str]] = None,
    token_cache: Optional[dict[str, SingleSampleTokens]] = None,
    hook_after_epoch: Optional[Callable[[int, SigtermGuard], None]] = None,
) -> dict[str, Any]:
    """Execute Stage 6A permissive CaMP-1 backbone SSL pretraining with SIGTERM checkpoint/resume."""
    # Idempotent skip if completed and verified
    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    # Strictly enforce Stage 6A SSL zero-leakage boundary (and optional Strict-LOCO isolation)
    cohort_names = [s.cohort_name for s in samples]
    assert_ssl_boundary(
        cohort_names,
        held_out_loco_lineage=config.strict_loco_lineage,
        sample_lineages=sample_lineages,
    )
    if config.strict_loco_lineage is not None:
        assert_strict_loco_isolation(
            config.strict_loco_lineage,
            ssl_cohorts=cohort_names,
            ssl_lineages=sample_lineages,
        )

    set_deterministic_seed(config.seed)
    device = resolve_device(config.device)
    arch = arch_config or (
        CaMP1ArchConfig.compact_smoke() if config.synthetic_smoke else CaMP1ArchConfig.production()
    )
    model = arch.build_core_model(include_ssl_heads=True).to(device)
    base_tokens = _get_base_tokens(samples, tokenizer, cache=token_cache)
    n_samples = len(base_tokens)
    batch_size = max(2, min(config.batch_size, n_samples))
    steps_per_epoch = max(1, n_samples // batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = _build_cosine_warmup_scheduler(optimizer, total_steps=steps_per_epoch * max(1, config.epochs))
    scaler = _make_grad_scaler(device, config.use_amp_bf16)
    ssl_loss_fn = CrossModalSSLLoss()

    ckpt_path = checkpoint_path_for(config)
    start_epoch = 0
    global_step = 0
    telemetry_history: list[dict[str, Any]] = []
    if ckpt_path.exists():
        ckpt = load_atomic_checkpoint(
            ckpt_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            map_location=device,
        )
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        telemetry_history = list(ckpt.get("telemetry_history", []))
    elif config.init_checkpoint is not None:
        init_blob = torch.load(Path(config.init_checkpoint), map_location=device, weights_only=False)
        model.load_state_dict(init_blob["model_state_dict"], strict=False)

    rng = np.random.default_rng(config.seed + start_epoch)
    force_drop_ct = config.strict_loco_lineage is not None

    with SigtermGuard(max_wall_minutes=config.max_wall_minutes) as guard:
        for epoch in range(start_epoch, config.epochs):
            model.train()
            perm = rng.permutation(n_samples)
            ep_losses: list[float] = []
            ep_paired_fracs: list[float] = []
            z_rna_all: list[torch.Tensor] = []
            z_dna_all: list[torch.Tensor] = []

            for b_start in range(0, n_samples, batch_size):
                if guard.should_stop:
                    save_atomic_checkpoint(
                        ckpt_path,
                        epoch=epoch - 1,
                        global_step=global_step,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        scheduler=scheduler,
                        telemetry_history=telemetry_history,
                    )
                    return {
                        "status": "interrupted_resumable",
                        "reason": guard.stop_reason,
                        "shard_id": config.shard_id,
                        "last_completed_epoch": epoch - 1,
                        "global_step": global_step,
                        "checkpoint_path": str(ckpt_path),
                    }

                idx = perm[b_start : b_start + batch_size]
                if len(idx) < 2:
                    continue
                batch_toks = [base_tokens[int(i)] for i in idx]
                ssl_pack = _make_paired_ssl_batches(
                    batch_toks,
                    rng=rng,
                    training=True,
                    force_drop_cancer_type=force_drop_ct,
                    mask_ratio=0.30,
                )
                masked_a = move_token_batch_to_device(ssl_pack["masked_a"], device)
                target_a = move_token_batch_to_device(ssl_pack["target_a"], device)
                mae_mask_a = ssl_pack["mae_mask_a"].to(device)
                masked_b = move_token_batch_to_device(ssl_pack["masked_b"], device)
                target_b = move_token_batch_to_device(ssl_pack["target_b"], device)
                mae_mask_b = ssl_pack["mae_mask_b"].to(device)
                paired_t = ssl_pack["paired_mask"].to(device)

                # Cross-modal targets aligned onto shared entity slots strictly for paired patients
                xmod_dna_tgt, xmod_dna_mask = _align_cross_modal_targets(
                    masked_a, target_b, paired_mask=paired_t, modality=Modality.DNA, dst_tensor=target_b.dna_features
                )
                xmod_rna_tgt, xmod_rna_mask = _align_cross_modal_targets(
                    masked_b, target_a, paired_mask=paired_t, modality=Modality.RNA, dst_tensor=target_a.rna_scalar
                )

                optimizer.zero_grad(set_to_none=True)
                with _amp_context(device, config.use_amp_bf16):
                    out_a = model(masked_a, compute_ssl=True, compute_cif_values=False)
                    out_b = model(masked_b, compute_ssl=True, compute_cif_values=False)

                # Strictly masked MultiMAE (ONLY on masked indices!) + Paired-only InfoNCE/distill/GRL (HB-V2-5)
                mask_rna_mae = mae_mask_a & target_a.attn_mask & target_a.modality_mask[..., Modality.RNA]
                mask_prot_mae = mae_mask_a & target_a.attn_mask & target_a.modality_mask[..., Modality.PROTEOMICS]
                mask_dna_mae = (
                    mae_mask_b
                    & target_b.attn_mask
                    & target_b.modality_mask[..., Modality.DNA]
                    & paired_t.unsqueeze(1)
                )

                loss_dict = ssl_loss_fn(
                    z_view_a=out_a.ssl_proj,
                    z_view_b=out_b.ssl_proj,
                    paired_mask=paired_t,
                    student_dna_z=out_b.pooled_z,
                    teacher_rna_or_multi_z=out_a.pooled_z,  # detached inside CrossModalSSLLoss
                    distill_mask=paired_t,
                    mod_logits_view_a=out_a.mod_adv_logits,
                    mod_targets_view_a=target_a.observed_modality_flags.float(),
                    mod_logits_view_b=out_b.mod_adv_logits,
                    mod_targets_view_b=target_b.observed_modality_flags.float(),
                    same_patient_mask=paired_t,
                    pred_rna=out_a.ssl_recon_rna,
                    target_rna=target_a.rna_scalar,
                    mask_rna=mask_rna_mae,
                    pred_dna=out_b.ssl_recon_dna,
                    target_dna=target_b.dna_features,
                    mask_dna=mask_dna_mae,
                    pred_prot=out_a.ssl_recon_prot,
                    target_prot=target_a.prot_scalar,
                    mask_prot=mask_prot_mae,
                )
                # Cross-modal reconstruction on genuinely paired multi-modal patients
                xmod_loss = ssl_loss_fn.multimae_recon_loss(
                    pred_rna=out_b.ssl_recon_rna if bool(xmod_rna_mask.any()) else None,
                    target_rna=xmod_rna_tgt if bool(xmod_rna_mask.any()) else None,
                    mask_rna=xmod_rna_mask if bool(xmod_rna_mask.any()) else None,
                    pred_dna=out_a.ssl_recon_dna if bool(xmod_dna_mask.any()) else None,
                    target_dna=xmod_dna_tgt if bool(xmod_dna_mask.any()) else None,
                    mask_dna=xmod_dna_mask if bool(xmod_dna_mask.any()) else None,
                )
                loss = loss_dict["total"] + 0.5 * xmod_loss

                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

                global_step += 1
                ep_losses.append(float(loss.detach().cpu().item()))
                ep_paired_fracs.append(float(paired_t.float().mean().item()))
                z_rna_all.append(out_a.pooled_z.detach().float().cpu())
                if bool(paired_t.any()):
                    z_dna_all.append(out_b.pooled_z[paired_t].detach().float().cpu())

            # eRank collapse telemetry (plan.md §6.2)
            z_rna_cat = torch.cat(z_rna_all, dim=0) if z_rna_all else torch.zeros((2, arch.d_model))
            z_dna_cat = torch.cat(z_dna_all, dim=0) if z_dna_all else z_rna_cat
            erank_rna = float(compute_effective_rank(z_rna_cat).item())
            erank_dna = float(compute_effective_rank(z_dna_cat).item())
            erank_ratio = erank_dna / max(erank_rna, 1e-8)

            ep_rec = {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "ssl_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
                "paired_batch_fraction": float(np.mean(ep_paired_fracs)) if ep_paired_fracs else 0.0,
                "erank_rna": erank_rna,
                "erank_dna": erank_dna,
                "erank_dna_to_rna_ratio": erank_ratio,
                "erank_tripwire_triggered": bool(erank_ratio < ERANK_DNA_RNA_MIN_RATIO),
            }
            telemetry_history.append(ep_rec)

            # Atomic epoch checkpoint flush
            save_atomic_checkpoint(
                ckpt_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                scheduler=scheduler,
                telemetry_history=telemetry_history,
            )

            if hook_after_epoch is not None:
                hook_after_epoch(epoch, guard)

            if guard.should_stop and (epoch + 1 < config.epochs):
                return {
                    "status": "interrupted_resumable",
                    "reason": guard.stop_reason,
                    "shard_id": config.shard_id,
                    "last_completed_epoch": int(epoch),
                    "global_step": int(global_step),
                    "checkpoint_path": str(ckpt_path),
                }

    # Modality-Mask-Only shortcut probe on paired views against real lineage/cohort attributes (W-V2-1)
    full_tokens = [
        slice_tokens_for_modalities(t, drop_cancer_type=force_drop_ct) for t in base_tokens
    ]
    mod_flags = np.stack([t.observed_modality_flags for t in full_tokens], axis=0).astype(np.float64)
    # Use real biological/cohort attribute (paired-view only when available so cohort-vs-modality isn't trivial)
    paired_idx = [
        i
        for i, t in enumerate(base_tokens)
        if bool((t.observed_modality_flags[Modality.RNA] or t.observed_modality_flags[Modality.PROTEOMICS]) and t.observed_modality_flags[Modality.DNA])
    ]
    probe_idx = paired_idx if len(paired_idx) >= 6 else list(range(len(base_tokens)))
    probe_flags = mod_flags[probe_idx]
    if sample_lineages is not None and len(sample_lineages) == len(base_tokens):
        probe_lins = [str(sample_lineages[i]) for i in probe_idx]
        top_lin = max(set(probe_lins), key=probe_lins.count)
        y_probe = np.array([1 if lin == top_lin else 0 for lin in probe_lins], dtype=np.int64)
        probe_target_name = f"lineage_is_{top_lin}"
    else:
        probe_cohorts = [str(base_tokens[i].cohort_name) for i in probe_idx]
        top_c = max(set(probe_cohorts), key=probe_cohorts.count)
        y_probe = np.array([1 if c == top_c else 0 for c in probe_cohorts], dtype=np.int64)
        probe_target_name = f"cohort_is_{top_c}"

    if len(np.unique(y_probe)) < 2:
        # Single-lineage/single-cohort pool: verify modality-mask carries zero spurious predictability
        y_probe = np.array([i % 2 for i in range(len(probe_idx))], dtype=np.int64)
        probe_target_name = "single_class_fallback_balanced"
    folds_probe = np.array([i % min(3, len(probe_idx)) for i in range(len(probe_idx))], dtype=np.int64)
    probe_res = run_modality_mask_shortcut_probe(
        observed_modality_flags=probe_flags,
        y_binary=y_probe,
        folds=folds_probe,
        max_auroc=SHORTCUT_PROBE_MAX_AUROC,
        seed=config.seed,
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out_path = out_dir / f"{config.shard_id}_core_ssl.pt"
    telem_out_path = out_dir / f"{config.shard_id}_telemetry.json"

    atomic_torch_save(
        {
            "track": ModelTrack.CAMP1_CORE.value,
            "arch_config": dataclasses.asdict(arch),
            "model_state_dict": model.state_dict(),
            "trunk_sha256": sha256_state_dict(model.trunk.state_dict()),
            "strict_loco_lineage": config.strict_loco_lineage,
            "seed": config.seed,
        },
        model_out_path,
    )
    summary_telem = {
        "shard_id": config.shard_id,
        "stage": config.stage,
        "epochs_completed": config.epochs,
        "global_step": global_step,
        "final_erank_rna": telemetry_history[-1]["erank_rna"] if telemetry_history else 0.0,
        "final_erank_dna": telemetry_history[-1]["erank_dna"] if telemetry_history else 0.0,
        "final_erank_ratio": telemetry_history[-1]["erank_dna_to_rna_ratio"] if telemetry_history else 0.0,
        "shortcut_probe_target": probe_target_name,
        "shortcut_probe_auroc": probe_res.oof_auroc,
        "shortcut_probe_passed": probe_res.passed,
        "history": telemetry_history,
    }
    atomic_json_write(summary_telem, telem_out_path)
    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        [model_out_path, telem_out_path],
        stage=config.stage,
        metadata={
            "shortcut_probe_auroc": probe_res.oof_auroc,
            "final_erank_ratio": summary_telem["final_erank_ratio"],
        },
    )
    return {
        "status": "completed",
        "shard_id": config.shard_id,
        "model_path": str(model_out_path),
        "telemetry_path": str(telem_out_path),
        "done_path": str(done_path),
        "telemetry": summary_telem,
    }


# ---------------------------------------------------------------------------
# Stage 6B-Core: Joint Head 1 + Head 2 PC-CSH (Zero MSK-MET Gradients)
# ---------------------------------------------------------------------------
def run_stage_6b_core(
    config: ShardConfig,
    *,
    samples: Sequence[SampleInput | SingleSampleTokens],
    tokenizer: Optional[SingleSampleTokenizer] = None,
    times: Sequence[float] | np.ndarray,
    events: Sequence[int] | np.ndarray,
    head_indicators: Sequence[int] | np.ndarray,
    is_train_mask: Sequence[bool] | np.ndarray,
    treat_groups: Sequence[str] | np.ndarray,
    sample_lineages: Optional[Sequence[str]] = None,
    arch_config: Optional[CaMP1ArchConfig] = None,
    grad_conflict_log_interval: int = 1,
    grad_conflict_patience: int = 2,
    token_cache: Optional[dict[str, SingleSampleTokens]] = None,
    hook_after_epoch: Optional[Callable[[int, SigtermGuard], None]] = None,
) -> dict[str, Any]:
    """Execute Stage 6B-core joint Head 1 + Head 2 PC-CSH training (zero MSK-MET gradients)."""
    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    # Strictly forbid MSK-MET or locked external cohorts from entering the permissive CaMP-1 survival trunk
    assert_ssl_boundary(
        [s.cohort_name for s in samples],
        held_out_loco_lineage=config.strict_loco_lineage,
        sample_lineages=sample_lineages,
    )

    set_deterministic_seed(config.seed)
    device = resolve_device(config.device)
    arch = arch_config or (
        CaMP1ArchConfig.compact_smoke() if config.synthetic_smoke else CaMP1ArchConfig.production()
    )
    model = arch.build_core_model(include_ssl_heads=True).to(device)

    ckpt_path = checkpoint_path_for(config)
    if (not ckpt_path.exists()) and config.init_checkpoint is not None:
        init_blob = torch.load(Path(config.init_checkpoint), map_location=device, weights_only=False)
        model.load_state_dict(init_blob["model_state_dict"], strict=False)

    times_arr = np.asarray(times, dtype=np.float32)
    events_arr = np.asarray(events, dtype=np.int64)
    head_arr = np.asarray(head_indicators, dtype=np.int64)
    train_mask = np.asarray(is_train_mask, dtype=bool)
    treat_arr = np.asarray([str(x).strip() for x in treat_groups], dtype=object)

    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(~train_mask)
    if len(val_idx) == 0:
        val_idx = train_idx

    base_tokens = _get_base_tokens(samples, tokenizer, cache=token_cache)
    batch_size = max(4, min(config.batch_size, len(train_idx)))
    steps_per_epoch = max(1, (len(train_idx) + batch_size - 1) // batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = _build_cosine_warmup_scheduler(optimizer, total_steps=steps_per_epoch * max(1, config.epochs))
    scaler = _make_grad_scaler(device, config.use_amp_bf16)
    pc_csh_loss = PiecewiseConstantCSHLoss(knots=PC_CSH_KNOTS_YEARS)
    gc_monitor = GradientConflictMonitor(
        threshold=GRAD_CONFLICT_COS_THRESHOLD,
        patience=grad_conflict_patience,
    )

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    best_state_dict: Optional[dict[str, torch.Tensor]] = None
    telemetry_history: list[dict[str, Any]] = []
    if ckpt_path.exists():
        ckpt = load_atomic_checkpoint(
            ckpt_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            map_location=device,
        )
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        telemetry_history = list(ckpt.get("telemetry_history", []))
        extra = ckpt.get("extra", {})
        best_val_loss = float(extra.get("best_val_loss", float("inf")))
        if extra.get("best_model_state_dict") is not None:
            best_state_dict = extra["best_model_state_dict"]
        if extra.get("adapters_activated"):
            model.activate_head_adapters(freeze_trunk=False)
            gc_monitor.adapters_activated = True

    rng = np.random.default_rng(config.seed + start_epoch)

    # Select trunk parameters for gradient-conflict cosine telemetry
    trunk_params = [p for p in model.trunk.perceiver.parameters() if p.requires_grad]
    if not trunk_params:
        trunk_params = [p for p in model.trunk.parameters() if p.requires_grad]

    val_tokens = [base_tokens[int(i)] for i in val_idx]
    val_times_t = torch.as_tensor(times_arr[val_idx], dtype=torch.float32)
    val_events_t = torch.as_tensor(events_arr[val_idx], dtype=torch.long)
    val_heads_t = torch.as_tensor(head_arr[val_idx], dtype=torch.long)

    with SigtermGuard(max_wall_minutes=config.max_wall_minutes) as guard:
        for epoch in range(start_epoch, config.epochs):
            model.train()
            perm = rng.permutation(train_idx)
            ep_h1_losses: list[float] = []
            ep_h2_losses: list[float] = []
            ep_cos: list[float] = []

            for b_start in range(0, len(perm), batch_size):
                if guard.should_stop:
                    save_atomic_checkpoint(
                        ckpt_path,
                        epoch=epoch - 1,
                        global_step=global_step,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        scheduler=scheduler,
                        telemetry_history=telemetry_history,
                        extra={
                            "adapters_activated": gc_monitor.adapters_activated,
                            "best_val_loss": best_val_loss,
                            "best_model_state_dict": best_state_dict,
                        },
                    )
                    return {
                        "status": "interrupted_resumable",
                        "reason": guard.stop_reason,
                        "shard_id": config.shard_id,
                        "last_completed_epoch": epoch - 1,
                        "global_step": global_step,
                        "checkpoint_path": str(ckpt_path),
                    }

                b_idx = perm[b_start : b_start + batch_size]
                toks = [
                    slice_tokens_for_modalities(
                        base_tokens[int(i)],
                        drop_cancer_type=(float(rng.random()) < 0.50),
                    )
                    for i in b_idx
                ]
                batch = move_token_batch_to_device(collate_token_batches(toks), device)
                b_times = torch.as_tensor(times_arr[b_idx], dtype=torch.float32, device=device)
                b_events = torch.as_tensor(events_arr[b_idx], dtype=torch.long, device=device)
                b_heads = torch.as_tensor(head_arr[b_idx], dtype=torch.long, device=device)
                mask_h1 = b_heads == 1
                mask_h2 = b_heads == 2

                optimizer.zero_grad(set_to_none=True)
                with _amp_context(device, config.use_amp_bf16):
                    out = model(batch, compute_ssl=False, compute_cif_values=False)

                loss_h1 = pc_csh_loss(out.head1_log_hazards, b_times, b_events, sample_mask=mask_h1)
                loss_h2 = pc_csh_loss(out.head2_log_hazards, b_times, b_events, sample_mask=mask_h2)

                # Monitor cos(g_H1, g_H2) on shared trunk every N steps when both heads present
                if (
                    (global_step % max(1, grad_conflict_log_interval) == 0)
                    and bool(mask_h1.any())
                    and bool(mask_h2.any())
                    and trunk_params
                ):
                    g1 = torch.autograd.grad(
                        loss_h1, trunk_params, retain_graph=True, allow_unused=True
                    )
                    g2 = torch.autograd.grad(
                        loss_h2, trunk_params, retain_graph=True, allow_unused=True
                    )
                    cos_val = float(compute_gradient_cosine(g1, g2).item())
                    gc_monitor.record(cos_val, model=model, step=global_step)
                    ep_cos.append(cos_val)

                total_loss = loss_h1 + loss_h2
                if scaler.is_enabled():
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

                global_step += 1
                if bool(mask_h1.any()):
                    ep_h1_losses.append(float(loss_h1.detach().cpu().item()))
                if bool(mask_h2.any()):
                    ep_h2_losses.append(float(loss_h2.detach().cpu().item()))

            # Mini-batched validation loss & best-val checkpoint selection (W-V2-1, HB-V2-1)
            val_out = _batched_core_forward(
                model,
                val_tokens,
                device=device,
                batch_size=config.batch_size,
                use_amp_bf16=config.use_amp_bf16,
                compute_cif_values=False,
            )
            val_loss = float(
                (
                    pc_csh_loss(val_out["head1_log_hazards"], val_times_t, val_events_t, sample_mask=(val_heads_t == 1))
                    + pc_csh_loss(val_out["head2_log_hazards"], val_times_t, val_events_t, sample_mask=(val_heads_t == 2))
                ).item()
            )
            if math.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            telemetry_history.append(
                {
                    "epoch": int(epoch),
                    "global_step": int(global_step),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "loss_h1": float(np.mean(ep_h1_losses)) if ep_h1_losses else 0.0,
                    "loss_h2": float(np.mean(ep_h2_losses)) if ep_h2_losses else 0.0,
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                    "mean_cos_h1_h2": float(np.mean(ep_cos)) if ep_cos else 0.0,
                    "adapters_activated": bool(gc_monitor.adapters_activated),
                }
            )
            save_atomic_checkpoint(
                ckpt_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                scheduler=scheduler,
                telemetry_history=telemetry_history,
                extra={
                    "adapters_activated": gc_monitor.adapters_activated,
                    "best_val_loss": best_val_loss,
                    "best_model_state_dict": best_state_dict,
                },
            )
            if hook_after_epoch is not None:
                hook_after_epoch(epoch, guard)
            if guard.should_stop and (epoch + 1 < config.epochs):
                return {
                    "status": "interrupted_resumable",
                    "reason": guard.stop_reason,
                    "shard_id": config.shard_id,
                    "last_completed_epoch": int(epoch),
                    "global_step": int(global_step),
                    "checkpoint_path": str(ckpt_path),
                }

    # Restore best-validation checkpoint weights before OOF calibration & saving (W-V2-1)
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict, strict=True)

    # Mini-batched OOF & Train predictions for temperature scaling & leak-free SCAN-B None intercept (HB-V2-1)
    all_out = _batched_core_forward(
        model,
        base_tokens,
        device=device,
        batch_size=config.batch_size,
        use_amp_bf16=config.use_amp_bf16,
        compute_cif_values=True,
    )
    h1_eta_all = all_out["head1_log_hazards"]
    h2_eta_all = all_out["head2_log_hazards"]
    h1_cif_all = all_out["head1_cif"].numpy()
    h2_cif_all = all_out["head2_cif"].numpy()

    # OOF temperature scaling strictly on validation Head 1 samples (falling back to all val)
    val_h1_mask = (~train_mask) & (head_arr == 1)
    if not np.any(val_h1_mask):
        val_h1_mask = ~train_mask if np.any(~train_mask) else (head_arr == 1)
    temp_fit = fit_temperature_scaling(
        h1_eta_all[val_h1_mask],
        times_arr[val_h1_mask],
        events_arr[val_h1_mask],
    )

    # Leak-free SCAN-B None untreated-stratum baseline-hazard intercept (strictly training-fold None!)
    scanb_none_fit = fit_scanb_none_untreated_intercept(
        raw_log_hazards=h1_eta_all,
        times=times_arr,
        events=events_arr,
        is_train_mask=train_mask,
        treat_groups=treat_arr,
    )

    # Build OOF prediction table (tau = 5.0 yr is index 6 in PC_CSH_KNOTS_YEARS)
    tau5_idx = list(PC_CSH_KNOTS_YEARS).index(5.0)
    oof_df = pd.DataFrame(
        {
            "sample_id": [s.sample_id for s in samples],
            "cohort_name": [s.cohort_name for s in samples],
            "is_train": train_mask.astype(bool),
            "treat_group": treat_arr.astype(str),
            "head": head_arr,
            "time_years": times_arr,
            "event_cr": events_arr,
            "head1_cif_k1_5yr": h1_cif_all[:, 0, tau5_idx],
            "head1_cif_k2_5yr": h1_cif_all[:, 1, tau5_idx],
            "head2_cif_k1_5yr": h2_cif_all[:, 0, tau5_idx],
        }
    )

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out_path = out_dir / f"{config.shard_id}_core_model.pt"
    oof_out_path = out_dir / f"{config.shard_id}_oof.parquet"
    cal_out_path = out_dir / f"{config.shard_id}_calibration.json"

    trunk_sha = sha256_state_dict(model.trunk.state_dict())
    atomic_torch_save(
        {
            "track": ModelTrack.CAMP1_CORE.value,
            "arch_config": dataclasses.asdict(arch),
            "model_state_dict": model.state_dict(),
            "trunk_sha256": trunk_sha,
            "adapters_activated": bool(gc_monitor.adapters_activated),
            "temperature": temp_fit["temperature"],
            "scanb_none_intercept": scanb_none_fit["intercept_shift"],
            "seed": config.seed,
        },
        model_out_path,
    )
    atomic_parquet_write(oof_df, oof_out_path)
    cal_payload = {
        "shard_id": config.shard_id,
        "temperature_scaling": temp_fit,
        "scanb_none_untreated_intercept": scanb_none_fit,
        "gradient_conflict": {
            "threshold": gc_monitor.threshold,
            "adapters_activated": gc_monitor.adapters_activated,
            "activated_at_step": gc_monitor.activated_at_step,
            "n_checks": len(gc_monitor.history),
            "history": gc_monitor.history,
        },
        "trunk_sha256": trunk_sha,
        "telemetry": telemetry_history,
    }
    atomic_json_write(cal_payload, cal_out_path)
    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        [model_out_path, oof_out_path, cal_out_path],
        stage=config.stage,
        metadata={
            "trunk_sha256": trunk_sha,
            "temperature": temp_fit["temperature"],
            "scanb_none_intercept": scanb_none_fit["intercept_shift"],
            "adapters_activated": gc_monitor.adapters_activated,
        },
    )
    return {
        "status": "completed",
        "shard_id": config.shard_id,
        "model_path": str(model_out_path),
        "oof_path": str(oof_out_path),
        "calibration_path": str(cal_out_path),
        "done_path": str(done_path),
        "trunk_sha256": trunk_sha,
        "calibration": cal_payload,
    }


# ---------------------------------------------------------------------------
# Stage 6B-Tropism-Frozen: 100% Frozen Core Trunk + Head 3 on Primary MSK-MET
# ---------------------------------------------------------------------------
def run_stage_6b_tropism_frozen(
    config: ShardConfig,
    *,
    samples: Sequence[SampleInput | SingleSampleTokens],
    tokenizer: Optional[SingleSampleTokenizer] = None,
    targets: np.ndarray,
    target_mask: Optional[np.ndarray] = None,
    is_train_mask: Optional[Sequence[bool] | np.ndarray] = None,
    arch_config: Optional[CaMP1ArchConfig] = None,
    force_drop_cancer_type: bool = False,
    token_cache: Optional[dict[str, SingleSampleTokens]] = None,
    hook_after_epoch: Optional[Callable[[int, SigtermGuard], None]] = None,
) -> dict[str, Any]:
    """Execute Stage 6B-tropism-frozen: 100% frozen Core trunk + trainable Head 3 adapter."""
    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    if config.init_checkpoint is None:
        raise ValueError("Stage 6B-tropism-frozen requires config.init_checkpoint pointing to the CaMP-1 survival checkpoint.")

    set_deterministic_seed(config.seed)
    device = resolve_device(config.device)

    core_blob = torch.load(Path(config.init_checkpoint), map_location=device, weights_only=False)
    arch = arch_config or CaMP1ArchConfig(**core_blob["arch_config"])
    core_model = arch.build_core_model(include_ssl_heads=True).to(device)
    core_model.load_state_dict(core_blob["model_state_dict"], strict=False)

    # Snapshot exact Core trunk bytes BEFORE Head 3 training
    trunk_snapshot_before = {
        k: v.detach().cpu().clone() for k, v in core_model.trunk.state_dict().items()
    }
    trunk_sha_before = sha256_state_dict(trunk_snapshot_before)

    targets_arr = np.asarray(targets, dtype=np.float32)
    if targets_arr.ndim != 2 or targets_arr.shape[1] != N_TROPISM_TARGETS:
        raise ValueError(f"targets must have shape [N, {N_TROPISM_TARGETS}], got {targets_arr.shape}.")
    mask_arr = (
        np.asarray(target_mask, dtype=bool)
        if target_mask is not None
        else np.isfinite(targets_arr)
    )
    train_mask = (
        np.asarray(is_train_mask, dtype=bool)
        if is_train_mask is not None
        else np.ones(len(samples), dtype=bool)
    )
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(~train_mask)
    if len(val_idx) == 0:
        val_idx = train_idx

    # Prevalence initialization for Head 3 bias (strictly on training fold)
    prevalences = []
    for j in range(N_TROPISM_TARGETS):
        valid_j = targets_arr[train_idx][mask_arr[train_idx, j], j]
        prev_j = float(np.mean(valid_j)) if len(valid_j) > 0 else 0.1
        prevalences.append(float(np.clip(prev_j, 1e-4, 1.0 - 1e-4)))

    model = CaMP1TropismFrozenModel(
        core_model=core_model,
        n_heads=arch.n_heads,
        dropout=arch.dropout,
        adapter_hidden_dim=arch.d_model,
        init_prevalences=prevalences,
    ).to(device)
    model.assert_trunk_frozen()

    base_tokens = _get_base_tokens(samples, tokenizer, cache=token_cache)
    batch_size = max(2, min(config.batch_size, len(train_idx)))
    steps_per_epoch = max(1, (len(train_idx) + batch_size - 1) // batch_size)

    optimizer = torch.optim.AdamW(
        model.trainable_parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = _build_cosine_warmup_scheduler(optimizer, total_steps=steps_per_epoch * max(1, config.epochs))
    scaler = _make_grad_scaler(device, config.use_amp_bf16)
    bce_loss = Head3OrganotropismBCELoss()

    ckpt_path = checkpoint_path_for(config)
    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    best_state_dict: Optional[dict[str, torch.Tensor]] = None
    telemetry_history: list[dict[str, Any]] = []
    if ckpt_path.exists():
        ckpt = load_atomic_checkpoint(
            ckpt_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            map_location=device,
        )
        model._lock_trunk()
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        telemetry_history = list(ckpt.get("telemetry_history", []))
        extra = ckpt.get("extra", {})
        best_val_loss = float(extra.get("best_val_loss", float("inf")))
        if extra.get("best_model_state_dict") is not None:
            best_state_dict = extra["best_model_state_dict"]

    rng = np.random.default_rng(config.seed + start_epoch)
    val_toks_eval = [
        slice_tokens_for_modalities(base_tokens[int(i)], drop_cancer_type=force_drop_cancer_type)
        for i in val_idx
    ]
    val_y_t = torch.as_tensor(targets_arr[val_idx], dtype=torch.float32)
    val_m_t = torch.as_tensor(mask_arr[val_idx], dtype=torch.bool)

    with SigtermGuard(max_wall_minutes=config.max_wall_minutes) as guard:
        for epoch in range(start_epoch, config.epochs):
            model.train()
            model.assert_trunk_frozen()
            perm = rng.permutation(train_idx)
            ep_losses: list[float] = []

            for b_start in range(0, len(perm), batch_size):
                if guard.should_stop:
                    save_atomic_checkpoint(
                        ckpt_path,
                        epoch=epoch - 1,
                        global_step=global_step,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        scheduler=scheduler,
                        telemetry_history=telemetry_history,
                        extra={"best_val_loss": best_val_loss, "best_model_state_dict": best_state_dict},
                    )
                    return {
                        "status": "interrupted_resumable",
                        "reason": guard.stop_reason,
                        "shard_id": config.shard_id,
                        "last_completed_epoch": epoch - 1,
                        "global_step": global_step,
                        "checkpoint_path": str(ckpt_path),
                    }

                b_idx = perm[b_start : b_start + batch_size]
                toks = [
                    slice_tokens_for_modalities(
                        base_tokens[int(i)],
                        drop_cancer_type=(force_drop_cancer_type or (float(rng.random()) < 0.50)),
                    )
                    for i in b_idx
                ]
                batch = move_token_batch_to_device(collate_token_batches(toks), device)
                b_y = torch.as_tensor(targets_arr[b_idx], dtype=torch.float32, device=device)
                b_m = torch.as_tensor(mask_arr[b_idx], dtype=torch.bool, device=device)

                optimizer.zero_grad(set_to_none=True)
                with _amp_context(device, config.use_amp_bf16):
                    out = model(batch)
                loss = bce_loss(out.head3_logits, b_y, target_mask=b_m)
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

                model.assert_trunk_frozen()
                global_step += 1
                ep_losses.append(float(loss.detach().cpu().item()))

            # Mini-batched validation loss & best-val checkpoint selection (W-V2-1, HB-V2-1)
            val_out = _batched_tropism_forward(
                model,
                val_toks_eval,
                device=device,
                batch_size=config.batch_size,
                use_amp_bf16=config.use_amp_bf16,
            )
            val_loss = float(bce_loss(val_out["head3_logits"], val_y_t, target_mask=val_m_t).item())
            if math.isfinite(val_loss) and val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            telemetry_history.append(
                {
                    "epoch": int(epoch),
                    "global_step": int(global_step),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "head3_bce": float(np.mean(ep_losses)) if ep_losses else 0.0,
                    "val_head3_bce": val_loss,
                    "best_val_loss": best_val_loss,
                }
            )
            save_atomic_checkpoint(
                ckpt_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                scheduler=scheduler,
                telemetry_history=telemetry_history,
                extra={"best_val_loss": best_val_loss, "best_model_state_dict": best_state_dict},
            )
            if hook_after_epoch is not None:
                hook_after_epoch(epoch, guard)
            if guard.should_stop and (epoch + 1 < config.epochs):
                return {
                    "status": "interrupted_resumable",
                    "reason": guard.stop_reason,
                    "shard_id": config.shard_id,
                    "last_completed_epoch": int(epoch),
                    "global_step": int(global_step),
                    "checkpoint_path": str(ckpt_path),
                }

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict, strict=True)
        model._lock_trunk()

    # HARD ASSERT: trunk weights are 100% byte-identical before & after training!
    model.assert_trunk_frozen()
    trunk_after = model.trunk.state_dict()
    trunk_sha_after = sha256_state_dict(trunk_after)
    if trunk_sha_before != trunk_sha_after:
        raise RuntimeError(
            f"HB-V1-1 VIOLATION: CaMP-1 frozen-trunk Head 3 mutated trunk SHA ({trunk_sha_before} != {trunk_sha_after})!"
        )
    for k, before_t in trunk_snapshot_before.items():
        if not torch.equal(before_t, trunk_after[k].detach().cpu()):
            raise RuntimeError(f"HB-V1-1 VIOLATION: Frozen trunk tensor {k!r} was mutated!")

    # Mini-batched OOM-safe inference predictions for archival (HB-V2-1)
    all_toks = [
        slice_tokens_for_modalities(t, drop_cancer_type=force_drop_cancer_type)
        for t in base_tokens
    ]
    all_out = _batched_tropism_forward(
        model,
        all_toks,
        device=device,
        batch_size=config.batch_size,
        use_amp_bf16=config.use_amp_bf16,
    )
    probs = all_out["head3_probs"].numpy()
    deltas = all_out["head3_delta"].numpy()

    pred_data: dict[str, Any] = {
        "sample_id": [s.sample_id for s in samples],
        "cohort_name": [s.cohort_name for s in samples],
    }
    for j, tname in enumerate(ALL_TROPISM_TARGETS):
        pred_data[f"y_{tname}"] = targets_arr[:, j]
        pred_data[f"prob_{tname}"] = probs[:, j]
        pred_data[f"delta_{tname}"] = deltas[:, j]
    pred_df = pd.DataFrame(pred_data)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out_path = out_dir / f"{config.shard_id}_tropism_frozen.pt"
    oof_out_path = out_dir / f"{config.shard_id}_oof.parquet"

    atomic_torch_save(
        {
            "track": ModelTrack.CAMP1_TROPISM_FROZEN.value,
            "arch_config": dataclasses.asdict(arch),
            "model_state_dict": model.state_dict(),
            "trunk_sha256_before": trunk_sha_before,
            "trunk_sha256_after": trunk_sha_after,
            "trunk_byte_identical": True,
            "seed": config.seed,
        },
        model_out_path,
    )
    atomic_parquet_write(pred_df, oof_out_path)
    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        [model_out_path, oof_out_path],
        stage=config.stage,
        metadata={
            "trunk_byte_identical": True,
            "trunk_sha256": trunk_sha_after,
            "final_head3_bce": telemetry_history[-1]["head3_bce"] if telemetry_history else 0.0,
        },
    )
    return {
        "status": "completed",
        "shard_id": config.shard_id,
        "model_path": str(model_out_path),
        "oof_path": str(oof_out_path),
        "done_path": str(done_path),
        "trunk_byte_identical": True,
        "trunk_sha256_before": trunk_sha_before,
        "trunk_sha256_after": trunk_sha_after,
        "telemetry": telemetry_history,
    }


# ---------------------------------------------------------------------------
# Stage 6B-Tropism-Forked: Co-Regularized Ablation (Source Core Untouched)
# ---------------------------------------------------------------------------
def _compute_paired_alignment_cosine(
    trunk: nn.Module,
    paired_base_tokens: Sequence[SingleSampleTokens],
    device: torch.device,
    seed: int,
    batch_size: int = 256,
    use_amp_bf16: bool = True,
) -> float:
    """Mini-batched mean cross-modal RNA/Multi <-> DNA cosine alignment strictly on paired samples."""
    rng = np.random.default_rng(seed)
    trunk.eval()
    cos_vals: list[torch.Tensor] = []
    bs = max(2, int(batch_size))
    with torch.no_grad():
        for start in range(0, len(paired_base_tokens), bs):
            sub = paired_base_tokens[start : start + bs]
            pack = _make_paired_ssl_batches(sub, rng=rng, training=False, mask_ratio=0.0)
            pm = pack["paired_mask"]
            if not bool(pm.any()):
                continue
            batch_a = move_token_batch_to_device(pack["target_a"], device)
            batch_b = move_token_batch_to_device(pack["target_b"], device)
            with _amp_context(device, use_amp_bf16):
                _, za = trunk(batch_a)
                _, zb = trunk(batch_b)
            cos = F.cosine_similarity(za.float(), zb.float(), dim=-1).cpu()
            cos_vals.append(cos[pm])
    if not cos_vals:
        return 0.0
    return float(torch.cat(cos_vals, dim=0).mean().item())


def run_stage_6b_tropism_forked(
    config: ShardConfig,
    *,
    msk_samples: Sequence[SampleInput | SingleSampleTokens],
    msk_targets: np.ndarray,
    ssl_paired_samples: Sequence[SampleInput | SingleSampleTokens],
    tokenizer: Optional[SingleSampleTokenizer] = None,
    arch_config: Optional[CaMP1ArchConfig] = None,
    ssl_reg_weight: float = 0.5,
    token_cache: Optional[dict[str, SingleSampleTokens]] = None,
    hook_after_epoch: Optional[Callable[[int, SigtermGuard], None]] = None,
) -> dict[str, Any]:
    """Execute Stage 6B-tropism-forked ablation co-regularized with paired TCGA+CPTAC-2 SSL."""
    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    if config.init_checkpoint is None:
        raise ValueError("Stage 6B-tropism-forked requires config.init_checkpoint pointing to the CaMP-1 survival checkpoint.")

    # Verify paired SSL co-regularization pool strictly obeys permissive SSL boundary
    assert_ssl_boundary([s.cohort_name for s in ssl_paired_samples])

    set_deterministic_seed(config.seed)
    device = resolve_device(config.device)

    core_ckpt_path = Path(config.init_checkpoint)
    core_file_sha_before = sha256_file(core_ckpt_path)
    core_blob = torch.load(core_ckpt_path, map_location=device, weights_only=False)
    arch = arch_config or CaMP1ArchConfig(**core_blob["arch_config"])
    core_model = arch.build_core_model(include_ssl_heads=True).to(device)
    core_model.load_state_dict(core_blob["model_state_dict"], strict=False)
    core_trunk_sha_before = sha256_state_dict(core_model.trunk.state_dict())

    msk_base_tokens = _get_base_tokens(msk_samples, tokenizer, cache=token_cache)
    ssl_base_tokens = _get_base_tokens(ssl_paired_samples, tokenizer, cache=token_cache)

    # Reference frozen alignment before forking
    frozen_alignment = _compute_paired_alignment_cosine(
        core_model.trunk,
        ssl_base_tokens,
        device,
        seed=config.seed + 777,
        batch_size=config.batch_size,
        use_amp_bf16=config.use_amp_bf16,
    )

    targets_arr = np.asarray(msk_targets, dtype=np.float32)
    prevalences = [
        float(np.clip(np.mean(targets_arr[:, j]), 1e-4, 1.0 - 1e-4))
        for j in range(N_TROPISM_TARGETS)
    ]

    model = CaMP1TropismForkedModel(
        core_model=core_model,
        n_heads=arch.n_heads,
        dropout=arch.dropout,
        adapter_hidden_dim=arch.d_model,
        init_prevalences=prevalences,
        lambda_adv=arch.lambda_adv,
    ).to(device)

    n_msk = len(msk_samples)
    batch_size = max(2, min(config.batch_size, n_msk))
    steps_per_epoch = max(1, (n_msk + batch_size - 1) // batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = _build_cosine_warmup_scheduler(optimizer, total_steps=steps_per_epoch * max(1, config.epochs))
    scaler = _make_grad_scaler(device, config.use_amp_bf16)
    bce_loss = Head3OrganotropismBCELoss()
    ssl_loss_fn = CrossModalSSLLoss()

    ckpt_path = checkpoint_path_for(config)
    start_epoch = 0
    global_step = 0
    telemetry_history: list[dict[str, Any]] = []
    if ckpt_path.exists():
        ckpt = load_atomic_checkpoint(
            ckpt_path,
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            scheduler=scheduler,
            map_location=device,
        )
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        telemetry_history = list(ckpt.get("telemetry_history", []))

    trunk_params = [p for p in model.trunk.perceiver.parameters() if p.requires_grad]
    rng = np.random.default_rng(config.seed + start_epoch)

    with SigtermGuard(max_wall_minutes=config.max_wall_minutes) as guard:
        for epoch in range(start_epoch, config.epochs):
            model.train()
            perm = rng.permutation(n_msk)
            ep_h3: list[float] = []
            ep_ssl: list[float] = []
            ep_cos: list[float] = []

            for b_start in range(0, n_msk, batch_size):
                if guard.should_stop:
                    save_atomic_checkpoint(
                        ckpt_path,
                        epoch=epoch - 1,
                        global_step=global_step,
                        model=model,
                        optimizer=optimizer,
                        scaler=scaler,
                        scheduler=scheduler,
                        telemetry_history=telemetry_history,
                    )
                    return {
                        "status": "interrupted_resumable",
                        "reason": guard.stop_reason,
                        "shard_id": config.shard_id,
                        "last_completed_epoch": epoch - 1,
                        "global_step": global_step,
                        "checkpoint_path": str(ckpt_path),
                    }

                b_idx = perm[b_start : b_start + batch_size]
                msk_toks = [
                    slice_tokens_for_modalities(
                        msk_base_tokens[int(i)],
                        drop_cancer_type=(float(rng.random()) < 0.50),
                    )
                    for i in b_idx
                ]
                msk_batch = move_token_batch_to_device(collate_token_batches(msk_toks), device)
                b_y = torch.as_tensor(targets_arr[b_idx], dtype=torch.float32, device=device)

                # Paired TCGA + CPTAC-2 SSL co-regularization batch with strict masking & paired_mask (HB-V2-5)
                ssl_idx = rng.choice(
                    len(ssl_base_tokens),
                    size=min(len(ssl_base_tokens), max(2, len(b_idx))),
                    replace=False,
                )
                ssl_batch_sub = [ssl_base_tokens[int(i)] for i in ssl_idx]
                ssl_pack = _make_paired_ssl_batches(
                    ssl_batch_sub, rng=rng, training=True, mask_ratio=0.30
                )
                masked_a = move_token_batch_to_device(ssl_pack["masked_a"], device)
                target_a = move_token_batch_to_device(ssl_pack["target_a"], device)
                mae_mask_a = ssl_pack["mae_mask_a"].to(device)
                masked_b = move_token_batch_to_device(ssl_pack["masked_b"], device)
                target_b = move_token_batch_to_device(ssl_pack["target_b"], device)
                mae_mask_b = ssl_pack["mae_mask_b"].to(device)
                paired_t = ssl_pack["paired_mask"].to(device)

                optimizer.zero_grad(set_to_none=True)
                with _amp_context(device, config.use_amp_bf16):
                    out_h3 = model(msk_batch, compute_ssl=False)
                    out_a = model(masked_a, compute_ssl=True)
                    out_b = model(masked_b, compute_ssl=True)

                loss_h3 = bce_loss(out_h3.head3_logits, b_y)
                loss_ssl = ssl_loss_fn(
                    z_view_a=out_a.ssl_proj,
                    z_view_b=out_b.ssl_proj,
                    paired_mask=paired_t,
                    student_dna_z=out_b.pooled_z,
                    teacher_rna_or_multi_z=out_a.pooled_z,
                    distill_mask=paired_t,
                    mod_logits_view_a=out_a.mod_adv_logits,
                    mod_targets_view_a=target_a.observed_modality_flags.float(),
                    mod_logits_view_b=out_b.mod_adv_logits,
                    mod_targets_view_b=target_b.observed_modality_flags.float(),
                    same_patient_mask=paired_t,
                    pred_rna=out_a.ssl_recon_rna,
                    target_rna=target_a.rna_scalar,
                    mask_rna=mae_mask_a & target_a.attn_mask & target_a.modality_mask[..., Modality.RNA],
                    pred_dna=out_b.ssl_recon_dna,
                    target_dna=target_b.dna_features,
                    mask_dna=mae_mask_b & target_b.attn_mask & target_b.modality_mask[..., Modality.DNA] & paired_t.unsqueeze(1),
                )["total"]

                # Log cos(g_SSL_H1, g_H3) circuit breaker (plan.md §6.1)
                if trunk_params:
                    g_ssl = torch.autograd.grad(
                        loss_ssl, trunk_params, retain_graph=True, allow_unused=True
                    )
                    g_h3 = torch.autograd.grad(
                        loss_h3, trunk_params, retain_graph=True, allow_unused=True
                    )
                    ep_cos.append(float(compute_gradient_cosine(g_ssl, g_h3).item()))

                total_loss = loss_h3 + float(ssl_reg_weight) * loss_ssl
                if scaler.is_enabled():
                    scaler.scale(total_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

                global_step += 1
                ep_h3.append(float(loss_h3.detach().cpu().item()))
                ep_ssl.append(float(loss_ssl.detach().cpu().item()))

            telemetry_history.append(
                {
                    "epoch": int(epoch),
                    "global_step": int(global_step),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "head3_bce": float(np.mean(ep_h3)) if ep_h3 else 0.0,
                    "ssl_loss": float(np.mean(ep_ssl)) if ep_ssl else 0.0,
                    "mean_cos_ssl_h3": float(np.mean(ep_cos)) if ep_cos else 0.0,
                }
            )
            save_atomic_checkpoint(
                ckpt_path,
                epoch=epoch,
                global_step=global_step,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                scheduler=scheduler,
                telemetry_history=telemetry_history,
            )
            if hook_after_epoch is not None:
                hook_after_epoch(epoch, guard)
            if guard.should_stop and (epoch + 1 < config.epochs):
                return {
                    "status": "interrupted_resumable",
                    "reason": guard.stop_reason,
                    "shard_id": config.shard_id,
                    "last_completed_epoch": int(epoch),
                    "global_step": int(global_step),
                    "checkpoint_path": str(ckpt_path),
                }

    # Verify original Core checkpoint (both on disk and in memory) was NEVER mutated!
    core_file_sha_after = sha256_file(core_ckpt_path)
    core_trunk_sha_after = sha256_state_dict(core_model.trunk.state_dict())
    if core_file_sha_before != core_file_sha_after or core_trunk_sha_before != core_trunk_sha_after:
        raise RuntimeError("HB-V1-1 VIOLATION: CaMP-1 (unfrozen-trunk ablation) mutated source permissive checkpoint!")

    forked_alignment = _compute_paired_alignment_cosine(
        model.trunk,
        ssl_base_tokens,
        device,
        seed=config.seed + 777,
        batch_size=config.batch_size,
        use_amp_bf16=config.use_amp_bf16,
    )
    alignment_delta = forked_alignment - frozen_alignment
    lock_frozen = bool(alignment_delta < -0.01)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out_path = out_dir / f"{config.shard_id}_tropism_forked.pt"
    metrics_out_path = out_dir / f"{config.shard_id}_metrics.json"

    atomic_torch_save(
        {
            "track": ModelTrack.CAMP1_TROPISM_FORKED.value,
            "arch_config": dataclasses.asdict(arch),
            "model_state_dict": model.state_dict(),
            "source_core_untouched": True,
            "seed": config.seed,
        },
        model_out_path,
    )
    metrics_payload = {
        "shard_id": config.shard_id,
        "source_core_untouched": True,
        "source_core_sha256": core_file_sha_after,
        "frozen_alignment_cosine": frozen_alignment,
        "forked_alignment_cosine": forked_alignment,
        "alignment_delta_vs_frozen": alignment_delta,
        "lock_frozen_as_sole_head3": lock_frozen,
        "mean_cos_ssl_h3": (
            float(np.mean([h["mean_cos_ssl_h3"] for h in telemetry_history]))
            if telemetry_history
            else 0.0
        ),
        "history": telemetry_history,
    }
    atomic_json_write(metrics_payload, metrics_out_path)
    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        [model_out_path, metrics_out_path],
        stage=config.stage,
        metadata={
            "source_core_untouched": True,
            "alignment_delta_vs_frozen": alignment_delta,
            "lock_frozen_as_sole_head3": lock_frozen,
        },
    )
    return {
        "status": "completed",
        "shard_id": config.shard_id,
        "model_path": str(model_out_path),
        "metrics_path": str(metrics_out_path),
        "done_path": str(done_path),
        "metrics": metrics_payload,
    }


# ---------------------------------------------------------------------------
# Stage 6C-LOCO: Strict Leave-One-Cancer-Out Shard Isolation
# ---------------------------------------------------------------------------
def run_stage_6c_loco(
    config: ShardConfig,
    *,
    ssl_samples: Sequence[SampleInput | SingleSampleTokens],
    ssl_lineages: Sequence[str],
    msk_samples: Sequence[SampleInput | SingleSampleTokens],
    msk_targets: np.ndarray,
    msk_lineages: Sequence[str],
    tokenizer: Optional[SingleSampleTokenizer] = None,
    arch_config: Optional[CaMP1ArchConfig] = None,
    token_cache: Optional[dict[str, SingleSampleTokens]] = None,
) -> dict[str, Any]:
    """Execute Stage 6C Strict-LOCO shard excluding `strict_loco_lineage` from BOTH 6A & Head 3."""
    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    held_out = config.strict_loco_lineage
    if not held_out:
        raise ValueError("Stage 6C-loco requires config.strict_loco_lineage to be specified.")

    tcga_banned = LOCO_LINEAGE_TO_TCGA_TYPES.get(held_out, frozenset())
    excluded_cohorts = LOCO_LINEAGE_TO_SSL_COHORTS_EXCLUDED.get(held_out, frozenset())

    # Filter BOTH 6A SSL pool and Head 3 training pool strictly excluding held-out lineage
    train_ssl_samples: list[SampleInput] = []
    train_ssl_lineages: list[str] = []
    for s, lin in zip(ssl_samples, ssl_lineages):
        c_norm = normalize_cohort_name(s.cohort_name)
        if (
            str(lin) == held_out
            or str(lin).upper() in tcga_banned
            or s.cohort_name in excluded_cohorts
            or c_norm in excluded_cohorts
        ):
            continue
        train_ssl_samples.append(s)
        train_ssl_lineages.append(str(lin))

    train_msk_idx = [i for i, lin in enumerate(msk_lineages) if str(lin) != held_out]
    test_msk_idx = [i for i, lin in enumerate(msk_lineages) if str(lin) == held_out]
    if not train_ssl_samples or not train_msk_idx or not test_msk_idx:
        raise ValueError(
            f"Insufficient samples for Strict-LOCO lineage {held_out!r}: "
            f"ssl_train={len(train_ssl_samples)}, msk_train={len(train_msk_idx)}, msk_test={len(test_msk_idx)}"
        )

    # Hard-assert Strict-LOCO isolation across BOTH SSL and Head 3 training pools
    assert_strict_loco_isolation(
        held_out,
        ssl_cohorts=[s.cohort_name for s in train_ssl_samples],
        ssl_lineages=train_ssl_lineages,
        head3_lineages=[msk_lineages[i] for i in train_msk_idx],
    )

    out_dir = Path(config.output_dir)
    loco_sub_dir = out_dir / f"{config.shard_id}_artifacts"
    loco_sub_dir.mkdir(parents=True, exist_ok=True)

    # 1) SSL-clean 6A backbone on C-1 lineages
    ssl_cfg = ShardConfig(
        shard_id=f"{config.shard_id}_ssl",
        stage="6A",
        track=ModelTrack.CAMP1_CORE,
        seed=config.seed,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        max_wall_minutes=config.max_wall_minutes,
        checkpoint_dir=config.checkpoint_dir,
        output_dir=str(loco_sub_dir),
        strict_loco_lineage=held_out,
        device=config.device,
        use_amp_bf16=config.use_amp_bf16,
        synthetic_smoke=config.synthetic_smoke,
    )
    ssl_res = run_stage_6a_ssl(
        ssl_cfg,
        samples=train_ssl_samples,
        tokenizer=tokenizer,
        arch_config=arch_config,
        sample_lineages=train_ssl_lineages,
        token_cache=token_cache,
    )
    if ssl_res.get("status") == "interrupted_resumable":
        return ssl_res
    ssl_model_path = ssl_res.get("model_path") or str(loco_sub_dir / f"{ssl_cfg.shard_id}_core_ssl.pt")

    # 2) Frozen-trunk Head 3 on C-1 lineages with CANCER_TYPE masked & lineage_prior_logits = 0
    msk_targets_arr = np.asarray(msk_targets, dtype=np.float32)
    h3_cfg = ShardConfig(
        shard_id=f"{config.shard_id}_head3",
        stage="6B-tropism-frozen",
        track=ModelTrack.CAMP1_TROPISM_FROZEN,
        seed=config.seed,
        epochs=config.epochs,
        batch_size=config.batch_size,
        lr=config.lr,
        weight_decay=config.weight_decay,
        max_wall_minutes=config.max_wall_minutes,
        checkpoint_dir=config.checkpoint_dir,
        output_dir=str(loco_sub_dir),
        init_checkpoint=ssl_model_path,
        strict_loco_lineage=held_out,
        device=config.device,
        use_amp_bf16=config.use_amp_bf16,
        synthetic_smoke=config.synthetic_smoke,
    )
    h3_res = run_stage_6b_tropism_frozen(
        h3_cfg,
        samples=[msk_samples[i] for i in train_msk_idx],
        tokenizer=tokenizer,
        targets=msk_targets_arr[train_msk_idx],
        arch_config=arch_config,
        force_drop_cancer_type=True,
        token_cache=token_cache,
    )
    if h3_res.get("status") == "interrupted_resumable":
        return h3_res
    h3_model_path = h3_res.get("model_path") or str(loco_sub_dir / f"{h3_cfg.shard_id}_tropism_frozen.pt")

    # 3) Zero-shot evaluation on held-out lineage (CANCER_TYPE masked, lineage_prior_logits == 0)
    device = resolve_device(config.device)
    blob = torch.load(Path(h3_model_path), map_location=device, weights_only=False)
    arch = arch_config or CaMP1ArchConfig(**blob["arch_config"])
    core_dummy = arch.build_core_model(include_ssl_heads=False).to(device)
    loco_model = CaMP1TropismFrozenModel(
        core_model=core_dummy,
        n_heads=arch.n_heads,
        dropout=arch.dropout,
        adapter_hidden_dim=arch.d_model,
    ).to(device)
    loco_model.load_state_dict(blob["model_state_dict"])
    loco_model.eval()

    test_base = _get_base_tokens([msk_samples[i] for i in test_msk_idx], tokenizer, cache=token_cache)
    test_toks = [
        slice_tokens_for_modalities(t, drop_cancer_type=True)
        for t in test_base
    ]
    # Explicitly assert lineage_prior_logits are zeroed when present
    for t in test_toks:
        if t.lineage_prior_logits is not None and float(np.abs(t.lineage_prior_logits).max()) != 0.0:
            raise AssertionError("Strict-LOCO test batch must have lineage_prior_logits == 0.")

    test_out = _batched_tropism_forward(
        loco_model,
        test_toks,
        device=device,
        batch_size=config.batch_size,
        use_amp_bf16=config.use_amp_bf16,
    )
    test_probs = test_out["head3_probs"].numpy()
    test_y = msk_targets_arr[test_msk_idx]

    organ_aurocs: dict[str, float] = {}
    for organ in CORE_ORGANS:
        j = ALL_TROPISM_TARGETS.index(organ)
        yj = test_y[:, j]
        pj = test_probs[:, j]
        if len(np.unique(yj)) == 2:
            organ_aurocs[organ] = float(roc_auc_score(yj, pj))
        else:
            organ_aurocs[organ] = 0.5
    median_auroc = float(np.median(list(organ_aurocs.values())))
    verdict_e22 = classify_experiment_verdict("E2.2", {"median_strict_loco_auroc": median_auroc})

    pred_rows: dict[str, Any] = {
        "sample_id": [msk_samples[i].sample_id for i in test_msk_idx],
        "held_out_lineage": [held_out] * len(test_msk_idx),
    }
    for j, tname in enumerate(ALL_TROPISM_TARGETS):
        pred_rows[f"y_{tname}"] = test_y[:, j]
        pred_rows[f"prob_{tname}"] = test_probs[:, j]
    pred_df = pd.DataFrame(pred_rows)

    preds_path = out_dir / f"{config.shard_id}_preds.parquet"
    metrics_path = out_dir / f"{config.shard_id}_metrics.json"
    atomic_parquet_write(pred_df, preds_path)
    metrics_payload = {
        "shard_id": config.shard_id,
        "strict_loco_lineage": held_out,
        "n_ssl_train": len(train_ssl_samples),
        "n_head3_train": len(train_msk_idx),
        "n_held_out_eval": len(test_msk_idx),
        "cancer_type_masked": True,
        "lineage_prior_zeroed": True,
        "organ_aurocs": organ_aurocs,
        "median_strict_loco_auroc": median_auroc,
        "verdict_e22": verdict_e22.value,
    }
    atomic_json_write(metrics_payload, metrics_path)
    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        [preds_path, metrics_path],
        stage=config.stage,
        metadata={
            "strict_loco_lineage": held_out,
            "median_strict_loco_auroc": median_auroc,
            "verdict_e22": verdict_e22.value,
        },
    )
    return {
        "status": "completed",
        "shard_id": config.shard_id,
        "preds_path": str(preds_path),
        "metrics_path": str(metrics_path),
        "done_path": str(done_path),
        "metrics": metrics_payload,
    }


# ---------------------------------------------------------------------------
# Stage 6C-ModDrop: 8-Subset Missing-Modality Zero-Retraining Inference Matrix
# ---------------------------------------------------------------------------
def run_stage_6c_moddrop(
    config: ShardConfig,
    *,
    core_checkpoint: Path | str,
    eval_samples: Sequence[SampleInput | SingleSampleTokens],
    eval_times: Sequence[float] | np.ndarray,
    eval_events: Sequence[int] | np.ndarray,
    eval_tau: float,
    eval_taus: Optional[Sequence[float]] = None,
    mask_unstable_ipcw: bool = False,
    tokenizer: Optional[SingleSampleTokenizer] = None,
    arch_config: Optional[CaMP1ArchConfig] = None,
    token_cache: Optional[dict[str, SingleSampleTokens]] = None,
) -> dict[str, Any]:
    """Zero-retraining inference across all 8 pre-registered missing-modality subsets (E1.2)."""
    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    device = resolve_device(config.device)
    model, blob, _arch = _load_core_model_from_checkpoint(
        core_checkpoint, device=device, arch_config=arch_config
    )
    adapters_active = bool(blob.get("adapters_activated", False))

    taus_list = [float(t) for t in (eval_taus if eval_taus is not None else (eval_tau,))]
    if not taus_list:
        raise ValueError("eval_taus must be non-empty.")

    t_arr = np.asarray(eval_times, dtype=np.float64)
    e_arr = np.asarray(eval_events, dtype=np.int64)
    stab_by_tau: dict[str, dict[str, Any]] = {
        f"{tau_v:g}": check_ipcw_stability(t_arr, e_arr, tau=tau_v) for tau_v in taus_list
    }
    primary_stab = stab_by_tau[f"{taus_list[0]:g}"]

    base_eval_tokens = _get_base_tokens(eval_samples, tokenizer, cache=token_cache)
    rows: list[dict[str, Any]] = []
    for subset_name, allowed_mods in MODDROP_SUBSETS.items():
        toks = [
            slice_tokens_for_modalities(t, allowed_modalities=allowed_mods)
            for t in base_eval_tokens
        ]
        out = _batched_core_forward(
            model,
            toks,
            device=device,
            batch_size=config.batch_size,
            use_amp_bf16=config.use_amp_bf16,
            compute_cif_values=True,
            eval_times=taus_list,
        )
        mean_obs = float(np.mean([len(t.entity_ids) for t in toks]))
        for t_idx, tau_v in enumerate(taus_list):
            stab_t = stab_by_tau[f"{tau_v:g}"]
            # Head 2 PFS/RFS risk (or Head 1 DMFS risk) at tau_v
            cif_h2 = out["head2_cif"][:, 0, t_idx].numpy().astype(np.float64)
            cif_h1 = out["head1_cif"][:, 0, t_idx].numpy().astype(np.float64)

            if mask_unstable_ipcw and not bool(stab_t["stable"]):
                auroc_val: Optional[float] = None
                cindex_val: Optional[float] = None
                brier_val: Optional[float] = None
                bss_val: Optional[float] = None
                ipcw_status = "NA_UNSTABLE_IPCW"
            else:
                auroc_val = float(
                    blanche_time_dependent_auc(
                        t_arr, e_arr, cif_h2, tau=tau_v, cause=1, definition="i", enforce_stability=False
                    )
                )
                cindex_val = float(
                    wolbers_truncated_c_index(
                        t_arr, e_arr, cif_h2, tau=tau_v, cause=1, enforce_stability=False
                    )
                )
                brier_val = float(
                    ipcw_brier_score(
                        t_arr, e_arr, cif_h2, tau=tau_v, cause=1, enforce_stability=False
                    )
                )
                bss_val = float(
                    ipcw_brier_skill_score(
                        t_arr, e_arr, cif_h2, tau=tau_v, cause=1, enforce_stability=False
                    )
                )
                ipcw_status = "OK" if bool(stab_t["stable"]) else "UNSTABLE_UNMASKED"

            rows.append(
                {
                    "subset": subset_name,
                    "n_samples": len(eval_samples),
                    "mean_observed_entities": mean_obs,
                    "tau_years": float(tau_v),
                    "ipcw_stable": bool(stab_t["stable"]),
                    "ipcw_status": ipcw_status,
                    "n_at_risk": int(stab_t["n_at_risk"]),
                    "g_tau": float(stab_t["g_tau"]),
                    "blanche_auroc_def_i": auroc_val,
                    "wolbers_cindex": cindex_val,
                    "ipcw_brier": brier_val,
                    "ipcw_bss": bss_val,
                    "mean_pred_h1_cif": float(np.mean(cif_h1)),
                    "mean_pred_h2_cif": float(np.mean(cif_h2)),
                }
            )

    df = pd.DataFrame(rows)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / f"{config.shard_id}_moddrop_matrix.parquet"
    summary_path = out_dir / f"{config.shard_id}_moddrop_summary.json"
    atomic_parquet_write(df, parquet_path)
    atomic_json_write(
        {
            "shard_id": config.shard_id,
            "adapters_activated": adapters_active,
            "n_subsets": len(MODDROP_SUBSETS),
            "taus_years": taus_list,
            "subsets": list(MODDROP_SUBSETS.keys()),
            "ipcw_stability": primary_stab,
            "ipcw_stability_by_tau": stab_by_tau,
            "rows": rows,
        },
        summary_path,
    )
    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        [parquet_path, summary_path],
        stage=config.stage,
        metadata={
            "n_subsets": len(MODDROP_SUBSETS),
            "taus_years": taus_list,
            "adapters_activated": adapters_active,
            "ipcw_stable": bool(primary_stab["stable"]),
        },
    )
    return {
        "status": "completed",
        "shard_id": config.shard_id,
        "matrix_path": str(parquet_path),
        "summary_path": str(summary_path),
        "done_path": str(done_path),
        "matrix_df": df,
    }


# ---------------------------------------------------------------------------
# Stage 6D: External Evaluation, Calibration/UQ/DCA, GSE25066, Tier 2 GEO, E3.1 & E3.3
# ---------------------------------------------------------------------------
TIER2_NONBREAST_GEO_SLUGS: tuple[str, ...] = (
    "gse39582",
    "gse31210",
    "gse50081",
    "gse116918",
    "gse30219",
    "gse65858",
    "gse14333",
    "gse17536",
)


def _eval_core_ensemble_on_tokens(
    member_specs: Sequence[tuple[nn.Module, float, float]],
    tokens: Sequence[SingleSampleTokens],
    *,
    device: torch.device,
    batch_size: int,
    use_amp_bf16: bool,
    tau: float = 5.0,
) -> dict[str, Any]:
    """Evaluate all Core ensemble members on `tokens` and return per-member & averaged CIFs."""
    h1_raw_f1: list[np.ndarray] = []
    h1_same_f1: list[np.ndarray] = []
    h1_raw_total: list[np.ndarray] = []
    h2_raw_f1: list[np.ndarray] = []

    for m_eval, m_temp, m_shift in member_specs:
        out_m = _batched_core_forward(
            m_eval,
            tokens,
            device=device,
            batch_size=batch_size,
            use_amp_bf16=use_amp_bf16,
            compute_cif_values=False,
        )
        t_scale = max(float(m_temp), 1e-4)
        eta1 = out_m["head1_log_hazards"]
        eta2 = out_m["head2_log_hazards"]

        haz1_raw = log_hazards_to_hazards(eta1 / t_scale)
        haz1_same = log_hazards_to_hazards((eta1 / t_scale) + float(m_shift))
        haz2_raw = log_hazards_to_hazards(eta2 / t_scale)

        cif1_raw = compute_cif(haz1_raw, eval_times=[tau])[:, :, 0]  # [N, 2]
        cif1_same = compute_cif(haz1_same, eval_times=[tau])[:, :, 0]  # [N, 2]
        cif2_raw = compute_cif(haz2_raw, eval_times=[tau])[:, :, 0]  # [N, 2]

        h1_raw_f1.append(cif1_raw[:, 0].numpy().astype(np.float64))
        h1_same_f1.append(cif1_same[:, 0].numpy().astype(np.float64))
        h1_raw_total.append(np.clip(cif1_raw[:, 0].numpy() + cif1_raw[:, 1].numpy(), 0.0, 1.0).astype(np.float64))
        h2_raw_f1.append(cif2_raw[:, 0].numpy().astype(np.float64))

    return {
        "n_members": len(member_specs),
        "h1_raw_f1_members": np.stack(h1_raw_f1, axis=0),
        "h1_same_f1_members": np.stack(h1_same_f1, axis=0),
        "h1_raw_total_members": np.stack(h1_raw_total, axis=0),
        "h2_raw_f1_members": np.stack(h2_raw_f1, axis=0),
    }


def _ensemble_mean_and_uq(member_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Return `(mean_prob, epistemic_uq, uq_method)` from `[M, N]` ensemble predictions."""
    mean_p = np.mean(member_probs, axis=0)
    if member_probs.shape[0] >= 2:
        ens_uq = aggregate_deep_ensemble(member_probs)
        return mean_p, ens_uq.js_divergence, "deep_ensemble_js_divergence"
    return mean_p, np.abs(mean_p - float(np.median(mean_p))) + 1e-4, "single_seed_smoke_proxy"


def run_stage_6d_external_eval(
    config: ShardConfig,
    *,
    core_checkpoint: Path | str,
    tropism_checkpoint: Path | str,
    gse2034_data: Mapping[str, Any],
    gse25066_data: Mapping[str, Any],
    metmap_data: Mapping[str, Any],
    depmap_data: Mapping[str, Any],
    gse7390_data: Optional[Mapping[str, Any]] = None,
    tier2_geo_cohorts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    tokenizer: Optional[SingleSampleTokenizer] = None,
    core_checkpoints: Optional[Sequence[Path | str]] = None,
    scanb_none_intercept: float = 0.0,
    temperature: float = 1.0,
    arch_config: Optional[CaMP1ArchConfig] = None,
    n_depmap_nulls: int = 50,
    token_cache: Optional[dict[str, SingleSampleTokens]] = None,
) -> dict[str, Any]:
    """Execute Stage 6D external evaluation, multi-seed ensemble JS UQ, DCA, GSE25066, Tier 2 GEO, E3.1 & E3.3."""
    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    device = resolve_device(config.device)
    ckpt_list = [Path(p) for p in core_checkpoints] if core_checkpoints else [Path(core_checkpoint)]

    member_specs: list[tuple[nn.Module, float, float]] = []
    member_adapters_activated: list[bool] = []
    arch: Optional[CaMP1ArchConfig] = arch_config
    for ck_idx, ck_path in enumerate(ckpt_list):
        m_eval, blob, arch_m = _load_core_model_from_checkpoint(
            ck_path, device=device, arch_config=arch_config
        )
        if ck_idx == 0 and arch is None:
            arch = arch_m
        member_adapters_activated.append(bool(blob.get("adapters_activated", False)))
        m_temp = float(blob.get("temperature", temperature))
        m_shift = float(blob.get("scanb_none_intercept", scanb_none_intercept))
        member_specs.append((m_eval, m_temp, m_shift))
    assert arch is not None

    trop_blob = torch.load(Path(tropism_checkpoint), map_location=device, weights_only=False)
    trop_core_dummy = arch.build_core_model(include_ssl_heads=False).to(device)
    trop_model = CaMP1TropismFrozenModel(
        core_model=trop_core_dummy,
        n_heads=arch.n_heads,
        dropout=arch.dropout,
        adapter_hidden_dim=arch.d_model,
    ).to(device)
    trop_model.load_state_dict(trop_blob["model_state_dict"])
    trop_model.eval()

    raw_pred_records: list[dict[str, Any]] = []
    tau_5yr = 5.0
    dca_pts = np.linspace(DCA_THRESHOLD_RANGES["adjuvant_head1"][0], DCA_THRESHOLD_RANGES["adjuvant_head1"][1], 5)

    def _evaluate_untreated_breast_head1(
        cohort_label: str,
        cohort_data: Mapping[str, Any],
    ) -> dict[str, Any]:
        c_samples = cohort_data["samples"]
        c_times = np.asarray(cohort_data["times"], dtype=np.float64)
        c_events = np.asarray(cohort_data["events"], dtype=np.int64)
        c_toks = _get_base_tokens(c_samples, tokenizer, cache=token_cache)
        ens_out = _eval_core_ensemble_on_tokens(
            member_specs,
            c_toks,
            device=device,
            batch_size=config.batch_size,
            use_amp_bf16=config.use_amp_bf16,
            tau=tau_5yr,
        )
        cif_raw, _, _ = _ensemble_mean_and_uq(ens_out["h1_raw_f1_members"])
        cif_same, uq_same, uq_method = _ensemble_mean_and_uq(ens_out["h1_same_f1_members"])

        cal_raw = austin_competing_risk_calibration(c_times, c_events, cif_raw, tau=tau_5yr, cause=1)
        cal_same = austin_competing_risk_calibration(c_times, c_events, cif_same, tau=tau_5yr, cause=1)
        auc_same = blanche_time_dependent_auc(
            c_times, c_events, cif_same, tau=tau_5yr, cause=1, definition="i", enforce_stability=False
        )
        cidx_same = wolbers_truncated_c_index(
            c_times, c_events, cif_same, tau=tau_5yr, cause=1, enforce_stability=False
        )
        brier_same = ipcw_brier_score(
            c_times, c_events, cif_same, tau=tau_5yr, cause=1, enforce_stability=False
        )
        bss_same = ipcw_brier_skill_score(
            c_times, c_events, cif_same, tau=tau_5yr, cause=1, enforce_stability=False
        )
        uq_res = ipcw_auroc_error_and_aurc(
            c_times, c_events, cif_same, uq_same, tau=tau_5yr, cause=1, enforce_stability=True
        )
        dca_res = competing_risk_dca(c_times, c_events, cif_same, tau=tau_5yr, thresholds=dca_pts, cause=1)

        for s, p_raw, p_same, u_i, t_i, e_i in zip(
            c_samples, cif_raw, cif_same, uq_same, c_times, c_events
        ):
            raw_pred_records.append(
                {
                    "sample_id": s.sample_id,
                    "cohort": cohort_label,
                    "track": ModelTrack.CAMP1_CORE.value,
                    "endpoint": "DMFS_5yr",
                    "time_years": float(t_i),
                    "event": int(e_i),
                    "pred_prob": float(p_same),
                    "pred_prob_cross_era_raw": float(p_raw),
                    "epistemic_uq": float(u_i),
                    "uq_method": uq_method,
                }
            )
        return {
            "n_samples": int(len(c_samples)),
            "auroc_5yr": float(auc_same),
            "wolbers_cindex_5yr": float(cidx_same),
            "ipcw_brier_5yr": float(brier_same),
            "ipcw_bss_5yr": float(bss_same),
            "cross_era_raw_ece": cal_raw["ece"],
            "same_era_scanb_none_ece": cal_same["ece"],
            "same_era_slope": cal_same["slope"],
            "uq_method": uq_method,
            "n_ensemble_members": int(ens_out["n_members"]),
            "ipcw_auroc_error": uq_res["auroc_error"],
            "ipcw_aurc": uq_res["aurc"],
            "ipcw_stable": uq_res["stable"],
            "dca_mean_net_benefit": float(np.mean(dca_res["net_benefit"])),
        }

    # 1) GSE2034 & GSE7390 (Untreated External Breast): Full Multi-Seed Ensemble + SCAN-B None Intercept + JS UQ
    gse2034_summary = _evaluate_untreated_breast_head1("GSE2034", gse2034_data)
    gse7390_summary = (
        _evaluate_untreated_breast_head1("GSE7390", gse7390_data)
        if gse7390_data is not None
        else None
    )

    # 2) GSE25066 (Neoadjuvant DRFS): strictly scored via F1 + F2 with full multi-seed ensemble averaging (W-V2-R2-2)
    g25066_samples = gse25066_data["samples"]
    g25066_times = np.asarray(gse25066_data["times"], dtype=np.float64)
    g25066_events = np.asarray(gse25066_data["events"], dtype=np.int64)
    g25066_toks = _get_base_tokens(g25066_samples, tokenizer, cache=token_cache)
    ens_25066 = _eval_core_ensemble_on_tokens(
        member_specs,
        g25066_toks,
        device=device,
        batch_size=config.batch_size,
        use_amp_bf16=config.use_amp_bf16,
        tau=tau_5yr,
    )
    h1_f1_mean = np.mean(ens_25066["h1_raw_f1_members"], axis=0)
    h1_f2_mean = np.clip(np.mean(ens_25066["h1_raw_total_members"], axis=0) - h1_f1_mean, 0.0, 1.0)
    h2_f1_mean = np.mean(ens_25066["h2_raw_f1_members"], axis=0)
    g25066_scored = score_gse25066_drfs(
        np.stack([h1_f1_mean, h1_f2_mean], axis=1),
        np.stack([h2_f1_mean, np.zeros_like(h2_f1_mean)], axis=1),
    )
    drfs_h1_total, uq_25066, uq_method_25066 = _ensemble_mean_and_uq(ens_25066["h1_raw_total_members"])
    drfs_h2_total = g25066_scored["drfs_pred_head2"].astype(np.float64)
    g25066_auc_h1 = blanche_time_dependent_auc(
        g25066_times, g25066_events, drfs_h1_total, tau=tau_5yr, cause=1, definition="i", enforce_stability=True
    )
    g25066_auc_h2 = blanche_time_dependent_auc(
        g25066_times, g25066_events, drfs_h2_total, tau=tau_5yr, cause=1, definition="i", enforce_stability=True
    )
    for s, p1, p2, f1_only, u_i, t_i, e_i in zip(
        g25066_samples,
        drfs_h1_total,
        drfs_h2_total,
        g25066_scored["head1_f1_only"],
        uq_25066,
        g25066_times,
        g25066_events,
    ):
        raw_pred_records.append(
            {
                "sample_id": s.sample_id,
                "cohort": "GSE25066",
                "track": ModelTrack.CAMP1_CORE.value,
                "endpoint": "DRFS_F1_PLUS_F2_5yr",
                "time_years": float(t_i),
                "event": int(e_i),
                "pred_prob": float(p1),
                "pred_prob_head2": float(p2),
                "pred_prob_f1_only_diagnostic": float(f1_only),
                "epistemic_uq": float(u_i),
                "uq_method": uq_method_25066,
            }
        )

    # 2b) Tier 2 Non-Breast External GEO Cohorts (8 cohorts, full multi-seed ensemble averaging, W-V2-R2-2)
    tier2_geo_summary: dict[str, Any] = {}
    if tier2_geo_cohorts:
        for c_name, c_data in tier2_geo_cohorts.items():
            c_samples = c_data["samples"]
            if len(c_samples) == 0:
                continue
            c_times = np.asarray(c_data["times"], dtype=np.float64)
            c_events = np.asarray(c_data["events"], dtype=np.int64)
            c_head = str(c_data.get("head", HeadName.HEAD2_RFS_PFI.value))
            c_endpoint = str(c_data.get("endpoint", "RFS_5yr"))
            c_toks = _get_base_tokens(c_samples, tokenizer, cache=token_cache)

            ens_c = _eval_core_ensemble_on_tokens(
                member_specs,
                c_toks,
                device=device,
                batch_size=config.batch_size,
                use_amp_bf16=config.use_amp_bf16,
                tau=tau_5yr,
            )
            use_head1 = c_head == HeadName.HEAD1_DMFS.value
            member_arr = ens_c["h1_raw_f1_members"] if use_head1 else ens_c["h2_raw_f1_members"]
            p_mean, uq_c, uq_m_c = _ensemble_mean_and_uq(member_arr)

            stab_c = check_ipcw_stability(c_times, c_events, tau=tau_5yr)
            mask_5yr_na = (not bool(stab_c["stable"])) and (not bool(config.synthetic_smoke))
            if mask_5yr_na:
                auc_c_out: Optional[float] = None
                cidx_c_out: Optional[float] = None
                brier_c_out: Optional[float] = None
                bss_c_out: Optional[float] = None
                ece_c_out: Optional[float] = None
                slope_c_out: Optional[float] = None
                auroc_err_out: Optional[float] = None
                aurc_out: Optional[float] = None
                ipcw_5yr_status = "NA_UNSTABLE_IPCW"
            else:
                auc_c_out = float(
                    blanche_time_dependent_auc(
                        c_times, c_events, p_mean, tau=tau_5yr, cause=1, definition="i", enforce_stability=False
                    )
                )
                cidx_c_out = float(
                    wolbers_truncated_c_index(
                        c_times, c_events, p_mean, tau=tau_5yr, cause=1, enforce_stability=False
                    )
                )
                brier_c_out = float(
                    ipcw_brier_score(
                        c_times, c_events, p_mean, tau=tau_5yr, cause=1, enforce_stability=False
                    )
                )
                bss_c_out = float(
                    ipcw_brier_skill_score(
                        c_times, c_events, p_mean, tau=tau_5yr, cause=1, enforce_stability=False
                    )
                )
                cal_c = austin_competing_risk_calibration(c_times, c_events, p_mean, tau=tau_5yr, cause=1)
                uq_res_c = ipcw_auroc_error_and_aurc(
                    c_times, c_events, p_mean, uq_c, tau=tau_5yr, cause=1, enforce_stability=False
                )
                ece_c_out = cal_c["ece"]
                slope_c_out = cal_c["slope"]
                auroc_err_out = uq_res_c["auroc_error"]
                aurc_out = uq_res_c["aurc"]
                ipcw_5yr_status = "OK" if bool(stab_c["stable"]) else "UNSTABLE_SYNTHETIC"

            # W-V3-5: Stability-safe tau=2.0 yr fallback whenever tau=5.0 yr fails IPCW stability (e.g. GSE65858)
            fallback_2yr: dict[str, Any] = {}
            if not bool(stab_c["stable"]):
                tau_2yr = 2.0
                stab_2yr = check_ipcw_stability(c_times, c_events, tau=tau_2yr)
                ens_c2 = _eval_core_ensemble_on_tokens(
                    member_specs,
                    c_toks,
                    device=device,
                    batch_size=config.batch_size,
                    use_amp_bf16=config.use_amp_bf16,
                    tau=tau_2yr,
                )
                member_arr2 = ens_c2["h1_raw_f1_members"] if use_head1 else ens_c2["h2_raw_f1_members"]
                p_mean2, uq_c2, uq_m_c2 = _ensemble_mean_and_uq(member_arr2)
                cal_2yr = austin_competing_risk_calibration(c_times, c_events, p_mean2, tau=tau_2yr, cause=1)
                uq_res_2yr = ipcw_auroc_error_and_aurc(
                    c_times, c_events, p_mean2, uq_c2, tau=tau_2yr, cause=1, enforce_stability=False
                )
                fallback_2yr = {
                    "ipcw_stable_2yr": bool(stab_2yr["stable"]),
                    "n_at_risk_2yr": int(stab_2yr["n_at_risk"]),
                    "g_tau_2yr": float(stab_2yr["g_tau"]),
                    "auroc_2yr": float(
                        blanche_time_dependent_auc(
                            c_times, c_events, p_mean2, tau=tau_2yr, cause=1, definition="i", enforce_stability=False
                        )
                    ),
                    "wolbers_cindex_2yr": float(
                        wolbers_truncated_c_index(
                            c_times, c_events, p_mean2, tau=tau_2yr, cause=1, enforce_stability=False
                        )
                    ),
                    "ipcw_brier_2yr": float(
                        ipcw_brier_score(
                            c_times, c_events, p_mean2, tau=tau_2yr, cause=1, enforce_stability=False
                        )
                    ),
                    "ipcw_bss_2yr": float(
                        ipcw_brier_skill_score(
                            c_times, c_events, p_mean2, tau=tau_2yr, cause=1, enforce_stability=False
                        )
                    ),
                    "ece_2yr": cal_2yr["ece"],
                    "slope_2yr": cal_2yr["slope"],
                    "ipcw_auroc_error_2yr": uq_res_2yr["auroc_error"],
                    "ipcw_aurc_2yr": uq_res_2yr["aurc"],
                }
                for s, p2_i, u2_i, t_i, e_i in zip(c_samples, p_mean2, uq_c2, c_times, c_events):
                    raw_pred_records.append(
                        {
                            "sample_id": s.sample_id,
                            "cohort": str(c_name),
                            "track": ModelTrack.CAMP1_CORE.value,
                            "endpoint": f"{c_endpoint}_2yr",
                            "time_years": float(t_i),
                            "event": int(e_i),
                            "pred_prob": float(p2_i),
                            "epistemic_uq": float(u2_i),
                            "uq_method": uq_m_c2,
                        }
                    )

            adj_ctx_list = c_data.get("adj_ctx")
            stratum_metrics: dict[str, Any] = {}
            if adj_ctx_list is not None and len(adj_ctx_list) == len(c_samples):
                adj_arr = np.asarray(adj_ctx_list, dtype=object)
                for st_val in ("N", "Y"):
                    m_st = adj_arr == st_val
                    if int(np.sum(m_st)) >= 10 and int(np.sum(c_events[m_st] == 1)) >= 2:
                        stratum_metrics[f"AdjCTX_{st_val}"] = {
                            "n_samples": int(np.sum(m_st)),
                            "auroc_5yr": float(
                                blanche_time_dependent_auc(
                                    c_times[m_st],
                                    c_events[m_st],
                                    p_mean[m_st],
                                    tau=tau_5yr,
                                    cause=1,
                                    definition="i",
                                    enforce_stability=False,
                                )
                            ),
                            "wolbers_cindex_5yr": float(
                                wolbers_truncated_c_index(
                                    c_times[m_st],
                                    c_events[m_st],
                                    p_mean[m_st],
                                    tau=tau_5yr,
                                    cause=1,
                                    enforce_stability=False,
                                )
                            ),
                        }

            tier2_geo_summary[str(c_name)] = {
                "n_samples": int(len(c_samples)),
                "head": c_head,
                "endpoint": c_endpoint,
                "n_ensemble_members": int(ens_c["n_members"]),
                "uq_method": uq_m_c,
                "ipcw_stable": bool(stab_c["stable"]),
                "ipcw_5yr_status": ipcw_5yr_status,
                "n_at_risk_5yr": int(stab_c["n_at_risk"]),
                "g_tau_5yr": float(stab_c["g_tau"]),
                "auroc_5yr": auc_c_out,
                "wolbers_cindex_5yr": cidx_c_out,
                "ipcw_brier_5yr": brier_c_out,
                "ipcw_bss_5yr": bss_c_out,
                "ece_5yr": ece_c_out,
                "slope_5yr": slope_c_out,
                "ipcw_auroc_error": auroc_err_out,
                "ipcw_aurc": aurc_out,
                **fallback_2yr,
                **({"strata": stratum_metrics} if stratum_metrics else {}),
            }

            for s, p_i, u_i, t_i, e_i in zip(c_samples, p_mean, uq_c, c_times, c_events):
                raw_pred_records.append(
                    {
                        "sample_id": s.sample_id,
                        "cohort": str(c_name),
                        "track": ModelTrack.CAMP1_CORE.value,
                        "endpoint": f"{c_endpoint}_5yr",
                        "time_years": float(t_i),
                        "event": int(e_i),
                        "pred_prob": float(p_i),
                        "epistemic_uq": float(u_i),
                        "uq_method": uq_m_c,
                    }
                )

    # 3) E3.1 MetMap 500 4-View CCLE Zero-Shot Evaluation (force_drop_cancer_type=True, mini-batched)
    metmap_samples = metmap_data["samples"]
    mm_base_tokens = _get_base_tokens(metmap_samples, tokenizer, cache=token_cache)
    view_modality_map: dict[str, frozenset[Modality]] = {
        "DNA_IMPACT468": frozenset({Modality.DNA, Modality.GLOBAL}),
        "RNA_only": frozenset({Modality.RNA, Modality.GLOBAL}),
        "RNA_DNA": frozenset({Modality.RNA, Modality.DNA, Modality.GLOBAL}),
        "RNA_DNA_Prot": frozenset({Modality.RNA, Modality.DNA, Modality.PROTEOMICS, Modality.GLOBAL}),
    }
    mm_score_rows: list[dict[str, Any]] = []
    for view_name in DEFAULT_METMAP_VIEWS:
        allowed_m = view_modality_map[view_name]
        v_toks = [
            slice_tokens_for_modalities(
                t,
                allowed_modalities=allowed_m,
                drop_cancer_type=True,
            )
            for t in mm_base_tokens
        ]
        v_out = _batched_tropism_forward(
            trop_model,
            v_toks,
            device=device,
            batch_size=config.batch_size,
            use_amp_bf16=config.use_amp_bf16,
        )
        v_probs = v_out["head3_probs"].numpy()
        v_deltas = v_out["head3_delta"].numpy()
        for s, pr, dl in zip(metmap_samples, v_probs, v_deltas):
            mm_score_rows.append(
                {
                    "depmap_id": s.sample_id,
                    "view": view_name,
                    "p_met": float(pr[0]),
                    "brain": float(dl[1]),
                    "bone": float(dl[2]),
                    "liver": float(dl[3]),
                    "lung": float(dl[4]),
                    "kidney": float(dl[5]),
                }
            )
            if view_name == "RNA_DNA":
                raw_pred_records.append(
                    {
                        "sample_id": s.sample_id,
                        "cohort": "MetMap500",
                        "track": ModelTrack.CAMP1_TROPISM_FROZEN.value,
                        "endpoint": "MetMap_RNA_DNA_p_met",
                        "time_years": None,
                        "event": None,
                        "pred_prob": float(pr[0]),
                    }
                )
    mm_scores_df = pd.DataFrame(mm_score_rows)
    metmap_res = evaluate_metmap_zeroshot(
        scores_df=mm_scores_df,
        metmap_df=metmap_data["metmap_df"],
        annotation_df=metmap_data["annotation_df"],
        views=DEFAULT_METMAP_VIEWS,
        primary_view="RNA_DNA",
    )

    # 4) E3.3 DepMap 24Q4 Chronos Vulnerability Evaluation (Head 3 p_met primary + 4-organ secondary)
    rna_dna_scores = (
        mm_scores_df[mm_scores_df["view"] == "RNA_DNA"]
        .set_index("depmap_id")[["p_met", "brain", "bone", "liver", "lung"]]
    )
    depmap_res = run_depmap_chronos_regression(
        chronos_df=depmap_data["chronos_df"],
        camp1_scores_df=rna_dna_scores,
        growth_rate_series=depmap_data["growth_rate"],
        lineage_series=depmap_data["lineage"],
        origin_series=depmap_data["origin"],
        cn_log2_df=depmap_data["cn_log2_df"],
    )
    univ = apply_symmetric_depmap_universe_filter(
        gene_universe=depmap_data["chronos_df"].columns,
        common_essentials=depmap_data["common_essentials"],
        prolif_genes=depmap_data["prolif_genes"],
        median_log2_tpm=depmap_data["median_log2_tpm"],
    )
    ref_sets = build_direction_split_reference_sets(
        cmgene_genes=depmap_data["cmgene_genes"],
        tsgene_genes=depmap_data["tsgene_genes"],
        eligible_universe=univ,
    )
    gene_stats = depmap_res.primary_df.set_index("gene").join(depmap_data["gene_4d_features"], how="inner")
    null_res = sample_4d_matched_nulls(
        gene_stats_df=gene_stats,
        target_genes=ref_sets.drivers,
        n_nulls=int(n_depmap_nulls),
        seed=config.seed,
        eligible_universe=univ,
    )

    # Binary calibration & DCA check on MetMap high-potential binarization (head3 calibration demo)
    ann_idx = metmap_data["annotation_df"].set_index("depmap_id")
    mm_all5 = metmap_data["metmap_df"][metmap_data["metmap_df"]["target"] == "All 5"].set_index("depmap_id")["mean"]
    common_mm = rna_dna_scores.index.intersection(mm_all5.index)
    y_mm_bin = (mm_all5.loc[common_mm].to_numpy() > float(np.median(mm_all5.loc[common_mm]))).astype(np.int64)
    p_mm_bin = rna_dna_scores.loc[common_mm, "p_met"].to_numpy(dtype=np.float64)
    bin_cal = binary_calibration_metrics(y_mm_bin, p_mm_bin, n_bins=5)
    bin_dca_res = binary_dca(y_mm_bin, p_mm_bin, thresholds=np.array([0.10, 0.20, 0.30]))

    # 5) Raw Per-Patient Prediction Archival (.parquet + .jsonl.gz)
    out_dir = Path(config.output_dir)
    raw_dir = out_dir / "raw_predictions"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_parquet_path = raw_dir / f"{config.shard_id}.parquet"
    raw_jsonl_gz_path = raw_dir / f"{config.shard_id}_audit.jsonl.gz"
    metmap_out_path = out_dir / f"{config.shard_id}_metmap_zeroshot.parquet"
    depmap_out_path = out_dir / f"{config.shard_id}_depmap_chronos.parquet"
    summary_path = out_dir / f"{config.shard_id}_summary.json"

    raw_df = pd.DataFrame(raw_pred_records)
    atomic_parquet_write(raw_df, raw_parquet_path)
    atomic_jsonl_gz_write(raw_pred_records, raw_jsonl_gz_path)
    atomic_parquet_write(metmap_res.results_df, metmap_out_path)
    atomic_parquet_write(depmap_res.primary_df, depmap_out_path)

    summary_payload = {
        "shard_id": config.shard_id,
        "member_adapters_activated": member_adapters_activated,
        "gse2034": gse2034_summary,
        **({"gse7390": gse7390_summary} if gse7390_summary is not None else {}),
        "gse25066": {
            "scoring_formula": g25066_scored["scoring_formula"],
            "uses_f1_plus_f2": True,
            "n_ensemble_members": int(ens_25066["n_members"]),
            "uq_method": uq_method_25066,
            "auroc_head1_f1_plus_f2": float(g25066_auc_h1),
            "auroc_head2": float(g25066_auc_h2),
        },
        **({"tier2_geo": tier2_geo_summary} if tier2_geo_summary else {}),
        "metmap_e3_1": {
            "primary_summary": metmap_res.primary_summary,
            "kidney_control_summary": metmap_res.kidney_control_summary,
            "n_rows": int(len(metmap_res.results_df)),
        },
        "depmap_e3_3": {
            "n_cell_lines": depmap_res.n_cell_lines,
            "n_genes": depmap_res.n_genes,
            "n_joint_secondary_tests": depmap_res.n_joint_secondary_tests,
            "n_hits_fdr_005": int(depmap_res.primary_df["is_dependency_hit"].sum()),
            "matched_null_p": null_res.p_matched,
            "matched_null_nes": null_res.nes,
        },
        "binary_cal_dca": {
            "ece": bin_cal["ece"],
            "dca_mean_nb": float(np.mean(bin_dca_res["net_benefit"])),
        },
        "n_raw_predictions_archived": len(raw_pred_records),
    }
    atomic_json_write(summary_payload, summary_path)

    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        [raw_parquet_path, raw_jsonl_gz_path, metmap_out_path, depmap_out_path, summary_path],
        stage=config.stage,
        metadata={
            "n_raw_predictions": len(raw_pred_records),
            "gse25066_uses_f1_plus_f2": True,
        },
    )
    return {
        "status": "completed",
        "shard_id": config.shard_id,
        "raw_parquet_path": str(raw_parquet_path),
        "raw_jsonl_gz_path": str(raw_jsonl_gz_path),
        "summary_path": str(summary_path),
        "done_path": str(done_path),
        "summary": summary_payload,
    }


# ---------------------------------------------------------------------------
# Stage 6D-Controls-E32: $0 CPU Controls (Venet/meta-PCNA, GENE_PANEL, E3.2, W-V3-4)
# ---------------------------------------------------------------------------
def _compute_n1_singscore_series(
    expr_df: pd.DataFrame,
    gene_symbols: Sequence[str],
) -> np.ndarray:
    """Compute strictly N=1 singscore for `gene_symbols` on `expr_df` (samples x genes)."""
    ranks, n_valid = _precompute_sample_ranks_n1(expr_df.to_numpy(dtype=np.float64))
    col_map = {str(c).upper(): idx for idx, c in enumerate(expr_df.columns)}
    hit_idx = np.asarray(
        [col_map[str(g).upper()] for g in dict.fromkeys(gene_symbols) if str(g).upper() in col_map],
        dtype=np.int64,
    )
    if len(hit_idx) == 0:
        raise ValueError("Zero overlapping genes found when computing N=1 singscore.")
    return _singscore_from_ranks(ranks, n_valid, hit_idx)


def _ablate_pathways_on_tokens(
    model: nn.Module,
    tokens: Sequence[SingleSampleTokens],
    pathway_eids: Sequence[int],
    vocab: EntityVocabulary,
    *,
    head_idx: int,
    tau: float,
    device: torch.device,
    batch_size: int,
    use_amp_bf16: bool,
) -> tuple[pd.Series, dict[str, np.ndarray], dict[str, int]]:
    """Counterfactual zero-masking attribution Delta_p = f(x) - f(x_{-p}) on SingleSampleTokens."""
    if len(tokens) == 0:
        return pd.Series(dtype=np.float64), {}, {}
    base_out = _batched_core_forward(
        model,
        tokens,
        device=device,
        batch_size=batch_size,
        use_amp_bf16=use_amp_bf16,
        compute_cif_values=True,
        eval_times=[float(tau)],
    )
    key = "head1_cif" if int(head_idx) == 1 else "head2_cif"
    base_pred = base_out[key][:, 0, 0].numpy().astype(np.float64)
    eid_sets = [set(t.entity_ids.tolist()) for t in tokens]

    mean_map: dict[str, float] = {}
    per_sample_map: dict[str, np.ndarray] = {}
    obs_counts: dict[str, int] = {}

    for eid in pathway_eids:
        pname = str(vocab.pathway_names[int(eid)])
        obs_idx = [i for i, es in enumerate(eid_sets) if int(eid) in es]
        obs_counts[pname] = len(obs_idx)
        deltas_all = np.zeros(len(tokens), dtype=np.float64)
        if obs_idx:
            cf_toks = [_drop_entities_from_token(tokens[i], (int(eid),)) for i in obs_idx]
            cf_out = _batched_core_forward(
                model,
                cf_toks,
                device=device,
                batch_size=batch_size,
                use_amp_bf16=use_amp_bf16,
                compute_cif_values=True,
                eval_times=[float(tau)],
            )
            cf_pred = cf_out[key][:, 0, 0].numpy().astype(np.float64)
            obs_deltas = base_pred[obs_idx] - cf_pred
            deltas_all[obs_idx] = obs_deltas
            mean_map[pname] = float(np.mean(obs_deltas))
        else:
            mean_map[pname] = float("nan")
        per_sample_map[pname] = deltas_all

    return pd.Series(mean_map, dtype=np.float64), per_sample_map, obs_counts


def _is_unlogged_linear_expression(expr_df: pd.DataFrame) -> bool:
    """Detect unlogged linear expression matrices (e.g. SCAN-B linear FPKM, GSE2034 MAS5).

    Already-log2 matrices (e.g. GSE7390 RMA, log2(TPM+1)) satisfy q99 <= 20 and max <= 30;
    unlogged linear FPKM/MAS5 cohorts exceed q99 > 30 and max > 50 (typically 10^2-10^5).
    """
    arr = expr_df.to_numpy(dtype=np.float64, copy=False)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return False
    return bool(float(np.quantile(finite, 0.99)) > 30.0 or float(np.max(finite)) > 50.0)


def _harmonize_expr_log2(expr_df: pd.DataFrame) -> pd.DataFrame:
    """Harmonize unlogged linear cohorts via log2(clip(x, 0) + 1); idempotent on log2 data."""
    if not _is_unlogged_linear_expression(expr_df):
        return expr_df
    arr = expr_df.to_numpy(dtype=np.float64, copy=False)
    logged = np.log2(np.clip(arr, 0.0, None) + 1.0)
    return pd.DataFrame(logged, index=expr_df.index, columns=expr_df.columns)


def _parse_scanb_ajcc_n(df: pd.DataFrame) -> pd.Series:
    """Parse binary lymph-node status (0.0=N0/SubMicroMet, 1.0=node-positive) for SCANB.9206.

    Primary lookup uses the actual SCANB.9206 `LN` numeric column ({0, 1, ''}),
    falling back to `LN.spec` ({'N0', 'SubMicroMet'} -> 0.0; {'1to3', '4toX'} -> 1.0)
    and legacy `LNstatus` if ever present.
    """
    out = pd.Series(np.nan, index=df.index, dtype=np.float64)
    if "LN" in df.columns:
        ln_num = pd.to_numeric(df["LN"], errors="coerce")
        valid_bin = ln_num.isin([0.0, 1.0])
        out = out.where(~valid_bin, ln_num)
    if "LN.spec" in df.columns:
        spec_map = {
            "N0": 0.0,
            "SUBMICROMET": 0.0,
            "1TO3": 1.0,
            "4TOX": 1.0,
        }
        ln_spec = df["LN.spec"].astype(str).str.strip().str.upper().map(spec_map)
        out = out.fillna(ln_spec)
    if "LNstatus" in df.columns:
        legacy_map = {
            "NODENEGATIVE": 0.0,
            "N0": 0.0,
            "NODEPOSITIVE": 1.0,
            "N+": 1.0,
        }
        ln_legacy = df["LNstatus"].astype(str).str.strip().str.upper().map(legacy_map)
        out = out.fillna(ln_legacy)
    return out


def run_stage_6d_controls_e32(
    config: ShardConfig,
    *,
    core_checkpoint: Path | str,
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
    venet_cohorts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    meta_pcna_genes: Optional[Sequence[str]] = None,
    msk_panel_data: Optional[Mapping[str, Any]] = None,
    e32_data: Optional[Mapping[str, Any]] = None,
    forked_eval_data: Optional[Mapping[str, Any]] = None,
    genefu_breast_cohorts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    genefu_reference_expr: Optional[pd.DataFrame] = None,
    genefu_spec_path: Optional[Path | str] = None,
    n_venet_random: int = 100,
    max_panel_latent_samples: int = 1000,
    arch_config: Optional[CaMP1ArchConfig] = None,
) -> dict[str, Any]:
    """Run $0 CPU pre-registered controls & E3.2 biological attribution shard (HB-V3-2 & W-V3-4).

    Executes:
      1. E1.3: Venet (2011) 100 size-matched random signatures (`results/venet_nulls.parquet`)
         + multivariable `meta-PCNA` Cox check on SCAN-B OOF, GSE2034, GSE7390.
      2. E2.1: MSK-MET `GENE_PANEL` (`IMPACT341`/`410`/`468`) shortcut probe (`<= 0.60` gate)
         + latent `pooled_z -> IMPACT468` linear probe.
      3. E3.2: Dual proliferation ablation audit (pathway zero-masking + training-fold-fit
         `meta-PCNA`-residualized gene-level input ablation) + CPTAC-3 protein/phospho
         concordance + biphasic `cGAS-STING`/`TGF-beta` diagnostics.
      4. Optional W-V3-4 polishes: `6B-tropism-forked` held-out fold-0 within-lineage AUROC
         and `genefu` (`PAM50`, `MammaPrint-70`, `Oncotype-21`) breast proxies on GSE2034/GSE7390.
    """
    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    set_deterministic_seed(config.seed)
    device = resolve_device(config.device)
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_files: list[Path] = []

    model, core_blob, arch = _load_core_model_from_checkpoint(
        core_checkpoint, device=device, arch_config=arch_config
    )

    pcna_genes = tuple(meta_pcna_genes) if meta_pcna_genes is not None else load_meta_pcna_genes()

    # ------------------------------------------------------------------
    # 1) E1.3: Venet 100 random signatures + multivariable meta-PCNA Cox
    # ------------------------------------------------------------------
    venet_summary: dict[str, Any] = {}
    meta_pcna_cox_summary: dict[str, Any] = {}
    venet_null_rows: list[dict[str, Any]] = []
    if venet_cohorts:
        for c_name, c_info in venet_cohorts.items():
            expr_df: pd.DataFrame = c_info["expr_df"]
            times_arr = np.asarray(c_info["times"], dtype=np.float64)
            events_arr = np.asarray(c_info["events"], dtype=np.int64)
            pred_arr = np.asarray(c_info["pred_score"], dtype=np.float64)
            tau_v = float(c_info.get("tau", 5.0))
            clin_df = c_info.get("clinical_df")

            obs_auc = float(
                blanche_time_dependent_auc(
                    times_arr, events_arr, pred_arr, tau=tau_v, cause=1, definition="i", enforce_stability=False
                )
            )
            pcna_scores = _compute_n1_singscore_series(expr_df, pcna_genes)
            pcna_auc = float(
                blanche_time_dependent_auc(
                    times_arr, events_arr, pcna_scores, tau=tau_v, cause=1, definition="i", enforce_stability=False
                )
            )
            n_sig = min(len(pcna_genes), max(1, expr_df.shape[1] - 1))

            def _score_sig(sig_scores: np.ndarray) -> float:
                return float(
                    blanche_time_dependent_auc(
                        times_arr, events_arr, sig_scores, tau=tau_v, cause=1, definition="i", enforce_stability=False
                    )
                )

            v_res = run_venet_random_signature_null(
                expr_df=expr_df,
                n_genes_sig=n_sig,
                score_fn=_score_sig,
                n_random=int(n_venet_random),
                seed=config.seed,
                obs_metric=obs_auc,
            )
            for draw_i, null_val in enumerate(v_res.null_metrics):
                venet_null_rows.append(
                    {
                        "cohort": str(c_name),
                        "draw_idx": int(draw_i),
                        "tau_years": tau_v,
                        "n_genes_sig": int(n_sig),
                        "null_auroc": float(null_val),
                        "obs_auroc": obs_auc,
                        "meta_pcna_auroc": pcna_auc,
                    }
                )
            venet_summary[str(c_name)] = {
                "n_samples": int(len(times_arr)),
                "tau_years": tau_v,
                "n_genes_sig": int(n_sig),
                "n_random": int(v_res.n_random),
                "obs_auroc": obs_auc,
                "meta_pcna_auroc": pcna_auc,
                "null_mean": float(v_res.null_mean),
                "null_sd": float(v_res.null_sd),
                "null_q95": float(v_res.null_q95),
                "n_ge_obs": int(v_res.n_ge_obs),
                "p_emp": float(v_res.p_emp),
                "passed": bool(v_res.passed),
            }

            cox_entry: dict[str, Any] = {}
            try:
                cox_res = multivariable_meta_pcna_cox_check(
                    times=times_arr,
                    events=events_arr,
                    pred_score=pred_arr,
                    meta_pcna_score=pcna_scores,
                    clinical_covariates=clin_df,
                    cause_of_interest=1,
                )
                cox_entry["adjusted"] = {
                    "with_clinical_covariates": clin_df is not None,
                    "hr": float(cox_res.hr),
                    "log_hr": float(cox_res.log_hr),
                    "ci_lower": float(cox_res.ci_lower),
                    "ci_upper": float(cox_res.ci_upper),
                    "p_value": float(cox_res.p_value),
                    "z_score": float(cox_res.z_score),
                    "meta_pcna_hr": float(cox_res.meta_pcna_hr),
                    "meta_pcna_p_value": float(cox_res.meta_pcna_p_value),
                    "n_samples": int(cox_res.n_samples),
                    "n_events": int(cox_res.n_events),
                    "passed": bool(cox_res.passed),
                }
            except Exception as exc:
                cox_entry["adjusted"] = {"error": str(exc), "passed": False}

            if clin_df is not None:
                try:
                    cox_noclin = multivariable_meta_pcna_cox_check(
                        times=times_arr,
                        events=events_arr,
                        pred_score=pred_arr,
                        meta_pcna_score=pcna_scores,
                        clinical_covariates=None,
                        cause_of_interest=1,
                    )
                    cox_entry["meta_pcna_only"] = {
                        "hr": float(cox_noclin.hr),
                        "ci_lower": float(cox_noclin.ci_lower),
                        "ci_upper": float(cox_noclin.ci_upper),
                        "p_value": float(cox_noclin.p_value),
                        "meta_pcna_hr": float(cox_noclin.meta_pcna_hr),
                        "meta_pcna_p_value": float(cox_noclin.meta_pcna_p_value),
                        "n_samples": int(cox_noclin.n_samples),
                        "n_events": int(cox_noclin.n_events),
                        "passed": bool(cox_noclin.passed),
                    }
                except Exception as exc:
                    cox_entry["meta_pcna_only"] = {"error": str(exc), "passed": False}

            meta_pcna_cox_summary[str(c_name)] = cox_entry

    venet_parquet_path = out_dir / "venet_nulls.parquet"
    if venet_null_rows:
        atomic_parquet_write(pd.DataFrame(venet_null_rows), venet_parquet_path)
        output_files.append(venet_parquet_path)

    # ------------------------------------------------------------------
    # 2) E2.1: MSK-MET GENE_PANEL Shortcut Probe (<= 0.60 gate)
    # ------------------------------------------------------------------
    gene_panel_summary: dict[str, Any] = {}
    if msk_panel_data:
        panels = [str(g) for g in msk_panel_data["gene_panels"]]
        targets_arr = np.asarray(msk_panel_data["targets"], dtype=np.float64)
        folds_arr = np.asarray(msk_panel_data["folds"], dtype=np.int64)
        per_target: dict[str, Any] = {}
        for j, tgt in enumerate(ALL_TROPISM_TARGETS):
            p_res = run_gene_panel_shortcut_probe(
                gene_panels=panels,
                y_binary=(targets_arr[:, j] > 0.5).astype(np.int64),
                folds=folds_arr,
                max_auroc=SHORTCUT_PROBE_MAX_AUROC,
                seed=config.seed,
            )
            per_target[str(tgt)] = {
                "oof_auroc": float(p_res.oof_auroc),
                "fold_aurocs": [float(x) for x in p_res.fold_aurocs],
                "max_auroc": float(p_res.max_auroc),
                "passed": bool(p_res.passed),
                "tripwire_triggered": bool(p_res.tripwire_triggered),
                "n_samples": int(p_res.n_samples),
                "n_positive": int(p_res.n_positive),
            }

        core4_aurocs = [per_target[t]["oof_auroc"] for t in CORE_ORGANS]
        gene_panel_summary = {
            "per_target": per_target,
            "max_core4_auroc": float(max(core4_aurocs)),
            "all_core4_passed": bool(all(per_target[t]["passed"] for t in CORE_ORGANS)),
            "all_6_passed": bool(all(per_target[t]["passed"] for t in ALL_TROPISM_TARGETS)),
        }

        if msk_panel_data.get("tokens") is not None:
            msk_toks = list(msk_panel_data["tokens"])
            rng_p = np.random.default_rng(config.seed + 19)
            n_lat = min(len(msk_toks), int(max_panel_latent_samples))
            if n_lat < len(msk_toks):
                sub_idx = np.sort(rng_p.choice(len(msk_toks), size=n_lat, replace=False))
            else:
                sub_idx = np.arange(len(msk_toks), dtype=np.int64)
            sub_toks = [msk_toks[int(i)] for i in sub_idx]
            z_out = _batched_core_forward(
                model,
                sub_toks,
                device=device,
                batch_size=config.batch_size,
                use_amp_bf16=config.use_amp_bf16,
                compute_cif_values=False,
            )
            z_np = z_out["pooled_z"].numpy().astype(np.float64)
            y_is_im6 = np.asarray(
                [1 if panels[int(i)].upper() in ("IMPACT468", "IM6") else 0 for i in sub_idx],
                dtype=np.int64,
            )
            sub_folds = folds_arr[sub_idx]
            if len(np.unique(y_is_im6)) == 2:
                lat_probe = run_modality_mask_shortcut_probe(
                    observed_modality_flags=z_np,
                    y_binary=y_is_im6,
                    folds=sub_folds,
                    max_auroc=SHORTCUT_PROBE_MAX_AUROC,
                    seed=config.seed,
                )
                gene_panel_summary["latent_z_to_impact468_probe"] = {
                    "n_samples": int(len(sub_idx)),
                    "n_impact468": int(np.sum(y_is_im6 == 1)),
                    "oof_auroc": float(lat_probe.oof_auroc),
                    "passed": bool(lat_probe.passed),
                }

    # ------------------------------------------------------------------
    # 3) E3.2: Dual Proliferation Ablation + CPTAC-3 Protein/Phospho Concordance
    # ------------------------------------------------------------------
    e32_summary: dict[str, Any] = {}
    if e32_data:
        pathway_eids = [int(i) for i in e32_data.get("pathway_indices", range(min(76, len(vocab.pathway_names))))]
        prolif_upper = {str(p).upper() for p in PROLIFERATION_PATHWAY_NAMES}
        prolif_eids = [
            int(i)
            for i, nm in enumerate(vocab.pathway_names)
            if str(nm).upper() in prolif_upper
        ]
        non_prolif_eids = [eid for eid in pathway_eids if eid not in set(prolif_eids)]

        train_expr_resid_raw: pd.DataFrame = e32_data["train_expr_for_resid"]
        train_expr_was_linear = _is_unlogged_linear_expression(train_expr_resid_raw)
        train_expr_resid: pd.DataFrame = _harmonize_expr_log2(train_expr_resid_raw)
        train_pcna_resid = np.asarray(e32_data["train_pcna_for_resid"], dtype=np.float64)
        e32_log2_harmonized: dict[str, bool] = {"train_resid_ref": bool(train_expr_was_linear)}

        attr_base: dict[str, pd.Series] = {}
        attr_masked: dict[str, pd.Series] = {}
        attr_resid: dict[str, pd.Series] = {}
        tgf_breast_vals: list[np.ndarray] = []

        tgf_name = "HALLMARK_TGF_BETA_SIGNALING"
        sting_name = "REACTOME_STING_MEDIATED_INDUCTION_OF_HOST_IMMUNE_RESPONSES"

        for cname, c_info in e32_data.get("rna_cohorts", {}).items():
            c_toks: list[SingleSampleTokens] = list(c_info["tokens"])
            c_expr: pd.DataFrame = c_info["expr_df"]
            c_pcna = np.asarray(c_info["pcna_scores"], dtype=np.float64)
            c_head = int(c_info.get("head", 1))
            c_tau = float(c_info.get("tau", 5.0))
            c_lid = int(c_info.get("lineage_id", 0))
            c_clins = c_info.get("clinical_dicts") or [{"CANCER_TYPE": c_lid} for _ in range(len(c_toks))]

            # Condition 1: Base counterfactual ablation
            s_base, per_base, _ = _ablate_pathways_on_tokens(
                model,
                c_toks,
                pathway_eids,
                vocab,
                head_idx=c_head,
                tau=c_tau,
                device=device,
                batch_size=config.batch_size,
                use_amp_bf16=config.use_amp_bf16,
            )
            attr_base[str(cname)] = s_base
            if tgf_name in per_base and str(c_info.get("cancer_group", "breast")).lower() == "breast":
                tgf_breast_vals.append(per_base[tgf_name])

            # Condition 2: Proliferation-pathway zero-masked counterfactual ablation
            masked_toks = [_drop_entities_from_token(t, prolif_eids) for t in c_toks]
            s_mask, _, _ = _ablate_pathways_on_tokens(
                model,
                masked_toks,
                non_prolif_eids,
                vocab,
                head_idx=c_head,
                tau=c_tau,
                device=device,
                batch_size=config.batch_size,
                use_amp_bf16=config.use_amp_bf16,
            )
            attr_masked[str(cname)] = s_mask

            # Condition 3: Training-fold-fit meta-PCNA gene-level residualized input ablation (W-V1-3)
            # Harmonize linear cohorts (SCAN-B FPKM, GSE2034 MAS5) to log2(clip(x, 0) + 1) so
            # train_expr_resid and target cohorts share a consistent log2 scale before OLS residualization.
            e32_log2_harmonized[str(cname)] = bool(_is_unlogged_linear_expression(c_expr))
            c_expr_log2 = _harmonize_expr_log2(c_expr)
            shared_genes = [g for g in c_expr_log2.columns if g in train_expr_resid.columns]
            if len(shared_genes) >= 20:
                resid_fit = fit_meta_pcna_residualizer(
                    train_expr_resid.loc[:, shared_genes], train_pcna_resid
                )
                c_expr_resid = apply_meta_pcna_residualizer(
                    c_expr_log2.loc[:, shared_genes], c_pcna, resid_fit, preserve_gene_mean=True
                )
                resid_toks: list[SingleSampleTokens] = []
                for idx_r, sid in enumerate(c_expr_resid.index):
                    cd = dict(c_clins[idx_r]) if idx_r < len(c_clins) else {"CANCER_TYPE": c_lid}
                    resid_toks.append(
                        tokenizer.tokenize_sample(
                            SampleInput(
                                sample_id=str(sid),
                                cohort_name=str(cname),
                                rna=c_expr_resid.iloc[idx_r],
                                clinical_dict=cd,
                                lineage_id=c_lid,
                            ),
                            training=False,
                        )
                    )
                s_resid, _, _ = _ablate_pathways_on_tokens(
                    model,
                    resid_toks,
                    non_prolif_eids,
                    vocab,
                    head_idx=c_head,
                    tau=c_tau,
                    device=device,
                    batch_size=config.batch_size,
                    use_amp_bf16=config.use_amp_bf16,
                )
                attr_resid[str(cname)] = s_resid
            else:
                attr_resid[str(cname)] = s_mask.copy()

        # CPTAC-3 Protein & Phospho concordance + biphasic cGAS-STING / TGF-beta diagnostics
        cptac3_prot_attr: Optional[pd.Series] = None
        cptac3_phos_attr: Optional[pd.Series] = None
        biphasic_data: dict[str, dict[str, Sequence[float]]] = {}
        c3_toks = list(e32_data.get("cptac3_tokens") or [])
        c3_cancers = [str(c).upper() for c in (e32_data.get("cptac3_cancers") or [])]

        if c3_toks:
            c3_prot_toks = [
                slice_tokens_for_modalities(t, allowed_modalities=frozenset({Modality.PROTEOMICS, Modality.CLINICAL}))
                for t in c3_toks
            ]
            c3_phos_toks = [
                slice_tokens_for_modalities(t, allowed_modalities=frozenset({Modality.PHOSPHO, Modality.CLINICAL}))
                for t in c3_toks
            ]
            c3_rna_toks = [
                slice_tokens_for_modalities(t, allowed_modalities=frozenset({Modality.RNA, Modality.CLINICAL}))
                for t in c3_toks
            ]
            cptac3_prot_attr, _, _ = _ablate_pathways_on_tokens(
                model,
                c3_prot_toks,
                non_prolif_eids,
                vocab,
                head_idx=2,
                tau=1.0,
                device=device,
                batch_size=config.batch_size,
                use_amp_bf16=config.use_amp_bf16,
            )
            cptac3_phos_attr, _, _ = _ablate_pathways_on_tokens(
                model,
                c3_phos_toks,
                non_prolif_eids,
                vocab,
                head_idx=2,
                tau=1.0,
                device=device,
                batch_size=config.batch_size,
                use_amp_bf16=config.use_amp_bf16,
            )
            # Biphasic diagnostics on CPTAC-3 RNA
            biph_eids = [
                eid
                for eid in pathway_eids
                if vocab.pathway_names[eid] in (tgf_name, sting_name)
            ]
            if biph_eids:
                _, c3_biph_per, _ = _ablate_pathways_on_tokens(
                    model,
                    c3_rna_toks,
                    biph_eids,
                    vocab,
                    head_idx=2,
                    tau=1.0,
                    device=device,
                    batch_size=config.batch_size,
                    use_amp_bf16=config.use_amp_bf16,
                )
                if sting_name in c3_biph_per and len(c3_toks) >= 6:
                    # Proxy CIN burden via sum of absolute DNA alteration channels per CPTAC-3 tumor
                    cin_scores = np.asarray(
                        [float(np.abs(t.dna_features).sum()) for t in c3_toks],
                        dtype=np.float64,
                    )
                    med_cin = float(np.median(cin_scores))
                    hi_m = cin_scores >= med_cin
                    lo_m = ~hi_m
                    if int(np.sum(hi_m)) >= 2 and int(np.sum(lo_m)) >= 2:
                        biphasic_data["cgas_sting"] = {
                            "high_cin": c3_biph_per[sting_name][hi_m],
                            "low_cin": c3_biph_per[sting_name][lo_m],
                        }
                if tgf_name in c3_biph_per and tgf_breast_vals and len(c3_cancers) == len(c3_toks):
                    pdac_m = np.asarray([c in ("PDAC", "COAD", "CRC") for c in c3_cancers], dtype=bool)
                    if int(np.sum(pdac_m)) >= 2:
                        biphasic_data["tgf_beta"] = {
                            "breast": np.concatenate(tgf_breast_vals),
                            "crc_pdac": c3_biph_per[tgf_name][pdac_m],
                        }

        if len(attr_base) >= 1:
            audit_res = dual_proliferation_ablation_audit(
                cohort_attributions_base=attr_base,
                cohort_attributions_pathway_masked=attr_masked,
                cohort_attributions_meta_pcna_resid=attr_resid,
                cptac3_protein_attributions=cptac3_prot_attr,
                cptac3_phospho_attributions=cptac3_phos_attr,
                biphasic_diagnostics_data=biphasic_data or None,
            )
            stab_rho_val = (
                float(audit_res.cross_cohort_stability_rho)
                if math.isfinite(float(audit_res.cross_cohort_stability_rho))
                else 0.0
            )
            e32_verdict = classify_experiment_verdict(
                "E3.2",
                {
                    "n_non_prolif_programs_surviving": audit_res.n_non_prolif_programs_surviving,
                    "cross_cohort_stability_rho": stab_rho_val,
                    "meta_pcna_signal_collapsed": audit_res.meta_pcna_signal_collapsed,
                    "cptac3_concordant": audit_res.cptac3_concordant,
                    "biphasic_polarity_resolved": audit_res.biphasic_polarity_resolved,
                },
            )
            e32_prog_path = out_dir / f"{config.shard_id}_e32_programs.parquet"
            atomic_parquet_write(audit_res.program_table, e32_prog_path)
            output_files.append(e32_prog_path)

            e32_summary = {
                "n_pathways_evaluated": len(non_prolif_eids),
                "cohorts_audited": list(attr_base.keys()),
                "n_cptac3_samples": len(c3_toks),
                "n_non_prolif_programs_surviving": int(audit_res.n_non_prolif_programs_surviving),
                "surviving_programs": list(audit_res.surviving_programs),
                "stability_rho_base": float(audit_res.stability_rho_base),
                "stability_rho_pathway_masked": float(audit_res.stability_rho_pathway_masked),
                "stability_rho_meta_pcna_resid": float(audit_res.stability_rho_meta_pcna_resid),
                "cross_cohort_stability_rho": float(audit_res.cross_cohort_stability_rho),
                "signal_retention_ratio": float(audit_res.signal_retention_ratio),
                "meta_pcna_signal_collapsed": bool(audit_res.meta_pcna_signal_collapsed),
                "cptac3_protein_concordance": audit_res.cptac3_protein_concordance,
                "cptac3_protein_rho": audit_res.cptac3_protein_rho,
                "cptac3_phospho_concordance": audit_res.cptac3_phospho_concordance,
                "cptac3_phospho_rho": audit_res.cptac3_phospho_rho,
                "cptac3_concordant": bool(audit_res.cptac3_concordant),
                "biphasic_diagnostics": audit_res.biphasic_diagnostics,
                "biphasic_polarity_resolved": bool(audit_res.biphasic_polarity_resolved),
                "expr_scale_harmonized_to_log2": e32_log2_harmonized,
                "verdict_e32": e32_verdict.value,
            }

    # ------------------------------------------------------------------
    # 4) Optional W-V3-4 Polish A: 6B-tropism-forked Held-Out Fold-0 OOF AUROC
    # ------------------------------------------------------------------
    forked_fold0_summary: dict[str, Any] = {}
    if forked_eval_data and Path(forked_eval_data["forked_checkpoint"]).exists():
        f_blob = torch.load(Path(forked_eval_data["forked_checkpoint"]), map_location=device, weights_only=False)
        f_arch = arch_config or CaMP1ArchConfig(**f_blob["arch_config"])
        f_core = f_arch.build_core_model(include_ssl_heads=True).to(device)
        f_model = CaMP1TropismForkedModel(
            core_model=f_core,
            n_heads=f_arch.n_heads,
            dropout=f_arch.dropout,
            adapter_hidden_dim=f_arch.d_model,
            lambda_adv=f_arch.lambda_adv,
        ).to(device)
        f_model.load_state_dict(f_blob["model_state_dict"], strict=True)
        f_model.eval()

        eval_fold = int(forked_eval_data.get("eval_fold", 0))
        f_folds = np.asarray(forked_eval_data["folds"], dtype=np.int64)
        val_idx = np.flatnonzero(f_folds == eval_fold)
        val_toks = [forked_eval_data["tokens"][int(i)] for i in val_idx]
        val_y = np.asarray(forked_eval_data["targets"], dtype=np.float64)[val_idx]
        val_lin = [str(forked_eval_data["lineages"][int(i)]) for i in val_idx]

        f_out = _batched_tropism_forward(
            f_model,
            val_toks,
            device=device,
            batch_size=config.batch_size,
            use_amp_bf16=config.use_amp_bf16,
        )
        f_probs = f_out["head3_probs"].numpy().astype(np.float64)
        f_deltas = f_out["head3_delta"].numpy().astype(np.float64)

        f_rec: dict[str, Any] = {
            "sample_id": [t.sample_id for t in val_toks],
            "lineage": val_lin,
            "fold": np.full(len(val_toks), eval_fold, dtype=np.int64),
        }
        overall_auroc: dict[str, float] = {}
        within_lin_auroc: dict[str, float] = {}
        lin_arr = np.asarray(val_lin, dtype=object)
        for j, tgt in enumerate(ALL_TROPISM_TARGETS):
            yj = (val_y[:, j] > 0.5).astype(np.int64)
            pj = f_probs[:, j]
            f_rec[f"y_{tgt}"] = yj
            f_rec[f"pred_prob_{tgt}"] = pj
            f_rec[f"pred_delta_{tgt}"] = f_deltas[:, j]
            overall_auroc[str(tgt)] = (
                float(roc_auc_score(yj, pj)) if len(np.unique(yj)) == 2 else float("nan")
            )
            per_lin_vals: list[float] = []
            for lin_name in sorted(set(val_lin)):
                lm = lin_arr == lin_name
                if int(np.sum(yj[lm] == 1)) >= 15 and int(np.sum(yj[lm] == 0)) >= 1:
                    per_lin_vals.append(float(roc_auc_score(yj[lm], pj[lm])))
            within_lin_auroc[str(tgt)] = float(np.mean(per_lin_vals)) if per_lin_vals else float("nan")

        forked_oof_path = out_dir / "6B-tropism-forked_fold0_oof.parquet"
        atomic_parquet_write(pd.DataFrame(f_rec), forked_oof_path)
        output_files.append(forked_oof_path)
        forked_fold0_summary = {
            "eval_fold": eval_fold,
            "n_val_samples": int(len(val_toks)),
            "overall_auroc": overall_auroc,
            "within_lineage_macro_auroc_min15pos": within_lin_auroc,
        }

    # ------------------------------------------------------------------
    # 5) Optional W-V3-4 Polish B: genefu Breast Proxies (PAM50, MammaPrint-70, Oncotype-21)
    # ------------------------------------------------------------------
    genefu_summary: dict[str, Any] = {}
    genefu_rows: list[dict[str, Any]] = []
    if genefu_breast_cohorts:
        from src.baselines.comparators import MammaPrint70Proxy, Oncotype21Proxy, PAM50Proxy

        spec_arg: Optional[Path] = None
        if genefu_spec_path is not None and Path(genefu_spec_path).exists():
            spec_arg = Path(genefu_spec_path)
        else:
            cand_spec = Path(__file__).resolve().parents[2] / "tests/fixtures/r_genefu_golden.json"
            if cand_spec.exists():
                spec_arg = cand_spec

        ref_expr_raw = (
            genefu_reference_expr
            if genefu_reference_expr is not None
            else (e32_data.get("train_expr_for_resid") if e32_data else None)
        )
        ref_expr_log2 = _harmonize_expr_log2(ref_expr_raw) if ref_expr_raw is not None else None

        for cname, c_info in genefu_breast_cohorts.items():
            expr_df = c_info["expr_df"]
            was_linear = _is_unlogged_linear_expression(expr_df)
            expr_df_log2 = _harmonize_expr_log2(expr_df)
            times_arr = np.asarray(c_info["times"], dtype=np.float64)
            events_arr = np.asarray(c_info["events"], dtype=np.int64)
            tau_v = float(c_info.get("tau", 5.0))
            c_res: dict[str, Any] = {
                "n_samples": int(len(times_arr)),
                "tau_years": tau_v,
                "input_was_linear_log2_harmonized": bool(was_linear),
            }

            pam50_proxy = PAM50Proxy(input_mode="canonical_log2", spec=spec_arg)
            pam50_scaling_mode = "test_cohort_fallback"
            if ref_expr_log2 is not None:
                try:
                    pam50_proxy.fit(ref_expr_log2)
                    pam50_scaling_mode = "train_reference_fit"
                except ValueError:
                    pam50_scaling_mode = "test_cohort_fallback"
            c_res["pam50_quantile_fit"] = pam50_scaling_mode

            proxies: list[tuple[str, Any]] = [
                ("PAM50_canonical", pam50_proxy),
                ("MammaPrint70_canonical", MammaPrint70Proxy(input_mode="canonical_log2", spec=spec_arg)),
                ("Oncotype21_canonical", Oncotype21Proxy(input_mode="canonical_log2", spec=spec_arg)),
            ]
            for pname, proxy in proxies:
                try:
                    risk = np.asarray(proxy.predict_risk(expr_df_log2), dtype=np.float64)
                    auc_v = float(
                        blanche_time_dependent_auc(
                            times_arr, events_arr, risk, tau=tau_v, cause=1, definition="i", enforce_stability=False
                        )
                    )
                    cidx_v = float(
                        wolbers_truncated_c_index(
                            times_arr, events_arr, risk, tau=tau_v, cause=1, enforce_stability=False
                        )
                    )
                    brier_v = float(
                        ipcw_brier_score(
                            times_arr, events_arr, risk, tau=tau_v, cause=1, enforce_stability=False
                        )
                    )
                    c_res[pname] = {
                        "auroc_5yr": auc_v,
                        "wolbers_cindex_5yr": cidx_v,
                        "ipcw_brier_5yr": brier_v,
                        "n_clipped_0": int(np.sum(risk == 0.0)),
                        "n_clipped_1": int(np.sum(risk == 1.0)),
                    }
                    for sid, r_i, t_i, e_i in zip(expr_df_log2.index, risk, times_arr, events_arr):
                        genefu_rows.append(
                            {
                                "cohort": str(cname),
                                "sample_id": str(sid),
                                "proxy": pname,
                                "risk_score": float(r_i),
                                "time_years": float(t_i),
                                "event": int(e_i),
                            }
                        )
                except Exception as exc:
                    c_res[pname] = {"error": str(exc)}
            genefu_summary[str(cname)] = c_res

    if genefu_rows:
        genefu_parquet_path = out_dir / f"{config.shard_id}_genefu_breast.parquet"
        atomic_parquet_write(pd.DataFrame(genefu_rows), genefu_parquet_path)
        output_files.append(genefu_parquet_path)

    summary_path = out_dir / f"{config.shard_id}_summary.json"
    summary_payload = {
        "shard_id": config.shard_id,
        "core_checkpoint_adapters_activated": bool(core_blob.get("adapters_activated", False)),
        "e1_3_venet_random_signatures": venet_summary,
        "e1_3_meta_pcna_cox": meta_pcna_cox_summary,
        "e2_1_gene_panel_probe": gene_panel_summary,
        "e3_2_dual_proliferation_ablation": e32_summary,
        **({"w_v3_4_tropism_forked_fold0": forked_fold0_summary} if forked_fold0_summary else {}),
        **({"w_v3_4_genefu_breast_proxies": genefu_summary} if genefu_summary else {}),
    }
    atomic_json_write(summary_payload, summary_path)
    output_files.append(summary_path)

    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        output_files,
        stage=config.stage,
        metadata={
            "n_venet_cohorts": len(venet_summary),
            "gene_panel_all_core4_passed": gene_panel_summary.get("all_core4_passed"),
            "e32_verdict": e32_summary.get("verdict_e32"),
        },
    )
    return {
        "status": "completed",
        "shard_id": config.shard_id,
        "summary_path": str(summary_path),
        "done_path": str(done_path),
        "summary": summary_payload,
    }


# ---------------------------------------------------------------------------
# Full 24.75M CaMP-1 1-Batch Forward Sanity Check + Synthetic Smoke Pipeline
# ---------------------------------------------------------------------------
def run_full_camp1_sanity_check(
    *,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run a fast 1-batch forward sanity check on the full 24.75M-param production CaMP-1 model."""
    t0 = time.perf_counter()
    set_deterministic_seed(seed)
    dev = resolve_device(device)
    model = CaMP1ArchConfig.production().build_core_model(include_ssl_heads=False).to(dev)
    model.eval()
    n_params = model.count_parameters(include_ssl=False)

    bsz, seq_len = 2, 16
    entity_ids = torch.arange(seq_len, dtype=torch.long, device=dev).unsqueeze(0).expand(bsz, -1)
    attn_mask = torch.ones((bsz, seq_len), dtype=torch.bool, device=dev)
    mod_mask = torch.zeros((bsz, seq_len, N_MODALITIES), dtype=torch.bool, device=dev)
    mod_mask[:, :8, Modality.RNA] = True
    mod_mask[:, 8:, Modality.DNA] = True
    obs_flags = mod_mask.any(dim=1)

    batch = TokenBatch(
        entity_ids=entity_ids,
        attn_mask=attn_mask,
        modality_mask=mod_mask,
        observed_modality_flags=obs_flags,
        rna_pathway_subfactors=torch.randn((bsz, seq_len, 8), device=dev),
        rna_scalar=torch.randn((bsz, seq_len, 2), device=dev),
        dna_features=torch.zeros((bsz, seq_len, 6), device=dev),
        sample_ids=("sanity_0", "sanity_1"),
        cohort_names=("SCANB.9206", "TCGA"),
    )
    with torch.no_grad():
        out = model(batch, compute_ssl=False, compute_cif_values=True)

    assert out.latents.shape == (bsz, CAMP1_N_LATENTS, CAMP1_D_MODEL)
    assert out.head1_cif.shape == (bsz, 2, len(PC_CSH_KNOTS_YEARS))
    assert out.head2_cif.shape == (bsz, 2, len(PC_CSH_KNOTS_YEARS))
    assert bool(torch.isfinite(out.head1_cif).all())
    assert bool((out.head1_cif >= 0.0).all() and (out.head1_cif.sum(dim=1) <= 1.0 + 1e-5).all())
    return {
        "passed": True,
        "inference_params": int(n_params),
        "latents_shape": list(out.latents.shape),
        "head1_cif_shape": list(out.head1_cif.shape),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }


def build_synthetic_smoke_suite(
    vocab: EntityVocabulary,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate compact, biologically realistic Tiers 1-5 synthetic datasets for CPU smoke testing."""
    rng = np.random.default_rng(seed)

    # Select 4 compact pathways + 8 IMPACT341 drivers so tokenization & attention are fast & 100% real symbols
    sorted_pw_idx = sorted(range(len(vocab.pathway_genes)), key=lambda i: len(vocab.pathway_genes[i]))[:4]
    pw_genes_union: list[str] = []
    for pi in sorted_pw_idx:
        for g in vocab.pathway_genes[pi]:
            if g in vocab.protein_coding_genes and g not in pw_genes_union:
                pw_genes_union.append(g)
    active_drivers = sorted(vocab.impact341_genes)[:8]
    rna_gene_pool = list(dict.fromkeys(pw_genes_union + active_drivers))
    prot_gene_pool = rna_gene_pool[: max(30, len(rna_gene_pool) // 2)]
    phospho_gene_pool = prot_gene_pool[:24]
    assayed_dna = frozenset(active_drivers)

    lineages = [
        "Breast Cancer",
        "Non-Small Cell Lung Cancer",
        "Colorectal Cancer",
        "Pancreatic Cancer",
    ]
    lineage_to_id = {name: i for i, name in enumerate(lineages)}
    lineage_priors = {
        "Breast Cancer": np.array([0.0, -1.2, -0.3, -0.8, -0.9, -2.5], dtype=np.float32),
        "Non-Small Cell Lung Cancer": np.array([0.2, -0.4, -0.6, -1.0, -0.2, -2.2], dtype=np.float32),
        "Colorectal Cancer": np.array([0.1, -1.6, -1.4, 0.2, -0.7, -2.6], dtype=np.float32),
        "Pancreatic Cancer": np.array([0.5, -1.8, -1.2, 0.6, -0.8, -2.4], dtype=np.float32),
    }

    def _make_sample(
        sid: str,
        cohort: str,
        risk_latent: float,
        lineage: str,
        *,
        with_rna: bool = True,
        with_dna: bool = True,
        with_prot: bool = False,
        with_phospho: bool = False,
        with_prior: bool = False,
    ) -> SampleInput:
        rna_map = (
            {
                g: float(rng.normal(loc=5.0 + (0.6 * risk_latent if idx % 5 == 0 else 0.0), scale=1.2))
                for idx, g in enumerate(rna_gene_pool)
            }
            if with_rna
            else None
        )
        prot_map = (
            {
                g: float(rng.normal(loc=0.5 * risk_latent if idx % 4 == 0 else 0.0, scale=1.0))
                for idx, g in enumerate(prot_gene_pool)
            }
            if with_prot
            else None
        )
        phospho_map = (
            {
                f"{g}:S{100 + k}": float(rng.normal(loc=0.4 * risk_latent, scale=1.0))
                for g in phospho_gene_pool
                for k in (1, 2)
            }
            if with_phospho
            else None
        )
        muts = None
        cna = None
        if with_dna:
            muts = []
            for g in active_drivers[:4]:
                if rng.random() < (0.35 if risk_latent > 0 else 0.15):
                    muts.append(
                        {
                            "Hugo_Symbol": g,
                            "Variant_Classification": "Missense_Mutation",
                            "oncokb_proxy": 0.8,
                        }
                    )
            cna = {g: float(rng.choice([-2, 0, 0, 0, 2])) for g in active_drivers[:6]}

        lin_id = lineage_to_id[lineage]
        return SampleInput(
            sample_id=sid,
            cohort_name=cohort,
            rna=rna_map,
            proteomics=prot_map,
            phospho=phospho_map,
            dna_mutations=muts,
            dna_cna=cna,
            dna_assayed_genes=assayed_dna if with_dna else None,
            globals_dict={"FGA_CIN": float(np.clip(0.2 + 0.1 * risk_latent + rng.normal(0, 0.05), 0.0, 1.0))},
            clinical_dict={
                "CANCER_TYPE": lin_id,
                "AGE": float(rng.normal(60.0, 10.0)),
                "AJCC_STAGE": float(rng.choice([1.0, 2.0, 3.0])),
            },
            lineage_id=lin_id,
            lineage_prior_logits=lineage_priors[lineage] if with_prior else None,
        )

    def _sim_survival(latents: np.ndarray, *, base_rate: float = 0.08, comp_rate: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
        n = len(latents)
        t_dm = rng.exponential(scale=1.0 / (base_rate * np.exp(0.6 * latents)))
        t_comp = rng.exponential(scale=1.0 / comp_rate, size=n)
        t_cens = rng.uniform(5.2, 11.5, size=n)
        times = np.minimum(np.minimum(t_dm, t_comp), t_cens)
        events = np.where(
            t_dm <= np.minimum(t_comp, t_cens),
            1,
            np.where(t_comp <= t_cens, 2, 0),
        )
        return times.astype(np.float32), events.astype(np.int64)

    # 1) Permissive SSL & 6B-Core cohorts: SCANB.9206 (Head 1 + TreatGroup="None"), TCGA, METABRIC, CPTAC-2
    core_samples: list[SampleInput] = []
    core_latents: list[float] = []
    core_heads: list[int] = []
    core_train_mask: list[bool] = []
    core_treat_groups: list[str] = []
    core_lineages: list[str] = []

    # 10 SCAN-B samples (5 untreated "None" + 5 treated "Chemo", 8 train / 2 val)
    for i in range(10):
        z = float(rng.normal())
        tg = "None" if i % 2 == 0 else "Chemo"
        core_samples.append(_make_sample(f"SCANB_{i:02d}", "SCANB.9206", z, "Breast Cancer", with_rna=True, with_dna=False))
        core_latents.append(z)
        core_heads.append(1)
        core_train_mask.append(i < 8)
        core_treat_groups.append(tg)
        core_lineages.append("Breast Cancer")

    # 8 TCGA samples (paired RNA+DNA across all 4 lineages, Head 2)
    for i in range(8):
        z = float(rng.normal())
        lin = lineages[i % len(lineages)]
        core_samples.append(_make_sample(f"TCGA_{i:02d}", "TCGA", z, lin, with_rna=True, with_dna=True))
        core_latents.append(z)
        core_heads.append(2)
        core_train_mask.append(i < 6)
        core_treat_groups.append("Mixed")
        core_lineages.append(lin)

    # 4 METABRIC samples (RNA+DNA, Head 2)
    for i in range(4):
        z = float(rng.normal())
        core_samples.append(_make_sample(f"METABRIC_{i:02d}", "METABRIC", z, "Breast Cancer", with_rna=True, with_dna=True))
        core_latents.append(z)
        core_heads.append(2)
        core_train_mask.append(i < 3)
        core_treat_groups.append("Mixed")
        core_lineages.append("Breast Cancer")

    # 4 CPTAC-2 samples (paired RNA+DNA+Prot+Phospho, SSL-only / Head 2)
    for i in range(4):
        z = float(rng.normal())
        lin = "Colorectal Cancer" if i % 2 == 0 else "Breast Cancer"
        core_samples.append(
            _make_sample(
                f"CPTAC2_{i:02d}", "CPTAC-2", z, lin, with_rna=True, with_dna=True, with_prot=True, with_phospho=True
            )
        )
        core_latents.append(z)
        core_heads.append(2)
        core_train_mask.append(True)
        core_treat_groups.append("Mixed")
        core_lineages.append(lin)

    core_times, core_events = _sim_survival(np.array(core_latents, dtype=np.float64))
    paired_tcga_cptac2 = [s for s in core_samples if s.cohort_name in ("TCGA", "CPTAC-2")]

    # 2) Tier 3 MSK-MET Primary Cohort (20 samples across 4 lineages, 5 per lineage)
    msk_samples: list[SampleInput] = []
    msk_targets = np.zeros((20, N_TROPISM_TARGETS), dtype=np.float32)
    msk_lineages: list[str] = []
    for i in range(20):
        lin = lineages[i % len(lineages)]
        z = float(rng.normal())
        msk_samples.append(
            _make_sample(
                f"MSK_{i:02d}", "MSK-MET", z, lin, with_rna=False, with_dna=True, with_prior=True
            )
        )
        msk_lineages.append(lin)
        base_logits = lineage_priors[lin] + 0.9 * z + rng.normal(0.0, 0.3, size=N_TROPISM_TARGETS)
        probs = 1.0 / (1.0 + np.exp(-base_logits))
        msk_targets[i] = (rng.random(N_TROPISM_TARGETS) < probs).astype(np.float32)
    bc_idx = [i for i, lin in enumerate(msk_lineages) if lin == "Breast Cancer"]
    for j in range(N_TROPISM_TARGETS):
        msk_targets[bc_idx[0], j] = 1.0
        msk_targets[bc_idx[1], j] = 0.0

    # 3) Tier 4 External CPTAC-3 (22 samples, 4-way matched RNA+DNA+Prot+Phospho+Clin, tau=1yr stable)
    cptac3_samples: list[SampleInput] = []
    cptac3_latents = rng.normal(size=22)
    for i in range(22):
        lin = lineages[(i % 3) + 1]
        cptac3_samples.append(
            _make_sample(
                f"CPTAC3_{i:02d}",
                "CPTAC-3",
                float(cptac3_latents[i]),
                lin,
                with_rna=True,
                with_dna=True,
                with_prot=True,
                with_phospho=True,
            )
        )
    cptac3_times = rng.uniform(0.3, 3.0, size=22).astype(np.float32)
    cptac3_times[:20] = rng.uniform(1.1, 3.0, size=20).astype(np.float32)  # guarantees n_at_risk(1.0) >= 20
    cptac3_events = np.array([1 if i % 4 == 0 else (2 if i % 7 == 0 else 0) for i in range(22)], dtype=np.int64)

    # 4) Tier 1 Locked External Breast GEO: GSE2034 (N=25) & GSE25066 (N=25), stable at tau=5.0 yr
    def _make_geo_cohort(prefix: str, n_geo: int) -> dict[str, Any]:
        zs = rng.normal(size=n_geo)
        samps = [
            _make_sample(f"{prefix}_{i:02d}", prefix, float(zs[i]), "Breast Cancer", with_rna=True, with_dna=False)
            for i in range(n_geo)
        ]
        ts, evs = _sim_survival(zs, base_rate=0.07, comp_rate=0.02)
        # Ensure >= 20 samples at risk beyond tau=5.0 yr for strict IPCW stability
        ts[:20] = np.maximum(ts[:20], rng.uniform(5.2, 10.0, size=20).astype(np.float32))
        evs[:20] = np.where(ts[:20] > 5.0, 0, evs[:20])
        evs[20:24] = 1
        ts[20:24] = rng.uniform(0.8, 4.5, size=4).astype(np.float32)
        return {"samples": samps, "times": ts, "events": evs}

    gse2034_data = _make_geo_cohort("GSE2034", 25)
    gse25066_data = _make_geo_cohort("GSE25066", 25)

    # 5) Tier 5 MetMap 500 + DepMap 24Q4 Synthetic Cell Lines (N=16 lines: 10 primary, 6 met)
    mm_ids = [f"ACH-{1000 + i:04d}" for i in range(16)]
    mm_latents = rng.normal(size=16)
    mm_samples = [
        _make_sample(
            mm_ids[i],
            "MetMap500",
            float(mm_latents[i]),
            lineages[i % len(lineages)],
            with_rna=True,
            with_dna=True,
            with_prot=True,
            with_phospho=False,
        )
        for i in range(16)
    ]
    ann_rows = []
    mm_long_rows = []
    for i, mid in enumerate(mm_ids):
        is_prim = i < 10
        ann_rows.append(
            {
                "depmap_id": mid,
                "corrected_site_of_origin": "primary" if is_prim else "metastasis",
                "primary_met_3category": "primary" if i < 9 else "metastasis",
                "PrimaryOrMetastasis": "Primary" if is_prim else "Metastasis",
                "OncotreeLineage": lineages[i % len(lineages)],
                "CRISPRInferredModelGrowthRate": float(rng.normal(0.03, 0.005)),
                "meta_pcna": float(rng.normal(0.0, 0.2)),
            }
        )
        for tgt in ("All 5", "brain", "lung", "bone", "liver", "kidney"):
            val = float(0.4 * mm_latents[i] + rng.normal(0.0, 0.6)) if tgt != "kidney" else float(rng.normal(0.0, 1.0))
            mm_long_rows.append(
                {
                    "depmap_id": mid,
                    "target": tgt,
                    "mean": val,
                    "penetrance": float(np.clip(0.5 + 0.1 * val, 0.0, 1.0)),
                }
            )
    metmap_data = {
        "samples": mm_samples,
        "metmap_df": pd.DataFrame(mm_long_rows),
        "annotation_df": pd.DataFrame(ann_rows),
    }

    # DepMap 24Q4 Chronos matrices (16 lines x 24 genes)
    dep_genes = [f"DEP_G{i:02d}" for i in range(24)]
    chronos_mat = rng.normal(-0.15, 0.25, size=(16, 24))
    chronos_mat[:, :5] -= 0.25 * mm_latents[:, None]
    cn_mat = rng.normal(0.0, 0.3, size=(16, 24))
    chronos_df = pd.DataFrame(chronos_mat, index=mm_ids, columns=dep_genes)
    cn_log2_df = pd.DataFrame(cn_mat, index=mm_ids, columns=dep_genes)
    ann_indexed = pd.DataFrame(ann_rows).set_index("depmap_id")
    growth_s = ann_indexed["CRISPRInferredModelGrowthRate"]
    lineage_s = ann_indexed["OncotreeLineage"]
    origin_s = ann_indexed["PrimaryOrMetastasis"]

    gene_4d = pd.DataFrame(
        {
            "mean_chronos": chronos_df.mean(axis=0),
            "sd_chronos": chronos_df.std(axis=0),
            "r_chronos_growth": [
                float(np.corrcoef(chronos_df[g].to_numpy(), growth_s.to_numpy())[0, 1])
                for g in dep_genes
            ],
            "mean_ccle_expr": rng.uniform(2.0, 8.0, size=len(dep_genes)),
        },
        index=dep_genes,
    )
    depmap_data = {
        "chronos_df": chronos_df,
        "cn_log2_df": cn_log2_df,
        "growth_rate": growth_s,
        "lineage": lineage_s,
        "origin": origin_s,
        "common_essentials": dep_genes[-4:],
        "prolif_genes": dep_genes[-8:-4],
        "median_log2_tpm": pd.Series(rng.uniform(2.0, 7.0, size=len(dep_genes)), index=dep_genes),
        "cmgene_genes": dep_genes[:8],
        "tsgene_genes": dep_genes[6:10],
        "gene_4d_features": gene_4d,
    }

    return {
        "core_samples": core_samples,
        "core_times": core_times,
        "core_events": core_events,
        "core_heads": np.array(core_heads, dtype=np.int64),
        "core_train_mask": np.array(core_train_mask, dtype=bool),
        "core_treat_groups": np.array(core_treat_groups, dtype=object),
        "core_lineages": core_lineages,
        "paired_tcga_cptac2": paired_tcga_cptac2,
        "msk_samples": msk_samples,
        "msk_targets": msk_targets,
        "msk_lineages": msk_lineages,
        "cptac3_samples": cptac3_samples,
        "cptac3_times": cptac3_times,
        "cptac3_events": cptac3_events,
        "gse2034_data": gse2034_data,
        "gse25066_data": gse25066_data,
        "metmap_data": metmap_data,
        "depmap_data": depmap_data,
    }


def run_synthetic_smoke_pipeline(
    work_dir: Path | str,
    *,
    seed: int = 42,
    epochs: int = 1,
    run_full_24m_check: bool = True,
) -> dict[str, Any]:
    """Execute the FULL CaMP-1 Stage 6 chain (6A -> 6B -> 6C -> 6D) on synthetic CPU data."""
    t_start = time.perf_counter()
    root = Path(work_dir).resolve()
    ckpt_dir = root / "stage_cache"
    out_dir = root / "results"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_24m_res = (
        run_full_camp1_sanity_check(seed=seed, device="cpu")
        if run_full_24m_check
        else {"passed": True, "skipped": True}
    )

    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=seed)
    arch = CaMP1ArchConfig.compact_smoke()
    token_cache: dict[str, SingleSampleTokens] = {}
    shard_configs: list[ShardConfig] = []

    # 1) Stage 6A: Permissive CaMP-1 Backbone SSL Pretraining
    cfg_6a = ShardConfig(
        shard_id="6A-smoke",
        stage="6A",
        track=ModelTrack.CAMP1_CORE,
        seed=seed,
        epochs=epochs,
        batch_size=32,
        lr=1e-3,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )
    shard_configs.append(cfg_6a)
    res_6a = run_stage_6a_ssl(
        cfg_6a,
        samples=suite["core_samples"],
        tokenizer=tokenizer,
        arch_config=arch,
        sample_lineages=suite["core_lineages"],
        token_cache=token_cache,
    )

    # 2) Stage 6B-core: Joint Head 1 + Head 2 PC-CSH + Gradient Conflict + SCAN-B None Intercept
    cfg_6b_core = ShardConfig(
        shard_id="6B-core-smoke",
        stage="6B-core",
        track=ModelTrack.CAMP1_CORE,
        seed=seed,
        epochs=epochs,
        batch_size=32,
        lr=1e-3,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        init_checkpoint=res_6a["model_path"],
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )
    shard_configs.append(cfg_6b_core)
    res_6b_core = run_stage_6b_core(
        cfg_6b_core,
        samples=suite["core_samples"],
        tokenizer=tokenizer,
        times=suite["core_times"],
        events=suite["core_events"],
        head_indicators=suite["core_heads"],
        is_train_mask=suite["core_train_mask"],
        treat_groups=suite["core_treat_groups"],
        arch_config=arch,
        token_cache=token_cache,
    )

    # 3) Stage 6B-tropism-frozen: 100% Frozen Core Trunk + Head 3 on Primary MSK-MET
    cfg_6b_frozen = ShardConfig(
        shard_id="6B-tropism-frozen-smoke",
        stage="6B-tropism-frozen",
        track=ModelTrack.CAMP1_TROPISM_FROZEN,
        seed=seed,
        epochs=epochs,
        batch_size=32,
        lr=1e-3,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        init_checkpoint=res_6b_core["model_path"],
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )
    shard_configs.append(cfg_6b_frozen)
    res_6b_frozen = run_stage_6b_tropism_frozen(
        cfg_6b_frozen,
        samples=suite["msk_samples"],
        tokenizer=tokenizer,
        targets=suite["msk_targets"],
        arch_config=arch,
        token_cache=token_cache,
    )

    # 4) Stage 6B-tropism-forked: Co-Regularized Ablation (Source Core Untouched)
    cfg_6b_forked = ShardConfig(
        shard_id="6B-tropism-forked-smoke",
        stage="6B-tropism-forked",
        track=ModelTrack.CAMP1_TROPISM_FORKED,
        seed=seed,
        epochs=epochs,
        batch_size=32,
        lr=1e-3,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        init_checkpoint=res_6b_core["model_path"],
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )
    shard_configs.append(cfg_6b_forked)
    res_6b_forked = run_stage_6b_tropism_forked(
        cfg_6b_forked,
        msk_samples=suite["msk_samples"],
        msk_targets=suite["msk_targets"],
        ssl_paired_samples=suite["paired_tcga_cptac2"],
        tokenizer=tokenizer,
        arch_config=arch,
        token_cache=token_cache,
    )

    # 5) Stage 6C-loco: Strict-LOCO Held-Out Lineage ("Breast Cancer")
    cfg_6c_loco = ShardConfig(
        shard_id="6C-loco-breast-smoke",
        stage="6C-loco",
        track=ModelTrack.CAMP1_TROPISM_FROZEN,
        seed=seed,
        epochs=1,
        batch_size=24,
        lr=1e-3,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        strict_loco_lineage="Breast Cancer",
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )
    shard_configs.append(cfg_6c_loco)
    res_6c_loco = run_stage_6c_loco(
        cfg_6c_loco,
        ssl_samples=suite["core_samples"],
        ssl_lineages=suite["core_lineages"],
        msk_samples=suite["msk_samples"],
        msk_targets=suite["msk_targets"],
        msk_lineages=suite["msk_lineages"],
        tokenizer=tokenizer,
        arch_config=arch,
        token_cache=token_cache,
    )

    # 6) Stage 6C-moddrop: 8-Subset Missing-Modality Zero-Retraining Matrix on CPTAC-3
    cfg_6c_moddrop = ShardConfig(
        shard_id="6C-moddrop-smoke",
        stage="6C-moddrop",
        track=ModelTrack.CAMP1_CORE,
        seed=seed,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )
    shard_configs.append(cfg_6c_moddrop)
    res_6c_moddrop = run_stage_6c_moddrop(
        cfg_6c_moddrop,
        core_checkpoint=res_6b_core["model_path"],
        eval_samples=suite["cptac3_samples"],
        eval_times=suite["cptac3_times"],
        eval_events=suite["cptac3_events"],
        eval_tau=1.0,
        tokenizer=tokenizer,
        arch_config=arch,
        token_cache=token_cache,
    )

    # 7) Stage 6D: External Evaluation, GSE25066 F1+F2, E3.1 MetMap 4-View, E3.3 DepMap Chronos
    cfg_6d = ShardConfig(
        shard_id="6D-smoke",
        stage="6D",
        track=ModelTrack.CAMP1_CORE,
        seed=seed,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )
    shard_configs.append(cfg_6d)
    cal_info = res_6b_core["calibration"]
    res_6d = run_stage_6d_external_eval(
        cfg_6d,
        core_checkpoint=res_6b_core["model_path"],
        tropism_checkpoint=res_6b_frozen["model_path"],
        gse2034_data=suite["gse2034_data"],
        gse25066_data=suite["gse25066_data"],
        metmap_data=suite["metmap_data"],
        depmap_data=suite["depmap_data"],
        tokenizer=tokenizer,
        scanb_none_intercept=cal_info["scanb_none_untreated_intercept"]["intercept_shift"],
        temperature=cal_info["temperature_scaling"]["temperature"],
        arch_config=arch,
        n_depmap_nulls=20,
        token_cache=token_cache,
    )

    # 8) Reproducibility Ledger & 100% SHA-256 Verification
    repro_path = write_repro_manifest(
        out_dir,
        seed=seed,
        shard_configs=shard_configs,
        extra_metadata={"full_24m_sanity_check": full_24m_res},
    )
    repro_check = verify_repro_manifest(repro_path, raise_on_error=True)

    elapsed = round(time.perf_counter() - t_start, 3)
    return {
        "status": "completed",
        "elapsed_seconds": elapsed,
        "output_dir": str(out_dir),
        "checkpoint_dir": str(ckpt_dir),
        "repro_path": str(repro_path),
        "repro_verification": repro_check,
        "full_24m_sanity_check": full_24m_res,
        "stages": {
            "6A": res_6a,
            "6B-core": res_6b_core,
            "6B-tropism-frozen": res_6b_frozen,
            "6B-tropism-forked": res_6b_forked,
            "6C-loco": res_6c_loco,
            "6C-moddrop": {k: v for k, v in res_6c_moddrop.items() if k != "matrix_df"},
            "6D": res_6d,
        },
    }


# ---------------------------------------------------------------------------
# Stage 6B-Comp-Neural & 6B-Comp-TabPFN Production Comparator Shards (HB-V2-1)
# ---------------------------------------------------------------------------
def _tokens_to_dense_pathway_matrix(
    tokens: Sequence[SingleSampleTokens],
    n_pathways: int = 350,
) -> np.ndarray:
    """Extract dense `[N, n_pathways]` single-sample pathway matrix from packed tokens."""
    mat = np.zeros((len(tokens), n_pathways), dtype=np.float32)
    for i, t in enumerate(tokens):
        for pos, eid in enumerate(t.entity_ids):
            e = int(eid)
            if 0 <= e < n_pathways:
                if t.modality_mask[pos, int(Modality.RNA)]:
                    mat[i, e] = float(t.rna_scalar[pos, 0])
                elif t.modality_mask[pos, int(Modality.DNA)]:
                    mat[i, e] = float(t.dna_features[pos, 2])
                elif t.modality_mask[pos, int(Modality.PROTEOMICS)]:
                    mat[i, e] = float(t.prot_scalar[pos, 0])
    return mat


def run_stage_6b_comp_classical(
    config: ShardConfig,
    *,
    core_tokens: Sequence[SingleSampleTokens],
    core_times: np.ndarray,
    core_events: np.ndarray,
    core_train_mask: np.ndarray,
    msk_tokens: Optional[Sequence[SingleSampleTokens]] = None,
    msk_targets: Optional[np.ndarray] = None,
    msk_lineages: Optional[Sequence[str]] = None,
    msk_train_mask: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Run CPU-bound classical comparators (Cox, Fine-Gray, ElasticNet, LightGBM, LineagePrior) on free CPU pod."""
    from src.baselines.comparators import (
        CancerTypeLineagePriorComparator,
        ElasticNetComparator,
        LightGBMComparator,
        PenalizedCauseSpecificCoxComparator,
        PenalizedFineGrayComparator,
    )

    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    set_deterministic_seed(config.seed)
    X_core = _tokens_to_dense_pathway_matrix(core_tokens)
    t_arr = np.asarray(core_times, dtype=np.float64)
    e_arr = np.asarray(core_events, dtype=np.int64)
    tr = np.asarray(core_train_mask, dtype=bool)
    va = ~tr if np.any(~tr) else tr
    tau_eval = 5.0

    surv_preds: dict[str, np.ndarray] = {}
    for name, model in [
        ("PenalizedCauseSpecificCox", PenalizedCauseSpecificCoxComparator(l2_penalty=1.0, eval_times=(tau_eval,))),
        ("PenalizedFineGray", PenalizedFineGrayComparator(l2_penalty=1.0, eval_times=(tau_eval,))),
        ("ElasticNet_Survival", ElasticNetComparator(task="survival", eval_times=(tau_eval,), random_state=config.seed)),
        ("LightGBM_Survival", LightGBMComparator(task="survival", eval_times=(tau_eval,), random_state=config.seed)),
    ]:
        model.fit(X_core[tr], t_arr[tr], e_arr[tr])
        cif = np.asarray(model.predict_cif(X_core[va], eval_times=[tau_eval]), dtype=np.float64)
        surv_preds[name] = cif[:, 0, 0] if cif.ndim == 3 else cif.reshape(-1)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    df_surv = pd.DataFrame(
        {
            "sample_id": [core_tokens[i].sample_id for i in np.flatnonzero(va)],
            "time_years": t_arr[va],
            "event_cr": e_arr[va],
            **{f"cif5_{k}": v for k, v in surv_preds.items()},
        }
    )
    pq_surv = out_dir / f"{config.shard_id}_classical_survival.parquet"
    atomic_parquet_write(df_surv, pq_surv)
    outputs.append(pq_surv)

    trop_models: list[str] = []
    if msk_tokens is not None and msk_targets is not None and msk_lineages is not None and msk_train_mask is not None:
        X_msk = _tokens_to_dense_pathway_matrix(msk_tokens)
        y_msk = np.asarray(msk_targets, dtype=np.float64)
        lin_arr = np.asarray(msk_lineages, dtype=object)
        mtr = np.asarray(msk_train_mask, dtype=bool)
        mva = ~mtr if np.any(~mtr) else mtr
        trop_cols: dict[str, Any] = {
            "sample_id": [msk_tokens[i].sample_id for i in np.flatnonzero(mva)],
            "lineage": lin_arr[mva].tolist(),
        }
        lp = CancerTypeLineagePriorComparator()
        lp.fit(X_msk[mtr], y_msk[mtr], lineages=lin_arr[mtr])
        p_lp = np.asarray(lp.predict_proba(X_msk[mva], lineages=lin_arr[mva]), dtype=np.float64)
        for j, tgt in enumerate(ALL_TROPISM_TARGETS):
            trop_cols[f"lineage_prior_{tgt}"] = p_lp[:, j]
        trop_models.append("CancerTypeLineagePrior")

        for name, clf in [
            ("ElasticNet_Tropism", ElasticNetComparator(task="organotropism", random_state=config.seed)),
            ("LightGBM_Tropism", LightGBMComparator(task="organotropism", random_state=config.seed)),
        ]:
            clf.fit(X_msk[mtr], y_msk[mtr])
            p_m = np.asarray(clf.predict_proba(X_msk[mva]), dtype=np.float64)
            for j, tgt in enumerate(ALL_TROPISM_TARGETS):
                trop_cols[f"{name}_{tgt}"] = p_m[:, j]
            trop_models.append(name)

        pq_trop = out_dir / f"{config.shard_id}_classical_tropism.parquet"
        atomic_parquet_write(pd.DataFrame(trop_cols), pq_trop)
        outputs.append(pq_trop)

    done_path = write_shard_done(
        out_dir,
        config.shard_id,
        outputs,
        stage=config.stage,
        metadata={"survival_comparators": list(surv_preds.keys()), "tropism_comparators": trop_models},
    )
    return {"status": "completed", "shard_id": config.shard_id, "outputs": [str(p) for p in outputs], "done_path": str(done_path)}


def run_stage_6b_comp_neural(
    config: ShardConfig,
    *,
    tokens: Sequence[SingleSampleTokens],
    times: np.ndarray,
    events: np.ndarray,
    is_train_mask: np.ndarray,
) -> dict[str, Any]:
    """Run Stage 6B-comp-neural comparators (PNET, NeuralFineGray, DeepHit alpha=0/>0, Cox, LightGBM)."""
    from src.baselines.comparators import (
        DeepHitComparator,
        LightGBMComparator,
        NeuralFineGrayComparator,
        PNETComparator,
        PenalizedCauseSpecificCoxComparator,
    )

    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    set_deterministic_seed(config.seed)
    dev_str = str(resolve_device(config.device))
    X = _tokens_to_dense_pathway_matrix(tokens)
    t_arr = np.asarray(times, dtype=np.float64)
    e_arr = np.asarray(events, dtype=np.int64)
    tr = np.asarray(is_train_mask, dtype=bool)
    va = ~tr if np.any(~tr) else tr
    tau_eval = 5.0

    preds: dict[str, np.ndarray] = {}
    neural_epochs = max(1, min(int(config.epochs), 50))
    for name, model in [
        ("PenalizedCauseSpecificCox", PenalizedCauseSpecificCoxComparator(l2_penalty=1.0, eval_times=(tau_eval,))),
        ("LightGBM", LightGBMComparator(task="survival", eval_times=(tau_eval,), random_state=config.seed)),
        ("PNET", PNETComparator(task="survival", eval_times=(tau_eval,), epochs=neural_epochs, batch_size=config.batch_size, random_state=config.seed, device=dev_str)),
        ("NeuralFineGray", NeuralFineGrayComparator(eval_times=(tau_eval,), epochs=neural_epochs, batch_size=config.batch_size, random_state=config.seed, device=dev_str)),
        ("DeepHit_alpha0", DeepHitComparator(alpha=0.0, eval_times=(tau_eval,), epochs=neural_epochs, batch_size=config.batch_size, random_state=config.seed, device=dev_str)),
        ("DeepHit_alpha05", DeepHitComparator(alpha=0.5, eval_times=(tau_eval,), epochs=neural_epochs, batch_size=config.batch_size, random_state=config.seed, device=dev_str)),
    ]:
        model.fit(X[tr], t_arr[tr], e_arr[tr])
        cif = np.asarray(model.predict_cif(X[va], eval_times=[tau_eval]), dtype=np.float64)
        preds[name] = cif[:, 0, 0] if cif.ndim == 3 else cif.reshape(-1)

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "sample_id": [tokens[i].sample_id for i in np.flatnonzero(va)],
            "time_years": t_arr[va],
            "event_cr": e_arr[va],
            **{f"cif5_{k}": v for k, v in preds.items()},
        }
    )
    pq_path = out_dir / f"{config.shard_id}_comp_neural.parquet"
    atomic_parquet_write(df, pq_path)
    done_path = write_shard_done(out_dir, config.shard_id, [pq_path], stage=config.stage, metadata={"comparators": list(preds.keys())})
    return {"status": "completed", "shard_id": config.shard_id, "preds_path": str(pq_path), "done_path": str(done_path)}


def run_stage_6b_comp_tabpfn(
    config: ShardConfig,
    *,
    tokens: Sequence[SingleSampleTokens],
    targets: np.ndarray,
    is_train_mask: np.ndarray,
    lineages: Optional[Sequence[str]] = None,
    times: Optional[np.ndarray] = None,
    events: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """Run Stage 6B-comp-tabpfn comparator (TabPFN v2, isolated in requirements-bench.txt)."""
    from src.baselines.comparators import TabPFNv2Comparator

    done_existing = check_shard_done(config.output_dir, config.shard_id)
    if done_existing is not None:
        return {"status": "skipped_completed", "shard_id": config.shard_id, "done": done_existing}

    set_deterministic_seed(config.seed)
    dev_str = str(resolve_device(config.device))
    X = _tokens_to_dense_pathway_matrix(tokens)
    tr = np.asarray(is_train_mask, dtype=bool)
    va = ~tr if np.any(~tr) else tr

    if times is not None and events is not None:
        comp = TabPFNv2Comparator(task="survival", eval_times=(5.0,), device=dev_str, random_state=config.seed)
        comp.fit(X[tr], np.asarray(times[tr], dtype=np.float64), np.asarray(events[tr], dtype=np.int64))
        cif = np.asarray(comp.predict_cif(X[va], eval_times=[5.0]), dtype=np.float64)
        p_val = cif[:, 0, 0] if cif.ndim == 3 else cif.reshape(-1)
        df = pd.DataFrame({"sample_id": [tokens[i].sample_id for i in np.flatnonzero(va)], "tabpfn_cif5": p_val})
    else:
        y_arr = np.asarray(targets, dtype=np.float64)
        lin_arr = np.asarray(lineages, dtype=object) if lineages is not None else None
        comp = TabPFNv2Comparator(task="organotropism", device=dev_str, random_state=config.seed)
        comp.fit(X[tr], y_arr[tr], lineages=lin_arr[tr] if lin_arr is not None else None)
        p_val = np.asarray(comp.predict_proba(X[va], lineages=lin_arr[va] if lin_arr is not None else None), dtype=np.float64)
        cols = {f"tabpfn_prob_{t}": p_val[:, j] for j, t in enumerate(ALL_TROPISM_TARGETS)}
        df = pd.DataFrame({"sample_id": [tokens[i].sample_id for i in np.flatnonzero(va)], **cols})

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pq_path = out_dir / f"{config.shard_id}_comp_tabpfn.parquet"
    atomic_parquet_write(df, pq_path)
    done_path = write_shard_done(out_dir, config.shard_id, [pq_path], stage=config.stage)
    return {"status": "completed", "shard_id": config.shard_id, "preds_path": str(pq_path), "done_path": str(done_path)}


def _select_gene_symbol_column(columns: Sequence[str], *, path: Path) -> str:
    """Select an HGNC symbol column, prioritizing 'symbol' and never picking '*id' columns."""
    cols = [str(c) for c in columns]
    lower_map = [(c, c.strip().lower()) for c in cols]

    for exact in ("genesymbol", "gene_symbol", "hgnc_symbol", "symbol"):
        for c, cl in lower_map:
            if cl == exact:
                return c

    for c, cl in lower_map:
        if "symbol" in cl and not (cl.endswith("id") or cl.endswith("_id")):
            return c

    for c, cl in lower_map:
        if "gene" in cl and not (
            cl.endswith("id")
            or cl.endswith("_id")
            or "entrez" in cl
            or "ensembl" in cl
            or "type" in cl
        ):
            return c

    raise ValueError(f"Could not locate an HGNC gene symbol column in {path} (columns={cols}).")


def _extract_hgnc_symbols_from_tsv(path: Path) -> list[str]:
    """Read a reference gene TSV and return sorted non-empty, non-numeric HGNC symbols."""
    df = pd.read_csv(path, sep="\t", low_memory=False)
    col = _select_gene_symbol_column(df.columns, path=path)
    raw_vals = [str(x).strip() for x in df[col].dropna() if str(x).strip()]
    numeric_vals = [v for v in raw_vals if v.isdigit()]
    symbols = sorted({v for v in raw_vals if not v.isdigit()})
    if not symbols or len(numeric_vals) >= len(raw_vals) / 2:
        raise ValueError(
            f"Reference gene file {path} column {col!r} did not yield valid non-numeric HGNC symbols "
            f"(n_valid={len(symbols)}, n_numeric={len(numeric_vals)})."
        )
    return symbols


def _load_real_depmap_ref_sets(
    repo_root: Optional[Path] = None,
) -> tuple[list[str], list[str], set[str]]:
    """Load real CMGene, TSGene 2.0, and Venet meta-PCNA reference gene lists from Stage 4."""
    from src.data.ingest_and_manifest import DEFAULT_REPO_ROOT

    root = Path(repo_root) if repo_root is not None else DEFAULT_REPO_ROOT
    ref_dir = root / "data/raw/refs"

    cm_genes: list[str] = []
    cm_path = ref_dir / "cmgene_human.txt"
    if cm_path.exists():
        cm_genes = _extract_hgnc_symbols_from_tsv(cm_path)

    ts_genes: list[str] = []
    ts_path = ref_dir / "Human_TSGs.txt"
    if ts_path.exists():
        ts_genes = _extract_hgnc_symbols_from_tsv(ts_path)

    prolif_set: set[str] = set()
    pcna_path = root / "data/venet_meta_pcna_131.json"
    if pcna_path.exists():
        pdata = json.loads(pcna_path.read_text(encoding="utf-8"))
        prolif_set = {str(g).strip() for g in pdata.get("symbols", pdata.get("genes", [])) if str(g).strip()}

    return cm_genes, ts_genes, prolif_set


# ---------------------------------------------------------------------------
# CLI Entrypoint (`python -m src.train.qualia_runner`)
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m src.train.qualia_runner",
        description="CaMP-1 Stage 6 Qualia Max A100 SIGTERM-hardened training & evaluation runner.",
    )
    p.add_argument("--synthetic-smoke", action="store_true", help="Run full synthetic CPU smoke pipeline (6A->6D).")
    p.add_argument("--verify-repro", type=str, default=None, help="Verify SHA-256 digests in a repro.json manifest.")
    p.add_argument("--write-repro", action="store_true", help="Write & SHA-256 verify repro.json across --output-dir.")
    p.add_argument(
        "--stage",
        type=str,
        default="6A",
        help="Stage 6 shard type (6A, 6B-core, 6B-tropism-frozen, 6B-tropism-forked, 6B-comp-classical, 6B-comp-neural, 6B-comp-tabpfn, 6C-loco, 6C-moddrop, 6D, 6D-controls-e32).",
    )
    p.add_argument("--shard-id", type=str, default="shard-0", help="Unique shard identifier.")
    p.add_argument("--stage-cache-dir", type=str, default="stage_cache", help="Pre-tokenized real Stage 4 stage_cache/ directory.")
    p.add_argument("--build-cache-if-missing", action="store_true", help="Auto-build pre-tokenized stage_cache/ shards if missing.")
    p.add_argument("--max-per-cohort", type=int, default=None, help="Optional cap per cohort when auto-building cache (for mini-smoke).")
    p.add_argument("--output-dir", type=str, default="results", help="Output directory for artifacts & .done.json.")
    p.add_argument("--checkpoint-dir", type=str, default="stage_cache", help="Directory for atomic ckpt_latest.pt.")
    p.add_argument("--init-checkpoint", type=str, default=None, help="Optional initialization checkpoint path.")
    p.add_argument("--tropism-checkpoint", type=str, default=None, help="Head 3 tropism checkpoint path for Stage 6D.")
    p.add_argument("--forked-checkpoint", type=str, default=None, help="Optional unfrozen-trunk ablation checkpoint for Stage 6D-controls-e32.")
    p.add_argument("--core-checkpoints", nargs="+", default=None, help="Optional list of 5-seed Core checkpoints for Stage 6D ensemble JS UQ.")
    p.add_argument("--e32-max-samples", type=int, default=48, help="Stratified max samples per cohort for E3.2 counterfactual pathway ablation.")
    p.add_argument("--n-venet-random", type=int, default=100, help="Number of size-matched random signatures for E1.3 Venet null.")
    p.add_argument("--strict-loco-lineage", type=str, default=None, help="Held-out lineage for Strict-LOCO isolation.")
    p.add_argument("--use-compact-arch", action="store_true", help="Use compact smoke arch (default: production 24.75M CaMP-1).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-wall-minutes", type=float, default=85.0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-amp-bf16", action="store_true")
    p.add_argument("--skip-24m-check", action="store_true", help="Skip 1-batch 24.75M forward check in smoke mode.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.verify_repro is not None:
        res = verify_repro_manifest(args.verify_repro, raise_on_error=False)
        print(json.dumps(res, indent=2))
        return 0 if res["passed"] else 1

    if args.write_repro:
        out_root = Path(args.output_dir)
        done_records = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(out_root.glob("*.done.json"))
        ]
        repro_path = write_repro_manifest(args.output_dir, seed=args.seed, shard_configs=done_records)
        res = verify_repro_manifest(repro_path, raise_on_error=False)
        print(json.dumps({"repro_path": str(repro_path), **res}, indent=2))
        return 0 if res["passed"] else 1

    if args.synthetic_smoke:
        summary = run_synthetic_smoke_pipeline(
            work_dir=args.output_dir,
            seed=args.seed,
            epochs=args.epochs,
            run_full_24m_check=(not args.skip_24m_check),
        )
        print(
            json.dumps(
                {
                    "status": summary["status"],
                    "elapsed_seconds": summary["elapsed_seconds"],
                    "repro_verified_files": summary["repro_verification"]["verified_count"],
                    "full_24m_params": summary["full_24m_sanity_check"].get("inference_params"),
                    "output_dir": summary["output_dir"],
                },
                indent=2,
            )
        )
        return 0

    # Production Stage 6 execution wired strictly to real Stage 4 pre-tokenized stage_cache/ (HB-V2-1)
    from src.data.stage_cache_builder import (
        assemble_core_pool,
        build_stage_cache,
        compute_empirical_lineage_priors,
        load_stage_cache_shard,
    )

    cache_dir = Path(args.stage_cache_dir)
    if args.build_cache_if_missing and not (cache_dir / "cache_index.json").exists():
        build_stage_cache(cache_dir, max_per_cohort=args.max_per_cohort, seed=args.seed)

    arch = CaMP1ArchConfig.compact_smoke() if args.use_compact_arch else CaMP1ArchConfig.production()
    cfg = ShardConfig(
        shard_id=args.shard_id,
        stage=args.stage,
        seed=args.seed,
        fold=args.fold,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_wall_minutes=args.max_wall_minutes,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        init_checkpoint=args.init_checkpoint,
        strict_loco_lineage=args.strict_loco_lineage,
        device=args.device,
        use_amp_bf16=(not args.no_amp_bf16),
        synthetic_smoke=False,
    )

    if args.stage == "6A":
        pool = assemble_core_pool(
            cache_dir,
            fold=args.fold,
            include_ssl_only_cptac2=True,
            held_out_loco_lineage=args.strict_loco_lineage,
        )
        res = run_stage_6a_ssl(
            cfg,
            samples=pool["tokens"],
            arch_config=arch,
            sample_lineages=pool["lineages"],
        )
    elif args.stage == "6B-core":
        pool = assemble_core_pool(
            cache_dir,
            fold=args.fold,
            include_ssl_only_cptac2=False,
            held_out_loco_lineage=args.strict_loco_lineage,
        )
        sup_idx = np.flatnonzero(pool["supervised_mask"])
        res = run_stage_6b_core(
            cfg,
            samples=[pool["tokens"][i] for i in sup_idx],
            times=pool["times"][sup_idx],
            events=pool["events"][sup_idx],
            head_indicators=pool["heads"][sup_idx],
            is_train_mask=pool["is_train_mask"][sup_idx],
            treat_groups=[pool["treat_groups"][i] for i in sup_idx],
            sample_lineages=[pool["lineages"][i] for i in sup_idx],
            arch_config=arch,
        )
    elif args.stage == "6B-tropism-frozen":
        msk = load_stage_cache_shard(cache_dir, "msk_met_marginal")
        train_mask = np.asarray(msk["folds"], dtype=np.int64) != int(args.fold)
        lin_map, glob_logits = compute_empirical_lineage_priors(msk["lineages"], msk["targets"], train_mask)
        toks_with_prior = [
            dataclasses.replace(tok, lineage_prior_logits=lin_map.get(str(lin), glob_logits).copy())
            for tok, lin in zip(msk["tokens"], msk["lineages"])
        ]
        res = run_stage_6b_tropism_frozen(
            cfg,
            samples=toks_with_prior,
            targets=msk["targets"],
            is_train_mask=train_mask,
            arch_config=arch,
        )
    elif args.stage == "6B-tropism-forked":
        msk = load_stage_cache_shard(cache_dir, "msk_met_marginal")
        tcga = load_stage_cache_shard(cache_dir, "tcga_pancan")
        cptac2 = load_stage_cache_shard(cache_dir, "cptac2_ssl")
        paired_tokens = list(tcga["tokens"]) + list(cptac2["tokens"])
        train_mask = np.asarray(msk["folds"], dtype=np.int64) != int(args.fold)
        lin_map, glob_logits = compute_empirical_lineage_priors(msk["lineages"], msk["targets"], train_mask)
        toks_with_prior = [
            dataclasses.replace(tok, lineage_prior_logits=lin_map.get(str(lin), glob_logits).copy())
            for tok, lin in zip(msk["tokens"], msk["lineages"])
        ]
        # W-V2-R2-2: Strictly filter MSK-MET training rows to train_mask (zero held-out fold leakage)
        tr_idx = np.flatnonzero(train_mask)
        res = run_stage_6b_tropism_forked(
            cfg,
            msk_samples=[toks_with_prior[int(i)] for i in tr_idx],
            msk_targets=msk["targets"][tr_idx],
            ssl_paired_samples=paired_tokens,
            arch_config=arch,
        )
    elif args.stage == "6B-comp-classical":
        pool = assemble_core_pool(cache_dir, fold=args.fold, include_ssl_only_cptac2=False)
        sup_idx = np.flatnonzero(pool["supervised_mask"])
        msk_shard = load_stage_cache_shard(cache_dir, "msk_met_marginal") if (cache_dir / "tokens" / "msk_met_marginal.pt").exists() else None
        res = run_stage_6b_comp_classical(
            cfg,
            core_tokens=[pool["tokens"][i] for i in sup_idx],
            core_times=pool["times"][sup_idx],
            core_events=pool["events"][sup_idx],
            core_train_mask=pool["is_train_mask"][sup_idx],
            msk_tokens=msk_shard["tokens"] if msk_shard is not None else None,
            msk_targets=msk_shard["targets"] if msk_shard is not None else None,
            msk_lineages=msk_shard["lineages"] if msk_shard is not None else None,
            msk_train_mask=(np.asarray(msk_shard["folds"], dtype=np.int64) != int(args.fold)) if msk_shard is not None else None,
        )
    elif args.stage == "6B-comp-neural":
        pool = assemble_core_pool(cache_dir, fold=args.fold, include_ssl_only_cptac2=False)
        sup_idx = np.flatnonzero(pool["supervised_mask"])
        res = run_stage_6b_comp_neural(
            cfg,
            tokens=[pool["tokens"][i] for i in sup_idx],
            times=pool["times"][sup_idx],
            events=pool["events"][sup_idx],
            is_train_mask=pool["is_train_mask"][sup_idx],
        )
    elif args.stage == "6B-comp-tabpfn":
        msk = load_stage_cache_shard(cache_dir, "msk_met_marginal")
        train_mask = np.asarray(msk["folds"], dtype=np.int64) != int(args.fold)
        res = run_stage_6b_comp_tabpfn(
            cfg,
            tokens=msk["tokens"],
            targets=msk["targets"],
            lineages=msk["lineages"],
            is_train_mask=train_mask,
        )
    elif args.stage == "6C-loco":
        pool = assemble_core_pool(cache_dir, fold=args.fold, include_ssl_only_cptac2=True, held_out_loco_lineage=None)
        msk = load_stage_cache_shard(cache_dir, "msk_met_marginal")
        res = run_stage_6c_loco(
            cfg,
            ssl_samples=pool["tokens"],
            ssl_lineages=pool["lineages"],
            msk_samples=msk["tokens"],
            msk_targets=msk["targets"],
            msk_lineages=msk["lineages"],
            arch_config=arch,
        )
    elif args.stage == "6C-moddrop":
        if not args.init_checkpoint:
            raise ValueError("Stage 6C-moddrop requires --init-checkpoint pointing to the CaMP-1 survival checkpoint.")
        c3 = load_stage_cache_shard(cache_dir, "cptac3_ext")
        v_idx = np.flatnonzero(c3["has_valid_pfs"])
        res = run_stage_6c_moddrop(
            cfg,
            core_checkpoint=args.init_checkpoint,
            eval_samples=[c3["tokens"][i] for i in v_idx],
            eval_times=c3["times"][v_idx],
            eval_events=c3["events"][v_idx],
            eval_tau=1.0,
            eval_taus=(1.0, 2.0, 5.0),
            mask_unstable_ipcw=True,
            arch_config=arch,
        )
    elif args.stage == "6D":
        core_ckpts = args.core_checkpoints or ([args.init_checkpoint] if args.init_checkpoint else [])
        if not core_ckpts or not args.tropism_checkpoint:
            raise ValueError("Stage 6D requires --init-checkpoint (or --core-checkpoints) and --tropism-checkpoint.")
        g2034 = load_stage_cache_shard(cache_dir, "gse2034")
        g25066 = load_stage_cache_shard(cache_dir, "gse25066")
        g7390_path = cache_dir / "tokens" / "gse7390.pt"
        g7390_payload = None
        if g7390_path.exists():
            g7390 = load_stage_cache_shard(cache_dir, "gse7390")
            g7390_payload = {"samples": g7390["tokens"], "times": g7390["times"], "events": g7390["events"]}
        tier2_payload: dict[str, dict[str, Any]] = {}
        for slug in TIER2_NONBREAST_GEO_SLUGS:
            t2_path = cache_dir / "tokens" / f"{slug}.pt"
            if t2_path.exists():
                sh = load_stage_cache_shard(cache_dir, slug)
                tier2_payload[str(sh.get("cohort_name", slug.upper()))] = {
                    "samples": sh["tokens"],
                    "times": sh["times"],
                    "events": sh["events"],
                    "head": sh.get("head", HeadName.HEAD2_RFS_PFI.value),
                    "endpoint": sh.get("endpoint", "RFS"),
                    "adj_ctx": sh.get("adj_ctx"),
                }
        mm = load_stage_cache_shard(cache_dir, "metmap_depmap")
        chronos_df = mm["crispr_chronos"]
        rna_df = mm["rna"]
        cn_df = mm["cn_log2"]
        common_genes = sorted(set(chronos_df.columns) & set(rna_df.columns) & set(cn_df.columns))
        med_tpm = pd.Series(np.nanmedian(rna_df[common_genes].to_numpy(dtype=np.float64), axis=0), index=common_genes)
        ann = mm["annotation_df"].set_index("depmap_id")
        gr_aligned = ann["growth_rate"].reindex(chronos_df.index)
        r_cg = chronos_df[common_genes].apply(lambda col: col.corr(gr_aligned), axis=0).fillna(0.0)
        gene_4d = pd.DataFrame(
            {
                "mean_chronos": chronos_df[common_genes].mean(axis=0).fillna(0.0),
                "sd_chronos": chronos_df[common_genes].std(axis=0).fillna(0.1),
                "r_chronos_growth": r_cg,
                "mean_ccle_expr": rna_df[common_genes].mean(axis=0).fillna(0.0),
            },
            index=common_genes,
        )
        cm_genes, ts_genes, prolif_set = _load_real_depmap_ref_sets()
        res = run_stage_6d_external_eval(
            cfg,
            core_checkpoint=core_ckpts[0],
            core_checkpoints=core_ckpts,
            tropism_checkpoint=args.tropism_checkpoint,
            gse2034_data={"samples": g2034["tokens"], "times": g2034["times"], "events": g2034["events"]},
            gse7390_data=g7390_payload,
            gse25066_data={"samples": g25066["tokens"], "times": g25066["times"], "events": g25066["events"]},
            tier2_geo_cohorts=tier2_payload or None,
            metmap_data={"samples": mm["tokens"], "metmap_df": mm["metmap_long_df"], "annotation_df": mm["annotation_df"]},
            depmap_data={
                "chronos_df": chronos_df[common_genes],
                "growth_rate": ann["growth_rate"],
                "lineage": ann["lineage"],
                "origin": ann["corrected_site_of_origin"],
                "cn_log2_df": cn_df[common_genes],
                "common_essentials": set(mm["common_essentials"]),
                "prolif_genes": prolif_set,
                "median_log2_tpm": med_tpm,
                "cmgene_genes": cm_genes,
                "tsgene_genes": ts_genes,
                "gene_4d_features": gene_4d,
            },
            arch_config=arch,
            n_depmap_nulls=1000,
        )
    elif args.stage == "6D-controls-e32":
        if not args.init_checkpoint:
            raise ValueError("Stage 6D-controls-e32 requires --init-checkpoint pointing to a CaMP-1 survival checkpoint (e.g. 6B-core-s0_core_model.pt).")
        from src.data.ingest_and_manifest import (
            DEFAULT_REPO_ROOT,
            load_gse2034_cohort,
            load_gse7390_cohort,
            load_scanb_cohort,
            load_scanb_expression_chunked,
        )
        from src.data.stage_cache_builder import _safe_float, get_lineage_id

        repo_root = DEFAULT_REPO_ROOT
        vocab = EntityVocabulary.from_files(repo_root=repo_root)
        tokenizer = SingleSampleTokenizer(vocab=vocab)
        pcna_genes = load_meta_pcna_genes()
        out_root = Path(args.output_dir)
        rng_cli = np.random.default_rng(int(args.seed))
        e32_max = int(args.e32_max_samples)

        def _stratified_event_indices(events_arr: np.ndarray, max_n: int) -> np.ndarray:
            n_tot = len(events_arr)
            if n_tot <= max_n:
                return np.arange(n_tot, dtype=np.int64)
            ev1 = np.flatnonzero(events_arr == 1)
            ev0 = np.flatnonzero(events_arr != 1)
            n1 = min(len(ev1), max(2, max_n // 2))
            n0 = min(len(ev0), max_n - n1)
            chosen = np.concatenate(
                [
                    rng_cli.choice(ev1, size=n1, replace=False) if n1 > 0 else np.zeros(0, dtype=np.int64),
                    rng_cli.choice(ev0, size=n0, replace=False) if n0 > 0 else np.zeros(0, dtype=np.int64),
                ]
            )
            return np.sort(chosen.astype(np.int64))

        venet_cohorts: dict[str, dict[str, Any]] = {}
        genefu_breast_cohorts: dict[str, dict[str, Any]] = {}
        e32_rna_cohorts: dict[str, dict[str, Any]] = {}
        train_expr_for_resid: Optional[pd.DataFrame] = None
        train_pcna_for_resid: Optional[np.ndarray] = None

        # A) SCAN-B leak-free 5-fold OOF (`~is_train` across 6B-core-s0..4_oof.parquet)
        oof_frames = []
        for s_k in range(5):
            p_oof = out_root / f"6B-core-s{s_k}_oof.parquet"
            if p_oof.exists():
                df_k = pd.read_parquet(p_oof)
                sub_k = df_k[(~df_k["is_train"].astype(bool)) & (df_k["cohort_name"] == "SCANB.9206")].copy()
                sub_k["oof_fold"] = int(s_k)
                oof_frames.append(sub_k)
        if oof_frames:
            scanb_oof = pd.concat(oof_frames, ignore_index=True).drop_duplicates(subset=["sample_id"], keep="first")
            scanb_clin = load_scanb_cohort(repo_root=repo_root, drfi_only=False, load_omics=False).clinical
            scanb_clin = scanb_clin[scanb_clin["GEX.assay"].notna()].drop_duplicates(subset=["Patient"], keep="first")
            merged_sb = scanb_oof.merge(
                scanb_clin,
                left_on="sample_id",
                right_on="Patient",
                how="inner",
                suffixes=("", "_clin"),
            )
            assay_ids = merged_sb["GEX.assay"].astype(str).tolist()
            pid_by_assay = dict(zip(merged_sb["GEX.assay"].astype(str), merged_sb["sample_id"].astype(str)))
            sb_rna_g_x_s = load_scanb_expression_chunked(
                repo_root=repo_root, sample_ids=assay_ids, map_to_hgnc=True
            )
            sb_expr = sb_rna_g_x_s.T
            sb_expr.index = [pid_by_assay[str(a)] for a in sb_expr.index]
            merged_sb = merged_sb.set_index("sample_id").reindex(sb_expr.index).dropna(subset=["head1_cif_k1_5yr"])
            sb_expr = sb_expr.loc[merged_sb.index]

            age_col = "Age (5-year range, e.g., 35(31-35), 40(36-40), 45(41-45) etc.)"
            sb_clin_cov = pd.DataFrame(
                {
                    "AGE": pd.to_numeric(merged_sb.get(age_col), errors="coerce"),
                    "TUMOR_SIZE_CM": pd.to_numeric(merged_sb.get("Size.mm"), errors="coerce") / 10.0,
                    "AJCC_N": _parse_scanb_ajcc_n(merged_sb),
                    "GRADE": pd.to_numeric(merged_sb.get("NHG"), errors="coerce"),
                },
                index=merged_sb.index,
            )
            sb_times = merged_sb["time_years"].to_numpy(dtype=np.float64)
            sb_events = merged_sb["event_cr"].to_numpy(dtype=np.int64)
            sb_preds = merged_sb["head1_cif_k1_5yr"].to_numpy(dtype=np.float64)
            venet_cohorts["SCANB.9206"] = {
                "expr_df": sb_expr,
                "times": sb_times,
                "events": sb_events,
                "pred_score": sb_preds,
                "clinical_df": sb_clin_cov,
                "tau": 5.0,
            }

            # Strictly training-fold (fold != 0) SCAN-B samples for leak-free MetaPCNAResidualizer
            sb_pcna_all = _compute_n1_singscore_series(sb_expr, pcna_genes)
            sb_folds = merged_sb["oof_fold"].to_numpy(dtype=np.int64)
            tr_sb_m = sb_folds != 0
            va_sb_idx = np.flatnonzero(sb_folds == 0)
            train_expr_for_resid = sb_expr.iloc[tr_sb_m]
            train_pcna_for_resid = sb_pcna_all[tr_sb_m]

            # Match fold-0 val samples to pre-tokenized stage_cache tokens for E3.2
            sb_shard = load_stage_cache_shard(cache_dir, "scanb_9206")
            sb_tok_map = {t.sample_id: t for t in sb_shard["tokens"]}
            va_pids_all = [str(merged_sb.index[i]) for i in va_sb_idx if str(merged_sb.index[i]) in sb_tok_map]
            va_ev_all = np.asarray([int(merged_sb.loc[pid, "event_cr"]) for pid in va_pids_all], dtype=np.int64)
            pick_sb = _stratified_event_indices(va_ev_all, e32_max)
            pick_pids = [va_pids_all[int(i)] for i in pick_sb]
            lid_brca = get_lineage_id("Breast Cancer")
            pick_clin_dicts = []
            for pid in pick_pids:
                cd: dict[str, Any] = {"CANCER_TYPE": lid_brca, "SEX": 0}
                for col_k in ("AGE", "TUMOR_SIZE_CM", "AJCC_N", "GRADE"):
                    v_c = _safe_float(sb_clin_cov.loc[pid, col_k])
                    if v_c is not None:
                        cd[col_k] = int(v_c) if col_k == "AJCC_N" else float(v_c)
                pick_clin_dicts.append(cd)
            e32_rna_cohorts["SCANB_fold0"] = {
                "tokens": [sb_tok_map[pid] for pid in pick_pids],
                "expr_df": sb_expr.loc[pick_pids],
                "pcna_scores": _compute_n1_singscore_series(sb_expr.loc[pick_pids], pcna_genes),
                "clinical_dicts": pick_clin_dicts,
                "lineage_id": lid_brca,
                "head": 1,
                "tau": 5.0,
                "cancer_group": "breast",
            }

        # B) GSE2034 & GSE7390 from freshly re-run 6D-external-ensemble.parquet (HB-V3-1 fixed)
        raw6d_path = out_root / "raw_predictions" / "6D-external-ensemble.parquet"
        raw6d_df = pd.read_parquet(raw6d_path) if raw6d_path.exists() else pd.DataFrame()
        lid_brca = get_lineage_id("Breast Cancer")
        for g_label, g_slug, loader_fn in (
            ("GSE2034", "gse2034", load_gse2034_cohort),
            ("GSE7390", "gse7390", load_gse7390_cohort),
        ):
            g_coh = loader_fn(repo_root=repo_root, load_omics=True)
            g_expr_full = g_coh.omics["rna"].T  # gsm x HGNC genes
            g_shard = load_stage_cache_shard(cache_dir, g_slug)
            g_tok_map = {t.sample_id: t for t in g_shard["tokens"]}

            if not raw6d_df.empty:
                sub6d = raw6d_df[(raw6d_df["cohort"] == g_label) & (raw6d_df["endpoint"] == "DMFS_5yr")].drop_duplicates(
                    subset=["sample_id"], keep="first"
                )
                common_gsms = [str(s) for s in sub6d["sample_id"] if str(s) in g_expr_full.index]
                sub6d = sub6d.set_index("sample_id").loc[common_gsms]
                g_expr = g_expr_full.loc[common_gsms]
                g_times = sub6d["time_years"].to_numpy(dtype=np.float64)
                g_events = sub6d["event"].to_numpy(dtype=np.int64)
                g_preds = sub6d["pred_prob"].to_numpy(dtype=np.float64)

                venet_cohorts[g_label] = {
                    "expr_df": g_expr,
                    "times": g_times,
                    "events": g_events,
                    "pred_score": g_preds,
                    "clinical_df": None,
                    "tau": 5.0,
                }
                genefu_breast_cohorts[g_label] = {
                    "expr_df": g_expr,
                    "times": g_times,
                    "events": g_events,
                    "tau": 5.0,
                }
                pick_g = _stratified_event_indices(g_events, e32_max)
                pick_gsms = [common_gsms[int(i)] for i in pick_g if common_gsms[int(i)] in g_tok_map]
                e32_rna_cohorts[g_label] = {
                    "tokens": [g_tok_map[gsm] for gsm in pick_gsms],
                    "expr_df": g_expr.loc[pick_gsms],
                    "pcna_scores": _compute_n1_singscore_series(g_expr.loc[pick_gsms], pcna_genes),
                    "clinical_dicts": [{"CANCER_TYPE": lid_brca} for _ in pick_gsms],
                    "lineage_id": lid_brca,
                    "head": 1,
                    "tau": 5.0,
                    "cancer_group": "breast",
                }

        # C) MSK-MET GENE_PANEL probe + optional 6B-tropism-forked held-out fold-0 eval
        msk = load_stage_cache_shard(cache_dir, "msk_met_marginal")
        msk_panel_payload = {
            "gene_panels": msk["gene_panels"],
            "targets": msk["targets"],
            "folds": msk["folds"],
            "tokens": msk["tokens"],
        }
        forked_ckpt = (
            Path(args.forked_checkpoint)
            if args.forked_checkpoint
            else (out_root / "6B-tropism-forked_tropism_forked.pt")
        )
        forked_eval_payload = None
        if forked_ckpt.exists():
            train_mask_f0 = np.asarray(msk["folds"], dtype=np.int64) != 0
            lin_map_f0, glob_logits_f0 = compute_empirical_lineage_priors(
                msk["lineages"], msk["targets"], train_mask_f0
            )
            toks_f0_prior = [
                dataclasses.replace(tok, lineage_prior_logits=lin_map_f0.get(str(lin), glob_logits_f0).copy())
                for tok, lin in zip(msk["tokens"], msk["lineages"])
            ]
            forked_eval_payload = {
                "forked_checkpoint": forked_ckpt,
                "tokens": toks_f0_prior,
                "targets": msk["targets"],
                "lineages": msk["lineages"],
                "folds": msk["folds"],
                "eval_fold": 0,
            }

        # D) CPTAC-3 stratified tokens across all 7 cancers (Protein/Phospho + STING/TGF-beta biphasic)
        c3 = load_stage_cache_shard(cache_dir, "cptac3_ext")
        v_idx = np.flatnonzero(c3["has_valid_pfs"])
        c3_raw_cancers = [str(c3["raw_cancers"][int(i)]) for i in v_idx]
        uniq_c3 = sorted(set(c3_raw_cancers))
        per_c = max(2, e32_max // max(1, len(uniq_c3)))
        c3_pick: list[int] = []
        for cname_c3 in uniq_c3:
            c_inds = [int(v_idx[k]) for k, cc in enumerate(c3_raw_cancers) if cc == cname_c3]
            if len(c_inds) > per_c:
                c_inds = sorted(rng_cli.choice(c_inds, size=per_c, replace=False).tolist())
            c3_pick.extend(c_inds)
        c3_pick = sorted(set(c3_pick))[:e32_max]
        e32_payload = (
            {
                "train_expr_for_resid": train_expr_for_resid,
                "train_pcna_for_resid": train_pcna_for_resid,
                "rna_cohorts": e32_rna_cohorts,
                "cptac3_tokens": [c3["tokens"][i] for i in c3_pick],
                "cptac3_cancers": [str(c3["raw_cancers"][i]) for i in c3_pick],
                "pathway_indices": list(range(min(76, len(vocab.pathway_names)))),
            }
            if train_expr_for_resid is not None and train_pcna_for_resid is not None
            else None
        )

        res = run_stage_6d_controls_e32(
            cfg,
            core_checkpoint=args.init_checkpoint,
            vocab=vocab,
            tokenizer=tokenizer,
            venet_cohorts=venet_cohorts,
            meta_pcna_genes=pcna_genes,
            msk_panel_data=msk_panel_payload,
            e32_data=e32_payload,
            forked_eval_data=forked_eval_payload,
            genefu_breast_cohorts=genefu_breast_cohorts,
            genefu_reference_expr=train_expr_for_resid,
            n_venet_random=int(args.n_venet_random),
            arch_config=arch,
        )
    else:
        raise ValueError(f"Unsupported CLI --stage: {args.stage!r}")

    print(json.dumps({"status": res["status"], "shard_id": cfg.shard_id, "stage": cfg.stage}, indent=2))
    # Exit cleanly with code 0 on both completed and interrupted_resumable
    return 0


__all__ = [
    "CaMP1ArchConfig",
    "GradientConflictMonitor",
    "MODDROP_SUBSETS",
    "SigtermGuard",
    "assert_strict_loco_isolation",
    "atomic_json_write",
    "atomic_jsonl_gz_write",
    "atomic_parquet_write",
    "atomic_torch_save",
    "build_arg_parser",
    "build_synthetic_smoke_suite",
    "capture_rng_state",
    "check_shard_done",
    "checkpoint_path_for",
    "done_path_for",
    "fit_scanb_none_untreated_intercept",
    "fit_temperature_scaling",
    "load_atomic_checkpoint",
    "main",
    "move_token_batch_to_device",
    "resolve_device",
    "restore_rng_state",
    "run_full_camp1_sanity_check",
    "run_stage_6a_ssl",
    "TIER2_NONBREAST_GEO_SLUGS",
    "run_stage_6b_comp_classical",
    "run_stage_6b_comp_neural",
    "run_stage_6b_comp_tabpfn",
    "run_stage_6b_core",
    "run_stage_6b_tropism_forked",
    "run_stage_6b_tropism_frozen",
    "run_stage_6c_loco",
    "run_stage_6c_moddrop",
    "run_stage_6d_controls_e32",
    "run_stage_6d_external_eval",
    "run_synthetic_smoke_pipeline",
    "save_atomic_checkpoint",
    "score_gse25066_drfs",
    "set_deterministic_seed",
    "sha256_file",
    "sha256_state_dict",
    "slice_tokens_for_modalities",
    "verify_repro_manifest",
    "write_repro_manifest",
    "write_shard_done",
]

if __name__ == "__main__":
    sys.exit(main())
