"""Stage 5 Slice S5.8 End-to-End Integration & SIGTERM Checkpoint-Resume Test Suite.

Verifies:
1. Full end-to-end synthetic smoke pipeline (`6A -> 6B-core -> 6B-tropism-frozen ->
   6B-tropism-forked -> 6C-loco -> 6C-moddrop -> 6D`) + 1-batch 24.75M BioBridge check,
   producing all `.done.json`, `.parquet`, `.jsonl.gz`, and `repro.json`, with
   100% SHA-256 `verify_repro_manifest` pass AND tamper detection on a 1-byte flip.
2. Real POSIX `SIGTERM` checkpoint-resume test (both in-process `os.kill(pid, SIGTERM)`
   mid-epoch across a 4-epoch shard AND real subprocess `proc.terminate()`), confirming
   atomic `ckpt_latest.pt`, zero `.done.json` before completion, zero leftover `.tmp`
   files, exact resume to epoch 4/4, `.done.json` creation, and idempotent skip.
3. Strict-LOCO isolation guard raising `ValueError` on held-out lineage leakage into
   SSL cohorts, SSL lineages, or Head 3 training lineages (plus SSL boundary rejection
   of MSK-MET / GEO / CPTAC-3 / MetMap).
4. `GSE25066` DRFS scorer (`score_gse25066_drfs`) asserting `pred == F1 + F2` (never
   `F1` alone whenever `F2 > 0`).
5. Gradient-conflict circuit breaker activating Head 1 & Head 2 residual adapters when
   `cos(g_H1, g_H2) < -0.10` persistently.
6. Leak-free `SCAN-B None` untreated-stratum intercept invariance to validation rows.
7. CLI invocation `python -m src.train.qualia_runner --synthetic-smoke --output-dir <tmp>`
   and `--verify-repro` exiting cleanly with code `0`.
"""

from __future__ import annotations

import gzip
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.contracts import ModelTrack, ShardConfig
from src.features.single_sample_tokens import EntityVocabulary, SingleSampleTokenizer
from src.train.qualia_runner import (
    BioBridgeArchConfig,
    GradientConflictMonitor,
    MODDROP_SUBSETS,
    SigtermGuard,
    assert_strict_loco_isolation,
    build_synthetic_smoke_suite,
    check_shard_done,
    checkpoint_path_for,
    done_path_for,
    fit_scanb_none_untreated_intercept,
    run_stage_6a_ssl,
    run_synthetic_smoke_pipeline,
    score_gse25066_drfs,
    verify_repro_manifest,
)


@pytest.fixture(scope="module")
def shared_vocab_and_suite():
    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=42)
    return vocab, tokenizer, suite


# ---------------------------------------------------------------------------
# 1. Full End-to-End Synthetic Smoke Pipeline + SHA-256 Repro Tamper Detection
# ---------------------------------------------------------------------------
def test_e2e_synthetic_smoke_pipeline_and_repro_tamper_detection(tmp_path: Path):
    work_dir = tmp_path / "smoke_run"
    summary = run_synthetic_smoke_pipeline(
        work_dir=work_dir,
        seed=42,
        epochs=1,
        run_full_24m_check=True,
    )

    assert summary["status"] == "completed"
    assert summary["elapsed_seconds"] < 45.0, f"Smoke took {summary['elapsed_seconds']}s >= 45s"
    # Verify full 24.75M production BioBridge 1-batch sanity check passed
    full_24m = summary["full_24m_sanity_check"]
    assert full_24m["passed"] is True
    assert full_24m["inference_params"] >= 24_000_000

    out_dir = Path(summary["output_dir"])
    repro_path = Path(summary["repro_path"])
    assert repro_path.exists()

    # Every Stage 6 shard produced a verified .done.json
    expected_shards = [
        "6A-smoke",
        "6B-core-smoke",
        "6B-tropism-frozen-smoke",
        "6B-tropism-forked-smoke",
        "6C-loco-breast-smoke",
        "6C-moddrop-smoke",
        "6D-smoke",
    ]
    for sid in expected_shards:
        done_info = check_shard_done(out_dir, sid)
        assert done_info is not None, f"Missing or invalid .done.json for {sid}"
        assert done_info["status"] == "completed"

    # HB-V1-1: Frozen trunk is byte-identical before & after; Forked left source Core untouched
    assert summary["stages"]["6B-tropism-frozen"]["trunk_byte_identical"] is True
    assert summary["stages"]["6B-tropism-forked"]["metrics"]["source_core_untouched"] is True

    # 6B-core: leak-free SCAN-B None intercept was fitted strictly on train-only None stratum
    scanb_cal = summary["stages"]["6B-core"]["calibration"]["scanb_none_untreated_intercept"]
    assert scanb_cal["leak_free_train_only"] is True
    assert scanb_cal["n_train_none"] > 0

    # 6C-moddrop: all 8 subsets present in parquet
    moddrop_df = pd.read_parquet(summary["stages"]["6C-moddrop"]["matrix_path"])
    assert set(moddrop_df["subset"].tolist()) == set(MODDROP_SUBSETS.keys())
    assert len(moddrop_df) == 8

    # 6D: raw predictions archived to .parquet and readable .jsonl.gz
    raw_pq = Path(summary["stages"]["6D"]["raw_parquet_path"])
    raw_gz = Path(summary["stages"]["6D"]["raw_jsonl_gz_path"])
    assert raw_pq.exists() and raw_gz.exists()
    raw_df = pd.read_parquet(raw_pq)
    assert len(raw_df) > 0
    assert {"GSE2034", "GSE25066", "MetMap500"}.issubset(set(raw_df["cohort"].unique()))

    with gzip.open(raw_gz, "rt", encoding="utf-8") as f:
        jsonl_lines = [json.loads(line) for line in f if line.strip()]
    assert len(jsonl_lines) == len(raw_df)

    # 6D: GSE25066 F1+F2, E3.1 MetMap 4-view, and E3.3 DepMap Chronos verified
    s6d = summary["stages"]["6D"]["summary"]
    assert s6d["gse25066"]["uses_f1_plus_f2"] is True
    assert s6d["metmap_e3_1"]["n_rows"] > 0
    assert s6d["metmap_e3_1"]["kidney_control_summary"]["tagged_divergence_control"] is True
    assert s6d["depmap_e3_3"]["n_genes"] > 0
    assert s6d["depmap_e3_3"]["n_joint_secondary_tests"] == 4 * s6d["depmap_e3_3"]["n_genes"]

    # Zero leftover .tmp.* files anywhere in work_dir
    tmp_leftovers = [p for p in work_dir.rglob("*") if ".tmp." in p.name]
    assert tmp_leftovers == []

    # 100% SHA-256 verification of repro.json passes
    check_ok = verify_repro_manifest(repro_path, raise_on_error=True)
    assert check_ok["passed"] is True
    assert check_ok["verified_count"] == check_ok["total_files"]
    assert check_ok["total_files"] >= 15

    # Tamper detection: flip 1 byte in raw_predictions parquet and verify mismatch caught!
    orig_bytes = raw_pq.read_bytes()
    tampered = bytearray(orig_bytes)
    tampered[-1] ^= 0x01
    raw_pq.write_bytes(bytes(tampered))

    check_bad = verify_repro_manifest(repro_path, raise_on_error=False)
    assert check_bad["passed"] is False
    assert len(check_bad["mismatched_files"]) == 1
    assert check_bad["mismatched_files"][0]["file"].endswith("6D-smoke.parquet")
    with pytest.raises(ValueError, match="SHA-256 verification FAILED"):
        verify_repro_manifest(repro_path, raise_on_error=True)


# ---------------------------------------------------------------------------
# 2. Real POSIX SIGTERM Checkpoint-Resume & Idempotent Skip Test
# ---------------------------------------------------------------------------
def test_real_sigterm_checkpoint_resume_and_idempotent_skip(tmp_path: Path, shared_vocab_and_suite):
    _, tokenizer, suite = shared_vocab_and_suite
    ckpt_dir = tmp_path / "stage_cache"
    out_dir = tmp_path / "results"
    arch = BioBridgeArchConfig.compact_smoke()

    cfg = ShardConfig(
        shard_id="6A-sigterm-test",
        stage="6A",
        track=ModelTrack.CAMP1_CORE,
        seed=123,
        epochs=4,
        batch_size=16,
        lr=1e-3,
        max_wall_minutes=85.0,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )

    # Deliver a REAL OS SIGTERM to this process right after epoch 1 completes (epochs 0, 1 done)
    def _send_real_sigterm_at_epoch_1(epoch: int, _guard: SigtermGuard) -> None:
        if epoch == 1:
            os.kill(os.getpid(), signal.SIGTERM)

    res_interrupted = run_stage_6a_ssl(
        cfg,
        samples=suite["core_samples"][:16],
        tokenizer=tokenizer,
        arch_config=arch,
        sample_lineages=suite["core_lineages"][:16],
        hook_after_epoch=_send_real_sigterm_at_epoch_1,
    )

    assert res_interrupted["status"] == "interrupted_resumable"
    assert res_interrupted["reason"] == "sigterm"
    assert res_interrupted["last_completed_epoch"] == 1

    ckpt_path = checkpoint_path_for(cfg)
    done_path = done_path_for(cfg)
    assert ckpt_path.exists()
    assert not done_path.exists(), ".done.json MUST NOT be written on SIGTERM interruption!"

    # Verify zero leftover .tmp files
    assert [p for p in tmp_path.rglob("*") if ".tmp." in p.name] == []

    # Verify atomic checkpoint contents
    ckpt_blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt_blob["epoch"] == 1
    assert ckpt_blob["global_step"] > 0
    for req_key in (
        "model_state_dict",
        "optimizer_state_dict",
        "scaler_state_dict",
        "rng_state",
        "telemetry_history",
    ):
        assert req_key in ckpt_blob
    assert len(ckpt_blob["telemetry_history"]) == 2  # epochs 0 and 1

    # Resume the exact same shard -> should run epochs 2 and 3, complete 4/4, write .done.json
    res_resumed = run_stage_6a_ssl(
        cfg,
        samples=suite["core_samples"][:16],
        tokenizer=tokenizer,
        arch_config=arch,
        sample_lineages=suite["core_lineages"][:16],
    )
    assert res_resumed["status"] == "completed"
    assert done_path.exists()
    assert len(res_resumed["telemetry"]["history"]) == 4
    assert [h["epoch"] for h in res_resumed["telemetry"]["history"]] == [0, 1, 2, 3]
    assert check_shard_done(out_dir, cfg.shard_id) is not None

    # Running again after completion skips idempotently without re-training
    res_skipped = run_stage_6a_ssl(
        cfg,
        samples=suite["core_samples"][:16],
        tokenizer=tokenizer,
        arch_config=arch,
        sample_lineages=suite["core_lineages"][:16],
    )
    assert res_skipped["status"] == "skipped_completed"


def test_subprocess_sigterm_clean_exit(tmp_path: Path, shared_vocab_and_suite):
    """Spawn a real child process running production CLI `--stage 6A` on pre-tokenized stage_cache,
    send OS SIGTERM, and verify exit code 0, atomic ckpt + scheduler_state_dict, and no .done.json."""
    _, tokenizer, suite = shared_vocab_and_suite
    cache_dir = tmp_path / "mini_stage_cache"
    tok_dir = cache_dir / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    # Build minimal pre-tokenized shards for production CLI path
    toks = [tokenizer.tokenize_sample(s, training=False) for s in suite["core_samples"][:12]]
    shard_stub = {
        "tokens": toks[:4],
        "sample_ids": [t.sample_id for t in toks[:4]],
        "cohort_names": ["SCANB.9206"] * 4,
        "lineages": ["Breast Cancer"] * 4,
        "folds": np.zeros(4, dtype=np.int64),
        "times": np.ones(4, dtype=np.float32),
        "events": np.ones(4, dtype=np.int64),
        "heads": np.ones(4, dtype=np.int64),
        "treat_groups": ["None"] * 4,
    }
    torch.save(shard_stub, tok_dir / "scanb_9206.pt")
    torch.save({**shard_stub, "tokens": toks[4:8], "sample_ids": [t.sample_id for t in toks[4:8]], "cohort_names": ["TCGA"] * 4, "lineages": ["Non-Small Cell Lung Cancer"] * 4}, tok_dir / "tcga_pancan.pt")
    torch.save({**shard_stub, "tokens": toks[8:10], "sample_ids": [t.sample_id for t in toks[8:10]], "cohort_names": ["METABRIC"] * 2, "lineages": ["Breast Cancer"] * 2, "folds": np.zeros(2, dtype=np.int64), "times": np.ones(2, dtype=np.float32), "events": np.ones(2, dtype=np.int64), "heads": np.full(2, 2, dtype=np.int64), "treat_groups": ["METABRIC"] * 2}, tok_dir / "metabric.pt")
    torch.save({**shard_stub, "tokens": toks[10:12], "sample_ids": [t.sample_id for t in toks[10:12]], "cohort_names": ["CPTAC-2:COAD"] * 2, "lineages": ["Colorectal Cancer"] * 2, "folds": np.full(2, -1, dtype=np.int64), "times": np.zeros(2, dtype=np.float32), "events": np.full(2, -1, dtype=np.int64), "heads": np.zeros(2, dtype=np.int64), "treat_groups": ["CPTAC2"] * 2}, tok_dir / "cptac2_ssl.pt")

    ckpt_dir = tmp_path / "sub_cache"
    out_dir = tmp_path / "sub_out"
    shard_id = "6A-subproc-term"
    ckpt_expected = ckpt_dir / shard_id / "ckpt_latest.pt"

    # Free parent memory & cap child OMP threads before spawning subprocess on 3.85 GiB WSL
    import gc
    gc.collect()
    sub_env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "src.train.qualia_runner",
            "--stage",
            "6A",
            "--stage-cache-dir",
            str(cache_dir),
            "--use-compact-arch",
            "--shard-id",
            shard_id,
            "--epochs",
            "80",
            "--batch-size",
            "8",
            "--device",
            "cpu",
            "--no-amp-bf16",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--output-dir",
            str(out_dir),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=sub_env,
    )

    # Wait until first epoch atomic checkpoint lands, then send OS SIGTERM
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if ckpt_expected.exists():
            proc.terminate()
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)

    stdout, stderr = proc.communicate(timeout=60)
    assert proc.returncode == 0, f"Subprocess failed on SIGTERM: rc={proc.returncode}, stderr={stderr}"
    assert ckpt_expected.exists()
    assert not (out_dir / f"{shard_id}.done.json").exists()
    blob = torch.load(ckpt_expected, map_location="cpu", weights_only=False)
    assert blob.get("scheduler_state_dict") is not None
    assert [p for p in tmp_path.rglob("*") if ".tmp." in p.name] == []
    parsed = json.loads(stdout.strip())
    assert parsed["status"] == "interrupted_resumable"


def test_sigterm_guard_wall_clock_margin():
    with SigtermGuard(max_wall_minutes=1e-6) as guard:
        time.sleep(0.005)
        assert guard.should_stop is True
        assert guard.stop_reason == "wall_clock_limit"


# ---------------------------------------------------------------------------
# 3. Strict-LOCO & SSL Boundary Isolation Guards
# ---------------------------------------------------------------------------
def test_strict_loco_isolation_guards(tmp_path: Path, shared_vocab_and_suite):
    _, tokenizer, suite = shared_vocab_and_suite

    # Clean non-leaking call passes
    assert_strict_loco_isolation(
        "Breast Cancer",
        ssl_cohorts=["TCGA", "CPTAC-2:COAD"],
        ssl_lineages=["LUAD", "COAD", "PAAD"],
        head3_lineages=["Non-Small Cell Lung Cancer", "Colorectal Cancer", "Pancreatic Cancer"],
    )

    # Held-out lineage leaking into SSL cohorts (SCANB.9206 is Breast Cancer) -> ValueError
    with pytest.raises(ValueError, match="Strict-LOCO"):
        assert_strict_loco_isolation(
            "Breast Cancer",
            ssl_cohorts=["SCANB.9206", "TCGA"],
            ssl_lineages=["LUAD"],
        )

    # Held-out lineage leaking into SSL sample lineages (TCGA BRCA alias) -> ValueError
    with pytest.raises(ValueError, match="Strict-LOCO"):
        assert_strict_loco_isolation(
            "Breast Cancer",
            ssl_cohorts=["TCGA"],
            ssl_lineages=["LUAD", "BRCA"],
        )

    # Held-out lineage leaking into Head 3 training lineages -> ValueError
    with pytest.raises(ValueError, match="Strict-LOCO Head 3 leakage"):
        assert_strict_loco_isolation(
            "Breast Cancer",
            ssl_cohorts=["TCGA"],
            ssl_lineages=["LUAD"],
            head3_lineages=["Colorectal Cancer", "Breast Cancer"],
        )

    # Stage 6A refuses MSK-MET or locked external cohorts
    cfg = ShardConfig(
        shard_id="6A-bad-cohort",
        stage="6A",
        epochs=1,
        checkpoint_dir=str(tmp_path / "c"),
        output_dir=str(tmp_path / "o"),
        device="cpu",
        synthetic_smoke=True,
    )
    with pytest.raises(ValueError, match="SSL zero-leakage boundary violation"):
        run_stage_6a_ssl(cfg, samples=suite["msk_samples"][:4], tokenizer=tokenizer)


# ---------------------------------------------------------------------------
# 4. GSE25066 DRFS F1 + F2 Scorer Verification
# ---------------------------------------------------------------------------
def test_gse25066_drfs_scorer_strictly_uses_f1_plus_f2():
    f1 = np.array([0.12, 0.25, 0.40, 0.05], dtype=np.float32)
    f2 = np.array([0.08, 0.10, 0.15, 0.07], dtype=np.float32)
    head1_cif = np.stack([f1, f2], axis=1)  # [4, 2]
    head2_cif = np.stack([f1 + 0.03, f2 - 0.01], axis=1)

    scored = score_gse25066_drfs(head1_cif, head2_cif)
    assert scored["uses_f1_plus_f2"] is True
    assert np.allclose(scored["drfs_pred_head1_total"], f1 + f2, atol=1e-6)
    # Strictly greater than F1 alone whenever F2 > 0
    assert np.all(scored["drfs_pred_head1_total"] > f1)
    assert np.allclose(scored["drfs_pred_head2"], (f1 + 0.03) + (f2 - 0.01), atol=1e-6)

    # Also verify 3D [N, 2, T] multi-horizon tensor input
    h1_3d = torch.tensor(head1_cif).unsqueeze(-1).repeat(1, 1, 3)
    scored_3d = score_gse25066_drfs(h1_3d)
    assert scored_3d["drfs_pred_head1_total"].shape == (4, 3)
    assert np.allclose(scored_3d["drfs_pred_head1_total"][:, 0], f1 + f2, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Gradient-Conflict Circuit Breaker Activates Per-Head Residual Adapters
# ---------------------------------------------------------------------------
def test_gradient_conflict_circuit_breaker_activates_adapters():
    model = BioBridgeArchConfig.compact_smoke().build_core_model(include_ssl_heads=False)
    assert model.head1.adapter_active is False
    assert model.head2.adapter_active is False

    monitor = GradientConflictMonitor(threshold=-0.10, patience=2)

    # Single conflict does not yet trigger (patience=2); benign step resets streak
    ev0 = monitor.record(-0.18, model=model, step=0)
    assert ev0["is_conflict"] is True
    assert ev0["adapters_activated"] is False
    assert model.head1.adapter_active is False

    ev1 = monitor.record(0.25, model=model, step=1)
    assert ev1["consecutive_conflicts"] == 0
    assert model.head1.adapter_active is False

    # Two persistent conflicts (< -0.10) automatically activate Head 1 & Head 2 residual adapters
    monitor.record(-0.12, model=model, step=2)
    assert model.head1.adapter_active is False
    ev3 = monitor.record(-0.22, model=model, step=3)
    assert ev3["triggered_now"] is True
    assert ev3["adapters_activated"] is True
    assert monitor.activated_at_step == 3
    assert model.head1.adapter_active is True
    assert model.head2.adapter_active is True


# ---------------------------------------------------------------------------
# 6. Leak-Free SCAN-B None Untreated-Stratum Intercept Invariance
# ---------------------------------------------------------------------------
def test_scanb_none_untreated_intercept_is_strictly_train_only():
    rng = np.random.default_rng(7)
    n = 24
    raw_eta = rng.normal(-2.0, 0.3, size=(n, 2, 11)).astype(np.float32)
    times = rng.uniform(0.5, 8.0, size=n).astype(np.float32)
    events = rng.choice([0, 1, 2], size=n, p=[0.5, 0.35, 0.15]).astype(np.int64)
    is_train = np.array([i < 16 for i in range(n)], dtype=bool)
    treat_groups = np.array(["None" if i % 2 == 0 else "Chemo" for i in range(n)], dtype=object)

    fit_a = fit_scanb_none_untreated_intercept(raw_eta, times, events, is_train, treat_groups)
    assert fit_a["leak_free_train_only"] is True
    assert fit_a["n_train_none"] == 8

    # Wildly perturb all validation rows (including validation TreatGroup == "None")
    raw_eta_pert = raw_eta.copy()
    times_pert = times.copy()
    events_pert = events.copy()
    raw_eta_pert[~is_train] += 10.0
    times_pert[~is_train] = 0.05
    events_pert[~is_train] = 1

    fit_b = fit_scanb_none_untreated_intercept(
        raw_eta_pert, times_pert, events_pert, is_train, treat_groups
    )
    assert fit_a["intercept_shift"] == pytest.approx(fit_b["intercept_shift"], abs=1e-12)


# ---------------------------------------------------------------------------
# 7. CLI Invocation `--synthetic-smoke` & `--verify-repro` Exit Code 0
# ---------------------------------------------------------------------------
def test_cli_synthetic_smoke_and_verify_repro(tmp_path: Path):
    import gc
    gc.collect()
    sub_env = {**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
    cli_out = tmp_path / "cli_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train.qualia_runner",
            "--synthetic-smoke",
            "--epochs",
            "1",
            "--output-dir",
            str(cli_out),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
        env=sub_env,
    )
    assert proc.returncode == 0, f"CLI failed: stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["status"] == "completed"
    assert payload["repro_verified_files"] >= 15
    assert payload["full_24m_params"] >= 24_000_000

    repro_path = Path(payload["output_dir"]) / "repro.json"
    assert repro_path.exists()

    proc_ver = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.train.qualia_runner",
            "--verify-repro",
            str(repro_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc_ver.returncode == 0
    ver_payload = json.loads(proc_ver.stdout)
    assert ver_payload["passed"] is True


# ---------------------------------------------------------------------------
# 8. Gate V2 Regression: HB-V2-5 (SSL paired_mask, masked MultiMAE, GradScaler) & W-V2-1
# ---------------------------------------------------------------------------
def test_hb_v2_5_ssl_paired_mask_multimae_zero_leak_and_bf16_gradscaler(shared_vocab_and_suite):
    from src.contracts import Modality
    from src.train.qualia_runner import _make_grad_scaler, _make_paired_ssl_batches

    _, tokenizer, suite = shared_vocab_and_suite
    # 1. GradScaler MUST be disabled whenever bf16 is active (even on CUDA!)
    assert _make_grad_scaler(torch.device("cuda"), use_amp_bf16=True).is_enabled() is False
    assert _make_grad_scaler(torch.device("cpu"), use_amp_bf16=True).is_enabled() is False

    # 2. paired_mask is strictly False on RNA-only SCAN-B and True on paired RNA+DNA TCGA/CPTAC-2
    rna_only_samples = [s for s in suite["core_samples"] if s.cohort_name == "SCANB.9206"][:3]
    paired_samples = suite["paired_tcga_cptac2"][:3]
    toks = [tokenizer.tokenize_sample(s, training=False) for s in (rna_only_samples + paired_samples)]
    rng = np.random.default_rng(99)
    pack = _make_paired_ssl_batches(toks, rng=rng, training=True, mask_ratio=0.30)

    pm = pack["paired_mask"].tolist()
    assert pm[:3] == [False, False, False], f"SCAN-B RNA-only leaked into paired_mask: {pm}"
    assert pm[3:] == [True, True, True], f"Paired RNA+DNA missed paired_mask: {pm}"

    # 3. Genuine masked MultiMAE: EVERY masked position has zeroed input features & cleared modality_mask
    mae_a = pack["mae_mask_a"]
    assert bool(mae_a.any()), "Expected non-empty MultiMAE mask on View A"
    masked_a = pack["masked_a"]
    assert float(masked_a.rna_scalar[mae_a].abs().max().item()) == 0.0
    assert float(masked_a.rna_pathway_subfactors[mae_a].abs().max().item()) == 0.0
    assert bool(masked_a.modality_mask[..., int(Modality.RNA)][mae_a].any()) is False

    mae_b = pack["mae_mask_b"]
    assert bool(mae_b.any()), "Expected non-empty MultiMAE mask on View B"
    masked_b = pack["masked_b"]
    assert float(masked_b.dna_features[mae_b].abs().max().item()) == 0.0
    assert bool(masked_b.modality_mask[..., int(Modality.DNA)][mae_b].any()) is False


# ---------------------------------------------------------------------------
# 9. Gate V2 Real-Data Mini-Smoke Pipeline (Stage 4 -> stage_cache -> 6A->6D + Ensemble JS UQ)
# ---------------------------------------------------------------------------
def test_hb_v2_1_real_data_mini_smoke_pipeline(tmp_path: Path):
    """End-to-end real-data mini-smoke across SCAN-B, TCGA, METABRIC, CPTAC-2, CPTAC-3,
    MSK-MET, GSE2034, GSE25066, GSE39582, MetMap/DepMap -> stage_cache -> 6A -> 6B-core (2 seeds)
    -> 6B-tropism-frozen -> 6C-moddrop -> 6D (true ensemble JS UQ) + SHA-256 repro.json."""
    from src.data.stage_cache_builder import (
        assemble_core_pool,
        build_stage_cache,
        compute_empirical_lineage_priors,
        load_stage_cache_shard,
    )
    from src.train.qualia_runner import (
        run_stage_6b_core,
        run_stage_6b_tropism_frozen,
        run_stage_6c_moddrop,
        run_stage_6d_external_eval,
        write_repro_manifest,
    )

    cache_dir = tmp_path / "real_stage_cache"
    out_dir = tmp_path / "real_results"
    ckpt_dir = tmp_path / "real_ckpts"

    # Build real pre-tokenized stage_cache shards (4-16 real patients per cohort; metmap>=16 for DepMap FWL >=10)
    from src.train.qualia_runner import build_arg_parser
    parsed_prod = build_arg_parser().parse_args(["--stage", "6A"])
    assert parsed_prod.synthetic_smoke is False and parsed_prod.use_compact_arch is False

    cache_summary = build_stage_cache(
        cache_dir,
        cohorts=[
            "scanb",
            "tcga",
            "metabric",
            "cptac2",
            "cptac3",
            "msk_met",
            "gse39582",
        ],
        max_per_cohort=6,
        seed=42,
    )
    ext_summary = build_stage_cache(
        cache_dir,
        cohorts=["gse2034", "gse25066", "metmap"],
        max_per_cohort=16,
        seed=42,
    )
    all_cohorts_built = {**cache_summary["cohorts"], **ext_summary["cohorts"]}
    for k in ("scanb", "tcga", "metabric", "cptac2", "cptac3", "msk_met", "gse2034", "gse25066", "gse39582", "metmap"):
        assert all_cohorts_built[k]["n_samples"] >= 2, f"Empty real cache shard for {k}"
    assert all_cohorts_built["metmap"]["n_samples"] >= 12

    # Verify W-V2-5: CPTAC-2 uses phase:cancer names and passes Strict-LOCO isolation checks
    c2_shard = load_stage_cache_shard(cache_dir, "cptac2_ssl")
    assert all(cn.startswith("CPTAC-2:") for cn in c2_shard["cohort_names"])
    pool_loco = assemble_core_pool(cache_dir, fold=0, include_ssl_only_cptac2=True, held_out_loco_lineage="Breast Cancer")
    assert_strict_loco_isolation(
        "Breast Cancer",
        ssl_cohorts=pool_loco["cohort_names"],
        ssl_lineages=pool_loco["lineages"],
    )

    arch = BioBridgeArchConfig.compact_smoke()
    shard_cfgs: list[ShardConfig] = []

    # 1) Stage 6A SSL on real pre-tokenized permissive pool
    pool_ssl = assemble_core_pool(cache_dir, fold=0, include_ssl_only_cptac2=True)
    cfg_6a = ShardConfig(
        shard_id="real-6A",
        stage="6A",
        seed=42,
        epochs=1,
        batch_size=8,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=False,
    )
    shard_cfgs.append(cfg_6a)
    res_6a = run_stage_6a_ssl(cfg_6a, samples=pool_ssl["tokens"], arch_config=arch, sample_lineages=pool_ssl["lineages"])
    assert res_6a["status"] == "completed"

    # 2) Stage 6B-Core (2 independent seeds to verify true multi-seed ensemble JS UQ!)
    pool_sup = assemble_core_pool(cache_dir, fold=0, include_ssl_only_cptac2=False)
    sup_idx = np.flatnonzero(pool_sup["supervised_mask"])
    core_ckpts: list[str] = []
    for s_idx, seed_val in enumerate((42, 43)):
        cfg_6b = ShardConfig(
            shard_id=f"real-6B-core-s{s_idx}",
            stage="6B-core",
            seed=seed_val,
            epochs=1,
            batch_size=8,
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            init_checkpoint=res_6a["model_path"],
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=False,
        )
        shard_cfgs.append(cfg_6b)
        res_6b = run_stage_6b_core(
            cfg_6b,
            samples=[pool_sup["tokens"][i] for i in sup_idx],
            times=pool_sup["times"][sup_idx],
            events=pool_sup["events"][sup_idx],
            head_indicators=pool_sup["heads"][sup_idx],
            is_train_mask=pool_sup["is_train_mask"][sup_idx],
            treat_groups=[pool_sup["treat_groups"][i] for i in sup_idx],
            sample_lineages=[pool_sup["lineages"][i] for i in sup_idx],
            arch_config=arch,
        )
        assert res_6b["status"] == "completed"
        core_ckpts.append(res_6b["model_path"])

    # 3) Stage 6B-Tropism-Frozen on real MSK-MET with empirical lineage priors
    msk = load_stage_cache_shard(cache_dir, "msk_met_marginal")
    tr_msk = np.ones(len(msk["tokens"]), dtype=bool)
    if len(tr_msk) >= 4:
        tr_msk[-1] = False
    lin_map, glob_logits = compute_empirical_lineage_priors(msk["lineages"], msk["targets"], tr_msk)
    import dataclasses

    msk_toks = [
        dataclasses.replace(tok, lineage_prior_logits=lin_map.get(str(lin), glob_logits).copy())
        for tok, lin in zip(msk["tokens"], msk["lineages"])
    ]
    cfg_h3 = ShardConfig(
        shard_id="real-6B-tropism-frozen",
        stage="6B-tropism-frozen",
        seed=42,
        epochs=1,
        batch_size=4,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        init_checkpoint=core_ckpts[0],
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=False,
    )
    shard_cfgs.append(cfg_h3)
    res_h3 = run_stage_6b_tropism_frozen(
        cfg_h3,
        samples=msk_toks,
        targets=msk["targets"],
        is_train_mask=tr_msk,
        arch_config=arch,
    )
    assert res_h3["status"] == "completed"
    assert res_h3["trunk_byte_identical"] is True

    # 4) Stage 6C-ModDrop on real CPTAC-3 4-way locked external cohort
    c3 = load_stage_cache_shard(cache_dir, "cptac3_ext")
    v3 = np.flatnonzero(c3["has_valid_pfs"])
    cfg_md = ShardConfig(
        shard_id="real-6C-moddrop",
        stage="6C-moddrop",
        seed=42,
        batch_size=4,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=False,
    )
    shard_cfgs.append(cfg_md)
    res_md = run_stage_6c_moddrop(
        cfg_md,
        core_checkpoint=core_ckpts[0],
        eval_samples=[c3["tokens"][i] for i in v3],
        eval_times=c3["times"][v3],
        eval_events=c3["events"][v3],
        eval_tau=1.0,
        arch_config=arch,
    )
    assert res_md["status"] == "completed"
    assert len(res_md["matrix_df"]) == 8

    # 5) Stage 6D External Eval on real GSE2034, GSE25066, MetMap/DepMap with 2-seed Ensemble JS UQ
    g2034 = load_stage_cache_shard(cache_dir, "gse2034")
    g25066 = load_stage_cache_shard(cache_dir, "gse25066")
    mm = load_stage_cache_shard(cache_dir, "metmap_depmap")
    chronos_df = mm["crispr_chronos"]
    rna_df = mm["rna"]
    cn_df = mm["cn_log2"]
    common_g = sorted(set(chronos_df.columns) & set(rna_df.columns) & set(cn_df.columns))[:80]
    med_tpm = pd.Series(np.nanmedian(rna_df[common_g].to_numpy(dtype=np.float64), axis=0), index=common_g)
    ann = mm["annotation_df"].set_index("depmap_id")
    gr_aligned = ann["growth_rate"].reindex(chronos_df.index)
    r_cg = chronos_df[common_g].apply(lambda col: col.corr(gr_aligned), axis=0).fillna(0.0)
    gene_4d = pd.DataFrame(
        {
            "mean_chronos": chronos_df[common_g].mean(axis=0).fillna(0.0),
            "sd_chronos": chronos_df[common_g].std(axis=0).fillna(0.1),
            "r_chronos_growth": r_cg,
            "mean_ccle_expr": rna_df[common_g].mean(axis=0).fillna(0.0),
        },
        index=common_g,
    )
    cfg_6d = ShardConfig(
        shard_id="real-6D",
        stage="6D",
        seed=42,
        batch_size=4,
        checkpoint_dir=str(ckpt_dir),
        output_dir=str(out_dir),
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=False,
    )
    shard_cfgs.append(cfg_6d)
    res_6d = run_stage_6d_external_eval(
        cfg_6d,
        core_checkpoint=core_ckpts[0],
        core_checkpoints=core_ckpts,
        tropism_checkpoint=res_h3["model_path"],
        gse2034_data={"samples": g2034["tokens"], "times": g2034["times"], "events": g2034["events"]},
        gse25066_data={"samples": g25066["tokens"], "times": g25066["times"], "events": g25066["events"]},
        metmap_data={"samples": mm["tokens"], "metmap_df": mm["metmap_long_df"], "annotation_df": mm["annotation_df"]},
        depmap_data={
            "chronos_df": chronos_df[common_g],
            "growth_rate": ann["growth_rate"],
            "lineage": ann["lineage"],
            "origin": ann["corrected_site_of_origin"],
            "cn_log2_df": cn_df[common_g],
            "common_essentials": set(mm["common_essentials"]),
            "prolif_genes": set(),
            "median_log2_tpm": med_tpm,
            "cmgene_genes": common_g[:10],
            "tsgene_genes": common_g[10:20],
            "gene_4d_features": gene_4d,
        },
        arch_config=arch,
        n_depmap_nulls=10,
    )
    assert res_6d["status"] == "completed"
    assert res_6d["summary"]["gse2034"]["uq_method"] == "deep_ensemble_js_divergence"
    assert res_6d["summary"]["gse2034"]["n_ensemble_members"] == 2
    assert res_6d["summary"]["gse25066"]["uses_f1_plus_f2"] is True

    # 6) Verify SHA-256 repro.json across all real-data mini-smoke artifacts
    repro_path = write_repro_manifest(out_dir, seed=42, shard_configs=shard_cfgs)
    ver = verify_repro_manifest(repro_path, raise_on_error=True)
    assert ver["passed"] is True and ver["verified_count"] == ver["total_files"]
