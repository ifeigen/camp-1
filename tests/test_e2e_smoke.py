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
    assert summary["elapsed_seconds"] < 20.0, f"Smoke took {summary['elapsed_seconds']}s >= 20s"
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


def test_subprocess_sigterm_clean_exit(tmp_path: Path):
    """Spawn a real child process running a multi-epoch shard, send SIGTERM, verify exit 0 & ckpt."""
    ckpt_dir = tmp_path / "sub_cache"
    out_dir = tmp_path / "sub_out"
    shard_id = "6A-subproc-term"
    ckpt_expected = ckpt_dir / shard_id / "ckpt_latest.pt"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "src.train.qualia_runner",
            "--stage",
            "6A",
            "--shard-id",
            shard_id,
            "--epochs",
            "80",
            "--batch-size",
            "16",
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
    )

    # Wait until first epoch atomic checkpoint lands, then send OS SIGTERM
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if ckpt_expected.exists():
            proc.terminate()
            break
        if proc.poll() is not None:
            break
        time.sleep(0.05)

    stdout, stderr = proc.communicate(timeout=20)
    assert proc.returncode == 0, f"Subprocess failed on SIGTERM: rc={proc.returncode}, stderr={stderr}"
    assert ckpt_expected.exists()
    assert not (out_dir / f"{shard_id}.done.json").exists()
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
        timeout=90,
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
