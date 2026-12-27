"""Fast targeted Stage 6 pre-launch unit tests for Gate V2 Round 2 polishes (W-V2-R2-1, W-V2-R2-2)
and fixed comparator CLI stages (`6B-comp-classical`, `6B-comp-neural`, `--write-repro`).

Runs strictly in-memory / synthetic (<15s) without scanning multi-GB Stage 4 files.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import torch

from src.contracts import (
    CLINICAL_ENTITY_NAMES,
    CLINICAL_ENTITY_OFFSET,
    HeadName,
    ModelTrack,
    ShardConfig,
)
from src.data.stage_cache_builder import (
    build_metabric_shard,
    build_scanb_shard,
)
from src.features.single_sample_tokens import EntityVocabulary, SingleSampleTokenizer
from src.train.qualia_runner import (
    TIER2_NONBREAST_GEO_SLUGS,
    BioBridgeArchConfig,
    build_synthetic_smoke_suite,
    main as runner_main,
    run_stage_6a_ssl,
    run_stage_6b_comp_classical,
    run_stage_6b_comp_neural,
    run_stage_6b_core,
    run_stage_6b_tropism_frozen,
    run_stage_6d_external_eval,
)


def _clinical_eid(name: str) -> int:
    return CLINICAL_ENTITY_OFFSET + CLINICAL_ENTITY_NAMES.index(name)


# ---------------------------------------------------------------------------
# 1. W-V2-R2-1: SCAN-B & METABRIC clinical key normalization (TUMOR_SIZE_CM, AJCC_N, GRADE)
# ---------------------------------------------------------------------------
def test_w_v2_r2_1_scanb_and_metabric_clinical_key_normalization():
    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    sample_genes = sorted(vocab.protein_coding_genes)[:20]

    # --- Mock SCAN-B ---
    scanb_clin = pd.DataFrame(
        [
            {
                "GEX.assay": "S_ASSAY_1",
                "Patient": "SCANB_P1",
                "Age (5-year range, e.g., 35(31-35), 40(36-40), 45(41-45) etc.)": 55.0,
                "Size.mm": 24.0,
                "LNstatus": "NodePositive",
                "NHG": 3.0,
                "fold": 0,
                "has_valid_drfi": True,
                "time_years": 4.2,
                "event_cr": 1,
                "TreatGroup": "ChemoEndo",
            },
            {
                "GEX.assay": "S_ASSAY_2",
                "Patient": "SCANB_P2",
                "Age (5-year range, e.g., 35(31-35), 40(36-40), 45(41-45) etc.)": 62.0,
                "Size.mm": 12.0,
                "LNstatus": "NodeNegative",
                "NHG": 1.0,
                "fold": 1,
                "has_valid_drfi": True,
                "time_years": 7.5,
                "event_cr": 0,
                "TreatGroup": "None",
            },
        ]
    )
    scanb_rna = pd.DataFrame(
        {
            "S_ASSAY_1": np.linspace(1.0, 10.0, len(sample_genes)),
            "S_ASSAY_2": np.linspace(10.0, 1.0, len(sample_genes)),
        },
        index=sample_genes,
    )
    with (
        patch("src.data.stage_cache_builder.load_scanb_cohort", return_value=SimpleNamespace(clinical=scanb_clin)),
        patch("src.data.stage_cache_builder.load_scanb_expression_chunked", return_value=scanb_rna),
    ):
        sh_scanb = build_scanb_shard(vocab, tokenizer)

    eid_sz = _clinical_eid("TUMOR_SIZE_CM")
    eid_n = _clinical_eid("AJCC_N")
    eid_gr = _clinical_eid("GRADE")

    assert len(sh_scanb["tokens"]) == 2
    for tok, exp_sz_cm, exp_n, exp_gr in [
        (sh_scanb["tokens"][0], 2.4, 1.0, 3.0),
        (sh_scanb["tokens"][1], 1.2, 0.0, 1.0),
    ]:
        eids = tok.entity_ids.tolist()
        assert eid_sz in eids, "TUMOR_SIZE_CM missing from SCAN-B token sequence"
        assert eid_n in eids, "AJCC_N missing from SCAN-B token sequence"
        assert eid_gr in eids, "GRADE missing from SCAN-B token sequence"
        assert float(tok.clinical_scalar[eids.index(eid_sz), 0]) == pytest.approx(exp_sz_cm, abs=1e-5)
        assert float(tok.clinical_scalar[eids.index(eid_n), 0]) == pytest.approx(exp_n, abs=1e-5)
        assert float(tok.clinical_scalar[eids.index(eid_gr), 0]) == pytest.approx(exp_gr, abs=1e-5)

    # --- Mock METABRIC ---
    mb_clin = pd.DataFrame(
        [
            {
                "sampleId": "MB-0001",
                "AGE_AT_DIAGNOSIS": 58.0,
                "TUMOR_SIZE": 35.0,
                "GRADE": 2.0,
                "LYMPH_NODES_EXAMINED_POSITIVE": 3.0,
                "fold": 0,
                "time_years": 6.0,
                "event_cr": 1,
            },
            {
                "sampleId": "MB-0002",
                "AGE_AT_DIAGNOSIS": 71.0,
                "TUMOR_SIZE": 15.0,
                "GRADE": 1.0,
                "LYMPH_NODES_EXAMINED_POSITIVE": 0.0,
                "fold": 2,
                "time_years": 9.0,
                "event_cr": 0,
            },
        ]
    )
    mb_rna = pd.DataFrame(
        {
            "MB-0001": np.linspace(2.0, 8.0, len(sample_genes)),
            "MB-0002": np.linspace(8.0, 2.0, len(sample_genes)),
        },
        index=sample_genes,
    )
    mb_loaded = SimpleNamespace(
        clinical=mb_clin,
        omics={"rna": mb_rna, "cna": pd.DataFrame(), "mutations": pd.DataFrame()},
        assay_masks={"dna_assayed_genes": []},
    )
    with patch("src.data.stage_cache_builder.load_metabric_cohort", return_value=mb_loaded):
        sh_mb = build_metabric_shard(vocab, tokenizer, repo_root=Path("/nonexistent_mock_root"))

    assert len(sh_mb["tokens"]) == 2
    for tok, exp_sz_cm, exp_n, exp_gr in [
        (sh_mb["tokens"][0], 3.5, 1.0, 2.0),
        (sh_mb["tokens"][1], 1.5, 0.0, 1.0),
    ]:
        eids = tok.entity_ids.tolist()
        assert eid_sz in eids, "TUMOR_SIZE_CM missing from METABRIC token sequence"
        assert eid_n in eids, "AJCC_N missing from METABRIC token sequence"
        assert eid_gr in eids, "GRADE missing from METABRIC token sequence"
        assert float(tok.clinical_scalar[eids.index(eid_sz), 0]) == pytest.approx(exp_sz_cm, abs=1e-5)
        assert float(tok.clinical_scalar[eids.index(eid_n), 0]) == pytest.approx(exp_n, abs=1e-5)
        assert float(tok.clinical_scalar[eids.index(eid_gr), 0]) == pytest.approx(exp_gr, abs=1e-5)


# ---------------------------------------------------------------------------
# 2. W-V2-R2-2(a): CLI `6B-tropism-forked` strictly filters MSK-MET to `train_mask`
# ---------------------------------------------------------------------------
def test_w_v2_r2_2a_cli_tropism_forked_filters_to_train_mask(tmp_path: Path):
    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=17)

    msk_toks = [tokenizer.tokenize_sample(s, training=False) for s in suite["msk_samples"][:15]]
    tcga_toks = [tokenizer.tokenize_sample(s, training=False) for s in suite["paired_tcga_cptac2"][:4]]
    folds = np.array([i % 5 for i in range(15)], dtype=np.int64)  # 3 rows in fold 2, 12 rows outside fold 2
    msk_shard = {
        "tokens": msk_toks,
        "targets": suite["msk_targets"][:15],
        "lineages": suite["msk_lineages"][:15],
        "folds": folds,
    }
    tcga_shard = {"tokens": tcga_toks}
    cptac2_shard = {"tokens": tcga_toks[:2]}

    tok_dir = tmp_path / "stage_cache" / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    torch.save(msk_shard, tok_dir / "msk_met_marginal.pt")
    torch.save(tcga_shard, tok_dir / "tcga_pancan.pt")
    torch.save(cptac2_shard, tok_dir / "cptac2_ssl.pt")

    captured: dict[str, object] = {}

    def _fake_forked(cfg, *, msk_samples, msk_targets, ssl_paired_samples, arch_config):
        captured["n_samples"] = len(msk_samples)
        captured["sample_ids"] = [t.sample_id for t in msk_samples]
        captured["targets_shape"] = tuple(msk_targets.shape)
        return {"status": "completed"}

    with patch("src.train.qualia_runner.run_stage_6b_tropism_forked", side_effect=_fake_forked):
        rc = runner_main(
            [
                "--stage",
                "6B-tropism-forked",
                "--shard-id",
                "fork-test",
                "--fold",
                "2",
                "--stage-cache-dir",
                str(tmp_path / "stage_cache"),
                "--output-dir",
                str(tmp_path / "out"),
                "--checkpoint-dir",
                str(tmp_path / "ckpt"),
                "--use-compact-arch",
                "--device",
                "cpu",
                "--no-amp-bf16",
            ]
        )

    assert rc == 0
    assert captured["n_samples"] == 12
    assert captured["targets_shape"] == (12, 6)
    val_ids = {msk_toks[i].sample_id for i in range(15) if folds[i] == 2}
    assert val_ids.isdisjoint(set(captured["sample_ids"]))


# ---------------------------------------------------------------------------
# 3. W-V2-R2-2(b): Stage 6D evaluates GSE7390 + all 8 Tier 2 GEO cohorts with multi-seed ensemble
# ---------------------------------------------------------------------------
def test_w_v2_r2_2b_stage6d_evaluates_gse7390_and_all8_tier2_geo_with_ensemble(tmp_path: Path):
    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=29)
    arch = BioBridgeArchConfig.compact_smoke()
    tok_cache = {}

    out_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "ckpts"

    # Train 6A + 2 distinct seeds of 6B-core + 6B-tropism-frozen
    r6a = run_stage_6a_ssl(
        ShardConfig(
            shard_id="6a-t",
            stage="6A",
            seed=11,
            epochs=1,
            batch_size=16,
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["core_samples"],
        tokenizer=tokenizer,
        arch_config=arch,
        sample_lineages=suite["core_lineages"],
        token_cache=tok_cache,
    )
    core_ckpts = []
    for s_idx, sd in enumerate((11, 22)):
        rc = run_stage_6b_core(
            ShardConfig(
                shard_id=f"6b-core-s{s_idx}",
                stage="6B-core",
                seed=sd,
                epochs=1,
                batch_size=16,
                init_checkpoint=r6a["model_path"],
                checkpoint_dir=str(ckpt_dir),
                output_dir=str(out_dir),
                device="cpu",
                use_amp_bf16=False,
                synthetic_smoke=True,
            ),
            samples=suite["core_samples"],
            tokenizer=tokenizer,
            times=suite["core_times"],
            events=suite["core_events"],
            head_indicators=suite["core_heads"],
            is_train_mask=suite["core_train_mask"],
            treat_groups=suite["core_treat_groups"],
            arch_config=arch,
            token_cache=tok_cache,
        )
        core_ckpts.append(rc["model_path"])

    rtrop = run_stage_6b_tropism_frozen(
        ShardConfig(
            shard_id="6b-trop-s0",
            stage="6B-tropism-frozen",
            track=ModelTrack.CAMP1_TROPISM_FROZEN,
            seed=11,
            epochs=1,
            batch_size=16,
            init_checkpoint=core_ckpts[0],
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["msk_samples"],
        tokenizer=tokenizer,
        targets=suite["msk_targets"],
        arch_config=arch,
        token_cache=tok_cache,
    )

    # Build synthetic GSE7390 + all 8 Tier 2 non-breast GEO cohorts
    g2034 = suite["gse2034_data"]
    g7390 = {
        "samples": g2034["samples"],
        "times": g2034["times"],
        "events": g2034["events"],
    }
    tier2 = {}
    for idx, slug in enumerate(TIER2_NONBREAST_GEO_SLUGS):
        cname = slug.upper()
        n_s = len(g2034["samples"])
        tier2[cname] = {
            "samples": g2034["samples"],
            "times": g2034["times"],
            "events": g2034["events"],
            "head": HeadName.HEAD1_DMFS.value if cname == "GSE116918" else HeadName.HEAD2_RFS_PFI.value,
            "endpoint": "MFS" if cname == "GSE116918" else "RFS",
            "adj_ctx": (["N"] * (n_s // 2) + ["Y"] * (n_s - n_s // 2)) if cname == "GSE39582" else None,
        }

    res6d = run_stage_6d_external_eval(
        ShardConfig(
            shard_id="6d-ens-test",
            stage="6D",
            seed=11,
            batch_size=16,
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        core_checkpoint=core_ckpts[0],
        core_checkpoints=core_ckpts,
        tropism_checkpoint=rtrop["model_path"],
        gse2034_data=g2034,
        gse7390_data=g7390,
        gse25066_data=suite["gse25066_data"],
        tier2_geo_cohorts=tier2,
        metmap_data=suite["metmap_data"],
        depmap_data=suite["depmap_data"],
        tokenizer=tokenizer,
        arch_config=arch,
        n_depmap_nulls=10,
        token_cache=tok_cache,
    )

    summ = res6d["summary"]
    assert summ["gse2034"]["n_ensemble_members"] == 2
    assert summ["gse2034"]["uq_method"] == "deep_ensemble_js_divergence"
    assert summ["gse7390"]["n_ensemble_members"] == 2
    assert summ["gse7390"]["uq_method"] == "deep_ensemble_js_divergence"
    assert summ["gse25066"]["n_ensemble_members"] == 2
    assert summ["gse25066"]["uq_method"] == "deep_ensemble_js_divergence"
    assert summ["gse25066"]["uses_f1_plus_f2"] is True

    assert "tier2_geo" in summ
    assert set(summ["tier2_geo"].keys()) == {s.upper() for s in TIER2_NONBREAST_GEO_SLUGS}
    for cname, rec in summ["tier2_geo"].items():
        assert rec["n_ensemble_members"] == 2
        assert rec["uq_method"] == "deep_ensemble_js_divergence"
    assert "strata" in summ["tier2_geo"]["GSE39582"]

    raw_df = pd.read_parquet(res6d["raw_parquet_path"])
    cohorts_archived = set(raw_df["cohort"].unique())
    expected_cohorts = {"GSE2034", "GSE7390", "GSE25066", "MetMap500"} | {s.upper() for s in TIER2_NONBREAST_GEO_SLUGS}
    assert expected_cohorts.issubset(cohorts_archived)

    # Also verify CLI `--write-repro` writes and verifies repro.json cleanly
    rc_repro = runner_main(["--write-repro", "--output-dir", str(out_dir), "--seed", "11"])
    assert rc_repro == 0
    assert (out_dir / "repro.json").exists()


# ---------------------------------------------------------------------------
# 4. Comparator CLI runners (`6B-comp-classical` & `6B-comp-neural`) live signature test
# ---------------------------------------------------------------------------
def test_comp_classical_and_neural_runners_live(tmp_path: Path):
    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=31)

    core_toks = [tokenizer.tokenize_sample(s, training=False) for s in suite["core_samples"]]
    msk_toks = [tokenizer.tokenize_sample(s, training=False) for s in suite["msk_samples"]]
    out_dir = tmp_path / "comp_out"

    res_cl = run_stage_6b_comp_classical(
        ShardConfig(
            shard_id="comp-classical-smoke",
            stage="6B-comp-classical",
            seed=31,
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
        ),
        core_tokens=core_toks,
        core_times=suite["core_times"],
        core_events=suite["core_events"],
        core_train_mask=suite["core_train_mask"],
        msk_tokens=msk_toks,
        msk_targets=suite["msk_targets"],
        msk_lineages=suite["msk_lineages"],
        msk_train_mask=np.arange(len(msk_toks)) % 5 != 0,
    )
    assert res_cl["status"] == "completed"
    assert len(res_cl["outputs"]) == 2
    for p in res_cl["outputs"]:
        assert Path(p).exists()

    res_nn = run_stage_6b_comp_neural(
        ShardConfig(
            shard_id="comp-neural-smoke",
            stage="6B-comp-neural",
            seed=31,
            epochs=2,
            batch_size=16,
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
        ),
        tokens=core_toks,
        times=suite["core_times"],
        events=suite["core_events"],
        is_train_mask=suite["core_train_mask"],
    )
    assert res_nn["status"] == "completed"
    df_nn = pd.read_parquet(res_nn["preds_path"])
    for col in (
        "cif5_PenalizedCauseSpecificCox",
        "cif5_LightGBM",
        "cif5_PNET",
        "cif5_NeuralFineGray",
        "cif5_DeepHit_alpha0",
        "cif5_DeepHit_alpha05",
    ):
        assert col in df_nn.columns
        assert np.isfinite(df_nn[col].to_numpy()).all()
