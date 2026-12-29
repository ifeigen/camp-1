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
    Modality,
    ModelTrack,
    ShardConfig,
    TokenBatch,
)
from src.data.stage_cache_builder import (
    build_metabric_shard,
    build_scanb_shard,
)
from src.features.single_sample_tokens import EntityVocabulary, SampleInput, SingleSampleTokenizer
from src.train.qualia_runner import (
    TIER2_NONBREAST_GEO_SLUGS,
    CaMP1ArchConfig,
    _align_cross_modal_targets,
    _harmonize_expr_log2,
    _is_unlogged_linear_expression,
    _load_core_model_from_checkpoint,
    _load_real_depmap_ref_sets,
    _parse_scanb_ajcc_n,
    build_synthetic_smoke_suite,
    main as runner_main,
    run_stage_6a_ssl,
    run_stage_6b_comp_classical,
    run_stage_6b_comp_neural,
    run_stage_6b_core,
    run_stage_6b_tropism_forked,
    run_stage_6b_tropism_frozen,
    run_stage_6c_loco,
    run_stage_6c_moddrop,
    run_stage_6d_controls_e32,
    run_stage_6d_external_eval,
    slice_tokens_for_modalities,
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
    arch = CaMP1ArchConfig.compact_smoke()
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


# ---------------------------------------------------------------------------
# 5. Stage 6 Hotfix: Bit-exact parity for vectorized `_align_cross_modal_targets`
# ---------------------------------------------------------------------------
def _reference_align_cross_modal_targets(
    src_batch: TokenBatch,
    dst_batch: TokenBatch,
    *,
    paired_mask: torch.Tensor,
    modality: Modality,
    dst_tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, l_src = src_batch.entity_ids.shape
    feat_dim = dst_tensor.shape[-1]
    aligned_target = torch.zeros((bsz, l_src, feat_dim), dtype=dst_tensor.dtype, device=dst_tensor.device)
    aligned_mask = torch.zeros((bsz, l_src), dtype=torch.bool, device=dst_tensor.device)

    src_eids = src_batch.entity_ids.detach().cpu().numpy()
    src_attn = src_batch.attn_mask.detach().cpu().numpy()
    dst_eids = dst_batch.entity_ids.detach().cpu().numpy()
    dst_valid = (dst_batch.attn_mask & dst_batch.modality_mask[..., int(modality)]).detach().cpu().numpy()
    p_np = paired_mask.detach().cpu().numpy()

    for b in range(bsz):
        if not bool(p_np[b]):
            continue
        dst_map: dict[int, int] = {}
        for j in range(dst_eids.shape[1]):
            if dst_valid[b, j]:
                dst_map[int(dst_eids[b, j])] = j
        if not dst_map:
            continue
        for i in range(l_src):
            if not src_attn[b, i]:
                continue
            j = dst_map.get(int(src_eids[b, i]))
            if j is not None:
                aligned_target[b, i] = dst_tensor[b, j]
                aligned_mask[b, i] = True
    return aligned_target, aligned_mask


def _make_minimal_token_batch(
    entity_ids: torch.Tensor,
    attn_mask: torch.Tensor,
    modality_mask: torch.Tensor,
) -> TokenBatch:
    bsz, seq_len = entity_ids.shape
    return TokenBatch(
        entity_ids=entity_ids,
        attn_mask=attn_mask,
        modality_mask=modality_mask,
        observed_modality_flags=modality_mask.any(dim=1),
        rna_pathway_subfactors=torch.zeros((bsz, seq_len, 8), dtype=torch.float32),
        rna_scalar=torch.zeros((bsz, seq_len, 1), dtype=torch.float32),
        prot_pathway_subfactors=torch.zeros((bsz, seq_len, 8), dtype=torch.float32),
        prot_scalar=torch.zeros((bsz, seq_len, 1), dtype=torch.float32),
        phospho_scalar=torch.zeros((bsz, seq_len, 2), dtype=torch.float32),
        dna_features=torch.zeros((bsz, seq_len, 6), dtype=torch.float32),
        global_scalar=torch.zeros((bsz, seq_len, 1), dtype=torch.float32),
        clinical_scalar=torch.zeros((bsz, seq_len, 1), dtype=torch.float32),
        clinical_cat_ids=torch.zeros((bsz, seq_len), dtype=torch.long),
        lineage_ids=torch.zeros((bsz,), dtype=torch.long),
        lineage_prior_logits=None,
        sample_ids=tuple(f"S{b}" for b in range(bsz)),
        cohort_names=tuple("MOCK" for _ in range(bsz)),
    )


def test_vectorized_align_cross_modal_targets_bit_exact_parity():
    # Adversarial batch covering:
    # - Row 0: paired, duplicates in dst (valid+valid -> last j; valid+invalid -> earlier valid j),
    #          missing modality on some slots, padded src/dst slots, NaN at unmatched dst[:, 0]
    # - Row 1: UNPAIRED (paired_mask=False) with matching entity IDs -> must remain all-zero/False
    # - Row 2: paired, dst has ZERO valid slots for target modality -> must remain all-zero/False
    # - Row 3: paired, asymmetric duplicates and negative/zero values
    src_eids = torch.tensor(
        [
            [10, 20, 30, 40, 50, 0, 10],
            [10, 20, 30, 40, 50, 60, 0],
            [10, 20, 30, 0, 0, 0, 0],
            [5, 15, 25, 35, 45, 55, 65],
        ],
        dtype=torch.long,
    )
    src_attn = torch.tensor(
        [
            [True, True, True, True, True, False, False],  # trailing padded slots (eid=10 padded!)
            [True, True, True, True, True, True, False],
            [True, True, True, False, False, False, False],
            [True, True, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )
    n_mods = len(Modality)
    src_mm = torch.zeros((4, 7, n_mods), dtype=torch.bool)
    src_mm[..., int(Modality.RNA)] = src_attn

    dst_eids = torch.tensor(
        [
            [99, 10, 20, 10, 20, 30, 40, 50, 0],  # 10 valid at j=1,3 -> pick j=3; 20 valid j=2, invalid j=4 -> pick j=2
            [10, 20, 30, 40, 50, 60, 0, 0, 0],
            [10, 20, 30, 0, 0, 0, 0, 0, 0],
            [5, 5, 15, 25, 35, 35, 35, 55, 0],
        ],
        dtype=torch.long,
    )
    dst_attn = torch.tensor(
        [
            [True, True, True, True, True, True, False, True, False],  # j=6 (eid=40) padded out
            [True, True, True, True, True, True, False, False, False],
            [True, True, True, False, False, False, False, False, False],
            [True, True, True, True, True, True, True, True, False],
        ],
        dtype=torch.bool,
    )
    dst_mm = torch.zeros((4, 9, n_mods), dtype=torch.bool)
    # Row 0 DNA valid at j=1,2,3,5 (j=4 has DNA=False, j=7 has DNA=False)
    dst_mm[0, [1, 2, 3, 5], int(Modality.DNA)] = True
    # Row 1 DNA valid everywhere attended (unpaired row -> must still be zeroed)
    dst_mm[1, :6, int(Modality.DNA)] = True
    # Row 2 DNA valid NOWHERE (only RNA present)
    dst_mm[2, :3, int(Modality.RNA)] = True
    # Row 3 DNA valid at j=0,1,2,4,5 (j=6 is False -> eid=35 picks j=5), j=7 True
    dst_mm[3, [0, 1, 2, 4, 5, 7], int(Modality.DNA)] = True

    src_batch = _make_minimal_token_batch(src_eids, src_attn, src_mm)
    dst_batch = _make_minimal_token_batch(dst_eids, dst_attn, dst_mm)
    paired_mask = torch.tensor([True, False, True, True], dtype=torch.bool)

    for mod, feat_dim in [(Modality.DNA, 6), (Modality.RNA, 1)]:
        gen = torch.Generator().manual_seed(1234 + feat_dim)
        dst_tensor = torch.randn((4, 9, feat_dim), generator=gen, dtype=torch.float32)
        # Inject NaN into unmatched slot j=0 on row 0 to ensure torch.where never leaks NaN
        dst_tensor[0, 0, :] = float("nan")

        ref_tgt, ref_mask = _reference_align_cross_modal_targets(
            src_batch, dst_batch, paired_mask=paired_mask, modality=mod, dst_tensor=dst_tensor
        )
        got_tgt, got_mask = _align_cross_modal_targets(
            src_batch, dst_batch, paired_mask=paired_mask, modality=mod, dst_tensor=dst_tensor
        )
        assert torch.equal(got_mask, ref_mask)
        assert torch.equal(got_tgt, ref_tgt)
        assert torch.isfinite(got_tgt).all()

    # Verify duplicate last-valid-j selection explicitly for Row 0 (DNA)
    dst_dna = torch.arange(4 * 9 * 6, dtype=torch.float32).reshape(4, 9, 6)
    got_tgt, got_mask = _align_cross_modal_targets(
        src_batch, dst_batch, paired_mask=paired_mask, modality=Modality.DNA, dst_tensor=dst_dna
    )
    assert got_mask[0].tolist() == [True, True, True, False, False, False, False]
    assert torch.equal(got_tgt[0, 0], dst_dna[0, 3])  # eid=10 -> last valid j=3
    assert torch.equal(got_tgt[0, 1], dst_dna[0, 2])  # eid=20 -> last valid j=2 (j=4 had DNA=False)
    assert torch.equal(got_tgt[0, 2], dst_dna[0, 5])  # eid=30 -> j=5
    assert not got_mask[1].any()  # unpaired row
    assert not got_mask[2].any()  # missing modality row

    # Randomized bulk stress parity check (B=16, L_src=64, L_dst=72)
    rng = torch.Generator().manual_seed(999)
    bsz, l_src, l_dst = 16, 64, 72
    r_src_eids = torch.randint(0, 40, (bsz, l_src), generator=rng)
    r_dst_eids = torch.randint(0, 40, (bsz, l_dst), generator=rng)
    r_src_attn = torch.rand((bsz, l_src), generator=rng) > 0.2
    r_dst_attn = torch.rand((bsz, l_dst), generator=rng) > 0.2
    r_src_mm = torch.rand((bsz, l_src, n_mods), generator=rng) > 0.4
    r_dst_mm = torch.rand((bsz, l_dst, n_mods), generator=rng) > 0.4
    r_paired = torch.rand((bsz,), generator=rng) > 0.3
    r_dst_tensor = torch.randn((bsz, l_dst, 6), generator=rng)
    r_src_b = _make_minimal_token_batch(r_src_eids, r_src_attn, r_src_mm)
    r_dst_b = _make_minimal_token_batch(r_dst_eids, r_dst_attn, r_dst_mm)

    ref_t, ref_m = _reference_align_cross_modal_targets(
        r_src_b, r_dst_b, paired_mask=r_paired, modality=Modality.DNA, dst_tensor=r_dst_tensor
    )
    got_t, got_m = _align_cross_modal_targets(
        r_src_b, r_dst_b, paired_mask=r_paired, modality=Modality.DNA, dst_tensor=r_dst_tensor
    )
    assert torch.equal(got_m, ref_m)
    assert torch.equal(got_t, ref_t)

    # Empty dimension edge cases (l_dst=0, l_src=0, bsz=0)
    for eb, els, eld in [(0, 4, 5), (2, 0, 5), (2, 4, 0)]:
        es_b = _make_minimal_token_batch(
            torch.zeros((eb, els), dtype=torch.long),
            torch.zeros((eb, els), dtype=torch.bool),
            torch.zeros((eb, els, n_mods), dtype=torch.bool),
        )
        ed_b = _make_minimal_token_batch(
            torch.zeros((eb, eld), dtype=torch.long),
            torch.zeros((eb, eld), dtype=torch.bool),
            torch.zeros((eb, eld, n_mods), dtype=torch.bool),
        )
        ep = torch.ones((eb,), dtype=torch.bool)
        et = torch.zeros((eb, eld, 6), dtype=torch.float32)
        gt, gm = _align_cross_modal_targets(es_b, ed_b, paired_mask=ep, modality=Modality.DNA, dst_tensor=et)
        assert gt.shape == (eb, els, 6)
        assert gm.shape == (eb, els)


# ---------------------------------------------------------------------------
# 6. Stage 6 Hotfix: `run_stage_6c_loco` propagates `interrupted_resumable` cleanly
# ---------------------------------------------------------------------------
def test_run_stage_6c_loco_propagates_interrupted_resumable_without_keyerror(tmp_path: Path):
    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=41)
    arch = CaMP1ArchConfig.compact_smoke()

    held_out = "Breast Cancer"
    loco_cfg = ShardConfig(
        shard_id="loco-interrupt-test",
        stage="6C-loco",
        track=ModelTrack.CAMP1_TROPISM_FROZEN,
        seed=41,
        epochs=2,
        batch_size=8,
        checkpoint_dir=str(tmp_path / "ckpt"),
        output_dir=str(tmp_path / "out"),
        strict_loco_lineage=held_out,
        device="cpu",
        use_amp_bf16=False,
        synthetic_smoke=True,
    )

    # Case 1: SSL stage interrupted -> returns immediately without calling Head 3 or KeyError
    ssl_interrupt = {
        "status": "interrupted_resumable",
        "reason": "SIGTERM",
        "shard_id": "loco-interrupt-test_ssl",
        "last_completed_epoch": 0,
    }
    with (
        patch("src.train.qualia_runner.run_stage_6a_ssl", return_value=ssl_interrupt) as mock_ssl,
        patch("src.train.qualia_runner.run_stage_6b_tropism_frozen") as mock_h3,
    ):
        res1 = run_stage_6c_loco(
            loco_cfg,
            ssl_samples=suite["core_samples"],
            ssl_lineages=suite["core_lineages"],
            msk_samples=suite["msk_samples"],
            msk_targets=suite["msk_targets"],
            msk_lineages=suite["msk_lineages"],
            tokenizer=tokenizer,
            arch_config=arch,
        )
    assert res1 == ssl_interrupt
    assert mock_ssl.call_count == 1
    assert mock_h3.call_count == 0

    # Case 2: SSL completed, Head 3 interrupted -> returns Head 3 interrupt dict cleanly
    h3_interrupt = {
        "status": "interrupted_resumable",
        "reason": "wall_clock",
        "shard_id": "loco-interrupt-test_head3",
        "last_completed_epoch": 0,
    }
    with (
        patch(
            "src.train.qualia_runner.run_stage_6a_ssl",
            return_value={"status": "completed", "model_path": str(tmp_path / "ssl_fake.pt")},
        ),
        patch("src.train.qualia_runner.run_stage_6b_tropism_frozen", return_value=h3_interrupt) as mock_h3_2,
    ):
        res2 = run_stage_6c_loco(
            loco_cfg,
            ssl_samples=suite["core_samples"],
            ssl_lineages=suite["core_lineages"],
            msk_samples=suite["msk_samples"],
            msk_targets=suite["msk_targets"],
            msk_lineages=suite["msk_lineages"],
            tokenizer=tokenizer,
            arch_config=arch,
        )
    assert res2 == h3_interrupt
    assert mock_h3_2.call_count == 1

    # Case 3: Resume after SSL already completed (`skipped_completed` without `model_path` key)
    captured_h3_cfg: dict[str, object] = {}

    def _capture_h3(cfg, **_kwargs):
        captured_h3_cfg["init_checkpoint"] = cfg.init_checkpoint
        return h3_interrupt

    with (
        patch(
            "src.train.qualia_runner.run_stage_6a_ssl",
            return_value={"status": "skipped_completed", "shard_id": "loco-interrupt-test_ssl", "done": {}},
        ),
        patch("src.train.qualia_runner.run_stage_6b_tropism_frozen", side_effect=_capture_h3),
    ):
        res3 = run_stage_6c_loco(
            loco_cfg,
            ssl_samples=suite["core_samples"],
            ssl_lineages=suite["core_lineages"],
            msk_samples=suite["msk_samples"],
            msk_targets=suite["msk_targets"],
            msk_lineages=suite["msk_lineages"],
            tokenizer=tokenizer,
            arch_config=arch,
        )
    assert res3 == h3_interrupt
    expected_ssl_pt = str(
        tmp_path / "out" / "loco-interrupt-test_artifacts" / "loco-interrupt-test_ssl_core_ssl.pt"
    )
    assert captured_h3_cfg["init_checkpoint"] == expected_ssl_pt


# ---------------------------------------------------------------------------
# 7. Stage 6D Hotfix: `_load_real_depmap_ref_sets` selects `GeneSymbol`, not `GeneID`
# ---------------------------------------------------------------------------
def test_load_real_depmap_ref_sets_selects_gene_symbol_not_gene_id(tmp_path: Path):
    ref_dir = tmp_path / "data" / "raw" / "refs"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "cmgene_human.txt").write_text(
        "GeneID\tGeneSymbol\tNumberOfPubMed\n"
        "7852\tCXCR4\t125\n"
        "999\tCDH1\t119\n"
        "2064\tERBB2\t94\n"
        "134079\t134079\t1\n",
        encoding="utf-8",
    )
    (ref_dir / "Human_TSGs.txt").write_text(
        "GeneID\tGeneSymbol\tAlias\n"
        "7157\tTP53\tP53\n"
        "43\tACHE\tYT\n"
        "672\tBRCA1\tIRIS\n",
        encoding="utf-8",
    )
    (tmp_path / "data" / "venet_meta_pcna_131.json").write_text(
        json.dumps({"symbols": ["PCNA", "MKI67", "TOP2A"]}),
        encoding="utf-8",
    )

    cm_genes, ts_genes, prolif_set = _load_real_depmap_ref_sets(repo_root=tmp_path)
    assert cm_genes == ["CDH1", "CXCR4", "ERBB2"]
    assert ts_genes == ["ACHE", "BRCA1", "TP53"]
    assert prolif_set == {"MKI67", "PCNA", "TOP2A"}
    assert all(not g.isdigit() for g in cm_genes)
    assert all(not g.isdigit() for g in ts_genes)

    # Reject a TSV containing ONLY a GeneID column (never silently fall back to numeric IDs)
    bad_root = tmp_path / "bad_only_id"
    bad_ref = bad_root / "data" / "raw" / "refs"
    bad_ref.mkdir(parents=True, exist_ok=True)
    (bad_ref / "cmgene_human.txt").write_text("GeneID\tNumberOfPubMed\n7852\t125\n999\t119\n", encoding="utf-8")
    with pytest.raises(ValueError, match="HGNC gene symbol column"):
        _load_real_depmap_ref_sets(repo_root=bad_root)

    # Verify against real Stage 4 files on disk when present
    from src.data.ingest_and_manifest import DEFAULT_REPO_ROOT

    if (DEFAULT_REPO_ROOT / "data/raw/refs/cmgene_human.txt").exists():
        real_cm, real_ts, real_prolif = _load_real_depmap_ref_sets()
        assert len(real_cm) >= 2000
        assert len(real_ts) >= 1200
        assert "CXCR4" in real_cm and "CDH1" in real_cm
        assert "ACHE" in real_ts and "TP53" in real_ts
        assert all(not g.isdigit() for g in real_cm)
        assert all(not g.isdigit() for g in real_ts)
        assert len(real_prolif) >= 100


def test_stage6d_cli_cpu_execution_no_cuda_assumptions(tmp_path: Path):
    """Verify `--stage 6D --device cpu --no-amp-bf16` executes end-to-end on CPU cleanly."""
    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=53)
    arch = CaMP1ArchConfig.compact_smoke()
    out_dir = tmp_path / "results"
    ckpt_dir = tmp_path / "ckpts"

    r6a = run_stage_6a_ssl(
        ShardConfig(
            shard_id="6A-cpu-test",
            stage="6A",
            track=ModelTrack.CAMP1_CORE,
            seed=53,
            epochs=1,
            batch_size=16,
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["core_samples"][:24],
        tokenizer=tokenizer,
        arch_config=arch,
    )
    r6b = run_stage_6b_core(
        ShardConfig(
            shard_id="6B-core-cpu-test",
            stage="6B-core",
            track=ModelTrack.CAMP1_CORE,
            seed=53,
            epochs=1,
            batch_size=16,
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            init_checkpoint=r6a["model_path"],
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["core_samples"][:24],
        tokenizer=tokenizer,
        times=suite["core_times"][:24],
        events=suite["core_events"][:24],
        head_indicators=suite["core_heads"][:24],
        is_train_mask=suite["core_train_mask"][:24],
        treat_groups=suite["core_treat_groups"][:24],
        arch_config=arch,
    )
    r_trop = run_stage_6b_tropism_frozen(
        ShardConfig(
            shard_id="6B-trop-cpu-test",
            stage="6B-tropism-frozen",
            track=ModelTrack.CAMP1_TROPISM_FROZEN,
            seed=53,
            epochs=1,
            batch_size=16,
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            init_checkpoint=r6b["model_path"],
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["msk_samples"][:24],
        tokenizer=tokenizer,
        targets=suite["msk_targets"][:24],
        arch_config=arch,
    )

    # Stage minimal token cache matching CLI `--stage 6D` schema
    tok_dir = tmp_path / "stage_cache" / "tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    g2034 = suite["gse2034_data"]
    g25066 = suite["gse25066_data"]
    mm = suite["metmap_data"]
    dm = suite["depmap_data"]
    g2034_toks = [tokenizer.tokenize_sample(s, training=False) for s in g2034["samples"]]
    g25066_toks = [tokenizer.tokenize_sample(s, training=False) for s in g25066["samples"]]
    mm_toks = [tokenizer.tokenize_sample(s, training=False) for s in mm["samples"]]
    torch.save(
        {"tokens": g2034_toks, "times": g2034["times"], "events": g2034["events"]},
        tok_dir / "gse2034.pt",
    )
    torch.save(
        {"tokens": g25066_toks, "times": g25066["times"], "events": g25066["events"]},
        tok_dir / "gse25066.pt",
    )
    ann_df = mm["annotation_df"].copy()
    ann_df["growth_rate"] = ann_df["CRISPRInferredModelGrowthRate"]
    ann_df["lineage"] = ann_df["OncotreeLineage"]
    torch.save(
        {
            "tokens": mm_toks,
            "metmap_long_df": mm["metmap_df"],
            "annotation_df": ann_df,
            "crispr_chronos": dm["chronos_df"],
            "rna": pd.DataFrame(
                np.tile(dm["median_log2_tpm"].to_numpy(), (len(dm["chronos_df"]), 1)),
                index=dm["chronos_df"].index,
                columns=dm["chronos_df"].columns,
            ),
            "cn_log2": dm["cn_log2_df"],
            "common_essentials": list(dm["common_essentials"]),
        },
        tok_dir / "metmap_depmap.pt",
    )

    fake_refs = (list(dm["cmgene_genes"]), list(dm["tsgene_genes"]), set(dm["prolif_genes"]))
    with patch("src.train.qualia_runner._load_real_depmap_ref_sets", return_value=fake_refs):
        rc = runner_main(
            [
                "--stage",
                "6D",
                "--shard-id",
                "6D-cpu-cli-test",
                "--stage-cache-dir",
                str(tmp_path / "stage_cache"),
                "--output-dir",
                str(out_dir),
                "--checkpoint-dir",
                str(ckpt_dir),
                "--core-checkpoints",
                r6b["model_path"],
                "--tropism-checkpoint",
                r_trop["model_path"],
                "--use-compact-arch",
                "--batch-size",
                "16",
                "--device",
                "cpu",
                "--no-amp-bf16",
            ]
        )
    assert rc == 0
    assert (out_dir / "6D-cpu-cli-test_summary.json").exists()
    assert (out_dir / "6D-cpu-cli-test.done.json").exists()


# ---------------------------------------------------------------------------
# 9. Gate V3 HB-V3-1: Adapter-activated checkpoint exact parity (max_abs_diff == 0.0)
#    between run_stage_6c_moddrop / run_stage_6d_external_eval and CaMP1.from_checkpoints()
# ---------------------------------------------------------------------------
def test_hb_v3_1_adapter_activation_exact_parity_with_unified_camp1(tmp_path: Path):
    from src.features.single_sample_tokens import collate_token_batches
    from src.models import CaMP1
    from src.train.qualia_runner import MODDROP_SUBSETS, atomic_torch_save

    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=71)
    arch = CaMP1ArchConfig.compact_smoke()

    # Build adapter-activated model with deliberately non-zero fc2 weights so bypassing adapters diverges
    torch.manual_seed(71)
    model = arch.build_core_model(include_ssl_heads=False)
    model.activate_head_adapters(freeze_trunk=False)
    with torch.no_grad():
        model.head1.adapter.fc1.weight.fill_(0.25)
        model.head1.adapter.fc2.weight.fill_(0.35)
        model.head1.adapter.fc2.bias.fill_(0.40)
        model.head2.adapter.fc1.weight.fill_(-0.20)
        model.head2.adapter.fc2.weight.fill_(0.30)
        model.head2.adapter.fc2.bias.fill_(-0.35)
    model.eval()

    core_ckpt = tmp_path / "core_adapters_active.pt"
    atomic_torch_save(
        {
            "track": ModelTrack.CAMP1_CORE.value,
            "arch_config": arch.__dict__,
            "model_state_dict": model.state_dict(),
            "adapters_activated": True,
            "temperature": 1.15,
            "scanb_none_intercept": -0.25,
        },
        core_ckpt,
    )

    # 1) Direct parity vs CaMP1.from_checkpoints() + prove adapter-off would differ
    unified = CaMP1.from_checkpoints(core_ckpt, map_location="cpu")
    loaded, blob, _ = _load_core_model_from_checkpoint(core_ckpt, device=torch.device("cpu"), arch_config=arch)
    assert loaded.head1.adapter_active is True
    assert loaded.head2.adapter_active is True

    g2034_samples = suite["gse2034_data"]["samples"]
    g2034_toks = [tokenizer.tokenize_sample(s, training=False) for s in g2034_samples]
    batch = collate_token_batches(g2034_toks)
    with torch.no_grad():
        out_u = unified(batch, compute_cif_values=True, eval_times=[1.0, 2.0, 5.0], apply_calibration=False)
        out_l = loaded(batch, compute_cif_values=True, eval_times=[1.0, 2.0, 5.0])
        assert float((out_u.head1_cif - out_l.head1_cif).abs().max().item()) == 0.0
        assert float((out_u.head2_cif - out_l.head2_cif).abs().max().item()) == 0.0

        # Confirm bug-detection power: turning adapter_active=False changes CIF appreciably
        loaded_off = arch.build_core_model(include_ssl_heads=False)
        loaded_off.load_state_dict(blob["model_state_dict"], strict=True)
        loaded_off.eval()
        out_off = loaded_off(batch, compute_cif_values=True, eval_times=[1.0, 2.0, 5.0])
        assert float((out_u.head1_cif - out_off.head1_cif).abs().max().item()) > 1e-3
        assert float((out_u.head2_cif - out_off.head2_cif).abs().max().item()) > 1e-3

    # 2) Stage 6C-moddrop exact parity + multi-tau (1.0, 2.0, 5.0) + NA guard on unstable tau=5.0
    rng = np.random.default_rng(71)
    # Short follow-up: n_at_risk >= 20 at 1.0 & 2.0 yr, n_at_risk == 0 at 5.0 yr
    n_c3 = 45
    c3_samples = (suite["core_samples"] * 2)[:n_c3]
    c3_toks = [tokenizer.tokenize_sample(s, training=False) for s in c3_samples]
    c3_times = np.linspace(1.2, 4.0, n_c3)
    c3_events = np.array([1 if i % 4 == 0 else (2 if i % 7 == 0 else 0) for i in range(n_c3)], dtype=np.int64)

    res_md = run_stage_6c_moddrop(
        ShardConfig(
            shard_id="6C-moddrop-parity",
            stage="6C-moddrop",
            seed=71,
            batch_size=16,
            output_dir=str(tmp_path / "out_md"),
            checkpoint_dir=str(tmp_path / "ckpt_md"),
            device="cpu",
            use_amp_bf16=False,
        ),
        core_checkpoint=core_ckpt,
        eval_samples=c3_toks,
        eval_times=c3_times,
        eval_events=c3_events,
        eval_tau=1.0,
        eval_taus=(1.0, 2.0, 5.0),
        mask_unstable_ipcw=True,
        arch_config=arch,
    )
    md_df = res_md["matrix_df"]
    assert set(md_df["tau_years"].unique().tolist()) == {1.0, 2.0, 5.0}
    # Verify unstable tau=5.0 is explicitly masked NA while tau=1.0 & 2.0 are finite
    sub_5 = md_df[md_df["tau_years"] == 5.0]
    assert (sub_5["ipcw_status"] == "NA_UNSTABLE_IPCW").all()
    assert sub_5["blanche_auroc_def_i"].isna().all()
    sub_2 = md_df[md_df["tau_years"] == 2.0]
    assert (sub_2["ipcw_status"] == "OK").all()
    assert sub_2["blanche_auroc_def_i"].notna().all()

    # Exact parity on Full Multi-Omic mean CIF vs CaMP1.from_checkpoints()
    full_subset_key = next(k for k in MODDROP_SUBSETS if "full" in k.lower())
    full_toks = [slice_tokens_for_modalities(t, allowed_modalities=MODDROP_SUBSETS[full_subset_key]) for t in c3_toks]
    with torch.no_grad():
        u_full = unified(collate_token_batches(full_toks), compute_cif_values=True, eval_times=[1.0, 2.0, 5.0], apply_calibration=False)
    for t_idx, tau_v in enumerate((1.0, 2.0, 5.0)):
        row_f = md_df[(md_df["subset"] == full_subset_key) & (md_df["tau_years"] == tau_v)].iloc[0]
        exp_h1 = float(u_full.head1_cif[:, 0, t_idx].mean().item())
        exp_h2 = float(u_full.head2_cif[:, 0, t_idx].mean().item())
        assert abs(float(row_f["mean_pred_h1_cif"]) - exp_h1) < 1e-6
        assert abs(float(row_f["mean_pred_h2_cif"]) - exp_h2) < 1e-6

    # 3) Stage 6D exact parity on GSE2034 calibrated predictions + W-V3-5 GSE65858 2yr/5yr=NA guard
    r_trop = run_stage_6b_tropism_frozen(
        ShardConfig(
            shard_id="6B-trop-parity",
            stage="6B-tropism-frozen",
            track=ModelTrack.CAMP1_TROPISM_FROZEN,
            seed=71,
            epochs=1,
            batch_size=16,
            init_checkpoint=str(core_ckpt),
            output_dir=str(tmp_path / "out_6d"),
            checkpoint_dir=str(tmp_path / "ckpt_6d"),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["msk_samples"][:20],
        tokenizer=tokenizer,
        targets=suite["msk_targets"][:20],
        arch_config=arch,
    )
    # Short-FU Tier 2 GEO cohort mimicking GSE65858 (stable at 2y: n_at_risk >= 20, 0 at risk at 5y)
    short_geo = {
        "GSE65858": {
            "samples": (g2034_toks * 4)[:40],
            "times": np.linspace(1.0, 4.0, 40),
            "events": np.array([1 if i % 3 == 0 else 0 for i in range(40)], dtype=np.int64),
            "head": HeadName.HEAD2_RFS_PFI.value,
            "endpoint": "RFS",
        }
    }
    res_6d = run_stage_6d_external_eval(
        ShardConfig(
            shard_id="6D-parity",
            stage="6D",
            seed=71,
            batch_size=len(g2034_toks),
            output_dir=str(tmp_path / "out_6d"),
            checkpoint_dir=str(tmp_path / "ckpt_6d"),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=False,
        ),
        core_checkpoint=core_ckpt,
        core_checkpoints=[core_ckpt],
        tropism_checkpoint=r_trop["model_path"],
        gse2034_data={"samples": g2034_toks, "times": suite["gse2034_data"]["times"], "events": suite["gse2034_data"]["events"]},
        gse25066_data=suite["gse25066_data"],
        tier2_geo_cohorts=short_geo,
        metmap_data=suite["metmap_data"],
        depmap_data=suite["depmap_data"],
        tokenizer=tokenizer,
        arch_config=arch,
        n_depmap_nulls=10,
    )
    raw_df = pd.read_parquet(res_6d["raw_parquet_path"])
    sub_2034 = raw_df[raw_df["cohort"] == "GSE2034"].reset_index(drop=True)
    with torch.no_grad():
        u_raw = unified(batch, compute_cif_values=True, eval_times=[5.0], apply_calibration=True, use_untreated_intercept=False)
        u_same = unified(batch, compute_cif_values=True, eval_times=[5.0], apply_calibration=True, use_untreated_intercept=True)
    diff_raw = np.max(np.abs(sub_2034["pred_prob_cross_era_raw"].to_numpy() - u_raw.head1_cif[:, 0, 0].numpy()))
    diff_same = np.max(np.abs(sub_2034["pred_prob"].to_numpy() - u_same.head1_cif[:, 0, 0].numpy()))
    assert float(diff_raw) == 0.0
    assert float(diff_same) == 0.0

    # W-V3-5 assertions on GSE65858
    g65 = res_6d["summary"]["tier2_geo"]["GSE65858"]
    assert g65["ipcw_stable"] is False
    assert g65["ipcw_5yr_status"] == "NA_UNSTABLE_IPCW"
    assert g65["auroc_5yr"] is None
    assert g65["ipcw_brier_5yr"] is None
    assert g65["ipcw_stable_2yr"] is True
    assert np.isfinite(g65["auroc_2yr"])
    assert "RFS_2yr" in set(raw_df[raw_df["cohort"] == "GSE65858"]["endpoint"])


# ---------------------------------------------------------------------------
# 10. Gate V3 HB-V3-2 + W-V3-4: Dedicated $0 CPU shard `run_stage_6d_controls_e32`
# ---------------------------------------------------------------------------
def test_hb_v3_2_controls_e32_runner_full_suite(tmp_path: Path):
    from src.baselines.comparators import ONCOTYPE_ALL_GENES, PAM50_GENES
    from src.eval.controls_and_biology import load_meta_pcna_genes

    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=83)
    arch = CaMP1ArchConfig.compact_smoke()
    out_dir = tmp_path / "out_ctrl"
    ckpt_dir = tmp_path / "ckpt_ctrl"

    r6a = run_stage_6a_ssl(
        ShardConfig(
            shard_id="6a-ctrl",
            stage="6A",
            seed=83,
            epochs=1,
            batch_size=16,
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["core_samples"][:24],
        tokenizer=tokenizer,
        arch_config=arch,
        sample_lineages=suite["core_lineages"][:24],
    )
    r6b = run_stage_6b_core(
        ShardConfig(
            shard_id="6b-ctrl",
            stage="6B-core",
            seed=83,
            epochs=1,
            batch_size=16,
            init_checkpoint=r6a["model_path"],
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["core_samples"][:24],
        tokenizer=tokenizer,
        times=suite["core_times"][:24],
        events=suite["core_events"][:24],
        head_indicators=suite["core_heads"][:24],
        is_train_mask=suite["core_train_mask"][:24],
        treat_groups=suite["core_treat_groups"][:24],
        arch_config=arch,
    )
    r_fork = run_stage_6b_tropism_forked(
        ShardConfig(
            shard_id="6B-tropism-forked",
            stage="6B-tropism-forked",
            track=ModelTrack.CAMP1_TROPISM_FORKED,
            seed=83,
            epochs=1,
            batch_size=12,
            init_checkpoint=r6b["model_path"],
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        msk_samples=suite["msk_samples"][:16],
        msk_targets=suite["msk_targets"][:16],
        ssl_paired_samples=suite["paired_tcga_cptac2"][:8],
        tokenizer=tokenizer,
        arch_config=arch,
    )

    # Synthetic expression matrices covering meta-PCNA + PAM50 + Oncotype21 + pathway genes
    pcna_genes = load_meta_pcna_genes()
    gene_pool = sorted(
        set(pcna_genes[:40])
        | set(PAM50_GENES)
        | set(ONCOTYPE_ALL_GENES)
        | set(vocab.pathway_genes[0][:25])
        | set(vocab.pathway_genes[1][:25])
        | set(vocab.pathway_genes[13][:25])
        | set(vocab.pathway_genes[43][:25])
        | set(vocab.pathway_genes[50][:25])
    )
    rng = np.random.default_rng(83)
    n_sb, n_g = 30, 20
    sb_ids = [f"SB_{i}" for i in range(n_sb)]
    g_ids = [f"GSM_{i}" for i in range(n_g)]
    sb_expr = pd.DataFrame(rng.normal(6.0, 1.5, size=(n_sb, len(gene_pool))), index=sb_ids, columns=gene_pool)
    g_expr = pd.DataFrame(rng.normal(6.0, 1.5, size=(n_g, len(gene_pool))), index=g_ids, columns=gene_pool)

    sb_times = rng.uniform(1.0, 8.0, size=n_sb)
    sb_events = np.array([1 if i % 3 == 0 else 0 for i in range(n_sb)], dtype=np.int64)
    g_times = rng.uniform(1.0, 8.0, size=n_g)
    g_events = np.array([1 if i % 3 == 0 else 0 for i in range(n_g)], dtype=np.int64)

    msk_toks = [tokenizer.tokenize_sample(s, training=False) for s in suite["msk_samples"][:20]]
    c3_toks = [tokenizer.tokenize_sample(s, training=False) for s in suite["paired_tcga_cptac2"][:8]]
    sb_toks = [
        tokenizer.tokenize_sample(SampleInput(sample_id=sid, cohort_name="SCANB.9206", rna=sb_expr.loc[sid], clinical_dict={"CANCER_TYPE": 0}, lineage_id=0), training=False)
        for sid in sb_ids[:8]
    ]
    g_toks = [
        tokenizer.tokenize_sample(SampleInput(sample_id=gid, cohort_name="GSE2034", rna=g_expr.loc[gid], clinical_dict={"CANCER_TYPE": 0}, lineage_id=0), training=False)
        for gid in g_ids[:8]
    ]

    res_ctrl = run_stage_6d_controls_e32(
        ShardConfig(
            shard_id="6D-controls-e32",
            stage="6D-controls-e32",
            seed=83,
            batch_size=8,
            output_dir=str(out_dir),
            checkpoint_dir=str(ckpt_dir),
            device="cpu",
            use_amp_bf16=False,
        ),
        core_checkpoint=r6b["model_path"],
        vocab=vocab,
        tokenizer=tokenizer,
        venet_cohorts={
            "SCANB.9206": {
                "expr_df": sb_expr,
                "times": sb_times,
                "events": sb_events,
                "pred_score": rng.uniform(0.05, 0.5, size=n_sb),
                "clinical_df": pd.DataFrame({"AGE": rng.uniform(40, 75, size=n_sb)}, index=sb_ids),
                "tau": 5.0,
            },
            "GSE2034": {
                "expr_df": g_expr,
                "times": g_times,
                "events": g_events,
                "pred_score": rng.uniform(0.05, 0.5, size=n_g),
                "clinical_df": None,
                "tau": 5.0,
            },
        },
        meta_pcna_genes=pcna_genes,
        msk_panel_data={
            "gene_panels": ["IMPACT341", "IMPACT410", "IMPACT468"] * 6 + ["IMPACT468", "IMPACT410"],
            "targets": suite["msk_targets"][:20],
            "folds": np.arange(20, dtype=np.int64) % 5,
            "tokens": msk_toks,
        },
        e32_data={
            "train_expr_for_resid": sb_expr.iloc[8:],
            "train_pcna_for_resid": rng.normal(0.0, 0.1, size=n_sb - 8),
            "rna_cohorts": {
                "SCANB_fold0": {
                    "tokens": sb_toks,
                    "expr_df": sb_expr.iloc[:8],
                    "pcna_scores": rng.normal(0.0, 0.1, size=8),
                    "lineage_id": 0,
                    "head": 1,
                    "tau": 5.0,
                    "cancer_group": "breast",
                },
                "GSE2034": {
                    "tokens": g_toks,
                    "expr_df": g_expr.iloc[:8],
                    "pcna_scores": rng.normal(0.0, 0.1, size=8),
                    "lineage_id": 0,
                    "head": 1,
                    "tau": 5.0,
                    "cancer_group": "breast",
                },
            },
            "cptac3_tokens": c3_toks,
            "cptac3_cancers": ["PDAC", "PDAC", "PDAC", "LUAD", "LUAD", "CCRCC", "GBM", "HNSCC"],
            "pathway_indices": [0, 1, 12, 13, 17, 43, 50],
        },
        forked_eval_data={
            "forked_checkpoint": r_fork["model_path"],
            "tokens": msk_toks,
            "targets": suite["msk_targets"][:20],
            "lineages": suite["msk_lineages"][:20],
            "folds": np.arange(20, dtype=np.int64) % 5,
            "eval_fold": 0,
        },
        genefu_breast_cohorts={
            "GSE2034": {"expr_df": g_expr, "times": g_times, "events": g_events, "tau": 5.0},
        },
        n_venet_random=10,
        max_panel_latent_samples=20,
        arch_config=arch,
    )

    assert res_ctrl["status"] == "completed"
    summ = res_ctrl["summary"]
    # E1.3 Venet + meta-PCNA Cox
    assert (out_dir / "venet_nulls.parquet").exists()
    vdf = pd.read_parquet(out_dir / "venet_nulls.parquet")
    assert len(vdf) == 20  # 2 cohorts x 10 draws
    assert "SCANB.9206" in summ["e1_3_venet_random_signatures"]
    assert "adjusted" in summ["e1_3_meta_pcna_cox"]["SCANB.9206"]
    # E2.1 GENE_PANEL probe
    assert set(summ["e2_1_gene_panel_probe"]["per_target"].keys()) == {"p_met", "brain", "bone", "liver", "lung", "kidney"}
    assert "latent_z_to_impact468_probe" in summ["e2_1_gene_panel_probe"]
    # E3.2 Dual proliferation ablation
    assert (out_dir / "6D-controls-e32_e32_programs.parquet").exists()
    assert summ["e3_2_dual_proliferation_ablation"]["verdict_e32"] in {
        "CONFIRMED",
        "PARTIAL-INCONCLUSIVE",
        "FALSIFIED",
    }
    # W-V3-4 polishes
    assert (out_dir / "6B-tropism-forked_fold0_oof.parquet").exists()
    assert summ["w_v3_4_tropism_forked_fold0"]["eval_fold"] == 0
    assert (out_dir / "6D-controls-e32_genefu_breast.parquet").exists()
    assert "PAM50_canonical" in summ["w_v3_4_genefu_breast_proxies"]["GSE2034"]


# ---------------------------------------------------------------------------
# 11. Pre-Gate-V3-R2 Surgical Fixes (6D-controls-e32 only):
#     (a) SCANB.9206 LN / LN.spec parsing for clinical-adjusted meta-PCNA Cox
#     (b) log2(clip(x, 0) + 1) scale harmonization + train-fit PAM50 quantiles
# ---------------------------------------------------------------------------
def test_scanb_ajcc_n_parsing_and_meta_pcna_cox_complete_cases():
    from src.eval.controls_and_biology import multivariable_meta_pcna_cox_check

    df = pd.DataFrame(
        {
            "LN": [0, 1, "", np.nan, "", "", 0.0, 1.0],
            "LN.spec": ["N0", "1to3", "SubMicroMet", "4toX", "N0", "", "N0", "1to3"],
        },
        index=[f"P{i}" for i in range(8)],
    )
    parsed = _parse_scanb_ajcc_n(df)
    assert parsed.loc["P0"] == 0.0
    assert parsed.loc["P1"] == 1.0
    assert parsed.loc["P2"] == 0.0  # fallback LN.spec == SubMicroMet -> 0.0
    assert parsed.loc["P3"] == 1.0  # fallback LN.spec == 4toX -> 1.0
    assert parsed.loc["P4"] == 0.0  # fallback LN.spec == N0 -> 0.0
    assert pd.isna(parsed.loc["P5"])
    assert parsed.loc["P6"] == 0.0
    assert parsed.loc["P7"] == 1.0

    # Verify LN.spec-only DataFrame (no LN column, no LNstatus column) works identically
    df_spec_only = pd.DataFrame({"LN.spec": ["N0", "SubMicroMet", "1to3", "4toX", ""]})
    parsed_spec = _parse_scanb_ajcc_n(df_spec_only)
    assert parsed_spec.iloc[:4].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert pd.isna(parsed_spec.iloc[4])

    # Verify multivariable_meta_pcna_cox_check fits cleanly on SCANB-schema clinical columns
    rng = np.random.default_rng(123)
    n = 80
    age_col = "Age (5-year range, e.g., 35(31-35), 40(36-40), 45(41-45) etc.)"
    sb_df = pd.DataFrame(
        {
            age_col: rng.choice([45, 55, 65, 75], size=n),
            "Size.mm": rng.uniform(8.0, 45.0, size=n),
            "LN": rng.choice([0, 1], size=n, p=[0.6, 0.4]),
            "LN.spec": rng.choice(["N0", "1to3", "4toX", "SubMicroMet"], size=n),
            "NHG": rng.choice([1, 2, 3], size=n),
        },
        index=[f"SB_{i}" for i in range(n)],
    )
    sb_clin_cov = pd.DataFrame(
        {
            "AGE": pd.to_numeric(sb_df.get(age_col), errors="coerce"),
            "TUMOR_SIZE_CM": pd.to_numeric(sb_df.get("Size.mm"), errors="coerce") / 10.0,
            "AJCC_N": _parse_scanb_ajcc_n(sb_df),
            "GRADE": pd.to_numeric(sb_df.get("NHG"), errors="coerce"),
        },
        index=sb_df.index,
    )
    assert int(sb_clin_cov["AJCC_N"].notna().sum()) == n
    cox_res = multivariable_meta_pcna_cox_check(
        times=rng.uniform(0.5, 9.0, size=n),
        events=rng.choice([0, 1], size=n, p=[0.65, 0.35]),
        pred_score=rng.uniform(0.05, 0.55, size=n),
        meta_pcna_score=rng.normal(0.0, 0.2, size=n),
        clinical_covariates=sb_clin_cov,
        cause_of_interest=1,
    )
    assert cox_res.n_samples == n
    assert cox_res.n_events >= 2
    assert np.isfinite(cox_res.hr) and np.isfinite(cox_res.p_value)


def test_controls_e32_log2_harmonization_and_pam50_train_fit(tmp_path: Path):
    from src.baselines.comparators import ONCOTYPE_ALL_GENES, PAM50_GENES, Oncotype21Proxy
    from src.eval.controls_and_biology import load_meta_pcna_genes

    rng = np.random.default_rng(2026)

    # 1) Direct unit check on _is_unlogged_linear_expression & _harmonize_expr_log2
    log2_base = pd.DataFrame(
        rng.uniform(2.0, 13.0, size=(24, 40)),
        index=[f"S{i}" for i in range(24)],
        columns=[f"G{j}" for j in range(40)],
    )
    linear_expr = pd.DataFrame(
        np.power(2.0, log2_base.to_numpy()) - 1.0,
        index=log2_base.index,
        columns=log2_base.columns,
    )
    # Inject one slightly negative value to check clip(x, 0) safety
    linear_expr.iloc[0, 0] = -0.25

    assert _is_unlogged_linear_expression(linear_expr) is True
    assert _is_unlogged_linear_expression(log2_base) is False

    harm = _harmonize_expr_log2(linear_expr)
    assert _is_unlogged_linear_expression(harm) is False
    assert np.all(np.isfinite(harm.to_numpy()))
    assert float(harm.iloc[0, 0]) == 0.0
    assert np.allclose(harm.to_numpy()[1:], log2_base.to_numpy()[1:], atol=1e-10)
    # Idempotent on already-log2 matrices
    harm_twice = _harmonize_expr_log2(harm)
    assert np.array_equal(harm_twice.to_numpy(), harm.to_numpy())
    log2_unchanged = _harmonize_expr_log2(log2_base)
    assert np.array_equal(log2_unchanged.to_numpy(), log2_base.to_numpy())

    # 2) End-to-end 6D-controls-e32 check with mixed linear (SCAN-B, GSE2034) + log2 (GSE7390)
    vocab = EntityVocabulary.from_files()
    tokenizer = SingleSampleTokenizer(vocab=vocab)
    suite = build_synthetic_smoke_suite(vocab, seed=91)
    arch = CaMP1ArchConfig.compact_smoke()
    out_dir = tmp_path / "out_harm"
    ckpt_dir = tmp_path / "ckpt_harm"

    r6a = run_stage_6a_ssl(
        ShardConfig(
            shard_id="6a-harm",
            stage="6A",
            seed=91,
            epochs=1,
            batch_size=16,
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["core_samples"][:20],
        tokenizer=tokenizer,
        arch_config=arch,
        sample_lineages=suite["core_lineages"][:20],
    )
    r6b = run_stage_6b_core(
        ShardConfig(
            shard_id="6b-harm",
            stage="6B-core",
            seed=91,
            epochs=1,
            batch_size=16,
            init_checkpoint=r6a["model_path"],
            checkpoint_dir=str(ckpt_dir),
            output_dir=str(out_dir),
            device="cpu",
            use_amp_bf16=False,
            synthetic_smoke=True,
        ),
        samples=suite["core_samples"][:20],
        tokenizer=tokenizer,
        times=suite["core_times"][:20],
        events=suite["core_events"][:20],
        head_indicators=suite["core_heads"][:20],
        is_train_mask=suite["core_train_mask"][:20],
        treat_groups=suite["core_treat_groups"][:20],
        arch_config=arch,
    )

    pcna_genes = load_meta_pcna_genes()
    gene_pool = sorted(
        set(pcna_genes[:35])
        | set(PAM50_GENES)
        | set(ONCOTYPE_ALL_GENES)
        | set(vocab.pathway_genes[0][:20])
        | set(vocab.pathway_genes[1][:20])
    )
    n_sb, n_g2, n_g7 = 28, 22, 18
    sb_log2 = pd.DataFrame(
        rng.uniform(4.0, 11.5, size=(n_sb, len(gene_pool))),
        index=[f"SB_{i}" for i in range(n_sb)],
        columns=gene_pool,
    )
    g2_log2 = pd.DataFrame(
        rng.uniform(4.5, 11.0, size=(n_g2, len(gene_pool))),
        index=[f"G2_{i}" for i in range(n_g2)],
        columns=gene_pool,
    )
    g7_log2 = pd.DataFrame(
        rng.uniform(4.5, 11.0, size=(n_g7, len(gene_pool))),
        index=[f"G7_{i}" for i in range(n_g7)],
        columns=gene_pool,
    )
    # Convert SCAN-B and GSE2034 to unlogged linear scale (FPKM / MAS5); keep GSE7390 in log2
    sb_linear = pd.DataFrame(np.power(2.0, sb_log2.to_numpy()) - 1.0, index=sb_log2.index, columns=gene_pool)
    g2_linear = pd.DataFrame(np.power(2.0, g2_log2.to_numpy()) - 1.0, index=g2_log2.index, columns=gene_pool)

    # Confirm raw linear GSE2034 WOULD severely clip Oncotype21 without harmonization
    spec_path = Path(__file__).resolve().parents[1] / "tests/fixtures/r_genefu_golden.json"
    onc_raw_linear = Oncotype21Proxy(input_mode="canonical_log2", spec=spec_path).predict_risk(g2_linear)
    onc_expected_log2 = Oncotype21Proxy(input_mode="canonical_log2", spec=spec_path).predict_risk(g2_log2)
    assert int(np.sum((onc_raw_linear == 0.0) | (onc_raw_linear == 1.0))) >= n_g2 - 1

    sb_toks = [
        tokenizer.tokenize_sample(
            SampleInput(sample_id=sid, cohort_name="SCANB.9206", rna=sb_linear.loc[sid], clinical_dict={"CANCER_TYPE": 0}, lineage_id=0),
            training=False,
        )
        for sid in sb_linear.index[:6]
    ]
    g2_toks = [
        tokenizer.tokenize_sample(
            SampleInput(sample_id=sid, cohort_name="GSE2034", rna=g2_linear.loc[sid], clinical_dict={"CANCER_TYPE": 0}, lineage_id=0),
            training=False,
        )
        for sid in g2_linear.index[:6]
    ]
    g7_toks = [
        tokenizer.tokenize_sample(
            SampleInput(sample_id=sid, cohort_name="GSE7390", rna=g7_log2.loc[sid], clinical_dict={"CANCER_TYPE": 0}, lineage_id=0),
            training=False,
        )
        for sid in g7_log2.index[:6]
    ]

    res = run_stage_6d_controls_e32(
        ShardConfig(
            shard_id="6D-controls-e32",
            stage="6D-controls-e32",
            seed=91,
            batch_size=8,
            output_dir=str(out_dir),
            checkpoint_dir=str(ckpt_dir),
            device="cpu",
            use_amp_bf16=False,
        ),
        core_checkpoint=r6b["model_path"],
        vocab=vocab,
        tokenizer=tokenizer,
        meta_pcna_genes=pcna_genes,
        e32_data={
            "train_expr_for_resid": sb_linear.iloc[6:],
            "train_pcna_for_resid": rng.normal(0.0, 0.1, size=n_sb - 6),
            "rna_cohorts": {
                "SCANB_fold0": {
                    "tokens": sb_toks,
                    "expr_df": sb_linear.iloc[:6],
                    "pcna_scores": rng.normal(0.0, 0.1, size=6),
                    "lineage_id": 0,
                    "head": 1,
                    "tau": 5.0,
                    "cancer_group": "breast",
                },
                "GSE2034": {
                    "tokens": g2_toks,
                    "expr_df": g2_linear.iloc[:6],
                    "pcna_scores": rng.normal(0.0, 0.1, size=6),
                    "lineage_id": 0,
                    "head": 1,
                    "tau": 5.0,
                    "cancer_group": "breast",
                },
                "GSE7390": {
                    "tokens": g7_toks,
                    "expr_df": g7_log2.iloc[:6],
                    "pcna_scores": rng.normal(0.0, 0.1, size=6),
                    "lineage_id": 0,
                    "head": 1,
                    "tau": 5.0,
                    "cancer_group": "breast",
                },
            },
            "pathway_indices": [0, 1, 12, 13, 17, 43, 50],
        },
        genefu_breast_cohorts={
            "GSE2034": {
                "expr_df": g2_linear,
                "times": rng.uniform(1.0, 8.0, size=n_g2),
                "events": np.array([1 if i % 3 == 0 else 0 for i in range(n_g2)], dtype=np.int64),
                "tau": 5.0,
            },
            "GSE7390": {
                "expr_df": g7_log2,
                "times": rng.uniform(1.0, 8.0, size=n_g7),
                "events": np.array([1 if i % 3 == 0 else 0 for i in range(n_g7)], dtype=np.int64),
                "tau": 5.0,
            },
        },
        genefu_reference_expr=sb_linear.iloc[6:],
        arch_config=arch,
    )

    assert res["status"] == "completed"
    summ = res["summary"]
    e32_h = summ["e3_2_dual_proliferation_ablation"]["expr_scale_harmonized_to_log2"]
    assert e32_h["train_resid_ref"] is True
    assert e32_h["SCANB_fold0"] is True
    assert e32_h["GSE2034"] is True
    assert e32_h["GSE7390"] is False

    gf = summ["w_v3_4_genefu_breast_proxies"]
    assert gf["GSE2034"]["input_was_linear_log2_harmonized"] is True
    assert gf["GSE7390"]["input_was_linear_log2_harmonized"] is False
    assert gf["GSE2034"]["pam50_quantile_fit"] == "train_reference_fit"
    assert gf["GSE7390"]["pam50_quantile_fit"] == "train_reference_fit"

    # Verify GSE2034 Oncotype21 scores match log2-harmonized scores (zero linear clipping distortion)
    gf_df = pd.read_parquet(out_dir / "6D-controls-e32_genefu_breast.parquet")
    got_onc = (
        gf_df[(gf_df["cohort"] == "GSE2034") & (gf_df["proxy"] == "Oncotype21_canonical")]
        .set_index("sample_id")
        .loc[g2_log2.index, "risk_score"]
        .to_numpy(dtype=np.float64)
    )
    assert np.allclose(got_onc, onc_expected_log2, atol=1e-10)
    assert gf["GSE2034"]["Oncotype21_canonical"]["n_clipped_0"] + gf["GSE2034"]["Oncotype21_canonical"]["n_clipped_1"] < n_g2 // 2
