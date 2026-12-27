"""Fast, low-RAM Stage 5 unit test suite for S5.1 (data/manifest) & S5.2 (N=1 tokens).

Designed to run in <15s on CPU within <3.85 GiB local WSL RAM, exercising both
sealed real Stage 4 artifacts and synthetic invariant checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.contracts import (
    BANNED_CPTAC_PDC_STUDIES,
    BANNED_ENCODER_COVARIATES,
    CANCER_TYPE_ENTITY_ID,
    CLINICAL_ENTITY_OFFSET,
    DNA_CHANNEL_DIM,
    DRIVER_ENTITY_OFFSET,
    GLOBAL_ENTITY_OFFSET,
    HeadName,
    Modality,
    N_CLINICAL_ENTITIES,
    N_DRIVER_ENTITIES,
    N_GLOBAL_ENTITIES,
    N_MODALITIES,
    N_PADDED_ENTITIES,
    N_PATHWAY_ENTITIES,
    N_TOTAL_ENTITIES,
    N_TROPISM_TARGETS,
    PATHWAY_BOTTLENECK_K,
    PATHWAY_ENTITY_OFFSET,
    QUARANTINED_CPTAC2_CASES,
    STRICT_INDUCTIVE_EXTERNAL_COHORTS,
    SplitRole,
    TRACK1_CORE_SSL_COHORTS,
    TokenBatch,
)
from src.data.ingest_and_manifest import (
    ManifestLoader,
    assert_no_banned_covariates,
    assert_ssl_boundary,
    check_cptac_tcga_maf_jaccard,
    filter_tcga_liu_table3,
    get_cohort_role,
    get_msk_panel_gene_mask,
    is_quarantined_cptac_id,
    load_cptac_cohort,
    load_gse7390_cohort,
    load_gse2034_cohort,
    load_gse25066_cohort,
    load_gygi_proteomics_subset,
    load_metabric_cohort,
    load_metmap_depmap_cohort,
    load_moffitt_crc_deduplicated,
    load_msk_met_cohort,
    load_nonbreast_geo_cohort,
    load_scanb_cohort,
    load_scanb_expression_chunked,
    load_tcga_cohort,
    normalize_cptac_case_id,
    validate_zero_leakage_splits,
    verify_manifest_integrity,
)
from src.features.single_sample_tokens import (
    EntityVocabulary,
    SampleInput,
    SingleSampleTokenizer,
    collate_token_batches,
    compute_pathway_subfactors,
    compute_rank_gauss_single_sample,
    compute_single_sample_singscore,
    encode_dna_single_sample,
    encode_phospho_single_sample,
    encode_proteomics_single_sample,
    encode_rna_single_sample,
)


@pytest.fixture(scope="module")
def vocab() -> EntityVocabulary:
    return EntityVocabulary.from_files()


@pytest.fixture(scope="module")
def tokenizer(vocab: EntityVocabulary) -> SingleSampleTokenizer:
    return SingleSampleTokenizer(vocab=vocab)


# ===========================================================================
# S5.1: Manifest, Split Integrity & Zero-Leakage Boundary Tests
# ===========================================================================
def test_manifest_integrity_and_roles() -> None:
    report = verify_manifest_integrity(check_split_hashes=True)
    assert report["status"] == "verified"
    assert report["schema_version"] == "camp1_dataset_manifest_v1"
    assert "604" in report["quarantined_cptac2_cases"]
    assert report["gse46691_deferred"] is True

    loader = ManifestLoader()
    assert loader.get_role("SCANB.9206") == SplitRole.TRANSDUCTIVE_SSL_OOF
    assert loader.get_role("TCGA") == SplitRole.TRANSDUCTIVE_SSL_OOF
    assert loader.get_role("METABRIC") == SplitRole.TRANSDUCTIVE_SSL_OOF
    assert loader.get_role("CPTAC-2") == SplitRole.SSL_ONLY_PERMISSIVE
    assert loader.get_role("MSK-MET") == SplitRole.HEAD3_ISOLATED
    for ext in STRICT_INDUCTIVE_EXTERNAL_COHORTS:
        assert get_cohort_role(ext) == SplitRole.STRICT_INDUCTIVE_EXTERNAL


def test_ssl_boundary_and_zero_leakage_splits() -> None:
    # Permissive Track 1 SSL cohorts pass cleanly
    assert_ssl_boundary(TRACK1_CORE_SSL_COHORTS)

    # Every strict external cohort & MSK-MET MUST raise ValueError if placed in SSL
    for forbidden in list(STRICT_INDUCTIVE_EXTERNAL_COHORTS) + ["MSK-MET", "CPTAC-3:LUAD"]:
        with pytest.raises(ValueError, match="SSL zero-leakage boundary violation"):
            assert_ssl_boundary(["SCANB.9206", forbidden])

    # Strict-LOCO check: Breast Cancer held-out forbids SCANB/METABRIC/BRCA in SSL
    with pytest.raises(ValueError, match="Strict-LOCO SSL leakage"):
        assert_ssl_boundary(["SCANB.9206", "TCGA"], held_out_loco_lineage="Breast Cancer")
    with pytest.raises(ValueError, match="Strict-LOCO SSL leakage"):
        assert_ssl_boundary(
            ["TCGA", "CPTAC-2"],
            held_out_loco_lineage="Non-Small Cell Lung Cancer",
            sample_lineages=["BRCA", "LUAD"],
        )

    # Full zero-leakage split validator passes on sealed splits
    val = validate_zero_leakage_splits()
    assert val["status"] == "passed"
    assert all(val["fold_disjoint_verified"].values())
    assert all(v == 0 for v in val["cross_cohort_overlaps"].values())

    # Strict-LOCO split validation for Breast Cancer auto-excludes SCANB & METABRIC
    val_loco = validate_zero_leakage_splits(held_out_loco_lineage="Breast Cancer")
    assert "SCANB.9206" not in val_loco["ssl_cohorts_validated"]
    assert "METABRIC" not in val_loco["ssl_cohorts_validated"]


def test_banned_covariates_rejected() -> None:
    assert_no_banned_covariates(["AGE", "SEX", "AJCC_STAGE", "ER_STATUS"])
    for banned in BANNED_ENCODER_COVARIATES:
        with pytest.raises(ValueError, match="Banned encoder covariate"):
            assert_no_banned_covariates(["AGE", banned])
        with pytest.raises(ValueError, match="Banned encoder covariate"):
            assert_no_banned_covariates([banned.upper()])


# ===========================================================================
# S5.1: Real Multi-Tier Cohort Hygiene & Count Verification Tests
# ===========================================================================
def test_real_scanb_treatgroup_none_and_chunked_rna() -> None:
    # Real SCAN-B Mendeley v4 2023-01-13 Excel (mandatory keep_default_na=False)
    cohort = load_scanb_cohort(drfi_only=False, load_omics=False)
    assert cohort.role == SplitRole.TRANSDUCTIVE_SSL_OOF
    assert cohort.head == HeadName.HEAD1_DMFS
    assert cohort.metadata["n_followup_unique_primary"] == 6660
    assert cohort.metadata["n_treatgroup_none_followup"] == 700
    assert cohort.metadata["n_drfi_valid"] == 5034
    assert cohort.metadata["n_treatgroup_none_drfi"] == 524
    assert cohort.metadata["n_drfi_dm_events"] == 379
    assert cohort.metadata["n_drfi_competing_deaths"] == 574

    # Bounded chunked gene-matrix loader on 2 samples, 50 genes (low RAM, <1s)
    two_assays = cohort.clinical["GEX.assay"].dropna().head(2).tolist()
    rna_sub = load_scanb_expression_chunked(sample_ids=two_assays, max_genes=50, map_to_hgnc=True)
    assert rna_sub.shape[1] == 2
    assert 1 <= rna_sub.shape[0] <= 50


def test_real_tier1_geo_gse2034_gse7390_gse25066() -> None:
    # GSE2034 + breastCancerVDX drops exact 58 GSE5327 samples
    g2034 = load_gse2034_cohort(load_omics=False)
    assert g2034.role == SplitRole.STRICT_INDUCTIVE_EXTERNAL
    assert len(g2034.clinical) == 286
    assert g2034.metadata["excluded_gse5327_rows"] == 58
    assert g2034.metadata["dmfs_events"] == 107

    # GSE7390 fixes README e.os==1 death & size in cm
    g7390 = load_gse7390_cohort(load_omics=False)
    assert len(g7390.clinical) == 198
    assert g7390.metadata["all_node_zero"] is True
    assert g7390.metadata["pure_dm_events"] == 51
    assert g7390.metadata["competing_deaths"] == 11
    assert g7390.metadata["readme_eos_fixed_mean_tos_dead_lt_alive"] is True
    assert g7390.metadata["size_unit"] == "cm"

    # GSE25066 uses drfs_even_time_years, HARD-BANS pathologic_response_pcr_rd, endpoint DRFS_F1_PLUS_F2
    g25066 = load_gse25066_cohort(load_omics=False)
    assert len(g25066.clinical) == 508
    assert g25066.endpoint == "DRFS_F1_PLUS_F2"
    assert "pathologic_response_pcr_rd" not in g25066.clinical.columns
    assert "pathologic_response_pcr_rd" in g25066.metadata["dropped_banned_columns"]
    assert g25066.clinical["time_years"].notna().sum() == 508

    with pytest.raises(ValueError, match="Banned encoder covariate"):
        load_gse25066_cohort(requested_feature_cols=["age", "pathologic_response_pcr_rd"])


def test_real_metabric_and_tcga_helpers() -> None:
    met = load_metabric_cohort()
    assert met.head == HeadName.HEAD2_RFS_PFI
    assert len(met.clinical) == 2371
    assert (met.clinical["time_years"] > 0).all()

    tcga = load_tcga_cohort(endpoint="PFI", m0_only=True, load_omics=False)
    assert tcga.role == SplitRole.TRANSDUCTIVE_SSL_OOF
    assert tcga.head == HeadName.HEAD2_RFS_PFI
    assert len(tcga.clinical) == 8351
    assert not tcga.clinical["type"].isin(["LAML", "PCPG"]).any()
    assert (tcga.clinical["Redaction"].fillna("") != "Redacted").all()

    # Liu Table 3 DFI & DSS exclusion helpers
    dfi_sub = filter_tcga_liu_table3(tcga.clinical, endpoint="DFI")
    assert not dfi_sub["type"].isin(["DLBC", "GBM", "OV", "SKCM", "TGCT", "THYM", "UVM"]).any()
    dss_sub = filter_tcga_liu_table3(tcga.clinical, endpoint="DSS")
    assert not dss_sub["type"].isin(["PRAD", "TGCT", "THCA", "THYM"]).any()


def test_real_tier2_nonbreast_geo_and_gse46691_disposition() -> None:
    g46 = load_nonbreast_geo_cohort("GSE46691", load_omics=False)
    assert g46.role == SplitRole.STRICT_INDUCTIVE_EXTERNAL
    assert len(g46.clinical) == 545
    assert g46.metadata["expr_deferred"] is True
    assert g46.metadata["expr_shape"] == (0, 545)

    with pytest.raises(ValueError, match="deferred pending"):
        load_nonbreast_geo_cohort("GSE46691", load_omics=True)

    g116 = load_nonbreast_geo_cohort("GSE116918", load_omics=False)
    assert len(g116.clinical) == 248
    assert g116.head == HeadName.HEAD1_DMFS

    moffitt = load_moffitt_crc_deduplicated(load_omics=False)
    assert moffitt.role == SplitRole.STRICT_INDUCTIVE_EXTERNAL
    assert moffitt.metadata["n_gse14333"] == 290
    assert moffitt.metadata["n_gse17536_kept"] == 177


def test_real_msk_met_counts_and_panel_masks() -> None:
    msk = load_msk_met_cohort(subset="primary", load_omics=False)
    assert msk.role == SplitRole.HEAD3_ISOLATED
    assert msk.head == HeadName.HEAD3_TROPISM
    counts = msk.metadata["counts"]
    assert counts["primary_only"] == 15632
    assert counts["marginal_clean"] == 13085
    assert counts["conditional_named"] == 9580
    assert counts["anomalous_false_excluded"] == 386
    assert counts["unspecified_only_excluded"] == 2161
    assert counts["post_surgery_metachronous"] > 2000
    assert counts["post_sequencing_metachronous"] > 1000
    assert counts["msi_instable_primary"] > 0
    assert "FGA" in msk.clinical.columns
    assert "FRACTION_GENOME_ALTERED" not in msk.clinical.columns

    msk_marg = load_msk_met_cohort(subset="marginal", load_omics=False)
    assert len(msk_marg.clinical) == 13085
    msk_cond = load_msk_met_cohort(subset="conditional", load_omics=False)
    assert len(msk_cond.clinical) == 9580

    # Exact IMPACT341 / 410 / 468 panel coverage masks
    panels = msk.assay_masks["panel_gene_sets"]
    assert len(panels["IMPACT341"]) == 341
    assert len(panels["IMPACT410"]) == 410
    assert len(panels["IMPACT468"]) == 469
    gene_only_468 = sorted(set(panels["IMPACT468"]) - set(panels["IMPACT341"]))[0]
    mask_341 = get_msk_panel_gene_mask("IMPACT341", ["TP53", gene_only_468], panels=panels)
    mask_468 = get_msk_panel_gene_mask("IMPACT468", ["TP53", gene_only_468], panels=panels)
    assert mask_341.tolist() == [True, False]
    assert mask_468.tolist() == [True, True]


def test_real_cptac_quarantine_604_pdc_blocklist_and_jaccard() -> None:
    # Unit-test quarantine matcher across all known aliases + leading-X + TCGA
    for bad_id in list(QUARANTINED_CPTAC2_CASES) + ["X604", "X604_T", "TCGA-A2-A0CM", "PDC000111"]:
        assert is_quarantined_cptac_id(bad_id), f"Failed to quarantine {bad_id}"
    assert normalize_cptac_case_id("X01BR001") == "01BR001"
    assert not is_quarantined_cptac_id("01BR001")

    # Blocklisted PDC studies raise ValueError
    for pdc in BANNED_CPTAC_PDC_STUDIES:
        with pytest.raises(ValueError, match="Blocklisted retrospective CPTAC-TCGA PDC study"):
            load_cptac_cohort("BRCA", pdc_study_id=pdc)

    # Real CPTAC-2 BRCA MUST hard-exclude case 604 (confirmed present in raw BRCA_survival.txt)
    brca = load_cptac_cohort("BRCA", load_omics=False)
    assert brca.role == SplitRole.SSL_ONLY_PERMISSIVE
    assert "604" in brca.metadata["quarantined_cases_dropped"]
    assert not any(is_quarantined_cptac_id(cid) for cid in brca.clinical["case_id"])
    assert "604" not in set(brca.clinical["case_id"])

    # Real CPTAC-3 (7 locked external cohorts)
    c3 = load_cptac_cohort("cptac3", load_omics=False)
    assert c3.role == SplitRole.STRICT_INDUCTIVE_EXTERNAL
    assert len(c3.metadata["cancers"]) == 7
    assert c3.metadata["n_valid_pfs"] == 673
    assert c3.metadata["n_pfs_events"] == 199
    assert c3.metadata["n_competing_deaths"] == 115

    # Genome-build-invariant CPTAC<->TCGA MAF Jaccard >= 0.15 checker
    shared_vars = {f"GENE{i}:p.R{i}H:Missense_Mutation" for i in range(10)}
    cp_extra = {f"CP{i}:p.A{i}T:Missense_Mutation" for i in range(10)}
    tc_extra = {f"TC{i}:p.G{i}V:Missense_Mutation" for i in range(10)}
    # Jaccard = 10 / (20 + 20 - 10) = 0.3333 >= 0.15
    hits = check_cptac_tcga_maf_jaccard(
        {"604_T": shared_vars | cp_extra, "01BR001": {f"U{i}:p.X{i}Y:Silent" for i in range(12)}},
        {"TCGA-A2-A0CM": shared_vars | tc_extra},
        threshold=0.15,
        min_variants=10,
    )
    assert len(hits) == 1
    assert hits[0]["cptac_id"] == "604_T"
    assert hits[0]["tcga_id"] == "TCGA-A2-A0CM"
    assert hits[0]["is_known_quarantined_case"] is True
    assert hits[0]["jaccard"] > 0.30


def test_real_metmap_depmap_and_gygi() -> None:
    mm = load_metmap_depmap_cohort(stratum="all", load_omics=False)
    assert mm.role == SplitRole.STRICT_INDUCTIVE_EXTERNAL
    assert mm.head == HeadName.HEAD4_METMAP_ZEROSHOT
    c = mm.metadata["counts"]
    assert c["n_all_lines"] == 488
    assert c["n_jin_primary_origin"] == 300
    assert c["n_jin_pure_primary"] == 264
    assert c["n_gygi_overlap"] == 251

    mm_prim = load_metmap_depmap_cohort(stratum="primary_origin", load_omics=False)
    assert len(mm_prim.clinical) == 300
    mm_pure = load_metmap_depmap_cohort(stratum="pure_primary", load_omics=False)
    assert len(mm_pure.clinical) == 264

    # Gygi quote stripping & replicate collapse on 2 lines, 20 proteins
    two_lines = mm.clinical.loc[mm.clinical["has_gygi_proteomics"], "CCLE_name"].head(2).tolist()
    gygi = load_gygi_proteomics_subset(ccle_names=two_lines, max_proteins=20)
    assert gygi.shape[1] == 2
    assert all('"' not in col for col in gygi.columns)


# ===========================================================================
# S5.2: Canonical 877-Entity Vocabulary & Strictly N=1 Tokenization Tests
# ===========================================================================
def test_canonical_877_vocabulary_layout(vocab: EntityVocabulary) -> None:
    assert vocab.n_total == N_TOTAL_ENTITIES == 877
    assert vocab.n_padded == N_PADDED_ENTITIES == 896
    assert len(vocab.pathway_names) == N_PATHWAY_ENTITIES == 350
    assert len(vocab.driver_genes) == N_DRIVER_ENTITIES == 505
    assert len(vocab.global_names) == N_GLOBAL_ENTITIES == 12
    assert len(vocab.clinical_names) == N_CLINICAL_ENTITIES == 10

    # IMPACT341 core occupies the FIRST 341 driver slots [350 .. 690]
    first_341 = set(vocab.driver_genes[:341])
    assert first_341 == vocab.impact341_genes
    assert vocab.clinical_to_id["CANCER_TYPE"] == CANCER_TYPE_ENTITY_ID == 867
    assert vocab.pathway_to_id[vocab.pathway_names[0]] == PATHWAY_ENTITY_OFFSET
    assert vocab.driver_to_id[vocab.driver_genes[0]] == DRIVER_ENTITY_OFFSET
    assert vocab.global_to_id[vocab.global_names[0]] == GLOBAL_ENTITY_OFFSET
    assert vocab.clinical_to_id[vocab.clinical_names[0]] == CLINICAL_ENTITY_OFFSET


def test_singscore_bounds_and_rank_gauss_primitives() -> None:
    genes = {f"G{i}": float(i) for i in range(1, 101)}
    ranks, u, z = compute_rank_gauss_single_sample(genes)
    assert len(ranks) == 100
    assert abs(sum(z.values())) < 1e-9  # Symmetric Rank-Gauss around 0

    # Top-10 pathway -> exact +0.5; Bottom-10 pathway -> exact -0.5
    top10 = [f"G{i}" for i in range(91, 101)]
    bot10 = [f"G{i}" for i in range(1, 11)]
    ss_top, m_top = compute_single_sample_singscore(ranks, 100, top10)
    ss_bot, m_bot = compute_single_sample_singscore(ranks, 100, bot10)
    assert m_top == 10 and abs(ss_top - 0.5) < 1e-9
    assert m_bot == 10 and abs(ss_bot - (-0.5)) < 1e-9

    # Coverage renormalization sqrt(|G_p| / |G_p_obs|) check
    p_genes = [f"G{i}" for i in range(1, 17)]  # 16 genes -> 2 per bucket
    z_full = {g: 1.0 for g in p_genes}
    sub_full, n_full, cov_full = compute_pathway_subfactors(z_full, p_genes, k=8)
    assert n_full == 16 and cov_full == 1.0
    assert np.allclose(sub_full, np.ones(8, dtype=np.float32))

    # Drop half the genes (1 per bucket 0..7): raw mean halves, renorm multiplies by sqrt(2) -> 1/sqrt(2)
    z_half = {p_genes[i]: 1.0 for i in range(8)}
    sub_half, n_half, cov_half = compute_pathway_subfactors(z_half, p_genes, k=8)
    assert n_half == 8 and cov_half == 0.5
    assert np.allclose(sub_half, np.full(8, 1.0 / np.sqrt(2.0), dtype=np.float32), atol=1e-6)


def test_strict_n1_invariance_exact_zero_delta(
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
) -> None:
    """Changing other samples in a cohort MUST change target sample's tokens by 0.0 exact."""
    p0_genes = list(vocab.pathway_genes[0])
    rng = np.random.default_rng(123)
    target_rna = {g: float(rng.uniform(0.5, 12.0)) for g in p0_genes}
    target_rna.update({"TP53": 9.2, "KRAS": 7.5, "PIK3CA": 4.1, "ERBB2": 11.4})
    target_prot = {g: float(rng.normal(22.0, 2.0)) for g in p0_genes[:20]}
    target_phospho = {f"{g}:S10": float(rng.normal(20.0, 2.5)) for g in p0_genes[:10]}
    target_phospho[f"{p0_genes[0]}:S20"] = 28.0

    target = SampleInput(
        sample_id="TARGET_1",
        cohort_name="GSE2034",
        rna=target_rna,
        proteomics=target_prot,
        phospho=target_phospho,
        dna_mutations=[{"Hugo_Symbol": "TP53", "Variant_Classification": "Nonsense_Mutation"}],
        dna_cna={"ERBB2": 2.0, "TP53": -1.0},
        dna_assayed_genes=vocab.impact341_genes,
        globals_dict={"FGA_CIN": 0.42, "LOG1P_TMB": 1.8},
        clinical_dict={"AGE": 62.0, "CANCER_TYPE": 3},
        lineage_id=3,
    )

    # Tokenize target alone
    tok_alone = tokenizer.tokenize_sample(target, training=False)

    # Tokenize target inside a batch with wildly shifted/extreme distractor samples
    extreme_rna = {g: float(1e6 * (i + 1)) for i, g in enumerate(p0_genes)}
    distractor = SampleInput(
        sample_id="DISTRACTOR_EXTREME",
        cohort_name="GSE2034",
        rna=extreme_rna,
        proteomics={g: -999.0 for g in p0_genes[:20]},
        phospho={f"{g}:S10": 1e5 for g in p0_genes[:10]},
        dna_assayed_genes=vocab.impact468_genes,
        globals_dict={"FGA_CIN": 0.99},
        clinical_dict={"AGE": 99.0, "CANCER_TYPE": 12},
        lineage_id=12,
    )
    tok_with_cohort = tokenizer.tokenize_sample(target, training=False)
    batch_alone = collate_token_batches([tok_alone])
    batch_paired = collate_token_batches([tok_with_cohort, tokenizer.tokenize_sample(distractor)])

    n_obs = len(tok_alone.entity_ids)
    assert torch.equal(batch_alone.entity_ids[0, :n_obs], batch_paired.entity_ids[0, :n_obs])
    assert torch.equal(batch_alone.modality_mask[0, :n_obs], batch_paired.modality_mask[0, :n_obs])
    for attr in (
        "rna_pathway_subfactors",
        "rna_scalar",
        "prot_pathway_subfactors",
        "prot_scalar",
        "phospho_scalar",
        "dna_features",
        "global_scalar",
        "clinical_scalar",
    ):
        a = getattr(batch_alone, attr)[0, :n_obs]
        b = getattr(batch_paired, attr)[0, :n_obs]
        max_diff = float((a - b).abs().max().item())
        assert max_diff == 0.0, f"N=1 invariance violated for {attr}: max_diff={max_diff}"


def test_zero_missing_tokens_and_coverage_thresholds(
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
) -> None:
    """Unobserved entities MUST be strictly absent from `entity_ids` (ZERO [MISSING] tokens)."""
    p0_genes = list(vocab.pathway_genes[0])
    # Provide <50% coverage for pathway 0 in RNA (only 3 genes) -> pathway 0 MUST NOT be emitted in RNA
    rna_low_cov = {g: float(i + 1) for i, g in enumerate(p0_genes[:3])}
    # Provide only 2 proteins in pathway 0 -> <3 threshold -> pathway 0 MUST NOT be emitted in Prot
    prot_two = {p0_genes[0]: 21.0, p0_genes[1]: 23.0}
    # Provide 3 proteins in pathway 1 -> >=3 threshold -> pathway 1 MUST be emitted in Prot
    p1_genes = list(vocab.pathway_genes[1])
    prot_three = {p1_genes[0]: 20.0, p1_genes[1]: 22.0, p1_genes[2]: 25.0}

    sample = SampleInput(
        sample_id="SPARSE_1",
        rna=rna_low_cov,
        proteomics={**prot_two, **prot_three},
        clinical_dict={"AGE": 55.0},
    )
    tok = tokenizer.tokenize_sample(sample, training=False)
    eids = set(tok.entity_ids.tolist())

    # Pathway 0 has <50% RNA and <3 prot -> strictly absent from entity_ids!
    assert PATHWAY_ENTITY_OFFSET + 0 not in eids
    # Pathway 1 has 3 prot -> strictly present with PROTEOMICS flag True and RNA flag False!
    p1_eid = PATHWAY_ENTITY_OFFSET + 1
    assert p1_eid in eids
    p1_pos = int(np.where(tok.entity_ids == p1_eid)[0][0])
    assert bool(tok.modality_mask[p1_pos, int(Modality.PROTEOMICS)]) is True
    assert bool(tok.modality_mask[p1_pos, int(Modality.RNA)]) is False

    # Every emitted entity MUST have at least one observed modality (ZERO [MISSING] sentinels)
    assert bool(tok.modality_mask.any(axis=1).all())

    # Collate with a shorter sample to verify padding masks out pad positions cleanly
    tiny = tokenizer.tokenize_sample(SampleInput(sample_id="TINY", clinical_dict={"AGE": 40.0}))
    batch = collate_token_batches([tok, tiny], pad_to_multiple=8)
    assert isinstance(batch, TokenBatch)
    assert batch.entity_ids.shape[1] % 8 == 0
    # Active positions have >=1 modality; padded positions have 0 modalities
    active_any_mod = batch.modality_mask[batch.attn_mask].any(dim=-1)
    assert bool(active_any_mod.all())
    pad_any_mod = batch.modality_mask[~batch.attn_mask].any(dim=-1)
    assert not bool(pad_any_mod.any())


def test_signed_magnitude_phospho_polarity_and_dispersion(vocab: EntityVocabulary) -> None:
    """W-V1-1: per-protein max-abs signed site score preserves +/- polarity & dispersion."""
    p0_genes = list(vocab.pathway_genes[0])
    # Neutral background sites around 0.0 so median is ~0.0
    bg = {f"BG{i}:S1": float((-1) ** i * 0.1) for i in range(10)}
    sites = {
        **bg,
        # Dominant positive activation (+5.0) with weaker inhibitory site (-1.0) -> positive + dispersion > 0
        "TP53:S15": 5.0,
        "TP53:S392": -1.0,
        # Dominant negative inhibition (-5.0) with weaker positive site (+1.0) -> negative + dispersion > 0
        "AKT1:S473": -5.0,
        "AKT1:T308": 1.0,
        # Single-site protein -> dispersion == 0.0 exact
        "EGFR:Y1068": 3.5,
        # 3 activated proteins in pathway 0 -> positive pathway score
        f"{p0_genes[0]}:S10": 4.0,
        f"{p0_genes[1]}:S20": 4.5,
        f"{p0_genes[2]}:S30": 3.8,
    }
    enc = encode_phospho_single_sample(sites, vocab, min_pathway_proteins=3)

    tp53_s, tp53_d = enc["protein_summary"]["TP53"]
    akt1_s, akt1_d = enc["protein_summary"]["AKT1"]
    egfr_s, egfr_d = enc["protein_summary"]["EGFR"]

    assert tp53_s > 0.0, "Positive dominant phosphosite must keep positive polarity"
    assert akt1_s < 0.0, "Negative dominant phosphosite must keep negative polarity"
    assert np.isclose(tp53_s, -akt1_s, atol=1e-6)
    assert tp53_d > 0.0 and akt1_d > 0.0, "Multi-site discordant phosphoproteins must have positive dispersion"
    assert egfr_d == 0.0, "Single-site phosphoprotein must have 0.0 dispersion"

    # Pathway 0 has 3 activated proteins -> emitted with positive signed channel
    p0_eid = PATHWAY_ENTITY_OFFSET + 0
    assert p0_eid in enc["pathway_scalar"]
    assert enc["pathway_scalar"][p0_eid][0] > 0.0

    # Flip signs on pathway 0 -> negative signed pathway channel
    sites_inhibited = dict(sites)
    sites_inhibited[f"{p0_genes[0]}:S10"] = -4.0
    sites_inhibited[f"{p0_genes[1]}:S20"] = -4.5
    sites_inhibited[f"{p0_genes[2]}:S30"] = -3.8
    enc_inh = encode_phospho_single_sample(sites_inhibited, vocab, min_pathway_proteins=3)
    assert enc_inh["pathway_scalar"][p0_eid][0] < 0.0


def test_dna_panel_mask_non_zero_filling_and_downgrade(
    vocab: EntityVocabulary,
    tokenizer: SingleSampleTokenizer,
) -> None:
    """Unassayed genes MUST be omitted completely (NEVER zero-filled as wild-type)."""
    gene_only_468 = sorted(vocab.impact468_genes - vocab.impact341_genes)[0]
    eid_468_only = vocab.driver_to_id[gene_only_468]
    eid_tp53 = vocab.driver_to_id["TP53"]

    # Mutate both TP53 (in IMPACT341) and gene_only_468 (NOT in IMPACT341)
    muts = [
        {"Hugo_Symbol": "TP53", "Variant_Classification": "Nonsense_Mutation"},
        {"Hugo_Symbol": gene_only_468, "Variant_Classification": "Missense_Mutation"},
    ]
    cna = {"TP53": -2.0, gene_only_468: 2.0}

    enc_341 = encode_dna_single_sample(vocab, assayed_genes=vocab.impact341_genes, mutations=muts, cna=cna)
    assert eid_tp53 in enc_341["driver_dna"]
    assert eid_468_only not in enc_341["driver_dna"], "Unassayed gene MUST NOT be zero-filled!"
    assert enc_341["driver_dna"][eid_tp53].shape == (DNA_CHANNEL_DIM,)
    assert enc_341["driver_dna"][eid_tp53][0] == 1.0  # truncating_lof
    assert enc_341["driver_dna"][eid_tp53][4] == 1.0  # is_homdel

    # Mutating an unassayed gene MUST have 0.0 effect on pathway DNA summaries under IMPACT341
    enc_341_nomut = encode_dna_single_sample(
        vocab,
        assayed_genes=vocab.impact341_genes,
        mutations=[muts[0]],
        cna={"TP53": -2.0},
    )
    assert enc_341["pathway_dna"].keys() == enc_341_nomut["pathway_dna"].keys()
    for peid in enc_341["pathway_dna"]:
        assert np.array_equal(enc_341["pathway_dna"][peid], enc_341_nomut["pathway_dna"][peid])

    # Panel downgrade WES -> IMPACT341 drops unassayed driver entities cleanly
    sample_wes = SampleInput(
        sample_id="DNA_PANEL_TEST",
        dna_mutations=muts,
        dna_cna=cna,
        dna_assayed_genes=vocab.impact468_genes,
    )
    tok_468 = tokenizer.tokenize_sample(sample_wes, training=False)
    tok_341 = tokenizer.tokenize_sample(sample_wes, training=False, downgrade_panel="IMPACT341")
    assert eid_468_only in set(tok_468.entity_ids.tolist())
    assert eid_468_only not in set(tok_341.entity_ids.tolist())
    assert len(tok_341.entity_ids) < len(tok_468.entity_ids)


def test_moddrop_cancer_type_drop_and_banned_covariate_rejection(
    tokenizer: SingleSampleTokenizer,
) -> None:
    sample = SampleInput(
        sample_id="CLIN_MODDROP_1",
        cohort_name="MSK-MET",
        clinical_dict={"CANCER_TYPE": 5, "AGE": 64.0, "SEX": 1.0},
        lineage_id=5,
        lineage_prior_logits=[0.1, -1.2, -0.8, -0.5, -0.6, -2.5],
    )

    # Inference (non-LOCO): CANCER_TYPE kept
    tok_eval = tokenizer.tokenize_sample(sample, training=False, force_drop_cancer_type=False)
    assert CANCER_TYPE_ENTITY_ID in set(tok_eval.entity_ids.tolist())
    assert tok_eval.lineage_id == 5
    assert tok_eval.lineage_prior_logits is not None and float(np.abs(tok_eval.lineage_prior_logits).sum()) > 0.0

    # Forced drop (LOCO / MetMap): CANCER_TYPE entity strictly absent, lineage_id == -1, prior zeroed
    tok_loco = tokenizer.tokenize_sample(sample, training=False, force_drop_cancer_type=True)
    assert CANCER_TYPE_ENTITY_ID not in set(tok_loco.entity_ids.tolist())
    assert tok_loco.lineage_id == -1
    assert tok_loco.lineage_prior_logits is not None
    assert np.allclose(tok_loco.lineage_prior_logits, np.zeros(N_TROPISM_TARGETS, dtype=np.float32))

    # Stochastic training drop at p=0.50 drops roughly half across 100 draws
    rng = np.random.default_rng(7)
    n_dropped = sum(
        CANCER_TYPE_ENTITY_ID
        not in set(
            tokenizer.tokenize_sample(sample, training=True, drop_cancer_type_prob=0.50, rng=rng).entity_ids.tolist()
        )
        for _ in range(100)
    )
    assert 30 <= n_dropped <= 70

    # Banned covariates MUST raise ValueError in SingleSampleTokenizer
    for banned in BANNED_ENCODER_COVARIATES:
        bad_sample = SampleInput(
            sample_id="BAD_COV",
            clinical_dict={"AGE": 50.0, banned: 1.0},
        )
        with pytest.raises(ValueError, match="Banned encoder covariate"):
            tokenizer.tokenize_sample(bad_sample)


# ===========================================================================
# Gate V2 Round 2 Regression Tests: HB-V2-2, HB-V2-3, HB-V2-4
# ===========================================================================
def test_hb_v2_2_cptac3_tumor_only_rna_cna_maf_and_604_quarantine() -> None:
    """HB-V2-2 & HB-V2-4: All 7 CPTAC-3 cohorts return non-empty tumor-only RNA, CNV, and MAF."""
    c3 = load_cptac_cohort(
        "cptac3",
        load_omics=True,
        omics_modalities=("rna", "cna", "mutations"),
        max_features=30,
    )
    assert len(c3.omics) == 7
    for cancer, om in c3.omics.items():
        rna = om["rna"]
        cna = om["cna"]
        mut = om["mutations"]
        assert 90 <= rna.shape[1] <= 120, f"{cancer} RNA cols={rna.shape[1]}"
        assert 90 <= cna.shape[1] <= 120, f"{cancer} CNV cols={cna.shape[1]}"
        assert len(mut) > 1000, f"{cancer} MAF rows={len(mut)}"
        # Zero adjacent normal (_A / _N) contamination and zero quarantined IDs
        assert all(not str(c).endswith(("_A", "_N")) for c in rna.columns)
        assert all(not str(c).endswith(("_A", "_N")) for c in cna.columns)
        assert not any(is_quarantined_cptac_id(str(c)) for c in rna.columns)
        assert not any(is_quarantined_cptac_id(str(c)) for c in mut["Tumor_Sample_Barcode"])

    # CPTAC-2 BRCA hard-excludes quarantined 604/604_T across ALL omics including MAF & CNV
    brca = load_cptac_cohort(
        "BRCA",
        load_omics=True,
        omics_modalities=("rna", "proteomics", "phospho", "cna", "mutations"),
        max_features=30,
    )
    for mod_name, obj in brca.omics["BRCA"].items():
        if mod_name == "mutations":
            assert not any(is_quarantined_cptac_id(str(x)) for x in obj["Tumor_Sample_Barcode"])
        else:
            assert not any(is_quarantined_cptac_id(str(c)) for c in obj.columns)


def test_hb_v2_3_geo_gpl_n1_mapping_and_nonbreast_survival(
    tokenizer: SingleSampleTokenizer,
) -> None:
    """HB-V2-3: All 4 GPL tables map real GEO to >700 tokens strictly N=1 + non-breast endpoints parsed."""
    from src.data.ingest_and_manifest import collapse_probes_to_hgnc_n1, load_gpl_probe_to_hgnc_map

    # 1. Verify all 4 GPL platforms tokenize real GEO patients to >700 canonical entities
    g2034 = load_gse2034_cohort(load_omics=True, sample_subset=["GSM36777", "GSM36778"])
    t_2034 = tokenizer.tokenize_sample(
        SampleInput(sample_id="GSM36777", cohort_name="GSE2034", rna=g2034.omics["rna"]["GSM36777"]),
        training=False,
    )
    assert len(t_2034.entity_ids) > 700
    assert bool(t_2034.observed_modality_flags[Modality.RNA]) is True

    # Strictly N=1 invariance of probe-to-HGNC median collapse (perturbing col 1 changes col 0 by exact 0.0)
    pmap96 = load_gpl_probe_to_hgnc_map("GPL96")
    raw_df = pd.DataFrame(
        {"S0": [2.0, 6.0, 10.0], "S1": [1.0, 2.0, 3.0]},
        index=list(pmap96.keys())[:3],
    )
    raw_df_pert = raw_df.copy()
    raw_df_pert["S1"] = [999.0, -500.0, 42.0]
    c_a = collapse_probes_to_hgnc_n1(raw_df, pmap96)
    c_b = collapse_probes_to_hgnc_n1(raw_df_pert, pmap96)
    assert np.array_equal(c_a["S0"].to_numpy(), c_b["S0"].to_numpy())

    # Verify GPL570 (GSE39582), GPL10558 (GSE65858), and GPL25318 (GSE116918) map & tokenize >700 entities
    for gse in ("GSE39582", "GSE65858", "GSE116918"):
        meta_cd = load_nonbreast_geo_cohort(gse, load_omics=False)
        first_gsm = str(meta_cd.clinical.loc[meta_cd.clinical["has_valid_survival"], "gsm"].iloc[0])
        cd = load_nonbreast_geo_cohort(gse, load_omics=True, sample_subset=[first_gsm])
        t = tokenizer.tokenize_sample(
            SampleInput(sample_id=first_gsm, cohort_name=gse, rna=cd.omics["rna"][first_gsm]),
            training=False,
        )
        assert len(t.entity_ids) > 700, f"{gse} tokenized only {len(t.entity_ids)} entities"
        assert bool(t.observed_modality_flags[Modality.RNA]) is True

    # 2. Verify all 8 active Tier 2 non-breast GEO cohorts parse valid time_years & event_cr
    for gse in ("GSE39582", "GSE31210", "GSE50081", "GSE116918", "GSE30219", "GSE65858", "GSE14333", "GSE17536"):
        cd = load_nonbreast_geo_cohort(gse, load_omics=False)
        assert "time_years" in cd.clinical.columns
        assert "event_cr" in cd.clinical.columns
        assert "has_valid_survival" in cd.clinical.columns
        assert cd.metadata["n_valid_survival"] >= 100
        assert cd.metadata["n_events"] >= 20

    # Cohort-specific hygiene checks: GSE39582 adj_ctx, GSE31210 n=204 complete resection, GSE14333 DFS_Cens polarity
    g39 = load_nonbreast_geo_cohort("GSE39582", load_omics=False)
    assert set(g39.clinical["adj_ctx"].unique()).issubset({"Y", "N", "NA"})
    assert "Y" in set(g39.clinical["adj_ctx"]) and "N" in set(g39.clinical["adj_ctx"])

    g31 = load_nonbreast_geo_cohort("GSE31210", load_omics=False, primary_m0_only=True)
    assert len(g31.clinical) == 204  # exact Okayama complete-resection untreated cohort

    g14 = load_nonbreast_geo_cohort("GSE14333", load_omics=False)
    ev1_med = float(g14.clinical.loc[g14.clinical["event_cr"] == 1.0, "time_years"].median())
    ev0_med = float(g14.clinical.loc[g14.clinical["event_cr"] == 0.0, "time_years"].median())
    assert ev1_med < ev0_med, "GSE14333 DFS_Cens polarity check failed (recurrence must have shorter median time)!"


def test_hb_v2_4_tcga_metabric_depmap_multiomic_loaders(vocab: EntityVocabulary) -> None:
    """HB-V2-4: TCGA MC3+CNA, METABRIC RNA+mut+CNA+173-panel, and DepMap mut+CRISPR+essentials."""
    # 1. TCGA RNA + MC3 mutations + gene-level CNA on 3 primary patients
    t_meta = load_tcga_cohort(endpoint="PFI", m0_only=True, load_omics=False)
    pts3 = t_meta.clinical["bcr_patient_barcode"].head(3).tolist()
    tcga = load_tcga_cohort(
        endpoint="PFI",
        m0_only=True,
        load_omics=True,
        omics_modalities=("rna", "mutations", "cna"),
        sample_subset=pts3,
        max_genes=50,
        cna_target_genes=list(vocab.driver_genes[:50]),
    )
    assert tcga.omics["rna"].shape[1] == 3
    assert len(tcga.omics["mutations"]) > 0
    assert tcga.omics["cna"].shape[1] >= 1

    # 2. METABRIC RNA + targeted mutations + discrete CNA + exact 173-gene panel mask
    m_meta = load_metabric_cohort(load_omics=False)
    assert len(m_meta.assay_masks["dna_assayed_genes"]) == 173
    sids3 = m_meta.clinical["sampleId"].head(5).tolist()
    met = load_metabric_cohort(load_omics=True, sample_subset=sids3, max_genes=100)
    assert met.omics["rna"].shape[0] > 0 and met.omics["rna"].shape[1] >= 1
    assert met.omics["cna"].shape[0] > 0 and met.omics["cna"].shape[1] >= 1
    assert "mutations" in met.omics and len(met.omics["mutations"]) >= 1

    # 3. DepMap OmicsSomaticMutations + CRISPRGeneEffect + CRISPRInferredCommonEssentials
    mm = load_metmap_depmap_cohort(
        stratum="pure_primary",
        load_omics=True,
        sample_subset=["ACH-000019", "ACH-000232"],
        max_genes=50,
    )
    assert {"rna", "cn_log2", "mutations", "crispr_chronos", "common_essentials", "gygi_proteomics"}.issubset(
        set(mm.omics.keys())
    )
    assert len(mm.omics["mutations"]) > 0
    assert mm.omics["crispr_chronos"].shape[0] >= 1 and mm.omics["crispr_chronos"].shape[1] == 50
    assert len(mm.omics["common_essentials"]) >= 500
