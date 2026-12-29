"""Unit tests for CaMP-1 Stage 5 slices S5.3 (losses) and S5.4 (CaMP-1 unified model & wrappers)."""

from __future__ import annotations

import math

import pytest
import torch

from src.contracts import (
    CLINICAL_ENTITY_OFFSET,
    DNA_CHANNEL_DIM,
    GLOBAL_ENTITY_OFFSET,
    Modality,
    ModelTrack,
    N_MODALITIES,
    N_PATHWAY_ENTITIES,
    N_TOTAL_ENTITIES,
    N_TROPISM_TARGETS,
    PATHWAY_BOTTLENECK_K,
    PC_CSH_EPS,
    PC_CSH_KNOTS_YEARS,
    PC_CSH_NUM_BINS,
    PHOSPHO_SCALAR_DIM,
    PROT_SCALAR_DIM,
    RNA_SCALAR_DIM,
    TokenBatch,
)
from src.losses.competing_risk import (
    CrossModalSSLLoss,
    GradientReversalLayer,
    Head3OrganotropismBCELoss,
    PiecewiseConstantCSHLoss,
    compute_cif,
    compute_effective_rank,
    compute_gradient_cosine,
    compute_prevalence_logit_bias,
    compute_total_event_prob,
    log_hazards_to_hazards,
)
from src.models.camp1_transformer import (
    CaMP1,
    CaMP1CoreModel,
    CaMP1TropismForkedModel,
    CaMP1TropismFrozenModel,
)


def _inv_softplus_minus_eps(lam: float, eps: float = PC_CSH_EPS) -> float:
    """Invert softplus(eta) + eps = lam cleanly in float64."""
    target = lam - eps
    assert target > 0.0
    return math.log(math.expm1(target))


def _make_synthetic_batch(
    batch_size: int = 4,
    seq_len: int = 16,
    *,
    mode: str = "full",
    pad_tail: int = 0,
    seed: int = 42,
    with_lineage_prior: bool = True,
) -> TokenBatch:
    """Build a valid variable-length packed TokenBatch with unique entity IDs per row."""
    g = torch.Generator().manual_seed(seed)
    total_len = seq_len + pad_tail

    entity_ids = torch.zeros((batch_size, total_len), dtype=torch.long)
    attn_mask = torch.zeros((batch_size, total_len), dtype=torch.bool)
    modality_mask = torch.zeros((batch_size, total_len, N_MODALITIES), dtype=torch.bool)

    for b in range(batch_size):
        # Mix pathway entities, driver genes, global entities, and clinical entities (unique IDs)
        n_path = max(2, seq_len // 2)
        n_drv = max(2, seq_len - n_path - 2)
        path_ids = torch.randperm(N_PATHWAY_ENTITIES, generator=g)[:n_path]
        drv_ids = N_PATHWAY_ENTITIES + torch.randperm(505, generator=g)[:n_drv]
        glob_id = torch.tensor([GLOBAL_ENTITY_OFFSET + (b % 12)], dtype=torch.long)
        clin_id = torch.tensor([CLINICAL_ENTITY_OFFSET + (b % 10)], dtype=torch.long)
        row_ids = torch.cat([path_ids, drv_ids, glob_id, clin_id])[:seq_len]
        entity_ids[b, :seq_len] = row_ids
        attn_mask[b, :seq_len] = True

        if mode == "rna_only":
            modality_mask[b, :seq_len, Modality.RNA] = True
        elif mode == "dna_only":
            modality_mask[b, :seq_len, Modality.DNA] = True
        elif mode == "prot_phospho":
            modality_mask[b, :seq_len, Modality.PROTEOMICS] = True
            modality_mask[b, :seq_len, Modality.PHOSPHO] = True
        elif mode == "full":
            modality_mask[b, :seq_len, Modality.RNA] = True
            modality_mask[b, :seq_len, Modality.DNA] = True
            modality_mask[b, :seq_len, Modality.PROTEOMICS] = True
            modality_mask[b, :seq_len, Modality.PHOSPHO] = True
            modality_mask[b, seq_len - 2, Modality.GLOBAL] = True
            modality_mask[b, seq_len - 1, Modality.CLINICAL] = True
        elif mode == "mixed":
            # Different observed modality subset per sample in the same batch
            if b % 4 == 0:
                modality_mask[b, :seq_len, Modality.RNA] = True
            elif b % 4 == 1:
                modality_mask[b, :seq_len, Modality.DNA] = True
            elif b % 4 == 2:
                modality_mask[b, :seq_len, Modality.PROTEOMICS] = True
                modality_mask[b, :seq_len, Modality.PHOSPHO] = True
            else:
                modality_mask[b, :seq_len, :] = True
        else:
            raise ValueError(f"Unknown mode: {mode}")

    rna_sub = torch.randn((batch_size, total_len, PATHWAY_BOTTLENECK_K), generator=g)
    rna_sc = torch.randn((batch_size, total_len, RNA_SCALAR_DIM), generator=g)
    prot_sub = torch.randn((batch_size, total_len, PATHWAY_BOTTLENECK_K), generator=g)
    prot_sc = torch.randn((batch_size, total_len, PROT_SCALAR_DIM), generator=g)
    phos_sc = torch.randn((batch_size, total_len, PHOSPHO_SCALAR_DIM), generator=g)
    dna_feat = torch.randn((batch_size, total_len, DNA_CHANNEL_DIM), generator=g)
    glob_sc = torch.randn((batch_size, total_len, 1), generator=g)
    clin_sc = torch.randn((batch_size, total_len, 1), generator=g)
    clin_cat = torch.full((batch_size, total_len), -1, dtype=torch.long)
    clin_cat[:, seq_len - 1] = torch.arange(batch_size) % 10

    if pad_tail > 0:
        # Fill padded tail with extreme garbage values to verify zero leakage
        entity_ids[:, seq_len:] = 17
        rna_sub[:, seq_len:] = 999.0
        rna_sc[:, seq_len:] = -888.0
        prot_sub[:, seq_len:] = 777.0
        prot_sc[:, seq_len:] = -666.0
        phos_sc[:, seq_len:] = 555.0
        dna_feat[:, seq_len:] = 444.0
        glob_sc[:, seq_len:] = -333.0
        clin_sc[:, seq_len:] = 222.0
        clin_cat[:, seq_len:] = 5

    obs_flags = modality_mask.any(dim=1)
    lineage_prior = (
        torch.randn((batch_size, N_TROPISM_TARGETS), generator=g) if with_lineage_prior else None
    )
    lineage_ids = torch.arange(batch_size, dtype=torch.long) if with_lineage_prior else None

    return TokenBatch(
        entity_ids=entity_ids,
        attn_mask=attn_mask,
        modality_mask=modality_mask,
        observed_modality_flags=obs_flags,
        rna_pathway_subfactors=None if mode in ("dna_only", "prot_phospho") else rna_sub,
        rna_scalar=None if mode in ("dna_only", "prot_phospho") else rna_sc,
        prot_pathway_subfactors=None if mode in ("rna_only", "dna_only") else prot_sub,
        prot_scalar=None if mode in ("rna_only", "dna_only") else prot_sc,
        phospho_scalar=None if mode in ("rna_only", "dna_only") else phos_sc,
        dna_features=None if mode in ("rna_only", "prot_phospho") else dna_feat,
        global_scalar=glob_sc if mode in ("full", "mixed") else None,
        clinical_scalar=clin_sc if mode in ("full", "mixed") else None,
        clinical_cat_ids=clin_cat if mode in ("full", "mixed") else None,
        lineage_ids=lineage_ids,
        lineage_prior_logits=lineage_prior,
        sample_ids=tuple(f"S{i}" for i in range(batch_size)),
        cohort_names=tuple("COHORT_A" for _ in range(batch_size)),
    )


# ---------------------------------------------------------------------------
# S5.3 Loss & Telemetry Tests
# ---------------------------------------------------------------------------
def test_pccsh_analytical_exponential_nll_and_cif_and_bf16_autocast() -> None:
    """Verify exact fp32 execution under bf16 autocast and analytical exponential match to 1e-6."""
    loss_fn = PiecewiseConstantCSHLoss()
    assert loss_fn.num_bins == PC_CSH_NUM_BINS == 11

    lam1, lam2 = 0.18, 0.07
    lam_tot = lam1 + lam2
    eta1 = _inv_softplus_minus_eps(lam1)
    eta2 = _inv_softplus_minus_eps(lam2)

    times = torch.tensor([0.25, 0.5, 1.25, 5.0, 12.0, 18.5], dtype=torch.float32)
    events = torch.tensor([1, 2, 0, 1, 2, 0], dtype=torch.long)
    bsz = times.shape[0]

    raw_eta = torch.empty((bsz, 2, PC_CSH_NUM_BINS), dtype=torch.float32)
    raw_eta[:, 0, :] = eta1
    raw_eta[:, 1, :] = eta2

    # Analytical NLL for constant exponential hazards: sum_j Delta_{i,j} * Lambda - I(E>0) * log(lam_E)
    expected_per_sample = []
    for t_val, e_val in zip(times.tolist(), events.tolist()):
        val = lam_tot * t_val
        if e_val == 1:
            val -= math.log(lam1)
        elif e_val == 2:
            val -= math.log(lam2)
        expected_per_sample.append(val)
    expected_nll = sum(expected_per_sample) / bsz

    # Run inside bf16 autocast with bf16-casted logits vs fp32 exact logits
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        nll_fp32_in = loss_fn(raw_eta, times, events)
        hazards_under_amp = log_hazards_to_hazards(raw_eta)
        eval_grid = torch.tensor([0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 22.0], dtype=torch.float32)
        cif = loss_fn.compute_cif(hazards_under_amp, eval_grid)
        total_prob = compute_total_event_prob(cif)

        # Also check that passing a bf16 tensor directly still produces fp32 outputs
        nll_from_bf16 = loss_fn(raw_eta.to(torch.bfloat16), times, events)

    assert nll_fp32_in.dtype == torch.float32
    assert hazards_under_amp.dtype == torch.float32
    assert cif.dtype == torch.float32
    assert total_prob.dtype == torch.float32
    assert nll_from_bf16.dtype == torch.float32

    assert torch.isclose(nll_fp32_in, torch.tensor(expected_nll, dtype=torch.float32), atol=1e-6)

    # Analytical competing-risk CIF: F_k(tau) = (lam_k / lam_tot) * (1 - exp(-lam_tot * tau))
    exp_f1 = (lam1 / lam_tot) * (1.0 - torch.exp(-lam_tot * eval_grid))
    exp_f2 = (lam2 / lam_tot) * (1.0 - torch.exp(-lam_tot * eval_grid))
    exp_tot = 1.0 - torch.exp(-lam_tot * eval_grid)

    assert torch.allclose(cif[0, 0], exp_f1, atol=1e-6)
    assert torch.allclose(cif[0, 1], exp_f2, atol=1e-6)
    assert torch.allclose(total_prob[0], exp_tot, atol=1e-6)


def test_pccsh_cif_bounds_monotonicity_and_k1_k2_support() -> None:
    """Verify 0 <= F_k <= 1, monotonicity in tau, F1+F2 <= 1, and K=1/K=2 equivalence."""
    torch.manual_seed(7)
    loss_fn = PiecewiseConstantCSHLoss()

    # Include extreme small and extreme large hazards to stress fp32 bounds
    raw_eta = torch.randn((6, 2, PC_CSH_NUM_BINS)) * 3.0
    raw_eta[0] = 20.0   # huge hazard -> saturates near 1
    raw_eta[1] = -20.0  # tiny hazard -> near 0
    hazards = loss_fn.raw_to_hazards(raw_eta)

    eval_times = torch.linspace(0.0, 25.0, steps=40)
    cif = compute_cif(hazards, eval_times)
    total_ev = compute_total_event_prob(cif)

    assert torch.all(cif >= 0.0)
    assert torch.all(cif <= 1.0)
    assert torch.all(cif.sum(dim=1) <= 1.0 + 1e-7)
    assert torch.all(total_ev >= 0.0) and torch.all(total_ev <= 1.0)
    # Monotonic non-decreasing in tau
    diffs = cif[:, :, 1:] - cif[:, :, :-1]
    assert torch.all(diffs >= -1e-7)

    # K=1 standard survival via [B, 1, J] or [B, J] matches K=2 with num_causes=1 / active_causes
    times = torch.tensor([0.4, 1.7, 4.2, 8.5, 14.9, 17.3])
    events_k1 = torch.tensor([1, 0, 1, 0, 1, 0])

    nll_k1_3d = loss_fn(raw_eta[:, :1, :], times, events_k1)
    nll_k1_2d = loss_fn(raw_eta[:, 0, :], times, events_k1)
    nll_k2_masked_int = loss_fn(raw_eta, times, events_k1, num_causes=1)
    nll_k2_masked_bool = loss_fn(
        raw_eta, times, events_k1, active_causes=torch.tensor([True, False])
    )
    assert torch.allclose(nll_k1_3d, nll_k1_2d, atol=1e-6)
    assert torch.allclose(nll_k1_3d, nll_k2_masked_int, atol=1e-6)
    assert torch.allclose(nll_k1_3d, nll_k2_masked_bool, atol=1e-6)

    # Mixed K=2 and K=1 within the same batch via per-sample num_causes tensor
    events_mixed = torch.tensor([2, 1, 0, 1, 2, 0])
    nc_vec = torch.tensor([2, 1, 1, 2, 2, 1])
    nll_mixed = loss_fn(raw_eta, times, events_mixed, num_causes=nc_vec, reduction="none")
    nll_row0 = loss_fn(raw_eta[:1], times[:1], events_mixed[:1], num_causes=2, reduction="none")
    nll_row1 = loss_fn(raw_eta[1:2, :1], times[1:2], events_mixed[1:2], reduction="none")
    assert torch.allclose(nll_mixed[0:1], nll_row0, atol=1e-6)
    assert torch.allclose(nll_mixed[1:2], nll_row1, atol=1e-6)


def test_head3_bce_loss_and_prevalence_bias() -> None:
    """Verify Head 3 unweighted BCE masking and exact prevalence logit bias."""
    prevalences = [0.70, 0.08, 0.24, 0.30, 0.28, 0.03]
    bias = compute_prevalence_logit_bias(prevalences)
    expected = torch.tensor([math.log(p / (1.0 - p)) for p in prevalences], dtype=torch.float32)
    assert torch.allclose(bias, expected, atol=1e-6)

    loss_fn = Head3OrganotropismBCELoss()
    logits = torch.randn((4, N_TROPISM_TARGETS), requires_grad=True)
    targets = torch.randint(0, 2, (4, N_TROPISM_TARGETS)).float()
    targets[1, 2] = float("nan")
    target_mask = torch.ones((4, N_TROPISM_TARGETS), dtype=torch.bool)
    target_mask[1, 2] = False
    sample_mask = torch.tensor([True, True, False, True])

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = loss_fn(logits, targets, target_mask=target_mask, sample_mask=sample_mask)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad[2] == 0.0)
    assert logits.grad[1, 2].item() == 0.0


def test_ssl_asymmetric_stop_grad_infonce_multimae_and_grl() -> None:
    """Verify stop-grad distillation gives ZERO teacher grad and nonzero student grad, plus SSL losses."""
    torch.manual_seed(11)
    ssl_loss = CrossModalSSLLoss(temperature=0.1)

    teacher_rna = torch.randn((8, 64), requires_grad=True)
    student_dna = torch.randn((8, 64), requires_grad=True)

    d_loss = ssl_loss.asymmetric_distillation_loss(student_dna, teacher_rna)
    d_loss.backward()

    # Teacher (RNA/Multi) MUST receive strictly zero gradient (detached)
    assert teacher_rna.grad is None
    assert student_dna.grad is not None
    assert student_dna.grad.abs().sum().item() > 0.0

    # Symmetric InfoNCE: matched views have much lower loss than shuffled views
    z_a = torch.randn((16, 64))
    z_b_match = z_a + 0.05 * torch.randn_like(z_a)
    z_b_shuf = z_a[torch.randperm(16)]
    assert ssl_loss.info_nce_loss(z_a, z_b_match) < ssl_loss.info_nce_loss(z_a, z_b_shuf)

    # MultiMAE Huber + 6-channel DNA (binary BCE + continuous Huber)
    pred_rna = torch.randn((4, 10, RNA_SCALAR_DIM), requires_grad=True)
    target_rna = torch.randn((4, 10, RNA_SCALAR_DIM))
    pred_dna = torch.randn((4, 10, DNA_CHANNEL_DIM), requires_grad=True)
    target_dna = torch.zeros((4, 10, DNA_CHANNEL_DIM))
    target_dna[..., [0, 1, 4, 5]] = torch.randint(0, 2, (4, 10, 4)).float()
    target_dna[..., [2, 3]] = torch.randn((4, 10, 2))
    mask = torch.ones((4, 10), dtype=torch.bool)
    mask[:, -2:] = False

    recon = ssl_loss.multimae_recon_loss(
        pred_rna=pred_rna,
        target_rna=target_rna,
        mask_rna=mask,
        pred_dna=pred_dna,
        target_dna=target_dna,
        mask_dna=mask,
    )
    recon.backward()
    assert torch.isfinite(recon)
    assert pred_rna.grad[:, -2:].abs().sum().item() == 0.0
    assert pred_dna.grad[:, -2:].abs().sum().item() == 0.0
    assert pred_dna.grad[:, :-2].abs().sum().item() > 0.0

    # GRL cap enforcement & exact negative scaling
    with pytest.raises(ValueError):
        GradientReversalLayer(lambda_adv=0.10)
    grl = GradientReversalLayer(lambda_adv=0.05)
    x = torch.randn((4, 16), requires_grad=True)
    y = grl(x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -0.05), atol=1e-7)


def test_effective_rank_and_gradient_cosine() -> None:
    """Numerical accuracy checks for eRank collapse telemetry and gradient cosine circuit breaker."""
    # Exact rank-r orthogonal centered matrix -> eRank == r
    r = 6
    q, _ = torch.linalg.qr(torch.randn((32, r)))
    # Center rows and re-orthonormalize columns so centered singular values are identical (1.0)
    q_c = q - q.mean(dim=0, keepdim=True)
    q_orth, _ = torch.linalg.qr(q_c)
    # Centering a column-space orthogonal to 1s keeps all r singular values equal to 1
    ones = torch.ones((32, 1)) / math.sqrt(32.0)
    q_perp = q_orth - ones @ (ones.T @ q_orth)
    q_exact, _ = torch.linalg.qr(q_perp)
    erank_r = compute_effective_rank(q_exact)
    assert torch.isclose(erank_r, torch.tensor(float(r)), atol=1e-4)

    # Rank-1 collapsed latent -> eRank == 1.0
    v = torch.arange(16, dtype=torch.float32).unsqueeze(1) @ torch.randn((1, 12))
    erank_1 = compute_effective_rank(v)
    assert torch.isclose(erank_1, torch.tensor(1.0), atol=1e-5)

    # Constant matrix -> eRank == 0.0
    const = torch.ones((8, 10))
    assert compute_effective_rank(const).item() == 0.0

    # Gradient cosine: parallel (+1), antiparallel (-1), orthogonal (0), and None handling
    ga = [torch.tensor([1.0, 2.0, 3.0]), None, torch.tensor([0.0, 4.0])]
    gb_same = [torch.tensor([2.0, 4.0, 6.0]), None, torch.tensor([0.0, 8.0])]
    gb_opp = [torch.tensor([-1.0, -2.0, -3.0]), None, torch.tensor([0.0, -4.0])]
    gb_orth = [torch.tensor([3.0, 0.0, -1.0]), torch.tensor([5.0]), torch.tensor([1.0, 0.0])]

    assert torch.isclose(compute_gradient_cosine(ga, gb_same), torch.tensor(1.0), atol=1e-6)
    assert torch.isclose(compute_gradient_cosine(ga, gb_opp), torch.tensor(-1.0), atol=1e-6)
    assert torch.isclose(compute_gradient_cosine(ga, gb_orth), torch.tensor(0.0), atol=1e-6)


# ---------------------------------------------------------------------------
# S5.4 CaMP-1 Architecture & Track Isolation Tests
# ---------------------------------------------------------------------------
def test_camp1_parameter_count_and_full_forward_backward() -> None:
    """Verify exact inference param count near 24.1M (within 20M-28M) and full forward/backward."""
    model = CaMP1CoreModel(include_ssl_heads=True)
    breakdown = model.parameter_breakdown()
    inf_params = breakdown["inference_total"]
    assert inf_params == model.count_parameters(include_ssl=False)
    print(f"\n[CaMP-1 parameter breakdown] {breakdown}")

    assert 20_000_000 <= inf_params <= 28_000_000, (
        f"Expected inference params in [20M, 28M] near 24.1M, got {inf_params:,}"
    )

    # Verify Head 3 refusal on CAMP1_CORE
    batch = _make_synthetic_batch(batch_size=2, seq_len=12, mode="mixed")
    with pytest.raises(RuntimeError):
        model(batch, run_head3=True)

    # Full forward + backward including SSL on default 24.1M architecture
    out = model(batch, compute_ssl=True)
    assert out.latents.shape == (2, 64, 384)
    assert out.pooled_z.shape == (2, 384)
    assert out.head1_log_hazards.shape == (2, 2, PC_CSH_NUM_BINS)
    assert out.head1_cif.shape == (2, 2, len(PC_CSH_KNOTS_YEARS))
    assert out.head2_log_hazards.shape == (2, 2, PC_CSH_NUM_BINS)
    assert out.ssl_proj.shape == (2, 128)
    assert out.mod_adv_logits.shape == (2, N_MODALITIES)

    loss_fn = PiecewiseConstantCSHLoss()
    times = torch.tensor([1.5, 6.0])
    events = torch.tensor([1, 2])
    loss = (
        loss_fn(out.head1_log_hazards, times, events)
        + loss_fn(out.head2_log_hazards, times, events)
        + out.ssl_proj.pow(2).mean()
        + out.ssl_recon_rna.pow(2).mean()
        + out.ssl_recon_dna.pow(2).mean()
        + out.ssl_recon_prot.pow(2).mean()
        + out.mod_adv_logits.pow(2).mean()
    )
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.trunk.parameters())


def _pad_batch_with_garbage(batch: TokenBatch, pad_tail: int) -> TokenBatch:
    """Right-pad an existing TokenBatch with extreme garbage values and attn_mask=False."""
    bsz = batch.entity_ids.shape[0]
    dev = batch.entity_ids.device

    def _cat_float(t: torch.Tensor | None, fill: float) -> torch.Tensor | None:
        if t is None:
            return None
        tail = torch.full((bsz, pad_tail, *t.shape[2:]), fill, dtype=t.dtype, device=dev)
        return torch.cat([t, tail], dim=1)

    return TokenBatch(
        entity_ids=torch.cat(
            [batch.entity_ids, torch.full((bsz, pad_tail), 17, dtype=torch.long, device=dev)],
            dim=1,
        ),
        attn_mask=torch.cat(
            [batch.attn_mask, torch.zeros((bsz, pad_tail), dtype=torch.bool, device=dev)],
            dim=1,
        ),
        modality_mask=torch.cat(
            [
                batch.modality_mask,
                torch.ones((bsz, pad_tail, N_MODALITIES), dtype=torch.bool, device=dev),
            ],
            dim=1,
        ),
        observed_modality_flags=~batch.observed_modality_flags,
        rna_pathway_subfactors=_cat_float(batch.rna_pathway_subfactors, 999.0),
        rna_scalar=_cat_float(batch.rna_scalar, -888.0),
        prot_pathway_subfactors=_cat_float(batch.prot_pathway_subfactors, 777.0),
        prot_scalar=_cat_float(batch.prot_scalar, -666.0),
        phospho_scalar=_cat_float(batch.phospho_scalar, 555.0),
        dna_features=_cat_float(batch.dna_features, 444.0),
        global_scalar=_cat_float(batch.global_scalar, -333.0),
        clinical_scalar=_cat_float(batch.clinical_scalar, 222.0),
        clinical_cat_ids=(
            torch.cat(
                [
                    batch.clinical_cat_ids,
                    torch.full((bsz, pad_tail), 5, dtype=torch.long, device=dev),
                ],
                dim=1,
            )
            if batch.clinical_cat_ids is not None
            else None
        ),
        lineage_ids=batch.lineage_ids,
        lineage_prior_logits=batch.lineage_prior_logits,
        sample_ids=tuple(f"ALT_{s}" for s in batch.sample_ids),
        cohort_names=tuple(f"DIFFERENT_COHORT_{i}" for i in range(bsz)),
    )


@pytest.mark.parametrize("mode", ["rna_only", "dna_only", "prot_phospho", "full", "mixed"])
def test_variable_length_modalities_and_zero_padding_leakage(mode: str) -> None:
    """Verify arbitrary missing modalities work cleanly and padded tokens do NOT affect outputs."""
    torch.manual_seed(101)
    model = CaMP1CoreModel(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        n_latents=8,
        n_perceiver_self_layers=1,
        dropout=0.0,
        drop_path=0.0,
        include_ssl_heads=False,
    )
    model.eval()

    batch_clean = _make_synthetic_batch(batch_size=4, seq_len=14, mode=mode, pad_tail=0, seed=55)
    # Append extreme garbage right-padding (with modality_mask=True on pad tail, attn_mask=False)
    # AND flip cohort_names + observed_modality_flags to assert encoder NEVER reads them.
    batch_padded = _pad_batch_with_garbage(batch_clean, pad_tail=10)

    with torch.no_grad():
        out_clean = model(batch_clean)
        out_padded = model(batch_padded)

    assert torch.allclose(out_clean.latents, out_padded.latents, atol=1e-5)
    assert torch.allclose(out_clean.pooled_z, out_padded.pooled_z, atol=1e-5)
    assert torch.allclose(out_clean.head1_log_hazards, out_padded.head1_log_hazards, atol=1e-5)
    assert torch.allclose(out_clean.head2_log_hazards, out_padded.head2_log_hazards, atol=1e-5)

    # Verify backward succeeds cleanly on this modality configuration
    model.train()
    out_tr = model(batch_padded)
    loss = out_tr.head1_log_hazards.pow(2).mean() + out_tr.head2_log_hazards.pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_core_head_adapter_activation_and_frozen_tamper_guard() -> None:
    """Verify circuit-breaker adapter zero-init identity and assert_trunk_frozen guard."""
    torch.manual_seed(505)
    core = CaMP1CoreModel(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        n_latents=8,
        n_perceiver_self_layers=1,
        dropout=0.0,
        drop_path=0.0,
        include_ssl_heads=False,
    )
    core.eval()
    batch = _make_synthetic_batch(batch_size=2, seq_len=10, mode="rna_only", seed=12)
    with torch.no_grad():
        out_before = core(batch)
    core.activate_head_adapters(freeze_trunk=False)
    with torch.no_grad():
        out_after = core(batch)
    # Zero-initialized residual adapter must preserve outputs identically upon activation
    assert torch.allclose(out_before.head1_log_hazards, out_after.head1_log_hazards, atol=1e-6)
    assert torch.allclose(out_before.head2_log_hazards, out_after.head2_log_hazards, atol=1e-6)

    # Frozen tamper guard catches requires_grad=True or training mode
    frozen = CaMP1TropismFrozenModel(core, n_heads=4, adapter_hidden_dim=64)
    frozen.assert_trunk_frozen()
    next(frozen.trunk.parameters()).requires_grad = True
    with pytest.raises(RuntimeError):
        frozen.assert_trunk_frozen()
    next(frozen.trunk.parameters()).requires_grad = False
    frozen.trunk.train(True)
    with pytest.raises(RuntimeError):
        frozen.assert_trunk_frozen()


def test_tropism_frozen_model_trunk_byte_identical_and_head3_updates() -> None:
    """Verify CaMP1TropismFrozenModel locks trunk byte-identically while Head 3 adapter updates."""
    torch.manual_seed(202)
    core = CaMP1CoreModel(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        n_latents=8,
        n_perceiver_self_layers=1,
        dropout=0.1,
        drop_path=0.1,
        include_ssl_heads=False,
    )
    # Snapshot trunk weights before wrapping and stepping
    trunk_snapshot = {k: v.detach().clone() for k, v in core.trunk.state_dict().items()}

    frozen = CaMP1TropismFrozenModel(core, n_heads=4, adapter_hidden_dim=64)
    assert frozen.track == ModelTrack.CAMP1_TROPISM_FROZEN

    # Even after calling .train(True), trunk MUST remain in eval() mode
    frozen.train(True)
    assert not frozen.trunk.training
    frozen.assert_trunk_frozen()

    adapter_before = {k: v.detach().clone() for k, v in frozen.head3.adapter.state_dict().items()}
    # Ensure optimizer only receives trainable Head 3 params (and test even if all params passed)
    opt = torch.optim.AdamW(frozen.trainable_parameters(), lr=1e-2)
    bce_loss = Head3OrganotropismBCELoss()

    batch = _make_synthetic_batch(batch_size=4, seq_len=14, mode="dna_only", seed=77)
    targets = torch.randint(0, 2, (4, N_TROPISM_TARGETS)).float()

    # Step twice so zero-initialized adapter fc2 gets non-zero fc1 grad on step 2 too
    for _ in range(2):
        opt.zero_grad()
        out = frozen(batch)
        loss = bce_loss(out.head3_logits, targets)
        loss.backward()
        opt.step()

    frozen.assert_trunk_frozen()
    for name, param in frozen.trunk.named_parameters():
        assert param.grad is None, f"Frozen trunk param {name} received gradient!"
        assert torch.equal(param.detach(), trunk_snapshot[name]), (
            f"Frozen trunk param {name} mutated!"
        )

    adapter_changed = any(
        not torch.equal(v.detach(), adapter_before[k])
        for k, v in frozen.head3.adapter.state_dict().items()
    )
    assert adapter_changed, "Head 3 residual adapter weights failed to update!"


def test_tropism_forked_model_does_not_mutate_source_core() -> None:
    """Verify CaMP1TropismForkedModel deep-copies trunk and never mutates source CaMP1CoreModel."""
    torch.manual_seed(303)
    core = CaMP1CoreModel(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        n_latents=8,
        n_perceiver_self_layers=1,
        dropout=0.0,
        drop_path=0.0,
        include_ssl_heads=True,
    )
    core_snapshot = {k: v.detach().clone() for k, v in core.state_dict().items()}

    forked = CaMP1TropismForkedModel(core, n_heads=4, adapter_hidden_dim=64)
    assert forked.track == ModelTrack.CAMP1_TROPISM_FORKED

    opt = torch.optim.AdamW(forked.parameters(), lr=1e-2)
    bce = Head3OrganotropismBCELoss()
    batch = _make_synthetic_batch(batch_size=4, seq_len=12, mode="full", seed=88)
    targets = torch.randint(0, 2, (4, N_TROPISM_TARGETS)).float()

    opt.zero_grad()
    out = forked(batch, compute_ssl=True)
    loss = bce(out.head3_logits, targets) + out.ssl_proj.pow(2).mean()
    loss.backward()
    opt.step()

    # Source CaMP1CoreModel MUST be 100% byte-identical
    for name, val in core.state_dict().items():
        assert torch.equal(val, core_snapshot[name]), f"Source core param {name} was mutated!"

    # Forked trunk MUST have updated away from source
    forked_trunk_changed = any(
        not torch.equal(p.detach(), core_snapshot[f"trunk.{n}"])
        for n, p in forked.trunk.named_parameters()
    )
    assert forked_trunk_changed, "Forked trunk did not update during fine-tuning!"


def test_head3_factorized_lineage_prior_residual_and_prevalence_init() -> None:
    """Verify head3_logits == lineage_prior_logits + head3_delta, None prior, and LOCO -1 mask."""
    torch.manual_seed(404)
    core = CaMP1CoreModel(
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        n_latents=8,
        n_perceiver_self_layers=1,
        dropout=0.0,
        drop_path=0.0,
        include_ssl_heads=False,
    )
    prevalences = [0.73, 0.085, 0.244, 0.301, 0.283, 0.029]
    frozen = CaMP1TropismFrozenModel(
        core, n_heads=4, adapter_hidden_dim=64, init_prevalences=prevalences
    )
    frozen.eval()

    expected_bias = compute_prevalence_logit_bias(prevalences)
    assert torch.allclose(frozen.head3.out_proj.bias.detach(), expected_bias, atol=1e-6)

    batch_with_prior = _make_synthetic_batch(
        batch_size=4, seq_len=12, mode="dna_only", seed=99, with_lineage_prior=True
    )
    batch_no_prior = _make_synthetic_batch(
        batch_size=4, seq_len=12, mode="dna_only", seed=99, with_lineage_prior=False
    )

    with torch.no_grad():
        out_prior = frozen(batch_with_prior)
        out_none = frozen(batch_no_prior)

    assert torch.allclose(
        out_prior.head3_logits,
        batch_with_prior.lineage_prior_logits + out_prior.head3_delta,
        atol=1e-6,
    )
    assert torch.allclose(out_prior.head3_probs, torch.sigmoid(out_prior.head3_logits), atol=1e-6)
    assert torch.allclose(out_none.head3_logits, out_none.head3_delta, atol=1e-7)
    assert torch.allclose(out_prior.head3_delta, out_none.head3_delta, atol=1e-6)

    # LOCO / MetMap per-sample masking via lineage_ids == -1
    batch_loco = _make_synthetic_batch(
        batch_size=4, seq_len=12, mode="dna_only", seed=99, with_lineage_prior=True
    )
    batch_loco.lineage_ids = torch.tensor([0, -1, 2, -1], dtype=torch.long)
    with torch.no_grad():
        out_loco = frozen(batch_loco)
    assert torch.allclose(
        out_loco.head3_logits[0],
        batch_loco.lineage_prior_logits[0] + out_loco.head3_delta[0],
        atol=1e-6,
    )
    assert torch.allclose(out_loco.head3_logits[1], out_loco.head3_delta[1], atol=1e-7)
    assert torch.allclose(out_loco.head3_logits[3], out_loco.head3_delta[3], atol=1e-7)


def test_unified_camp1_strict_loading_bit_exact_parity_and_separated_export(tmp_path) -> None:
    """Verify unified `CaMP1` loads separated Stage 6 checkpoints with `strict=True`,
    achieves exact `max_abs_diff == 0.0` vs separate wrappers, detects trunk mismatch,
    and round-trips `export_separated_state_dicts()` cleanly.
    """
    torch.manual_seed(707)
    arch_dict = {
        "d_model": 64,
        "n_heads": 4,
        "n_layers": 2,
        "d_ff": 128,
        "n_latents": 8,
        "n_perceiver_self_layers": 1,
        "dropout": 0.0,
        "drop_path": 0.0,
    }
    core = CaMP1CoreModel(**arch_dict, include_ssl_heads=True)
    frozen = CaMP1TropismFrozenModel(core, n_heads=4, dropout=0.0, adapter_hidden_dim=64)
    core.eval()
    frozen.eval()

    base_ckpt = tmp_path / "6B-core-s0_core_model.pt"
    trop_ckpt = tmp_path / "6B-tropism-s0_tropism_frozen.pt"
    torch.save(
        {
            "track": ModelTrack.CAMP1_CORE.value,
            "arch_config": arch_dict,
            "model_state_dict": core.state_dict(),
            "adapters_activated": False,
            "temperature": 1.25,
            "scanb_none_intercept": -0.35,
            "seed": 0,
        },
        base_ckpt,
    )
    torch.save(
        {
            "track": ModelTrack.CAMP1_TROPISM_FROZEN.value,
            "arch_config": arch_dict,
            "model_state_dict": frozen.state_dict(),
            "trunk_byte_identical": True,
            "seed": 0,
        },
        trop_ckpt,
    )

    # 1) Load unified CaMP1 with strict=True and verify exact bit-identical outputs (max_abs_diff == 0.0)
    unified = CaMP1.from_checkpoints(base_ckpt, trop_ckpt, map_location="cpu", verify_trunk_match=True)
    batch = _make_synthetic_batch(batch_size=3, seq_len=14, mode="mixed", seed=88, with_lineage_prior=True)

    with torch.no_grad():
        out_core = core(batch, compute_ssl=False, compute_cif_values=True)
        out_trop = frozen(batch)
        out_uni = unified(batch, compute_cif_values=True, apply_calibration=False)

    for name, a, b in [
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
    ]:
        max_diff = float((a - b).abs().max().item())
        assert max_diff == 0.0, f"Unified CaMP1 mismatch on {name}: max_abs_diff={max_diff}"

    # 2) Verify calibrated forward path applies temperature and untreated intercept accurately
    with torch.no_grad():
        out_cal = unified(batch, compute_cif_values=True, apply_calibration=True, use_untreated_intercept=True)
    expected_h1_eta = (out_core.head1_log_hazards.float() / 1.25) - 0.35
    expected_h2_eta = out_core.head2_log_hazards.float() / 1.25
    assert torch.allclose(out_cal.head1_log_hazards, expected_h1_eta, atol=1e-6)
    assert torch.allclose(out_cal.head2_log_hazards, expected_h2_eta, atol=1e-6)

    # 3) Verify separated state_dict export (permissive base + head3-only CC BY 4.0) round-trips bit-exact
    sep = unified.export_separated_state_dicts()
    assert all(k.startswith(("trunk.", "head1.", "head2.")) for k in sep["base_permissive"])
    assert all(k.startswith("head3.") for k in sep["organotropism_cc_by_4"])
    sep_base_path = tmp_path / "camp1_base_permissive.pt"
    sep_org_path = tmp_path / "camp1_organotropism_cc_by_4.pt"
    torch.save({"arch_config": arch_dict, "model_state_dict": sep["base_permissive"]}, sep_base_path)
    torch.save({"model_state_dict": sep["organotropism_cc_by_4"]}, sep_org_path)

    reloaded = CaMP1.from_checkpoints(sep_base_path, sep_org_path, map_location="cpu")
    with torch.no_grad():
        out_rel = reloaded(batch, compute_cif_values=True)
    assert float((out_rel.head1_cif - out_uni.head1_cif).abs().max().item()) == 0.0
    assert float((out_rel.head3_probs - out_uni.head3_probs).abs().max().item()) == 0.0

    # 4) Base-only load (survival heads only, head3=None) works cleanly
    base_only = CaMP1.from_checkpoints(base_ckpt, organotropism_checkpoint=None, map_location="cpu")
    assert base_only.head3 is None
    with torch.no_grad():
        out_base = base_only(batch, compute_cif_values=True)
    assert out_base.head3_probs is None
    assert float((out_base.head1_cif - out_uni.head1_cif).abs().max().item()) == 0.0

    # 5) Trunk mismatch detection raises RuntimeError when verify_trunk_match=True
    bad_trop_sd = {k: v.clone() for k, v in frozen.state_dict().items()}
    bad_trop_sd["trunk.encoder_norm.weight"] = bad_trop_sd["trunk.encoder_norm.weight"] + 0.01
    bad_trop_ckpt = tmp_path / "bad_tropism.pt"
    torch.save({"arch_config": arch_dict, "model_state_dict": bad_trop_sd}, bad_trop_ckpt)
    with pytest.raises(RuntimeError, match="trunk mismatch"):
        CaMP1.from_checkpoints(base_ckpt, bad_trop_ckpt, map_location="cpu", verify_trunk_match=True)
