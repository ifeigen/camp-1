"""BioBridge masked biological Transformer and decoupled CaMP-1 track wrappers (S5.4).

Grounded strictly on:
- src/contracts.py (entity vocabulary, channel dims, BioBridge hyperparameters, ModelTrack, TokenBatch, ModelOutputs)
- plan.md (§1 HB-V1-1 two-track isolation, §4 S5.4, §6 circuit breakers)
- deep-research-result.md (§2.2 BioBridge ~24.1M-param architecture)

Design invariants:
1. ZERO [MISSING] sentinel tokens: unobserved entities are packed out prior to
   batching; right-padding is masked strictly via TokenBatch.attn_mask so padded
   positions never influence non-padded outputs.
2. EntitySlotGatedPooling fuses any observed subset of modalities (RNA, DNA,
   Proteomics, Phospho, Global, Clinical) per entity slot using TokenBatch.modality_mask
   and NEVER accesses cohort_names, sample_ids, or observed_modality_flags.
3. All PC-CSH hazard/CIF head projections and Head 3 organotropism logits execute
   strictly in torch.float32 (disabling AMP autocast internally).
4. Strict HB-V1-1 two-track checkpoint isolation:
   - CaMP1CoreModel (CAMP1_CORE): trunk + Head 1 + Head 2 (+ optional SSL); forbids Head 3.
   - CaMP1TropismFrozenModel (CAMP1_TROPISM_FROZEN): 100% frozen eval-locked trunk + trainable Head 3.
   - CaMP1TropismForkedModel (CAMP1_TROPISM_FORKED): deep-copied trunk + Head 3 + SSL ablation.
"""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.contracts import (
    BIOBRIDGE_D_FF,
    BIOBRIDGE_D_MODEL,
    BIOBRIDGE_DROP_PATH,
    BIOBRIDGE_DROPOUT,
    BIOBRIDGE_MAX_CANCER_TYPES,
    BIOBRIDGE_N_HEADS,
    BIOBRIDGE_N_LATENTS,
    BIOBRIDGE_N_LAYERS,
    BIOBRIDGE_PERCEIVER_SELF_LAYERS,
    CLINICAL_SCALAR_DIM,
    DNA_CHANNEL_DIM,
    GLOBAL_SCALAR_DIM,
    ModelOutputs,
    ModelTrack,
    Modality,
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
    GradientReversalLayer,
    compute_cif,
    compute_prevalence_logit_bias,
    log_hazards_to_hazards,
)

__all__ = [
    "RMSNorm",
    "DropPath",
    "SwiGLUFFN",
    "PeriodicLinearReLU",
    "SparsePathwayBottleneck",
    "EntitySlotGatedPooling",
    "BioBridgeEncoderLayer",
    "PerceiverIOBridge",
    "ResidualBottleneckAdapter",
    "PCCSHQueryHead",
    "OrganotropismQueryHead",
    "SSLHeads",
    "BioBridgeTrunk",
    "CaMP1CoreModel",
    "CaMP1TropismFrozenModel",
    "CaMP1TropismForkedModel",
]


def _autocast_disabled(tensor: torch.Tensor):
    dev_type = tensor.device.type
    if dev_type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=dev_type, enabled=False)
    return nullcontext()


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computed in float32 for stability."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(dtype=x.dtype) * self.weight


class DropPath(nn.Module):
    """Stochastic Depth (per-sample residual drop path)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob)
        return x * random_tensor / keep_prob


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network (Shazeer 2020)."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        d_ff: int = BIOBRIDGE_D_FF,
        dropout: float = BIOBRIDGE_DROPOUT,
    ) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))


class PeriodicLinearReLU(nn.Module):
    """PLR scalar embedding (Gorishniy et al., NeurIPS 2022).

    Maps scalar inputs x [..., C] via learnable periodic frequencies:
        v = [sin(2*pi*c*x), cos(2*pi*c*x)] -> Linear -> ReLU -> [..., d_out].
    """

    def __init__(
        self,
        in_features: int,
        d_out: int = BIOBRIDGE_D_MODEL,
        n_frequencies: int = 16,
        sigma: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.d_out = int(d_out)
        self.n_frequencies = int(n_frequencies)
        self.frequencies = nn.Parameter(
            torch.randn(self.in_features, self.n_frequencies) * float(sigma)
        )
        self.linear = nn.Linear(self.in_features * 2 * self.n_frequencies, self.d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"PeriodicLinearReLU expected last dim {self.in_features}, got {x.shape[-1]}."
            )
        angles = (2.0 * math.pi) * x.unsqueeze(-1) * self.frequencies
        periodic = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        flat = periodic.reshape(*x.shape[:-1], self.in_features * 2 * self.n_frequencies)
        return F.relu(self.linear(flat))


class SparsePathwayBottleneck(nn.Module):
    """Sparse/padded einsum pathway bottleneck projecting k=8 sub-factors to d_model.

    For each observed pathway entity e in [0, N_PATHWAY_ENTITIES), scatters its
    k-dimensional sub-factor vector into a padded [B, P, K] tensor, applies a
    single fused per-pathway contraction `einsum('bpk,pkd->bpd', x_padded, W)`,
    and gathers strictly the observed pathway slots back to [B, L_obs, d_model].
    Unobserved or non-pathway slots remain identically zero.
    """

    def __init__(
        self,
        n_pathways: int = N_PATHWAY_ENTITIES,
        subfactors_k: int = PATHWAY_BOTTLENECK_K,
        d_model: int = BIOBRIDGE_D_MODEL,
    ) -> None:
        super().__init__()
        self.n_pathways = int(n_pathways)
        self.subfactors_k = int(subfactors_k)
        self.d_model = int(d_model)
        self.weight = nn.Parameter(
            torch.empty(self.n_pathways, self.subfactors_k, self.d_model)
        )
        nn.init.normal_(self.weight, mean=0.0, std=1.0 / math.sqrt(self.subfactors_k * self.d_model))

    def forward(
        self,
        subfactors: torch.Tensor,
        entity_ids: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, k_dim = subfactors.shape
        if k_dim != self.subfactors_k:
            raise ValueError(
                f"SparsePathwayBottleneck expected k={self.subfactors_k}, got {k_dim}."
            )

        out = torch.zeros((bsz, seq_len, self.d_model), dtype=subfactors.dtype, device=subfactors.device)
        is_pathway = valid_mask & (entity_ids >= 0) & (entity_ids < self.n_pathways)
        if not bool(is_pathway.any()):
            return out

        b_idx, l_idx = torch.nonzero(is_pathway, as_tuple=True)
        p_idx = entity_ids[b_idx, l_idx]
        x_padded = torch.zeros(
            (bsz, self.n_pathways, self.subfactors_k),
            dtype=subfactors.dtype,
            device=subfactors.device,
        )
        x_padded = x_padded.index_put((b_idx, p_idx), subfactors[b_idx, l_idx])
        h_padded = torch.einsum(
            "bpk,pkd->bpd", x_padded, self.weight.to(dtype=subfactors.dtype)
        )
        out = out.index_put((b_idx, l_idx), h_padded[b_idx, p_idx])
        return out


class EntitySlotGatedPooling(nn.Module):
    """Fuses any observed modality subset per entity slot into h_e in R^d_model.

    Strictly honors TokenBatch.modality_mask and TokenBatch.attn_mask:
    - ZERO [MISSING] sentinel tokens.
    - Unobserved modalities have exact weight 0.0 and never leak into observed slots.
    - Padded positions (~attn_mask) are zeroed out identically.
    - NEVER reads cohort_names, sample_ids, or observed_modality_flags.
    """

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_total_entities: int = N_TOTAL_ENTITIES,
        n_pathways: int = N_PATHWAY_ENTITIES,
        pathway_k: int = PATHWAY_BOTTLENECK_K,
        max_clinical_cats: int = BIOBRIDGE_MAX_CANCER_TYPES,
        dropout: float = BIOBRIDGE_DROPOUT,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_total_entities = int(n_total_entities)
        self.max_clinical_cats = int(max_clinical_cats)

        self.entity_embed = nn.Embedding(self.n_total_entities, self.d_model)
        self.modality_embed = nn.Embedding(N_MODALITIES, self.d_model)
        self.clinical_cat_embed = nn.Embedding(self.max_clinical_cats, self.d_model)
        nn.init.normal_(self.entity_embed.weight, std=0.02)
        nn.init.normal_(self.modality_embed.weight, std=0.02)
        nn.init.normal_(self.clinical_cat_embed.weight, std=0.02)

        # Pathway bottlenecks for continuous pathway-resolved omics (RNA, Proteomics)
        self.rna_pathway_bottleneck = SparsePathwayBottleneck(
            n_pathways=n_pathways, subfactors_k=pathway_k, d_model=self.d_model
        )
        self.prot_pathway_bottleneck = SparsePathwayBottleneck(
            n_pathways=n_pathways, subfactors_k=pathway_k, d_model=self.d_model
        )

        # PLR scalar encoders per continuous/ordinal modality
        self.rna_scalar_plr = PeriodicLinearReLU(RNA_SCALAR_DIM, self.d_model)
        self.prot_scalar_plr = PeriodicLinearReLU(PROT_SCALAR_DIM, self.d_model)
        self.phospho_scalar_plr = PeriodicLinearReLU(PHOSPHO_SCALAR_DIM, self.d_model)
        self.global_scalar_plr = PeriodicLinearReLU(GLOBAL_SCALAR_DIM, self.d_model)
        self.clinical_scalar_plr = PeriodicLinearReLU(CLINICAL_SCALAR_DIM, self.d_model)

        # Modality-specific projection heads -> R^d_model
        self.rna_proj = nn.Sequential(RMSNorm(self.d_model), nn.Linear(self.d_model, self.d_model))
        self.dna_proj = nn.Sequential(
            nn.Linear(DNA_CHANNEL_DIM, self.d_model),
            RMSNorm(self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.prot_proj = nn.Sequential(RMSNorm(self.d_model), nn.Linear(self.d_model, self.d_model))
        self.phospho_proj = nn.Sequential(
            RMSNorm(self.d_model), nn.Linear(self.d_model, self.d_model)
        )
        self.global_proj = nn.Sequential(
            RMSNorm(self.d_model), nn.Linear(self.d_model, self.d_model)
        )
        self.clinical_proj = nn.Sequential(
            RMSNorm(self.d_model), nn.Linear(self.d_model, self.d_model)
        )

        # Entity-slot modality gating network
        gate_dim = 128
        self.gate_u = nn.Linear(self.d_model, gate_dim, bias=False)
        self.gate_e = nn.Linear(self.d_model, gate_dim, bias=True)
        self.gate_out = nn.Linear(gate_dim, 1, bias=False)

        self.out_proj = nn.Linear(self.d_model, self.d_model)
        self.out_norm = RMSNorm(self.d_model)
        self.dropout = nn.Dropout(dropout)

    def _encode_modality_tokens(
        self, batch: TokenBatch, attn_mask: torch.Tensor, mod_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return stacked modality tokens [B, L, 6, D] and effective_mask [B, L, 6]."""
        bsz, seq_len = batch.entity_ids.shape
        device = batch.entity_ids.device
        dtype = self.entity_embed.weight.dtype

        mod_tokens: list[torch.Tensor] = []
        eff_masks: list[torch.Tensor] = []

        # Helper to index modality embedding cleanly
        mod_ids = torch.arange(N_MODALITIES, device=device)
        mod_embs = self.modality_embed(mod_ids)  # [6, D]

        # 0: RNA
        has_rna_input = (batch.rna_scalar is not None) or (batch.rna_pathway_subfactors is not None)
        m_rna = attn_mask & mod_mask[..., Modality.RNA] if has_rna_input else torch.zeros_like(attn_mask)
        if bool(m_rna.any()):
            h_rna = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
            if batch.rna_scalar is not None:
                h_rna = h_rna + self.rna_scalar_plr(batch.rna_scalar.to(dtype=dtype))
            if batch.rna_pathway_subfactors is not None:
                h_rna = h_rna + self.rna_pathway_bottleneck(
                    batch.rna_pathway_subfactors.to(dtype=dtype), batch.entity_ids, m_rna
                )
            u_rna = (self.rna_proj(h_rna) + mod_embs[Modality.RNA]) * m_rna.unsqueeze(-1).to(dtype=dtype)
        else:
            u_rna = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
        mod_tokens.append(u_rna)
        eff_masks.append(m_rna)

        # 1: DNA
        m_dna = attn_mask & mod_mask[..., Modality.DNA] if batch.dna_features is not None else torch.zeros_like(attn_mask)
        if bool(m_dna.any()):
            u_dna = (
                self.dna_proj(batch.dna_features.to(dtype=dtype)) + mod_embs[Modality.DNA]
            ) * m_dna.unsqueeze(-1).to(dtype=dtype)
        else:
            u_dna = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
        mod_tokens.append(u_dna)
        eff_masks.append(m_dna)

        # 2: PROTEOMICS
        has_prot_input = (batch.prot_scalar is not None) or (batch.prot_pathway_subfactors is not None)
        m_prot = attn_mask & mod_mask[..., Modality.PROTEOMICS] if has_prot_input else torch.zeros_like(attn_mask)
        if bool(m_prot.any()):
            h_prot = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
            if batch.prot_scalar is not None:
                h_prot = h_prot + self.prot_scalar_plr(batch.prot_scalar.to(dtype=dtype))
            if batch.prot_pathway_subfactors is not None:
                h_prot = h_prot + self.prot_pathway_bottleneck(
                    batch.prot_pathway_subfactors.to(dtype=dtype), batch.entity_ids, m_prot
                )
            u_prot = (self.prot_proj(h_prot) + mod_embs[Modality.PROTEOMICS]) * m_prot.unsqueeze(-1).to(dtype=dtype)
        else:
            u_prot = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
        mod_tokens.append(u_prot)
        eff_masks.append(m_prot)

        # 3: PHOSPHO
        m_phos = attn_mask & mod_mask[..., Modality.PHOSPHO] if batch.phospho_scalar is not None else torch.zeros_like(attn_mask)
        if bool(m_phos.any()):
            h_phos = self.phospho_scalar_plr(batch.phospho_scalar.to(dtype=dtype))
            u_phos = (self.phospho_proj(h_phos) + mod_embs[Modality.PHOSPHO]) * m_phos.unsqueeze(-1).to(dtype=dtype)
        else:
            u_phos = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
        mod_tokens.append(u_phos)
        eff_masks.append(m_phos)

        # 4: GLOBAL
        m_glob = attn_mask & mod_mask[..., Modality.GLOBAL] if batch.global_scalar is not None else torch.zeros_like(attn_mask)
        if bool(m_glob.any()):
            h_glob = self.global_scalar_plr(batch.global_scalar.to(dtype=dtype))
            u_glob = (self.global_proj(h_glob) + mod_embs[Modality.GLOBAL]) * m_glob.unsqueeze(-1).to(dtype=dtype)
        else:
            u_glob = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
        mod_tokens.append(u_glob)
        eff_masks.append(m_glob)

        # 5: CLINICAL
        has_clin_input = (batch.clinical_scalar is not None) or (batch.clinical_cat_ids is not None)
        m_clin = attn_mask & mod_mask[..., Modality.CLINICAL] if has_clin_input else torch.zeros_like(attn_mask)
        if bool(m_clin.any()):
            h_clin = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
            if batch.clinical_scalar is not None:
                h_clin = h_clin + self.clinical_scalar_plr(batch.clinical_scalar.to(dtype=dtype))
            if batch.clinical_cat_ids is not None:
                cat_valid = m_clin & (batch.clinical_cat_ids >= 0)
                safe_cats = batch.clinical_cat_ids.clamp(0, self.max_clinical_cats - 1)
                h_cat = self.clinical_cat_embed(safe_cats) * cat_valid.unsqueeze(-1).to(dtype=dtype)
                h_clin = h_clin + h_cat
            u_clin = (self.clinical_proj(h_clin) + mod_embs[Modality.CLINICAL]) * m_clin.unsqueeze(-1).to(dtype=dtype)
        else:
            u_clin = torch.zeros((bsz, seq_len, self.d_model), dtype=dtype, device=device)
        mod_tokens.append(u_clin)
        eff_masks.append(m_clin)

        stacked_u = torch.stack(mod_tokens, dim=2)  # [B, L, 6, D]
        stacked_m = torch.stack(eff_masks, dim=2)   # [B, L, 6]
        return stacked_u, stacked_m

    def forward(self, batch: TokenBatch) -> torch.Tensor:
        """Fuse observed modalities per entity slot into [B, L_obs, d_model]."""
        attn_mask = batch.attn_mask.to(dtype=torch.bool)
        mod_mask = batch.modality_mask.to(dtype=torch.bool)
        safe_entity_ids = batch.entity_ids.clamp(0, self.n_total_entities - 1)
        entity_emb = self.entity_embed(safe_entity_ids)  # [B, L, D]

        stacked_u, effective_mod_mask = self._encode_modality_tokens(batch, attn_mask, mod_mask)

        # Compute entity-conditioned modality gate weights strictly over observed modalities
        gate_hidden = F.silu(self.gate_u(stacked_u) + self.gate_e(entity_emb).unsqueeze(2))
        gate_logits = self.gate_out(gate_hidden).squeeze(-1).float()  # [B, L, 6]

        masked_logits = torch.where(
            effective_mod_mask, gate_logits, torch.full_like(gate_logits, -1e9)
        )
        max_logits = masked_logits.max(dim=-1, keepdim=True).values
        exp_w = torch.exp((masked_logits - max_logits).clamp(min=-80.0, max=0.0)) * effective_mod_mask.float()
        weights = exp_w / exp_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)  # [B, L, 6]

        fused = (weights.to(dtype=stacked_u.dtype).unsqueeze(-1) * stacked_u).sum(dim=2)
        tokens = self.out_norm(self.dropout(self.out_proj(fused)) + entity_emb)
        # Strictly zero out padded positions
        return tokens * attn_mask.unsqueeze(-1).to(dtype=tokens.dtype)


class _QKNormAttention(nn.Module):
    """Multi-head attention with QK-Norm and PyTorch native SDPA (FlashAttention-ready)."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        dropout: float = BIOBRIDGE_DROPOUT,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}.")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout_p = float(dropout)

        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.o_proj = nn.Linear(self.d_model, self.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.out_dropout = nn.Dropout(self.dropout_p)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        kv_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute multi-head attention.

        Args:
            q_in: [B, L_q, D]
            kv_in: [B, L_k, D]
            kv_mask: Optional BoolTensor [B, L_k] where True = valid key, False = pad.
        """
        bsz, l_q, _ = q_in.shape
        l_k = kv_in.shape[1]

        q = self.q_proj(q_in).view(bsz, l_q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(bsz, l_k, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(bsz, l_k, self.n_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        sdpa_mask: Optional[torch.Tensor] = None
        all_empty_row: Optional[torch.Tensor] = None
        if kv_mask is not None:
            kv_bool = kv_mask.to(dtype=torch.bool)
            if not bool(kv_bool.all()):
                any_valid = kv_bool.any(dim=-1)  # [B]
                if not bool(any_valid.all()):
                    all_empty_row = ~any_valid
                    kv_bool = kv_bool.clone()
                    kv_bool[all_empty_row, 0] = True
                # Shape [B, 1, 1, L_k] broadcasts cleanly across heads and queries
                sdpa_mask = kv_bool[:, None, None, :]

        drop_p = self.dropout_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=sdpa_mask, dropout_p=drop_p, is_causal=False
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, l_q, self.d_model)
        out = self.out_dropout(self.o_proj(attn_out))
        if all_empty_row is not None:
            out = out * (~all_empty_row)[:, None, None].to(dtype=out.dtype)
        return out


class BioBridgeEncoderLayer(nn.Module):
    """Pre-RMSNorm, QK-Norm, SwiGLU Transformer layer with SDPA and DropPath."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        d_ff: int = BIOBRIDGE_D_FF,
        dropout: float = BIOBRIDGE_DROPOUT,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = _QKNormAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.drop_path1 = DropPath(drop_path)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.drop_path2 = DropPath(drop_path)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.drop_path1(self.attn(h, h, kv_mask=attn_mask))
        x = x + self.drop_path2(self.ffn(self.norm2(x)))
        if attn_mask is not None:
            x = x * attn_mask.unsqueeze(-1).to(dtype=x.dtype)
        return x


class _CrossAttentionBlock(nn.Module):
    """Pre-RMSNorm QK-Norm Cross-Attention + SwiGLU FFN block."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        d_ff: int = BIOBRIDGE_D_FF,
        dropout: float = BIOBRIDGE_DROPOUT,
        drop_path: float = 0.0,
        include_ffn: bool = True,
    ) -> None:
        super().__init__()
        self.q_norm = RMSNorm(d_model)
        self.kv_norm = RMSNorm(d_model)
        self.attn = _QKNormAttention(d_model=d_model, n_heads=n_heads, dropout=dropout)
        self.drop_path1 = DropPath(drop_path)

        self.include_ffn = bool(include_ffn)
        if self.include_ffn:
            self.ffn_norm = RMSNorm(d_model)
            self.ffn = SwiGLUFFN(d_model=d_model, d_ff=d_ff, dropout=dropout)
            self.drop_path2 = DropPath(drop_path)

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        kv_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q = q + self.drop_path1(self.attn(self.q_norm(q), self.kv_norm(kv), kv_mask=kv_mask))
        if self.include_ffn:
            q = q + self.drop_path2(self.ffn(self.ffn_norm(q)))
        return q


class PerceiverIOBridge(nn.Module):
    """Perceiver IO latent bottleneck (M=64 latents, 1 Cross-Attn + 2 Self-Attn)."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        d_ff: int = BIOBRIDGE_D_FF,
        n_latents: int = BIOBRIDGE_N_LATENTS,
        n_self_layers: int = BIOBRIDGE_PERCEIVER_SELF_LAYERS,
        dropout: float = BIOBRIDGE_DROPOUT,
        drop_path: float = BIOBRIDGE_DROP_PATH,
    ) -> None:
        super().__init__()
        self.n_latents = int(n_latents)
        self.d_model = int(d_model)

        self.latents = nn.Parameter(torch.randn(1, self.n_latents, self.d_model) * 0.02)
        self.cross_block = _CrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            drop_path=drop_path * 0.5,
            include_ffn=True,
        )
        self.self_blocks = nn.ModuleList(
            [
                BioBridgeEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    drop_path=drop_path,
                )
                for _ in range(n_self_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.pool_scorer = nn.Linear(d_model, 1, bias=False)

    def forward(
        self,
        tokens: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (latents [B, M=64, D=384], pooled_z [B, D=384])."""
        bsz = tokens.shape[0]
        z = self.latents.expand(bsz, -1, -1)
        z = self.cross_block(z, tokens, kv_mask=attn_mask)
        for blk in self.self_blocks:
            z = blk(z, attn_mask=None)
        z = self.final_norm(z)

        # Learned attention pooling over the M=64 biological latents
        pool_weights = F.softmax(self.pool_scorer(z).float(), dim=1).to(dtype=z.dtype)
        pooled_z = (z * pool_weights).sum(dim=1)
        return z, pooled_z


class ResidualBottleneckAdapter(nn.Module):
    """2-layer residual per-head adapter (zero-initialized output for safe activation)."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        hidden_dim: int = 192,
        dropout: float = BIOBRIDGE_DROPOUT,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(self.dropout(F.silu(self.fc1(self.norm(x)))))


class PCCSHQueryHead(nn.Module):
    """Decoupled Perceiver IO query head emitting fp32 PC-CSH hazards & CIF (K=2, J=11)."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        num_causes: int = 2,
        num_bins: int = PC_CSH_NUM_BINS,
        knots: Sequence[float] = PC_CSH_KNOTS_YEARS,
        eps: float = PC_CSH_EPS,
        dropout: float = BIOBRIDGE_DROPOUT,
        adapter_hidden_dim: int = 192,
        adapter_active: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_causes = int(num_causes)
        self.num_bins = int(num_bins)
        self.knots = tuple(float(k) for k in knots)
        self.eps = float(eps)
        self.adapter_active = bool(adapter_active)

        self.query = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.cross_block = _CrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            drop_path=0.0,
            include_ffn=False,
        )
        self.adapter = ResidualBottleneckAdapter(
            d_model=d_model, hidden_dim=adapter_hidden_dim, dropout=dropout
        )
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, self.num_causes * self.num_bins)
        # Initialize raw eta slightly negative so initial softplus hazard is modest (~0.1-0.2/yr)
        nn.init.constant_(self.out_proj.bias, -2.0)

    def set_adapter_active(self, active: bool = True) -> None:
        """Activate/deactivate the 2-layer residual adapter (Stage 6B circuit breaker)."""
        self.adapter_active = bool(active)

    def forward(
        self,
        latents: torch.Tensor,
        *,
        compute_cif_values: bool = True,
        eval_times: Optional[Union[Sequence[float], torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        bsz = latents.shape[0]
        q = self.query.expand(bsz, -1, -1)
        h = self.cross_block(q, latents, kv_mask=None).squeeze(1)  # [B, D]
        if self.adapter_active:
            h = self.adapter(h)
        h = self.out_norm(h)

        # Strictly compute hazard logits, positive hazards, and CIF in float32
        with _autocast_disabled(h):
            h_f = h.float()
            raw_eta = F.linear(
                h_f,
                self.out_proj.weight.float(),
                self.out_proj.bias.float() if self.out_proj.bias is not None else None,
            ).view(bsz, self.num_causes, self.num_bins)
            hazards = log_hazards_to_hazards(raw_eta, eps=self.eps)
            cif: Optional[torch.Tensor] = None
            if compute_cif_values:
                times_grid = self.knots if eval_times is None else eval_times
                cif = compute_cif(hazards, eval_times=times_grid, knots=self.knots)
        return raw_eta, hazards, cif


class OrganotropismQueryHead(nn.Module):
    """Head 3 Pan-Cancer Organotropism Perceiver query decoder + 2-layer residual adapter.

    Implements factorized lineage-prior residual:
        logits = lineage_prior_logits + delta
    When lineage_prior_logits is None (or masked to 0 for LOCO/MetMap), outputs pure delta.
    """

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        n_targets: int = N_TROPISM_TARGETS,
        dropout: float = BIOBRIDGE_DROPOUT,
        adapter_hidden_dim: int = 384,
        init_prevalences: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_targets = int(n_targets)

        self.query = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.cross_block = _CrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            drop_path=0.0,
            include_ffn=False,
        )
        self.adapter = ResidualBottleneckAdapter(
            d_model=d_model, hidden_dim=adapter_hidden_dim, dropout=dropout
        )
        self.out_norm = RMSNorm(d_model)
        self.out_proj = nn.Linear(d_model, self.n_targets)

        if init_prevalences is not None:
            self.init_bias_from_prevalences(init_prevalences)

    @torch.no_grad()
    def init_bias_from_prevalences(
        self, prevalences: Union[Sequence[float], torch.Tensor]
    ) -> None:
        """Initialize output bias to exact log(pi / (1 - pi)) prevalence logits."""
        bias = compute_prevalence_logit_bias(prevalences)
        if bias.ndim != 1 or bias.shape[0] != self.n_targets:
            raise ValueError(
                f"Expected {self.n_targets} prevalences, got shape {tuple(bias.shape)}."
            )
        self.out_proj.bias.copy_(bias.to(device=self.out_proj.bias.device, dtype=self.out_proj.bias.dtype))

    def forward(
        self,
        latents: torch.Tensor,
        lineage_prior_logits: Optional[torch.Tensor] = None,
        lineage_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logits [B, 6], probs [B, 6], delta [B, 6]) in float32."""
        bsz = latents.shape[0]
        q = self.query.expand(bsz, -1, -1)
        h = self.cross_block(q, latents, kv_mask=None).squeeze(1)
        h = self.adapter(h)
        h = self.out_norm(h)

        with _autocast_disabled(h):
            h_f = h.float()
            delta = F.linear(
                h_f,
                self.out_proj.weight.float(),
                self.out_proj.bias.float() if self.out_proj.bias is not None else None,
            )
            if lineage_prior_logits is not None:
                prior = lineage_prior_logits.to(device=delta.device, dtype=torch.float32)
                if prior.shape != delta.shape:
                    raise ValueError(
                        f"lineage_prior_logits shape {tuple(prior.shape)} != {tuple(delta.shape)}."
                    )
                if lineage_ids is not None:
                    valid_lin = (lineage_ids.to(device=delta.device) >= 0).unsqueeze(-1)
                    prior = torch.where(valid_lin, prior, torch.zeros_like(prior))
                logits = prior + delta
            else:
                logits = delta
            probs = torch.sigmoid(logits)
        return logits, probs, delta


class SSLHeads(nn.Module):
    """Stage 6A & Forked-Ablation SSL projection, MultiMAE decoders, and Paired-View GRL."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        proj_dim: int = 128,
        n_total_entities: int = N_TOTAL_ENTITIES,
        lambda_adv: float = 0.05,
        dropout: float = BIOBRIDGE_DROPOUT,
    ) -> None:
        super().__init__()
        self.n_total_entities = int(n_total_entities)

        # Contrastive InfoNCE projector
        self.ssl_proj = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, proj_dim),
        )

        # MultiMAE entity-conditioned cross-modal decoder
        self.dec_entity_embed = nn.Embedding(self.n_total_entities, d_model)
        nn.init.normal_(self.dec_entity_embed.weight, std=0.02)
        self.dec_cross = _CrossAttentionBlock(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            drop_path=0.0,
            include_ffn=False,
        )
        self.dec_norm = RMSNorm(d_model)
        self.recon_rna = nn.Linear(d_model, RNA_SCALAR_DIM)
        self.recon_dna = nn.Linear(d_model, DNA_CHANNEL_DIM)
        self.recon_prot = nn.Linear(d_model, PROT_SCALAR_DIM)

        # Paired-View-Only GRL modality discriminator
        self.grl = GradientReversalLayer(lambda_adv=lambda_adv)
        self.mod_disc = nn.Sequential(
            RMSNorm(d_model),
            nn.Linear(d_model, 192),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(192, N_MODALITIES),
        )

    def forward(
        self,
        latents: torch.Tensor,
        pooled_z: torch.Tensor,
        entity_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        proj = F.normalize(self.ssl_proj(pooled_z).float(), dim=-1, eps=1e-8)

        safe_ids = entity_ids.clamp(0, self.n_total_entities - 1)
        q_ent = self.dec_entity_embed(safe_ids)
        dec_h = self.dec_norm(self.dec_cross(q_ent, latents, kv_mask=None))
        if attn_mask is not None:
            dec_h = dec_h * attn_mask.unsqueeze(-1).to(dtype=dec_h.dtype)

        recon_rna = self.recon_rna(dec_h)
        recon_dna = self.recon_dna(dec_h)
        recon_prot = self.recon_prot(dec_h)

        mod_adv_logits = self.mod_disc(self.grl(pooled_z))
        return {
            "ssl_proj": proj,
            "ssl_recon_rna": recon_rna,
            "ssl_recon_dna": recon_dna,
            "ssl_recon_prot": recon_prot,
            "mod_adv_logits": mod_adv_logits,
        }


class BioBridgeTrunk(nn.Module):
    """Shared BioBridge biological encoder trunk: EntitySlotGatedPooling -> 8L Transformer -> PerceiverIO."""

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        n_layers: int = BIOBRIDGE_N_LAYERS,
        d_ff: int = BIOBRIDGE_D_FF,
        n_latents: int = BIOBRIDGE_N_LATENTS,
        n_perceiver_self_layers: int = BIOBRIDGE_PERCEIVER_SELF_LAYERS,
        dropout: float = BIOBRIDGE_DROPOUT,
        drop_path: float = BIOBRIDGE_DROP_PATH,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.input_pooling = EntitySlotGatedPooling(d_model=d_model, dropout=dropout)

        dp_rates = (
            [drop_path * i / max(1, n_layers - 1) for i in range(n_layers)]
            if n_layers > 1
            else [0.0]
        )
        self.encoder_layers = nn.ModuleList(
            [
                BioBridgeEncoderLayer(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    drop_path=dp_rates[i],
                )
                for i in range(n_layers)
            ]
        )
        self.encoder_norm = RMSNorm(d_model)
        self.perceiver = PerceiverIOBridge(
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            n_latents=n_latents,
            n_self_layers=n_perceiver_self_layers,
            dropout=dropout,
            drop_path=drop_path,
        )

    def forward(self, batch: TokenBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode TokenBatch into (latents [B, M=64, D=384], pooled_z [B, D=384])."""
        attn_mask = batch.attn_mask.to(dtype=torch.bool)
        x = self.input_pooling(batch)
        for layer in self.encoder_layers:
            x = layer(x, attn_mask=attn_mask)
        x = self.encoder_norm(x) * attn_mask.unsqueeze(-1).to(dtype=x.dtype)
        return self.perceiver(x, attn_mask=attn_mask)


class CaMP1CoreModel(nn.Module):
    """Track 1 permissive backbone (`CAMP1_CORE`): BioBridge trunk + Head 1 + Head 2 (+ SSL).

    Strictly isolated from Head 3 / MSK-MET gradients per HB-V1-1.
    Inference parameter count (trunk + Head 1 + Head 2, excluding SSL decoders): ~24.1M.
    """

    track: ModelTrack = ModelTrack.CAMP1_CORE

    def __init__(
        self,
        d_model: int = BIOBRIDGE_D_MODEL,
        n_heads: int = BIOBRIDGE_N_HEADS,
        n_layers: int = BIOBRIDGE_N_LAYERS,
        d_ff: int = BIOBRIDGE_D_FF,
        n_latents: int = BIOBRIDGE_N_LATENTS,
        n_perceiver_self_layers: int = BIOBRIDGE_PERCEIVER_SELF_LAYERS,
        dropout: float = BIOBRIDGE_DROPOUT,
        drop_path: float = BIOBRIDGE_DROP_PATH,
        include_ssl_heads: bool = True,
        lambda_adv: float = 0.05,
        head_adapters_active: bool = False,
    ) -> None:
        super().__init__()
        self.track = ModelTrack.CAMP1_CORE
        self.trunk = BioBridgeTrunk(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            d_ff=d_ff,
            n_latents=n_latents,
            n_perceiver_self_layers=n_perceiver_self_layers,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.head1 = PCCSHQueryHead(
            d_model=d_model,
            n_heads=n_heads,
            num_causes=2,
            num_bins=PC_CSH_NUM_BINS,
            dropout=dropout,
            adapter_active=head_adapters_active,
        )
        self.head2 = PCCSHQueryHead(
            d_model=d_model,
            n_heads=n_heads,
            num_causes=2,
            num_bins=PC_CSH_NUM_BINS,
            dropout=dropout,
            adapter_active=head_adapters_active,
        )
        self.ssl_heads: Optional[SSLHeads] = (
            SSLHeads(d_model=d_model, n_heads=n_heads, lambda_adv=lambda_adv, dropout=dropout)
            if include_ssl_heads
            else None
        )

    def activate_head_adapters(self, freeze_trunk: bool = False) -> None:
        """Activate Head 1 & Head 2 residual adapters (Stage 6B gradient-conflict circuit breaker)."""
        self.head1.set_adapter_active(True)
        self.head2.set_adapter_active(True)
        if freeze_trunk:
            for p in self.trunk.parameters():
                p.requires_grad = False

    def count_parameters(self, include_ssl: bool = False) -> int:
        """Return exact parameter count (inference-only by default, excluding SSL heads)."""
        total = (
            sum(p.numel() for p in self.trunk.parameters())
            + sum(p.numel() for p in self.head1.parameters())
            + sum(p.numel() for p in self.head2.parameters())
        )
        if include_ssl and self.ssl_heads is not None:
            total += sum(p.numel() for p in self.ssl_heads.parameters())
        return total

    def parameter_breakdown(self) -> dict[str, int]:
        """Return per-component parameter counts for audit/telemetry."""
        breakdown = {
            "input_pooling": sum(p.numel() for p in self.trunk.input_pooling.parameters()),
            "encoder_8l": sum(p.numel() for p in self.trunk.encoder_layers.parameters())
            + sum(p.numel() for p in self.trunk.encoder_norm.parameters()),
            "perceiver_bridge": sum(p.numel() for p in self.trunk.perceiver.parameters()),
            "head1_dmfs": sum(p.numel() for p in self.head1.parameters()),
            "head2_rfs_pfi": sum(p.numel() for p in self.head2.parameters()),
        }
        breakdown["inference_total"] = sum(breakdown.values())
        breakdown["ssl_heads"] = (
            sum(p.numel() for p in self.ssl_heads.parameters())
            if self.ssl_heads is not None
            else 0
        )
        breakdown["training_total"] = breakdown["inference_total"] + breakdown["ssl_heads"]
        return breakdown

    def forward(
        self,
        batch: TokenBatch,
        *,
        compute_ssl: bool = False,
        compute_cif_values: bool = True,
        eval_times: Optional[Union[Sequence[float], torch.Tensor]] = None,
        run_head3: bool = False,
    ) -> ModelOutputs:
        if run_head3:
            raise RuntimeError(
                "CaMP1CoreModel (ModelTrack.CAMP1_CORE) strictly refuses Head 3 execution/gradients "
                "(HB-V1-1). Wrap with CaMP1TropismFrozenModel or CaMP1TropismForkedModel."
            )

        latents, pooled_z = self.trunk(batch)
        h1_eta, h1_haz, h1_cif = self.head1(
            latents, compute_cif_values=compute_cif_values, eval_times=eval_times
        )
        h2_eta, h2_haz, h2_cif = self.head2(
            latents, compute_cif_values=compute_cif_values, eval_times=eval_times
        )

        ssl_out: dict[str, Optional[torch.Tensor]] = {
            "ssl_proj": None,
            "ssl_recon_rna": None,
            "ssl_recon_dna": None,
            "ssl_recon_prot": None,
            "mod_adv_logits": None,
        }
        if compute_ssl:
            if self.ssl_heads is None:
                raise RuntimeError("compute_ssl=True requested, but include_ssl_heads=False.")
            ssl_out = self.ssl_heads(latents, pooled_z, batch.entity_ids, attn_mask=batch.attn_mask)

        return ModelOutputs(
            latents=latents,
            pooled_z=pooled_z,
            head1_log_hazards=h1_eta,
            head1_hazards=h1_haz,
            head1_cif=h1_cif,
            head2_log_hazards=h2_eta,
            head2_hazards=h2_haz,
            head2_cif=h2_cif,
            ssl_proj=ssl_out["ssl_proj"],
            ssl_recon_rna=ssl_out["ssl_recon_rna"],
            ssl_recon_dna=ssl_out["ssl_recon_dna"],
            ssl_recon_prot=ssl_out["ssl_recon_prot"],
            mod_adv_logits=ssl_out["mod_adv_logits"],
        )


class CaMP1TropismFrozenModel(nn.Module):
    """Track 2 primary Head 3 wrapper (`CAMP1_TROPISM_FROZEN`) per HB-V1-1.

    Locks the wrapped CaMP1CoreModel trunk 100% frozen (requires_grad=False,
    eval mode permanently enforced, no_grad forward). ONLY Head 3 Perceiver
    query + 2-layer residual adapter are trainable.
    """

    track: ModelTrack = ModelTrack.CAMP1_TROPISM_FROZEN

    def __init__(
        self,
        core_model: CaMP1CoreModel,
        n_heads: int = BIOBRIDGE_N_HEADS,
        dropout: float = BIOBRIDGE_DROPOUT,
        adapter_hidden_dim: int = 384,
        init_prevalences: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.track = ModelTrack.CAMP1_TROPISM_FROZEN
        self.trunk = core_model.trunk
        self._lock_trunk()

        self.head3 = OrganotropismQueryHead(
            d_model=self.trunk.d_model,
            n_heads=n_heads,
            n_targets=N_TROPISM_TARGETS,
            dropout=dropout,
            adapter_hidden_dim=adapter_hidden_dim,
            init_prevalences=init_prevalences,
        )

    def _lock_trunk(self) -> None:
        self.trunk.eval()
        for p in self.trunk.parameters():
            p.requires_grad = False
            p.grad = None

    def train(self, mode: bool = True) -> "CaMP1TropismFrozenModel":
        super().train(mode)
        # Always keep trunk permanently locked in eval() mode
        self.trunk.eval()
        return self

    def assert_trunk_frozen(self) -> None:
        """Hard-assert that every trunk parameter is frozen and trunk is in eval() mode."""
        for mod_name, mod in self.trunk.named_modules():
            if mod.training:
                raise RuntimeError(
                    f"CaMP1TropismFrozenModel trunk submodule {mod_name!r} is in training mode!"
                )
        for name, param in self.trunk.named_parameters():
            if param.requires_grad:
                raise RuntimeError(
                    f"CaMP1TropismFrozenModel trunk parameter {name!r} has requires_grad=True!"
                )
            if param.grad is not None:
                raise RuntimeError(
                    f"CaMP1TropismFrozenModel trunk parameter {name!r} has non-None grad!"
                )

    def trainable_parameters(self):
        """Yield exclusively trainable Head 3 parameters."""
        return self.head3.parameters()

    def init_head3_bias(self, prevalences: Union[Sequence[float], torch.Tensor]) -> None:
        self.head3.init_bias_from_prevalences(prevalences)

    def forward(self, batch: TokenBatch) -> ModelOutputs:
        self.assert_trunk_frozen()
        with torch.no_grad():
            latents, pooled_z = self.trunk(batch)
        # Detach explicitly as a belt-and-suspenders guard
        latents = latents.detach()
        pooled_z = pooled_z.detach()

        logits, probs, delta = self.head3(
            latents,
            lineage_prior_logits=batch.lineage_prior_logits,
            lineage_ids=batch.lineage_ids,
        )
        return ModelOutputs(
            latents=latents,
            pooled_z=pooled_z,
            head3_logits=logits,
            head3_probs=probs,
            head3_delta=delta,
        )


class CaMP1TropismForkedModel(nn.Module):
    """Track 2 secondary ablation (`CAMP1_TROPISM_FORKED`) per HB-V1-1.

    Deep-copies a CaMP1CoreModel trunk (never mutating the source checkpoint)
    for co-regularized Head 3 + paired cross-modal SSL fine-tuning.
    """

    track: ModelTrack = ModelTrack.CAMP1_TROPISM_FORKED

    def __init__(
        self,
        core_model: CaMP1CoreModel,
        n_heads: int = BIOBRIDGE_N_HEADS,
        dropout: float = BIOBRIDGE_DROPOUT,
        adapter_hidden_dim: int = 384,
        init_prevalences: Optional[Sequence[float]] = None,
        lambda_adv: float = 0.05,
    ) -> None:
        super().__init__()
        self.track = ModelTrack.CAMP1_TROPISM_FORKED
        # Deep-copy trunk & SSL heads so source CaMP1CoreModel is NEVER mutated
        self.trunk = copy.deepcopy(core_model.trunk)
        for p in self.trunk.parameters():
            p.requires_grad = True
            p.grad = None

        if core_model.ssl_heads is not None:
            self.ssl_heads = copy.deepcopy(core_model.ssl_heads)
            for p in self.ssl_heads.parameters():
                p.requires_grad = True
                p.grad = None
        else:
            self.ssl_heads = SSLHeads(
                d_model=self.trunk.d_model,
                n_heads=n_heads,
                lambda_adv=lambda_adv,
                dropout=dropout,
            )

        self.head3 = OrganotropismQueryHead(
            d_model=self.trunk.d_model,
            n_heads=n_heads,
            n_targets=N_TROPISM_TARGETS,
            dropout=dropout,
            adapter_hidden_dim=adapter_hidden_dim,
            init_prevalences=init_prevalences,
        )

    def init_head3_bias(self, prevalences: Union[Sequence[float], torch.Tensor]) -> None:
        self.head3.init_bias_from_prevalences(prevalences)

    def forward(
        self,
        batch: TokenBatch,
        *,
        compute_ssl: bool = True,
    ) -> ModelOutputs:
        latents, pooled_z = self.trunk(batch)
        logits, probs, delta = self.head3(
            latents,
            lineage_prior_logits=batch.lineage_prior_logits,
            lineage_ids=batch.lineage_ids,
        )

        ssl_out: dict[str, Optional[torch.Tensor]] = {
            "ssl_proj": None,
            "ssl_recon_rna": None,
            "ssl_recon_dna": None,
            "ssl_recon_prot": None,
            "mod_adv_logits": None,
        }
        if compute_ssl:
            ssl_out = self.ssl_heads(latents, pooled_z, batch.entity_ids, attn_mask=batch.attn_mask)

        return ModelOutputs(
            latents=latents,
            pooled_z=pooled_z,
            head3_logits=logits,
            head3_probs=probs,
            head3_delta=delta,
            ssl_proj=ssl_out["ssl_proj"],
            ssl_recon_rna=ssl_out["ssl_recon_rna"],
            ssl_recon_dna=ssl_out["ssl_recon_dna"],
            ssl_recon_prot=ssl_out["ssl_recon_prot"],
            mod_adv_logits=ssl_out["mod_adv_logits"],
        )
