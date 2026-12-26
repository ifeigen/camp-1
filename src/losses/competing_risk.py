"""Competing-risk PC-CSH, Head 3 BCE, cross-modal SSL losses, and telemetry (S5.3).

Grounded strictly on:
- src/contracts.py (PC_CSH_KNOTS_YEARS, PC_CSH_NUM_BINS, PC_CSH_EPS, channel dims)
- plan.md (§1, §4 S5.3, §6) & deep-research-result.md (§2.2, §3.1)

Design invariants:
1. PiecewiseConstantCSHLoss and CIF computation execute strictly in torch.float32
   with AMP autocast explicitly disabled inside the loss/CIF scope.
2. Exact continuous-time NLL with knots (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5,
   10.0, 15.0) yr -> J=11 bins, supporting K=2 competing risk and K=1 survival.
3. Closed-form CIF guarantees 0 <= F_k <= 1, monotonicity in tau, and sum_k F_k <= 1.
4. Head 3 uses strictly proper unweighted BCEWithLogitsLoss (never Focal Loss).
5. Asymmetric SSL distillation strictly detaches teacher RNA/Multi latents so
   low-entropy DNA panels never compress RNA representations.
6. GradientReversalLayer enforces lambda_adv <= 0.05 and operates strictly over
   paired views of the same patient.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Iterable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.contracts import (
    DNA_CHANNEL_DIM,
    PC_CSH_EPS,
    PC_CSH_KNOTS_YEARS,
    PC_CSH_NUM_BINS,
)

__all__ = [
    "PiecewiseConstantCSHLoss",
    "log_hazards_to_hazards",
    "compute_cif",
    "compute_total_event_prob",
    "Head3OrganotropismBCELoss",
    "compute_prevalence_logit_bias",
    "GradientReversalLayer",
    "gradient_reversal",
    "CrossModalSSLLoss",
    "compute_effective_rank",
    "compute_gradient_cosine",
]


def _autocast_disabled(tensor: torch.Tensor):
    """Return a context manager disabling AMP autocast for tensor's device."""
    dev_type = tensor.device.type
    if dev_type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=dev_type, enabled=False)
    return nullcontext()


def _build_bin_bounds(
    knots: Sequence[float],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build float32 (knots, bin_starts, bin_ends) tensors for J = len(knots) + 1 bins."""
    knots_t = torch.as_tensor(knots, dtype=torch.float32, device=device)
    if knots_t.ndim != 1 or knots_t.numel() < 1:
        raise ValueError("knots must be a non-empty 1D sequence of strictly increasing times.")
    if not bool(torch.all(knots_t > 0.0)):
        raise ValueError("All knots must be strictly positive.")
    if knots_t.numel() > 1 and not bool(torch.all(knots_t[1:] > knots_t[:-1])):
        raise ValueError("knots must be strictly increasing.")

    zero = torch.zeros(1, dtype=torch.float32, device=device)
    inf = torch.full((1,), float("inf"), dtype=torch.float32, device=device)
    bin_starts = torch.cat([zero, knots_t], dim=0)
    bin_ends = torch.cat([knots_t, inf], dim=0)
    return knots_t, bin_starts, bin_ends


def _compute_exposure(
    times: torch.Tensor,
    bin_starts: torch.Tensor,
    bin_ends: torch.Tensor,
) -> torch.Tensor:
    """Compute exact per-bin exposure Delta_{..., j} = clamp(min(t, t_end_j) - t_start_j, 0)."""
    t_fp32 = times.to(dtype=torch.float32).clamp(min=0.0)
    upper = torch.minimum(t_fp32.unsqueeze(-1), bin_ends)
    return (upper - bin_starts).clamp(min=0.0)


def _resolve_active_causes(
    batch_size: int,
    num_causes_dim: int,
    device: torch.device,
    active_causes: Optional[torch.Tensor] = None,
    num_causes: Optional[Union[int, torch.Tensor]] = None,
) -> torch.Tensor:
    """Resolve a float32 [B, K] active-cause indicator mask."""
    mask = torch.ones((batch_size, num_causes_dim), dtype=torch.bool, device=device)

    if active_causes is not None:
        ac = torch.as_tensor(active_causes, dtype=torch.bool, device=device)
        if ac.ndim == 1:
            if ac.shape[0] != num_causes_dim:
                raise ValueError(
                    f"active_causes length {ac.shape[0]} != K={num_causes_dim}."
                )
            ac = ac.unsqueeze(0).expand(batch_size, -1)
        elif ac.ndim == 2:
            if ac.shape != (batch_size, num_causes_dim):
                raise ValueError(
                    f"active_causes shape {tuple(ac.shape)} != ({batch_size}, {num_causes_dim})."
                )
        else:
            raise ValueError("active_causes must be 1D [K] or 2D [B, K].")
        mask = mask & ac

    if num_causes is not None:
        cause_idx = torch.arange(num_causes_dim, device=device).unsqueeze(0)  # [1, K]
        if isinstance(num_causes, int):
            if num_causes < 1 or num_causes > num_causes_dim:
                raise ValueError(
                    f"num_causes={num_causes} out of range [1, {num_causes_dim}]."
                )
            nc_mask = cause_idx < num_causes
            mask = mask & nc_mask.expand(batch_size, -1)
        else:
            nc = torch.as_tensor(num_causes, dtype=torch.long, device=device)
            if nc.ndim != 1 or nc.shape[0] != batch_size:
                raise ValueError(
                    f"num_causes tensor shape {tuple(nc.shape)} != ({batch_size},)."
                )
            mask = mask & (cause_idx < nc.unsqueeze(1))

    return mask.to(dtype=torch.float32)


def log_hazards_to_hazards(
    raw_eta: torch.Tensor,
    eps: float = PC_CSH_EPS,
) -> torch.Tensor:
    """Convert raw log-hazard logits eta to strictly positive fp32 hazards.

    lambda_{j, k} = softplus(eta_{j, k}) + eps
    """
    with _autocast_disabled(raw_eta):
        return F.softplus(raw_eta.to(dtype=torch.float32)) + float(eps)


def compute_cif(
    hazards: torch.Tensor,
    eval_times: Union[float, Sequence[float], torch.Tensor],
    knots: Sequence[float] = PC_CSH_KNOTS_YEARS,
    active_causes: Optional[torch.Tensor] = None,
    num_causes: Optional[Union[int, torch.Tensor]] = None,
) -> torch.Tensor:
    """Compute exact closed-form competing-risk CIF F_k(tau | z) in float32.

    Formula:
        F_k(tau | z) = sum_j S(t_{j-1} | z) * lambda_{j, k} * (1 - exp(-Lambda_j * Delta_{tau, j})) / Lambda_j

    Args:
        hazards: Strictly positive hazards of shape [B, K, J] (or [B, J] for K=1).
        eval_times: Evaluation horizon(s) tau in years: scalar, [T], or [B, T].
        knots: Knot boundaries in years (default PC_CSH_KNOTS_YEARS -> J=11).
        active_causes: Optional [K] or [B, K] bool/float mask of active causes.
        num_causes: Optional int or [B] long tensor of active cause counts.

    Returns:
        Float32 CIF tensor of shape [B, K, T] (or [B, K] if eval_times is 0D scalar).
        Guarantees 0 <= F_k <= 1, monotonicity in tau, and sum_k F_k <= 1.
    """
    with _autocast_disabled(hazards):
        if hazards.ndim == 2:
            haz_f = hazards.to(dtype=torch.float32).unsqueeze(1)
        elif hazards.ndim == 3:
            haz_f = hazards.to(dtype=torch.float32)
        else:
            raise ValueError(f"Expected hazards shape [B, K, J] or [B, J], got {tuple(hazards.shape)}.")

        bsz, k_dim, j_dim = haz_f.shape
        knots_t, bin_starts, bin_ends = _build_bin_bounds(knots, device=haz_f.device)
        expected_bins = knots_t.numel() + 1
        if j_dim != expected_bins:
            raise ValueError(f"hazards has J={j_dim} bins, expected {expected_bins} for given knots.")

        active_mask = _resolve_active_causes(
            batch_size=bsz,
            num_causes_dim=k_dim,
            device=haz_f.device,
            active_causes=active_causes,
            num_causes=num_causes,
        )
        haz_active = haz_f * active_mask.unsqueeze(-1)  # [B, K, J]
        total_hazard = haz_active.sum(dim=1)  # [B, J]

        # Exact overall survival at the left boundary t_{j-1} of every bin j.
        # Only bounded bins 0..J-2 contribute to S(t_{j-1}), avoiding any inf * 0.
        bounded_widths = knots_t - bin_starts[:-1]  # [J-1]
        cum_h_bounded = torch.cumsum(
            total_hazard[:, :-1] * bounded_widths.unsqueeze(0), dim=-1
        )  # [B, J-1]
        zeros_col = torch.zeros((bsz, 1), dtype=torch.float32, device=haz_f.device)
        cum_h_start = torch.cat([zeros_col, cum_h_bounded], dim=-1)  # [B, J]
        surv_start = torch.exp(-cum_h_start)  # [B, J] in (0, 1]

        tau_t = torch.as_tensor(eval_times, dtype=torch.float32, device=haz_f.device)
        scalar_eval = tau_t.ndim == 0
        if scalar_eval:
            tau_t = tau_t.reshape(1)

        if tau_t.ndim == 1:
            # Shared evaluation grid [T] -> [1, T, J]
            delta_tau = _compute_exposure(tau_t, bin_starts, bin_ends).unsqueeze(0)
        elif tau_t.ndim == 2:
            if tau_t.shape[0] != bsz:
                raise ValueError(
                    f"2D eval_times batch size {tau_t.shape[0]} != hazards batch size {bsz}."
                )
            delta_tau = _compute_exposure(tau_t, bin_starts, bin_ends)  # [B, T, J]
        else:
            raise ValueError("eval_times must be scalar, 1D [T], or 2D [B, T].")

        # (1 - exp(-Lambda_j * Delta_{tau, j})) using -expm1 for small-x accuracy
        interval_event_prob = -torch.expm1(-total_hazard.unsqueeze(1) * delta_tau)  # [B, T, J]

        # Factorize lambda_{j, k} / Lambda_j so sum_k cause_frac == 1 wherever Lambda_j > 0
        cause_frac = torch.where(
            total_hazard.unsqueeze(1) > 0.0,
            haz_active / total_hazard.unsqueeze(1).clamp(min=1e-12),
            torch.zeros_like(haz_active),
        )  # [B, K, J]

        cif = torch.einsum("bj,bkj,btj->bkt", surv_start, cause_frac, interval_event_prob)
        cif = cif.clamp(min=0.0)

        # Guard against 1-ULP float32 rounding overshoot when cumulative hazard is huge
        total_cif = cif.sum(dim=1, keepdim=True)
        cif = torch.where(total_cif > 1.0, cif / total_cif.clamp(min=1e-12), cif)

        if scalar_eval:
            return cif.squeeze(-1)
        return cif


def compute_total_event_prob(cif: torch.Tensor) -> torch.Tensor:
    """Compute total event probability 1 - S(tau) = sum_k F_k(tau).

    Used e.g. for GSE25066 DRFS (composite DM or death = F_1(tau) + F_2(tau)).
    Expects cif of shape [B, K, T] (or [B, K] for single horizon) and sums over K.
    """
    with _autocast_disabled(cif):
        cif_f = cif.to(dtype=torch.float32)
        if cif_f.ndim == 3:
            return cif_f.sum(dim=1).clamp(0.0, 1.0)
        if cif_f.ndim == 2:
            return cif_f.sum(dim=1).clamp(0.0, 1.0)
        raise ValueError(f"Expected cif shape [B, K, T] or [B, K], got {tuple(cif_f.shape)}.")


class PiecewiseConstantCSHLoss(nn.Module):
    """Exact continuous-time Piecewise-Constant Cause-Specific Hazard (PC-CSH) NLL.

    Strictly computed in float32 (AMP autocast explicitly disabled internally).
    Default knots from src.contracts.PC_CSH_KNOTS_YEARS yield J = 11 bins:
        [0, 0.5], (0.5, 1.0], ..., (10.0, 15.0], (15.0, +inf).

    Supports both K=2 competing risks (cause 1 = DM/PFS, cause 2 = competing death)
    and K=1 standard survival via optional active_causes or num_causes.
    """

    def __init__(
        self,
        knots: Sequence[float] = PC_CSH_KNOTS_YEARS,
        eps: float = PC_CSH_EPS,
    ) -> None:
        super().__init__()
        knots_t, bin_starts, bin_ends = _build_bin_bounds(knots, device=torch.device("cpu"))
        self.register_buffer("knots", knots_t)
        self.register_buffer("bin_starts", bin_starts)
        self.register_buffer("bin_ends", bin_ends)
        self.eps = float(eps)
        self.num_bins = int(knots_t.numel() + 1)
        self.knots_tuple = tuple(float(k) for k in knots)

    def raw_to_hazards(self, raw_eta: torch.Tensor) -> torch.Tensor:
        """Transform raw log-hazard outputs into strictly positive fp32 hazards."""
        return log_hazards_to_hazards(raw_eta, eps=self.eps)

    def compute_cif(
        self,
        hazards: torch.Tensor,
        eval_times: Union[float, Sequence[float], torch.Tensor],
        active_causes: Optional[torch.Tensor] = None,
        num_causes: Optional[Union[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Compute exact closed-form CIF F_k(tau | z) in float32."""
        return compute_cif(
            hazards=hazards,
            eval_times=eval_times,
            knots=self.knots_tuple,
            active_causes=active_causes,
            num_causes=num_causes,
        )

    @staticmethod
    def compute_total_event_prob(cif: torch.Tensor) -> torch.Tensor:
        """Compute 1 - S(tau) = sum_k F_k(tau) in float32."""
        return compute_total_event_prob(cif)

    def forward(
        self,
        raw_eta: torch.Tensor,
        times: torch.Tensor,
        events: torch.Tensor,
        *,
        active_causes: Optional[torch.Tensor] = None,
        num_causes: Optional[Union[int, torch.Tensor]] = None,
        sample_mask: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute exact continuous-time PC-CSH negative log-likelihood in float32.

        Args:
            raw_eta: Raw hazard logits [B, K, J] (or [B, J] for K=1).
            times: Observed event/censoring times in years [B], non-negative.
            events: Integer event indicators [B]: 0=censored, 1..K=cause 1..K.
            active_causes: Optional bool/float mask [K] or [B, K] of active causes.
            num_causes: Optional int or [B] long tensor (e.g. 1 for K=1, 2 for K=2).
            sample_mask: Optional bool/float mask [B] selecting valid samples.
            sample_weight: Optional non-negative per-sample weights [B].
            reduction: 'mean', 'sum', or 'none'.
        """
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction!r}.")

        with _autocast_disabled(raw_eta):
            if raw_eta.ndim == 2:
                eta_f = raw_eta.to(dtype=torch.float32).unsqueeze(1)
            elif raw_eta.ndim == 3:
                eta_f = raw_eta.to(dtype=torch.float32)
            else:
                raise ValueError(
                    f"Expected raw_eta shape [B, K, J] or [B, J], got {tuple(raw_eta.shape)}."
                )

            bsz, k_dim, j_dim = eta_f.shape
            if j_dim != self.num_bins:
                raise ValueError(f"Expected J={self.num_bins} bins, got J={j_dim}.")

            times_f = times.to(device=eta_f.device, dtype=torch.float32)
            events_l = events.to(device=eta_f.device, dtype=torch.long)
            if times_f.shape != (bsz,) or events_l.shape != (bsz,):
                raise ValueError(
                    f"times {tuple(times_f.shape)} and events {tuple(events_l.shape)} must match batch size {bsz}."
                )

            knots = self.knots.to(device=eta_f.device, dtype=torch.float32)
            bin_starts = self.bin_starts.to(device=eta_f.device, dtype=torch.float32)
            bin_ends = self.bin_ends.to(device=eta_f.device, dtype=torch.float32)

            hazards = F.softplus(eta_f) + self.eps  # [B, K, J]
            active_mask = _resolve_active_causes(
                batch_size=bsz,
                num_causes_dim=k_dim,
                device=eta_f.device,
                active_causes=active_causes,
                num_causes=num_causes,
            )  # [B, K]

            # Build per-sample effective weights first so masked-out rows never fail validation
            weights = torch.ones((bsz,), dtype=torch.float32, device=eta_f.device)
            if sample_mask is not None:
                sm = sample_mask.to(device=eta_f.device, dtype=torch.bool)
                if sm.shape != (bsz,):
                    raise ValueError(f"sample_mask shape {tuple(sm.shape)} != ({bsz},).")
                weights = weights * sm.to(dtype=torch.float32)
            if sample_weight is not None:
                sw = sample_weight.to(device=eta_f.device, dtype=torch.float32)
                if sw.shape != (bsz,):
                    raise ValueError(f"sample_weight shape {tuple(sw.shape)} != ({bsz},).")
                weights = weights * sw.clamp(min=0.0)

            valid_row = weights > 0.0
            has_event = (events_l > 0) & valid_row
            if bool(has_event.any()):
                ev_vals = events_l[has_event]
                if bool((ev_vals > k_dim).any()):
                    raise ValueError(
                        f"Observed event code exceeds K={k_dim}: max={int(ev_vals.max().item())}."
                    )
                ev_causes = ev_vals - 1
                ev_active = active_mask[has_event, ev_causes]
                if bool((ev_active <= 0.0).any()):
                    raise ValueError(
                        "Observed event refers to a cause disabled by active_causes/num_causes."
                    )

            # Total cause-specific hazard Lambda_j = sum_k active_k * lambda_{j, k}
            total_hazard = (hazards * active_mask.unsqueeze(-1)).sum(dim=1)  # [B, J]

            # Exact bin exposures Delta_{i, j} and bin index j(i) for right-closed bins
            t_clamped = times_f.clamp(min=0.0)
            delta = _compute_exposure(t_clamped, bin_starts, bin_ends)  # [B, J]
            cum_hazard_integral = (delta * total_hazard).sum(dim=-1)  # [B]

            # Event log-hazard term I(E_i > 0) * log(lambda_{j(i), E_i})
            bin_idx = torch.searchsorted(knots, t_clamped, right=False).clamp(0, j_dim - 1)
            cause_idx = (events_l - 1).clamp(0, k_dim - 1)
            batch_idx = torch.arange(bsz, device=eta_f.device)
            event_hazards = hazards[batch_idx, cause_idx, bin_idx]
            event_indicator = (events_l > 0).to(dtype=torch.float32)
            log_event_term = event_indicator * torch.log(event_hazards)

            nll = cum_hazard_integral - log_event_term  # [B]

            if reduction == "none":
                return nll * weights
            if reduction == "sum":
                return (nll * weights).sum()

            denom = weights.sum()
            if float(denom.item()) <= 0.0:
                return eta_f.sum() * 0.0
            return (nll * weights).sum() / denom


def compute_prevalence_logit_bias(
    prevalences: Union[float, Sequence[float], torch.Tensor],
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute exact prevalence logit bias b_0 = log(pi / (1 - pi)) in float32."""
    pi = torch.as_tensor(prevalences, dtype=torch.float32)
    pi = pi.clamp(min=float(eps), max=1.0 - float(eps))
    return torch.log(pi / (1.0 - pi))


class Head3OrganotropismBCELoss(nn.Module):
    """Strictly proper unweighted BCEWithLogitsLoss for Head 3 organotropism.

    Never uses Focal Loss or pos_weight (preserving calibrated probabilities).
    Supports per-target and per-sample validity masks (e.g., excluding
    UNSPECIFIED-only primaries or unmapped organs).
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        *,
        target_mask: Optional[torch.Tensor] = None,
        sample_mask: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction: {reduction!r}.")

        with _autocast_disabled(logits):
            logits_f = logits.to(dtype=torch.float32)
            targets_f = targets.to(device=logits_f.device, dtype=torch.float32)
            if logits_f.shape != targets_f.shape:
                raise ValueError(
                    f"logits shape {tuple(logits_f.shape)} != targets shape {tuple(targets_f.shape)}."
                )

            valid = torch.isfinite(targets_f)
            if target_mask is not None:
                tm = target_mask.to(device=logits_f.device, dtype=torch.bool)
                if tm.shape != logits_f.shape:
                    raise ValueError(
                        f"target_mask shape {tuple(tm.shape)} != logits shape {tuple(logits_f.shape)}."
                    )
                valid = valid & tm

            if sample_mask is not None:
                sm = sample_mask.to(device=logits_f.device, dtype=torch.bool)
                if sm.ndim != 1 or sm.shape[0] != logits_f.shape[0]:
                    raise ValueError(
                        f"sample_mask shape {tuple(sm.shape)} != ({logits_f.shape[0]},)."
                    )
                valid = valid & sm.unsqueeze(-1)

            safe_targets = torch.where(valid, targets_f, torch.zeros_like(targets_f))
            bce = F.binary_cross_entropy_with_logits(
                logits_f, safe_targets, reduction="none"
            )
            valid_f = valid.to(dtype=torch.float32)
            masked_bce = bce * valid_f

            if reduction == "none":
                return masked_bce
            if reduction == "sum":
                return masked_bce.sum()

            denom = valid_f.sum()
            if float(denom.item()) <= 0.0:
                return logits_f.sum() * 0.0
            return masked_bce.sum() / denom


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_adv: float) -> torch.Tensor:
        ctx.lambda_adv = float(lambda_adv)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_adv * grad_output, None


def gradient_reversal(x: torch.Tensor, lambda_adv: float = 0.05) -> torch.Tensor:
    """Apply Gradient Reversal with scale lambda_adv (strictly <= 0.05)."""
    if lambda_adv < 0.0 or lambda_adv > 0.05:
        raise ValueError(f"lambda_adv must be in [0.0, 0.05], got {lambda_adv}.")
    return _GradientReversalFn.apply(x, lambda_adv)


class GradientReversalLayer(nn.Module):
    """Paired-View-Only Gradient Reversal Layer with strict lambda_adv <= 0.05 cap."""

    MAX_LAMBDA_ADV: float = 0.05

    def __init__(self, lambda_adv: float = 0.05) -> None:
        super().__init__()
        self.set_lambda(lambda_adv)

    def set_lambda(self, lambda_adv: float) -> None:
        val = float(lambda_adv)
        if val < 0.0 or val > self.MAX_LAMBDA_ADV:
            raise ValueError(
                f"lambda_adv must satisfy 0.0 <= lambda_adv <= {self.MAX_LAMBDA_ADV}, got {val}."
            )
        self.lambda_adv = val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFn.apply(x, self.lambda_adv)


class CrossModalSSLLoss(nn.Module):
    """Cross-modal SSL alignment loss suite for CaMP-1 Stage 6A and forked ablation.

    Components:
    1. Symmetric cross-modal InfoNCE (temperature-scaled NT-Xent across paired views).
    2. MultiMAE cross-modal masked reconstruction:
       - Huber loss for continuous RNA, Proteomics, and Phospho scalars.
       - Masked BCE (binary channels 0,1,4,5) + Huber (continuous channels 2,3) for
         6-channel DNA features.
    3. Asymmetric stop-gradient distillation (RNA/Multi teacher -> DNA student):
       strictly calls .detach() on teacher latents so low-entropy DNA never
       compresses high-entropy RNA representations.
    4. Paired-View-Only GRL modality discriminator loss computed strictly across
       paired views of the exact same patient.
    """

    DNA_BINARY_CHANNELS: tuple[int, ...] = (0, 1, 4, 5)
    DNA_CONTINUOUS_CHANNELS: tuple[int, ...] = (2, 3)

    def __init__(
        self,
        temperature: float = 0.07,
        huber_delta: float = 1.0,
        w_infonce: float = 1.0,
        w_multimae: float = 1.0,
        w_distill: float = 1.0,
        w_adv: float = 0.05,
        distill_mode: str = "cosine",
    ) -> None:
        super().__init__()
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        if distill_mode not in ("cosine", "mse"):
            raise ValueError(f"Unsupported distill_mode: {distill_mode!r}.")
        self.temperature = float(temperature)
        self.huber_delta = float(huber_delta)
        self.w_infonce = float(w_infonce)
        self.w_multimae = float(w_multimae)
        self.w_distill = float(w_distill)
        self.w_adv = float(w_adv)
        self.distill_mode = distill_mode

    def info_nce_loss(
        self,
        z_view_a: torch.Tensor,
        z_view_b: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Symmetric temperature-scaled NT-Xent InfoNCE loss across paired views."""
        with _autocast_disabled(z_view_a):
            za = z_view_a.to(dtype=torch.float32)
            zb = z_view_b.to(device=za.device, dtype=torch.float32)
            if za.shape != zb.shape or za.ndim != 2:
                raise ValueError(
                    f"z_view_a {tuple(za.shape)} and z_view_b {tuple(zb.shape)} must match as [B, D]."
                )
            if valid_mask is not None:
                vm = valid_mask.to(device=za.device, dtype=torch.bool)
                za = za[vm]
                zb = zb[vm]
            if za.shape[0] < 2:
                return (z_view_a.sum() + z_view_b.sum()) * 0.0

            za = F.normalize(za, dim=-1, eps=1e-8)
            zb = F.normalize(zb, dim=-1, eps=1e-8)
            logits = (za @ zb.transpose(0, 1)) / self.temperature
            labels = torch.arange(za.shape[0], device=za.device, dtype=torch.long)
            loss_ab = F.cross_entropy(logits, labels)
            loss_ba = F.cross_entropy(logits.transpose(0, 1), labels)
            return 0.5 * (loss_ab + loss_ba)

    def _masked_huber(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        pred_f = pred.to(dtype=torch.float32)
        target_f = target.to(device=pred_f.device, dtype=torch.float32)
        if mask is None:
            valid = torch.isfinite(target_f)
        else:
            m = mask.to(device=pred_f.device, dtype=torch.bool)
            if m.ndim == pred_f.ndim - 1:
                m = m.unsqueeze(-1).expand_as(pred_f)
            valid = m & torch.isfinite(target_f)

        safe_t = torch.where(valid, target_f, torch.zeros_like(target_f))
        elem = F.huber_loss(pred_f, safe_t, reduction="none", delta=self.huber_delta)
        valid_f = valid.to(dtype=torch.float32)
        denom = valid_f.sum()
        if float(denom.item()) <= 0.0:
            return pred_f.sum() * 0.0
        return (elem * valid_f).sum() / denom

    def _masked_dna_recon(
        self,
        pred_dna: torch.Tensor,
        target_dna: torch.Tensor,
        mask_dna: Optional[torch.Tensor],
    ) -> torch.Tensor:
        pred_f = pred_dna.to(dtype=torch.float32)
        target_f = target_dna.to(device=pred_f.device, dtype=torch.float32)
        if pred_f.shape[-1] != DNA_CHANNEL_DIM or target_f.shape[-1] != DNA_CHANNEL_DIM:
            raise ValueError(
                f"Expected last dim {DNA_CHANNEL_DIM} for DNA recon, got {pred_f.shape[-1]} / {target_f.shape[-1]}."
            )

        if mask_dna is None:
            valid = torch.isfinite(target_f)
        else:
            m = mask_dna.to(device=pred_f.device, dtype=torch.bool)
            if m.ndim == pred_f.ndim - 1:
                m = m.unsqueeze(-1).expand_as(pred_f)
            valid = m & torch.isfinite(target_f)

        safe_t = torch.where(valid, target_f, torch.zeros_like(target_f))
        valid_f = valid.to(dtype=torch.float32)

        bin_idx = list(self.DNA_BINARY_CHANNELS)
        cont_idx = list(self.DNA_CONTINUOUS_CHANNELS)

        bce_elem = F.binary_cross_entropy_with_logits(
            pred_f[..., bin_idx], safe_t[..., bin_idx], reduction="none"
        )
        huber_elem = F.huber_loss(
            pred_f[..., cont_idx], safe_t[..., cont_idx], reduction="none", delta=self.huber_delta
        )

        bin_valid = valid_f[..., bin_idx]
        cont_valid = valid_f[..., cont_idx]

        total_num = (bce_elem * bin_valid).sum() + (huber_elem * cont_valid).sum()
        total_den = bin_valid.sum() + cont_valid.sum()
        if float(total_den.item()) <= 0.0:
            return pred_f.sum() * 0.0
        return total_num / total_den

    def multimae_recon_loss(
        self,
        *,
        pred_rna: Optional[torch.Tensor] = None,
        target_rna: Optional[torch.Tensor] = None,
        mask_rna: Optional[torch.Tensor] = None,
        pred_prot: Optional[torch.Tensor] = None,
        target_prot: Optional[torch.Tensor] = None,
        mask_prot: Optional[torch.Tensor] = None,
        pred_phospho: Optional[torch.Tensor] = None,
        target_phospho: Optional[torch.Tensor] = None,
        mask_phospho: Optional[torch.Tensor] = None,
        pred_dna: Optional[torch.Tensor] = None,
        target_dna: Optional[torch.Tensor] = None,
        mask_dna: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """MultiMAE masked cross-modal reconstruction loss across observed targets."""
        terms: list[torch.Tensor] = []
        ref_tensor: Optional[torch.Tensor] = None

        for pred, target, mask in (
            (pred_rna, target_rna, mask_rna),
            (pred_prot, target_prot, mask_prot),
            (pred_phospho, target_phospho, mask_phospho),
        ):
            if pred is not None and target is not None:
                ref_tensor = pred
                with _autocast_disabled(pred):
                    terms.append(self._masked_huber(pred, target, mask))

        if pred_dna is not None and target_dna is not None:
            ref_tensor = pred_dna
            with _autocast_disabled(pred_dna):
                terms.append(self._masked_dna_recon(pred_dna, target_dna, mask_dna))

        if not terms:
            device = ref_tensor.device if ref_tensor is not None else torch.device("cpu")
            return torch.zeros((), dtype=torch.float32, device=device)
        return torch.stack(terms).mean()

    def asymmetric_distillation_loss(
        self,
        student_dna_z: torch.Tensor,
        teacher_rna_or_multi_z: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Asymmetric stop-gradient distillation: teacher RNA/Multi -> student DNA.

        Strictly detaches teacher_rna_or_multi_z so ZERO gradient flows into
        RNA/Multi representations.
        """
        with _autocast_disabled(student_dna_z):
            student = student_dna_z.to(dtype=torch.float32)
            # Explicit stop-gradient on teacher (RNA/Multi)
            teacher = teacher_rna_or_multi_z.detach().to(
                device=student.device, dtype=torch.float32
            )
            if student.shape != teacher.shape:
                raise ValueError(
                    f"student shape {tuple(student.shape)} != teacher shape {tuple(teacher.shape)}."
                )

            if self.distill_mode == "cosine":
                s_norm = F.normalize(student, dim=-1, eps=1e-8)
                t_norm = F.normalize(teacher, dim=-1, eps=1e-8)
                per_sample = 1.0 - (s_norm * t_norm).sum(dim=-1)
            else:
                per_sample = F.mse_loss(student, teacher, reduction="none").mean(dim=-1)

            if valid_mask is not None:
                vm = valid_mask.to(device=student.device, dtype=torch.float32)
                denom = vm.sum()
                if float(denom.item()) <= 0.0:
                    return student.sum() * 0.0
                return (per_sample * vm).sum() / denom
            return per_sample.mean()

    def paired_view_adv_loss(
        self,
        mod_logits_view_a: torch.Tensor,
        mod_targets_view_a: torch.Tensor,
        mod_logits_view_b: torch.Tensor,
        mod_targets_view_b: torch.Tensor,
        same_patient_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Modality discriminator loss strictly over paired views of the same patient.

        Supports multi-label modality presence targets ([B, N_MODALITIES] float/bool -> BCE)
        or categorical view-type targets ([B] long -> CrossEntropy).
        """
        with _autocast_disabled(mod_logits_view_a):
            la = mod_logits_view_a.to(dtype=torch.float32)
            lb = mod_logits_view_b.to(device=la.device, dtype=torch.float32)
            if la.shape != lb.shape:
                raise ValueError(
                    f"Paired view modality logits shapes must match: {tuple(la.shape)} vs {tuple(lb.shape)}."
                )

            bsz = la.shape[0]
            if same_patient_mask is None:
                valid = torch.ones((bsz,), dtype=torch.bool, device=la.device)
            else:
                valid = same_patient_mask.to(device=la.device, dtype=torch.bool)
                if valid.shape != (bsz,):
                    raise ValueError(
                        f"same_patient_mask shape {tuple(valid.shape)} != ({bsz},)."
                    )

            if not bool(valid.any()):
                return (la.sum() + lb.sum()) * 0.0

            ta = mod_targets_view_a.to(device=la.device)
            tb = mod_targets_view_b.to(device=la.device)
            la_v = la[valid]
            lb_v = lb[valid]
            ta_v = ta[valid]
            tb_v = tb[valid]

            if ta_v.ndim == 1 and ta_v.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8):
                loss_a = F.cross_entropy(la_v, ta_v.long())
                loss_b = F.cross_entropy(lb_v, tb_v.long())
            else:
                loss_a = F.binary_cross_entropy_with_logits(la_v, ta_v.to(dtype=torch.float32))
                loss_b = F.binary_cross_entropy_with_logits(lb_v, tb_v.to(dtype=torch.float32))
            return 0.5 * (loss_a + loss_b)

    def forward(
        self,
        *,
        z_view_a: Optional[torch.Tensor] = None,
        z_view_b: Optional[torch.Tensor] = None,
        paired_mask: Optional[torch.Tensor] = None,
        student_dna_z: Optional[torch.Tensor] = None,
        teacher_rna_or_multi_z: Optional[torch.Tensor] = None,
        distill_mask: Optional[torch.Tensor] = None,
        mod_logits_view_a: Optional[torch.Tensor] = None,
        mod_targets_view_a: Optional[torch.Tensor] = None,
        mod_logits_view_b: Optional[torch.Tensor] = None,
        mod_targets_view_b: Optional[torch.Tensor] = None,
        same_patient_mask: Optional[torch.Tensor] = None,
        pred_rna: Optional[torch.Tensor] = None,
        target_rna: Optional[torch.Tensor] = None,
        mask_rna: Optional[torch.Tensor] = None,
        pred_prot: Optional[torch.Tensor] = None,
        target_prot: Optional[torch.Tensor] = None,
        mask_prot: Optional[torch.Tensor] = None,
        pred_phospho: Optional[torch.Tensor] = None,
        target_phospho: Optional[torch.Tensor] = None,
        mask_phospho: Optional[torch.Tensor] = None,
        pred_dna: Optional[torch.Tensor] = None,
        target_dna: Optional[torch.Tensor] = None,
        mask_dna: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Compute weighted Cross-Modal SSL loss dictionary."""
        ref = next(
            (
                t
                for t in (
                    z_view_a,
                    student_dna_z,
                    pred_rna,
                    pred_prot,
                    pred_phospho,
                    pred_dna,
                    mod_logits_view_a,
                )
                if t is not None
            ),
            None,
        )
        device = ref.device if ref is not None else torch.device("cpu")
        zero = torch.zeros((), dtype=torch.float32, device=device)

        loss_infonce = (
            self.info_nce_loss(z_view_a, z_view_b, valid_mask=paired_mask)
            if (z_view_a is not None and z_view_b is not None)
            else zero
        )
        loss_multimae = self.multimae_recon_loss(
            pred_rna=pred_rna,
            target_rna=target_rna,
            mask_rna=mask_rna,
            pred_prot=pred_prot,
            target_prot=target_prot,
            mask_prot=mask_prot,
            pred_phospho=pred_phospho,
            target_phospho=target_phospho,
            mask_phospho=mask_phospho,
            pred_dna=pred_dna,
            target_dna=target_dna,
            mask_dna=mask_dna,
        )
        loss_distill = (
            self.asymmetric_distillation_loss(
                student_dna_z=student_dna_z,
                teacher_rna_or_multi_z=teacher_rna_or_multi_z,
                valid_mask=distill_mask,
            )
            if (student_dna_z is not None and teacher_rna_or_multi_z is not None)
            else zero
        )
        loss_adv = (
            self.paired_view_adv_loss(
                mod_logits_view_a=mod_logits_view_a,
                mod_targets_view_a=mod_targets_view_a,
                mod_logits_view_b=mod_logits_view_b,
                mod_targets_view_b=mod_targets_view_b,
                same_patient_mask=same_patient_mask,
            )
            if (
                mod_logits_view_a is not None
                and mod_targets_view_a is not None
                and mod_logits_view_b is not None
                and mod_targets_view_b is not None
            )
            else zero
        )

        total = (
            self.w_infonce * loss_infonce
            + self.w_multimae * loss_multimae
            + self.w_distill * loss_distill
            + self.w_adv * loss_adv
        )
        return {
            "total": total,
            "infonce": loss_infonce,
            "multimae": loss_multimae,
            "distill": loss_distill,
            "adv": loss_adv,
        }


def compute_effective_rank(z: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute Roy & Vetterli (2007) effective rank eRank = exp(-sum p_i log p_i).

    Computed on singular values of the batch-centered latent matrix z [N, D]
    in float32 for modality-collapse telemetry (plan.md §6.2).
    """
    with _autocast_disabled(z):
        z_f = z.to(dtype=torch.float32)
        if z_f.ndim != 2:
            raise ValueError(f"Expected 2D latent tensor [N, D], got {tuple(z_f.shape)}.")
        if z_f.shape[0] < 2 or z_f.shape[1] < 1:
            return torch.zeros((), dtype=torch.float32, device=z_f.device)

        centered = z_f - z_f.mean(dim=0, keepdim=True)
        singular_values = torch.linalg.svdvals(centered)
        sv_sum = singular_values.sum()
        if float(sv_sum.item()) <= eps:
            return torch.zeros((), dtype=torch.float32, device=z_f.device)

        p = singular_values / sv_sum
        nonzero = p > eps
        p_nz = p[nonzero]
        entropy = -(p_nz * torch.log(p_nz)).sum()
        return torch.exp(entropy)


def compute_gradient_cosine(
    grads_a: Union[torch.Tensor, Iterable[Optional[torch.Tensor]]],
    grads_b: Union[torch.Tensor, Iterable[Optional[torch.Tensor]]],
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute cosine similarity between two gradient vectors/lists in float32.

    Used for Stage 6B gradient-conflict circuit breaker (cos(g_H1, g_H2) < -0.10).
    Accepts either two Tensors or two iterables of Optional[Tensor] (e.g. from
    torch.autograd.grad(..., allow_unused=True)).
    """
    if isinstance(grads_a, torch.Tensor) and isinstance(grads_b, torch.Tensor):
        list_a: list[Optional[torch.Tensor]] = [grads_a]
        list_b: list[Optional[torch.Tensor]] = [grads_b]
    else:
        list_a = list(grads_a)
        list_b = list(grads_b)
        if len(list_a) != len(list_b):
            raise ValueError(
                f"grads_a (len={len(list_a)}) and grads_b (len={len(list_b)}) must have equal length."
            )

    ref = next((g for g in (*list_a, *list_b) if g is not None), None)
    if ref is None:
        return torch.zeros((), dtype=torch.float32)

    with _autocast_disabled(ref):
        dot = torch.zeros((), dtype=torch.float32, device=ref.device)
        norm_a_sq = torch.zeros((), dtype=torch.float32, device=ref.device)
        norm_b_sq = torch.zeros((), dtype=torch.float32, device=ref.device)

        for ga, gb in zip(list_a, list_b):
            if ga is not None:
                ga_f = ga.detach().to(device=ref.device, dtype=torch.float32).reshape(-1)
                norm_a_sq = norm_a_sq + torch.dot(ga_f, ga_f)
            else:
                ga_f = None
            if gb is not None:
                gb_f = gb.detach().to(device=ref.device, dtype=torch.float32).reshape(-1)
                norm_b_sq = norm_b_sq + torch.dot(gb_f, gb_f)
            else:
                gb_f = None
            if ga_f is not None and gb_f is not None:
                if ga_f.numel() != gb_f.numel():
                    raise ValueError(
                        f"Mismatched gradient element counts: {ga_f.numel()} vs {gb_f.numel()}."
                    )
                dot = dot + torch.dot(ga_f, gb_f)

        denom = torch.sqrt(norm_a_sq) * torch.sqrt(norm_b_sq)
        if float(denom.item()) <= eps:
            return torch.zeros((), dtype=torch.float32, device=ref.device)
        return (dot / denom).clamp(-1.0, 1.0)
