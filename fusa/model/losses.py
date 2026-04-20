"""
Loss functions module for FUSA-Net.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional

from .config import FUSANetConfig


def build_musical_target_matrix(
    piece_ids: List[str],
    augmentation_types: List[str],
    device: torch.device
) -> torch.Tensor:
    """
    Constructs the ground truth target matrix for musically-informed contrastive learning.
    
    UPDATED (Exact Fragment Alignment):
    - ONLY the exact same sample is a positive pair (Identity Matrix).
    - Different fragments of the same piece are treated as NEGATIVES.
    - This forces the model to distinguish between different structural parts of the same work.
    
    Args:
        piece_ids: List of piece identifiers [B] (Ignored for positive assignment now)
        augmentation_types: List of augmentation types [B] (Ignored)
        device: Target device for tensor
    
    Returns:
        Target matrix [B, B] where 1.0 = positive pair, 0.0 = negative pair
    """
    batch_size = len(piece_ids)
    # Identity targets: only i==j is a positive pair.
    # Exact fragment-level alignment is required by the retrieval metric,
    # so different fragments of the same piece must be negatives.
    return torch.eye(batch_size, device=device)


def decoupled_contrastive_loss(
    logits: torch.Tensor,
    target_matrix: torch.Tensor,
    weight_pos: float = 1.0,
    weight_neg: float = 1.0
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Decoupled Contrastive Loss (DCL) - vectorized stable implementation.
    
    Fast batch computation using ONLY logsumexp and masking, NO torch.exp.
    Expects logits to be ALREADY SCALED by logit_scale (learnable temperature).
    
    Reference: "Decoupled Contrastive Learning" (https://arxiv.org/abs/2110.06848)
    
    Args:
        logits: Similarity matrix [B, B] already scaled by logit_scale
        target_matrix: Ground truth matrix [B, B] (1.0 for positives, 0.0 for negatives)
        weight_pos: Weight for positive pairs
        weight_neg: Weight for negative pairs
    
    Returns:
        Scalar loss value
    """
    device = logits.device
    
    # Logits are already scaled by the model's learnable logit_scale parameter
    # NO temperature division here
    
    # Boolean masks
    pos_mask = target_matrix.bool()
    neg_mask = ~pos_mask
    
    # Count positives per row [B, 1]
    num_pos = pos_mask.sum(dim=1, keepdim=True).clamp(min=1)
    
    # Positive term: mean of -s_pos per row
    # Set negatives to 0, sum positives, divide by count
    pos_logits = torch.where(pos_mask, logits, torch.zeros_like(logits))
    pos_term = -(pos_logits.sum(dim=1, keepdim=True) / num_pos)  # [B, 1]
    
    # Negative term: logsumexp over negatives only
    # Mask positives with -inf so they don't contribute to logsumexp
    neg_logits = torch.where(neg_mask, logits, torch.full_like(logits, float('-inf')))
    neg_term = torch.logsumexp(neg_logits, dim=1, keepdim=True)  # [B, 1]
    
    # Combine with weights
    loss_per_row = weight_pos * pos_term + weight_neg * neg_term  # [B, 1]

    # Only average over rows that have positives
    has_pos = (num_pos.squeeze() > 0).float()  # [B]
    total_loss = (loss_per_row.squeeze() * has_pos).sum() / has_pos.sum().clamp(min=1.0)

    # For diagnostics, compute mean pos/neg terms across rows (for logging)
    # Use .mean() over the rows that have positives to avoid dilution
    if has_pos.sum() > 0:
        masked_pos = (pos_term.squeeze() * has_pos).sum() / has_pos.sum()
        masked_neg = (neg_term.squeeze() * has_pos).sum() / has_pos.sum()
    else:
        masked_pos = torch.tensor(0.0, device=device)
        masked_neg = torch.tensor(0.0, device=device)

    metrics = {
        "pos_term_mean": masked_pos.item() if isinstance(masked_pos, torch.Tensor) else float(masked_pos),
        "neg_term_mean": masked_neg.item() if isinstance(masked_neg, torch.Tensor) else float(masked_neg),
        "num_pos_per_row_mean": (num_pos.float().mean().item())
    }

    return total_loss, metrics


def calculate_symmetric_dcl_loss(
    audio_emb: torch.Tensor,
    score_emb: torch.Tensor,
    logit_scale: torch.Tensor,
    piece_ids: List[str],
    augmentation_types: List[str],
    weight_pos: float = 1.0,
    weight_neg: float = 1.0
)-> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Calculates bidirectional (symmetric) decoupled contrastive loss.
    
    Args:
        audio_emb: Audio embeddings [B, D] (already normalized by model)
        score_emb: Score embeddings [B, D] (already normalized by model)
        logit_scale: Learnable temperature parameter from model (scalar tensor)
        piece_ids: List of piece identifiers
        augmentation_types: List of augmentation types
        weight_pos, weight_neg: DCL weights
    
    Returns:
        total_loss: Combined loss (audio->score + score->audio) / 2
        metrics: Dictionary with loss components for logging
    """
    device = audio_emb.device
    
    # Model already normalizes embeddings with eps=1e-8, but we re-normalize
    # here for safety (redundant but ensures numerical stability)
    audio_emb = F.normalize(audio_emb, p=2, dim=-1, eps=1e-8)
    score_emb = F.normalize(score_emb, p=2, dim=-1, eps=1e-8)
    
    # Build musically-informed target matrix
    target_matrix = build_musical_target_matrix(piece_ids, augmentation_types, device)
    
    # Compute similarity matrices and APPLY logit_scale (learnable 1/temperature)
    logits_audio_to_score = torch.matmul(audio_emb, score_emb.t()) * logit_scale
    logits_score_to_audio = logits_audio_to_score.t()
    
    # Calculate DCL in both directions (logits already scaled)
    loss_a2s, metrics_a2s = decoupled_contrastive_loss(
        logits_audio_to_score,
        target_matrix,
        weight_pos,
        weight_neg
    )

    loss_s2a, metrics_s2a = decoupled_contrastive_loss(
        logits_score_to_audio,
        target_matrix.t(),
        weight_pos,
        weight_neg
    )
    
    # Symmetric loss
    total_loss = (loss_a2s + loss_s2a) / 2.0    # Calculate metrics for logging
    num_positives = target_matrix.sum().item()
    num_negatives = (1.0 - target_matrix).sum().item()
    
    metrics = {
        "dcl_loss_a2s": loss_a2s.item(),
        "dcl_loss_s2a": loss_s2a.item(),
        "num_positive_pairs": num_positives,
        "num_negative_pairs": num_negatives,
        # Expose diagnostic components from each direction
        "dcl_a2s_pos_term_mean": metrics_a2s.get("pos_term_mean", None),
        "dcl_a2s_neg_term_mean": metrics_a2s.get("neg_term_mean", None),
        "dcl_s2a_pos_term_mean": metrics_s2a.get("pos_term_mean", None),
        "dcl_s2a_neg_term_mean": metrics_s2a.get("neg_term_mean", None),
        "dcl_a2s_num_pos_mean": metrics_a2s.get("num_pos_per_row_mean", None),
        "dcl_s2a_num_pos_mean": metrics_s2a.get("num_pos_per_row_mean", None),
    }
    
    return total_loss, metrics


def calculate_mtl_losses(
    outputs: Dict[str, torch.Tensor],
    metadata: Dict[str, torch.Tensor],
    config: FUSANetConfig,
    mtl_log_vars: Optional[nn.ParameterDict] = None
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Calculates MTL losses with SYMMETRIC and ASYMMETRIC design.
    
    SYMMETRIC TASKS (both modalities learn the same concept):
    - Tonality (key): Visual sees key signature, audio hears tonal center
    - Register: Visual sees staff position, audio hears frequency
    - Polyphony: Visual sees vertical chords, audio hears harmonic richness
    - Density: Visual sees "blackness", audio hears events/sec
    - Num Notes: Visual counts symbols, audio counts onsets
    - Num Barlines: Visual counts bar lines, audio estimates downbeats
    
    ASYMMETRIC TASKS (specialist encoders):
    - Tempo: AUDIO ONLY (rhythm estimation, visual can't read "♩ = 120")
    - Meter: VISUAL ONLY (reads "4/4" symbol, audio can't differentiate 4/4 from 2/2)
    
    Args:
        outputs: Model outputs dictionary
        metadata: Ground truth labels
        config: Training configuration
    
    Returns:
        total_mtl_loss: Weighted sum of all MTL losses
        metrics: Dictionary with individual loss components
    """
    metrics = {}
    losses = []
    device = outputs["audio_emb"].device

    def apply_weight(task_name: str, raw_loss: torch.Tensor, fixed_weight: float) -> torch.Tensor:
        """Applies Kendall weighting if log_vars are present; otherwise uses fixed scalar weight."""
        if mtl_log_vars is not None and task_name in mtl_log_vars:
            # log_vars contain log(sigma). Variance = sigma^2 = exp(2 * log_sigma)
            log_sigma = mtl_log_vars[task_name]
            var = torch.exp(2 * log_sigma)
            # Add small epsilon to variance to prevent division by zero instability
            weighted_loss = raw_loss / (2 * var + 1e-6) + log_sigma
            # Also log the effective weight 1/(2*sigma^2)
            metrics[f"weight_eff/{task_name}"] = (1.0 / (2 * torch.exp(2 * log_sigma.detach()))).item()
            return weighted_loss
        else:
            return fixed_weight * raw_loss
    
    # ========== SYMMETRIC TASK 1: Key Signature (Classification) ==========
    if "key_label" in metadata:
        try:
            key_label = metadata["key_label"].long()
            if (key_label >= 0).all() and (key_label < config.num_key_classes).all():
                loss_key_audio = F.cross_entropy(
                    outputs["key_pred_audio"], key_label, label_smoothing=0.1
                )
                loss_key_score = F.cross_entropy(
                    outputs["key_pred_score"], key_label, label_smoothing=0.1
                )
                
                if not (torch.isnan(loss_key_audio) or torch.isnan(loss_key_score)):
                    # Symmetric: select branch if requested, else average both
                    if config.mtl_audio_only:
                        loss_key = loss_key_audio
                    elif config.mtl_visual_only:
                        loss_key = loss_key_score
                    else:
                        loss_key = (loss_key_audio + loss_key_score) / 2.0
                    
                    losses.append(apply_weight("key", loss_key, config.weight_mtl_key))
                    metrics["mtl_key"] = loss_key.item()
                    metrics["mtl_key_audio"] = loss_key_audio.item()
                    metrics["mtl_key_score"] = loss_key_score.item()
        except Exception:
            pass
    
    # ========== SYMMETRIC TASK 2: Register (Regression) ==========
    if "register_label" in metadata:
        try:
            register_label = metadata["register_label"].float().unsqueeze(1)
            register_norm = (register_label - config.register_mean) / config.register_std
            
            register_pred_audio = outputs["register_pred_audio"].clamp(-5.0, 5.0)
            register_pred_score = outputs["register_pred_score"].clamp(-5.0, 5.0)
            
            loss_reg_audio = F.smooth_l1_loss(register_pred_audio, register_norm)
            loss_reg_score = F.smooth_l1_loss(register_pred_score, register_norm)
            
            if not (torch.isnan(loss_reg_audio) or torch.isnan(loss_reg_score)):
                # Symmetric: select branch if requested, else average both
                if config.mtl_audio_only:
                    loss_reg = loss_reg_audio
                elif config.mtl_visual_only:
                    loss_reg = loss_reg_score
                else:
                    loss_reg = (loss_reg_audio + loss_reg_score) / 2.0
                    
                losses.append(apply_weight("register", loss_reg, config.weight_mtl_register))
                metrics["mtl_register"] = loss_reg.item()
                metrics["mtl_register_audio"] = loss_reg_audio.item()
                metrics["mtl_register_score"] = loss_reg_score.item()
        except Exception:
            pass
    
    # ========== SYMMETRIC TASK 3: Polyphony (Classification) ==========
    if "polyphony_label" in metadata:
        try:
            polyphony_label = metadata["polyphony_label"].long()
            if (polyphony_label >= 0).all() and (polyphony_label < config.num_polyphony_classes).all():
                loss_poly_audio = F.cross_entropy(
                    outputs["polyphony_pred_audio"], polyphony_label, label_smoothing=0.1
                )
                loss_poly_score = F.cross_entropy(
                    outputs["polyphony_pred_score"], polyphony_label, label_smoothing=0.1
                )
                
                if not (torch.isnan(loss_poly_audio) or torch.isnan(loss_poly_score)):
                    # Symmetric: select branch if requested, else average both
                    if config.mtl_audio_only:
                        loss_poly = loss_poly_audio
                    elif config.mtl_visual_only:
                        loss_poly = loss_poly_score
                    else:
                        loss_poly = (loss_poly_audio + loss_poly_score) / 2.0
                        
                    losses.append(apply_weight("polyphony", loss_poly, config.weight_mtl_polyphony))
                    metrics["mtl_polyphony"] = loss_poly.item()
                    metrics["mtl_polyphony_audio"] = loss_poly_audio.item()
                    metrics["mtl_polyphony_score"] = loss_poly_score.item()
        except Exception:
            pass
    
    # ========== SYMMETRIC TASK 4: Density (Regression) ==========
    if "density_label" in metadata:
        try:
            density_label = metadata["density_label"].float().unsqueeze(1)
            density_norm = (density_label - config.density_mean) / config.density_std
            
            density_pred_audio = outputs["density_pred_audio"].clamp(-5.0, 5.0)
            density_pred_score = outputs["density_pred_score"].clamp(-5.0, 5.0)
            
            loss_dens_audio = F.smooth_l1_loss(density_pred_audio, density_norm)
            loss_dens_score = F.smooth_l1_loss(density_pred_score, density_norm)
            
            if not (torch.isnan(loss_dens_audio) or torch.isnan(loss_dens_score)):
                # Symmetric: select branch if requested, else average both
                if config.mtl_audio_only:
                    loss_dens = loss_dens_audio
                elif config.mtl_visual_only:
                    loss_dens = loss_dens_score
                else:
                    loss_dens = (loss_dens_audio + loss_dens_score) / 2.0
                    
                losses.append(apply_weight("density", loss_dens, config.weight_mtl_density))
                metrics["mtl_density"] = loss_dens.item()
                metrics["mtl_density_audio"] = loss_dens_audio.item()
                metrics["mtl_density_score"] = loss_dens_score.item()
        except Exception:
            pass
    
    # ========== SYMMETRIC TASK 5: Num Notes (Regression) ==========
    if "num_notes_label" in metadata:
        try:
            num_notes_label = metadata["num_notes_label"].float().unsqueeze(1)
            num_notes_norm = (num_notes_label - config.num_notes_mean) / config.num_notes_std
            
            num_notes_pred_audio = outputs["num_notes_pred_audio"].clamp(-5.0, 5.0)
            num_notes_pred_score = outputs["num_notes_pred_score"].clamp(-5.0, 5.0)
            
            loss_notes_audio = F.smooth_l1_loss(num_notes_pred_audio, num_notes_norm)
            loss_notes_score = F.smooth_l1_loss(num_notes_pred_score, num_notes_norm)
            
            if not (torch.isnan(loss_notes_audio) or torch.isnan(loss_notes_score)):
                # Symmetric: select branch if requested, else average both
                if config.mtl_audio_only:
                    loss_notes = loss_notes_audio
                elif config.mtl_visual_only:
                    loss_notes = loss_notes_score
                else:
                    loss_notes = (loss_notes_audio + loss_notes_score) / 2.0
                    
                losses.append(apply_weight("num_notes", loss_notes, config.weight_mtl_num_notes))
                metrics["mtl_num_notes"] = loss_notes.item()
                metrics["mtl_num_notes_audio"] = loss_notes_audio.item()
                metrics["mtl_num_notes_score"] = loss_notes_score.item()
        except Exception:
            pass
    
    # ========== SYMMETRIC TASK 6: Num Barlines (Regression) ==========
    if "num_barlines_label" in metadata:
        try:
            num_barlines_label = metadata["num_barlines_label"].float().unsqueeze(1)
            num_barlines_norm = (num_barlines_label - config.num_barlines_mean) / config.num_barlines_std
            
            num_barlines_pred_audio = outputs["num_barlines_pred_audio"].clamp(-5.0, 5.0)
            num_barlines_pred_score = outputs["num_barlines_pred_score"].clamp(-5.0, 5.0)
            
            loss_barlines_audio = F.smooth_l1_loss(num_barlines_pred_audio, num_barlines_norm)
            loss_barlines_score = F.smooth_l1_loss(num_barlines_pred_score, num_barlines_norm)
            
            if not (torch.isnan(loss_barlines_audio) or torch.isnan(loss_barlines_score)):
                # Symmetric: select branch if requested, else average both
                if config.mtl_audio_only:
                    loss_barlines = loss_barlines_audio
                elif config.mtl_visual_only:
                    loss_barlines = loss_barlines_score
                else:
                    loss_barlines = (loss_barlines_audio + loss_barlines_score) / 2.0
                    
                losses.append(apply_weight("num_barlines", loss_barlines, config.weight_mtl_num_barlines))
                metrics["mtl_num_barlines"] = loss_barlines.item()
                metrics["mtl_num_barlines_audio"] = loss_barlines_audio.item()
                metrics["mtl_num_barlines_score"] = loss_barlines_score.item()
        except Exception:
            pass
    
    # ========== ASYMMETRIC TASK 7: Tempo (AUDIO ONLY) ==========
    if "tempo_label" in metadata:
        try:
            tempo_label = metadata["tempo_label"].float().unsqueeze(1)
            tempo_norm = (tempo_label - config.tempo_mean) / config.tempo_std
            
            tempo_pred_audio = outputs["tempo_pred_audio"].clamp(-5.0, 5.0)
            
            loss_tempo_audio = F.smooth_l1_loss(tempo_pred_audio, tempo_norm)
            
            if not torch.isnan(loss_tempo_audio):
                # Asymmetric: ONLY audio specialist (only if not mtl_visual_only)
                if not config.mtl_visual_only:
                    losses.append(apply_weight("tempo", loss_tempo_audio, config.weight_mtl_tempo))
                    metrics["mtl_tempo"] = loss_tempo_audio.item()
                    metrics["mtl_tempo_audio"] = loss_tempo_audio.item()
        except Exception:
            pass
    
    # ========== ASYMMETRIC TASK 8: Meter (VISUAL ONLY) ==========
    if "meter_label" in metadata:
        try:
            meter_label = metadata["meter_label"].long()
            if (meter_label >= 0).all() and (meter_label < config.num_meter_classes).all():
                loss_meter_score = F.cross_entropy(
                    outputs["meter_pred_score"], meter_label, label_smoothing=0.1
                )
                
                if not torch.isnan(loss_meter_score):
                    # Asymmetric: ONLY visual specialist (only if not mtl_audio_only)
                    if not config.mtl_audio_only:
                        losses.append(apply_weight("meter", loss_meter_score, config.weight_mtl_meter))
                        metrics["mtl_meter"] = loss_meter_score.item()
                        metrics["mtl_meter_score"] = loss_meter_score.item()
        except Exception:
            pass
    
    # Total MTL loss
    if losses:
        total_mtl_loss = sum(losses)
    else:
        # If all tasks failed, return 0 with grad
        total_mtl_loss = torch.tensor(0.0, device=device, requires_grad=True)
    
    metrics["mtl_total"] = total_mtl_loss.item() if isinstance(total_mtl_loss, torch.Tensor) else total_mtl_loss
    
    return total_mtl_loss, metrics
