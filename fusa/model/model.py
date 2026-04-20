"""
Model architecture module for FUSA-Net.
Improved Version: High-Capacity Residual Adapter & CCA Protection.
"""
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import re
from transformers import (
    AutoModel,
    AutoImageProcessor,
    ConvNextModel,
    ConvNextConfig
)
from huggingface_hub import hf_hub_download
from muq import MuQ
from .config import FUSANetConfig

try:
    from safetensors.torch import load_file as load_safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False


class SMTWrapper(nn.Module):
    """
    Wraps a Score Music Transformer (SMT) ConvNext backbone loaded from a Hugging Face repo.

    Detects the ConvNext configuration automatically from the checkpoint state dict so that
    no separate config file is required.
    """

    def __init__(self, repo_id: str):
        """Load SMT weights from ``repo_id`` and build a ConvNextModel around them."""
        super().__init__()
        self.repo_id = repo_id
        print(f"[SMTWrapper] Initializing SMT from {repo_id}...")
        try:
            if SAFETENSORS_AVAILABLE:
                try:
                    weights_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
                    state_dict = load_safetensors(weights_path)
                except:
                    weights_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
                    state_dict = torch.load(weights_path, map_location="cpu")
            else:
                weights_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
                state_dict = torch.load(weights_path, map_location="cpu")
        except Exception as e:
            raise ValueError(f"Could not load SMT weights: {e}")

        config = self._detect_config(state_dict)
        config.hidden_size = config.hidden_sizes[-1]
        self.config = config
        self.model = ConvNextModel(config)
        
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("encoder."):
                new_state_dict[k.replace("encoder.", "", 1)] = v
            else:
                new_state_dict[k] = v
        
        self.model.load_state_dict(new_state_dict, strict=False)

    def _detect_config(self, state_dict: Dict) -> ConvNextConfig:
        """Infer ConvNextConfig (channels, hidden sizes, depths) by inspecting the state dict."""
        all_keys = list(state_dict.keys())
        input_channels = 1
        for k in all_keys:
            if "patch_embeddings.weight" in k:
                input_channels = state_dict[k].shape[1]
                break
        
        stage_indices = sorted(list({int(re.search(r"stages\.(\d+)", k).group(1)) for k in all_keys if re.search(r"stages\.(\d+)", k)}))
        hidden_sizes = []
        depths = []
        
        for stage_idx in stage_indices:
            stage_prefix = f"stages.{stage_idx}"
            dim = 96
            for k in all_keys:
                if stage_prefix in k and "norm.weight" in k:
                    dim = state_dict[k].shape[0]
                    break
            hidden_sizes.append(dim)
            
            max_block = -1
            for k in all_keys:
                if stage_prefix in k:
                    match = re.search(r"(blocks|layers)\.(\d+)", k)
                    if match and int(match.group(2)) > max_block:
                        max_block = int(match.group(2))
            depths.append(max_block + 1)
            
        return ConvNextConfig(
            num_channels=input_channels, 
            hidden_sizes=hidden_sizes, 
            depths=depths, 
            num_stages=len(hidden_sizes), 
            patch_size=4
        )

    def forward(self, pixel_values, **kwargs):
        """Run a forward pass, collapsing RGB to single-channel input if the model expects it."""
        if pixel_values.shape[1] == 3 and self.config.num_channels == 1:
            pixel_values = pixel_values[:, 0:1, :, :]
        return self.model(pixel_values).last_hidden_state


class GeM(nn.Module):
    """Generalized Mean (GeM) pooling layer with an optionally learnable exponent ``p``."""

    def __init__(self, p=3.0, eps=1e-6, learnable=True):
        """
        Args:
            p: Initial pooling exponent. Higher values emphasize peak activations.
            eps: Clamp floor to avoid numerical instability when raising near-zero values to ``p``.
            learnable: If True, ``p`` is treated as a trainable parameter.
        """
        super().__init__()
        self.p = nn.Parameter(torch.ones(1)*p) if learnable else p
        self.eps = eps

    def forward(self, x):
        """Apply generalized mean pooling over the last two spatial dimensions."""
        return x.clamp(min=self.eps).pow(self.p).mean(dim=[-2, -1]).pow(1.0/self.p)


class AttentionPooling(nn.Module):
    """Soft attention pooling that collapses a sequence into a single weighted-sum vector."""

    def __init__(self, dim: int):
        """
        Args:
            dim: Feature dimensionality of each sequence token.
        """
        super().__init__()
        self.scorer = nn.Linear(dim, 1)

    def forward(self, x):
        """Compute attention weights over the sequence dimension and return the weighted sum."""
        scores = self.scorer(x).squeeze(-1)
        attn = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (x * attn).sum(dim=1)


class ResidualProjection(nn.Module):
    """
    Projector with a Linear shortcut (for CCA) and a Non-Linear Residual (for MLP).
    IMPROVED: Uses Inverted Bottleneck (4x expansion) and LayerNorm for the non-linear branch.
    """
    def __init__(self, in_dim, out_dim, hidden_dim=None, dropout=0.0):
        super().__init__()
        # Use 4x expansion if not specified to allow capacity for non-linear modeling
        hidden_dim = hidden_dim or (out_dim * 4)
        
        # 1. Linear Base: This will hold the CCA weights
        self.linear_base = nn.Linear(in_dim, out_dim, bias=False)
        
        # 2. Non-Linear Correction: This learns the "residuals"
        # We use LayerNorm to stabilize the input to the MLP
        self.norm = nn.LayerNorm(in_dim)
        self.correction = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.Dropout(dropout)
        )
        
        # Gate initialized to 0.5 to prevent Gradient Starvation.
        # Since the MLP is zero-initialized, this still ensures we start exactly at CCA performance,
        # but allows gradients to flow at a much healthier scale compared to 1e-3.
        self.gate = nn.Parameter(torch.tensor(0.5))

        # Initialization
        if in_dim == out_dim:
            nn.init.eye_(self.linear_base.weight)
        else:
            nn.init.orthogonal_(self.linear_base.weight)

        # Zero-Init the last layer of the MLP to ensure it starts as a silent partner
        # This prevents random noise from destroying the CCA signal at step 0
        nn.init.zeros_(self.correction[2].weight)
        nn.init.zeros_(self.correction[2].bias)

    def forward(self, x):
        # f(x) = CCA(x) + alpha * MLP(Norm(x))
        linear_out = self.linear_base(x)
        correction_out = self.correction(self.norm(x))
        return linear_out + self.gate * correction_out


class FUSANet(nn.Module):
    """
    Fine-Grained Unified Score-Audio Network (FUSA-Net).

    Dual-encoder model that embeds piano score images and audio waveforms into a shared
    metric space using decoupled contrastive learning and multi-task learning auxiliary heads.
    """

    def __init__(self, config: FUSANetConfig):
        """Build encoders, pooling layers, projection heads, and MTL heads from ``config``."""
        super().__init__()
        self.config = config
        
        # --- Audio Encoder ---
        print(f"[Model] Audio: {config.audio_model_name}")
        self.audio_encoder = MuQ.from_pretrained(config.audio_model_name)
        self.audio_dim = self.audio_encoder.config.w2v2_config['hidden_size']
        
        # --- Score Encoder ---
        print(f"[Model] Score: {config.score_model_name}")
        if "smt" in config.score_model_name.lower():
            self.score_encoder = SMTWrapper(config.score_model_name)
        else:
            self.score_encoder = AutoModel.from_pretrained(config.score_model_name)

        try:
            self.score_processor = AutoImageProcessor.from_pretrained(config.score_model_name)
        except:
            self.score_processor = AutoImageProcessor.from_pretrained("facebook/convnext-base-224-22k")

        raw_score_dim = 1024
        if hasattr(self.score_encoder, "config"):
            if hasattr(self.score_encoder.config, "hidden_sizes"):
                raw_score_dim = self.score_encoder.config.hidden_sizes[-1]
            elif hasattr(self.score_encoder.config, "hidden_size"):
                raw_score_dim = self.score_encoder.config.hidden_size
        
        # Partially Freeze Backbones: freeze all, then selectively unfreeze last N layers.
        # This is critical: fully frozen backbones mean the MLP can never beat CCA
        # (CCA already found the optimal linear projection of frozen features).
        # Unfreezing the last layers gives the model NEW features CCA never saw.
        n_unfreeze = getattr(config, 'unfreeze_last_n_layers', 0)
        
        for p in self.audio_encoder.parameters():
            p.requires_grad = False
        for p in self.score_encoder.parameters():
            p.requires_grad = False
        
        if n_unfreeze > 0:
            self._unfreeze_last_n_layers(self.audio_encoder, n_unfreeze, name="audio")
            self._unfreeze_last_n_layers(self.score_encoder, n_unfreeze, name="score")
            
        # Pooling Strategies
        self.visual_pooling_type = getattr(config, 'pooling_type', 'concat')
        self.visual_gem = GeM(p=config.gem_p_init, learnable=True)
        self.score_dim = raw_score_dim * 2 if self.visual_pooling_type == 'concat' else raw_score_dim
        
        audio_pooling = getattr(config, 'audio_pooling_type', 'mean')
        self.audio_pooling = AttentionPooling(self.audio_dim) if audio_pooling == 'attention' else nn.Identity()

        # Batch Norms (Frozen after CCA)
        self.audio_bn = nn.BatchNorm1d(self.audio_dim)
        self.score_bn = nn.BatchNorm1d(self.score_dim)
        
        # Projection Heads (Enhanced)
        projector_type = getattr(config, 'projector_type', 'residual')
        if projector_type == 'residual':
            self.audio_projection = ResidualProjection(
                self.audio_dim, 
                config.shared_embedding_dim,
                dropout=config.adapter_dropout
            )
            self.score_projection = ResidualProjection(
                self.score_dim, 
                config.shared_embedding_dim, 
                dropout=config.adapter_dropout
            )
        elif projector_type == 'linear':
            self.audio_projection = nn.Linear(self.audio_dim, config.shared_embedding_dim, bias=False)
            self.score_projection = nn.Linear(self.score_dim, config.shared_embedding_dim, bias=False)
        elif projector_type == 'mlp':
            self.audio_projection = nn.Sequential(
                nn.Linear(self.audio_dim, self.audio_dim * 4),
                nn.GELU(),
                nn.Dropout(config.adapter_dropout),
                nn.Linear(self.audio_dim * 4, config.shared_embedding_dim)
            )
            self.score_projection = nn.Sequential(
                nn.Linear(self.score_dim, self.score_dim * 4),
                nn.GELU(),
                nn.Dropout(config.adapter_dropout),
                nn.Linear(self.score_dim * 4, config.shared_embedding_dim)
            )
        else:
            raise ValueError(f"Unknown projector_type: {projector_type}")
        
        # Logit Scale
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / config.dcl_temperature))

        # ── Learnable MTL Weights (Kendall et al. 2018 Uncertainty Weighting) ──
        # For each task i, we learn log(sigma_i). The loss becomes:
        #   L_i / (2 * sigma_i^2) + log(sigma_i)
        # where sigma_i = exp(log_sigma_i), so the task can dynamically down/up-weight itself.
        # Initialized so that sigma_i starts such that 1/(2*sigma_i^2) ≈ config.weight_mtl_i
        # i.e. log_sigma_i = 0.5 * log(1 / (2 * w_i))
        self._mtl_task_names = [
            "key", "register", "polyphony", "density",
            "num_notes", "num_barlines", "tempo", "meter"
        ]
        if getattr(config, 'learnable_mtl_weights', False):
            init_weights = {
                "key":          config.weight_mtl_key,
                "register":     config.weight_mtl_register,
                "polyphony":    config.weight_mtl_polyphony,
                "density":      config.weight_mtl_density,
                "num_notes":    config.weight_mtl_num_notes,
                "num_barlines": config.weight_mtl_num_barlines,
                "tempo":        config.weight_mtl_tempo,
                "meter":        config.weight_mtl_meter,
            }
            # log_sigma init: sigma = sqrt(1/(2*w)), log_sigma = 0.5*log(1/(2*w))
            self.mtl_log_vars = nn.ParameterDict({
                task: nn.Parameter(
                    torch.tensor(0.5 * np.log(1.0 / max(2.0 * w, 1e-6)))
                )
                for task, w in init_weights.items()
            })
        else:
            self.mtl_log_vars = None

        self._init_mtl_heads(config)


    def train(self, mode: bool = True):
        """
        Override default train() to ensure that frozen layers (specifically BatchNorm 
        and Dropout layers inside the frozen parts of the encoders) remain in eval mode.
        If we don't do this, PyTorch will set them to train() mode in Phase 3, dropping 
        their highly-optimized running statistics and causing catastrophic feature collapse.
        """
        super().train(mode)
        if not mode:
            return self
            
        # For every submodule, if ALL its parameters are frozen, force it to eval mode
        for module in self.modules():
            # If the module has parameters and all of them are frozen
            has_params = False
            all_frozen = True
            for p in module.parameters(recurse=False):
                has_params = True
                if p.requires_grad:
                    all_frozen = False
                    break
            
            # Submodules like Dropout or BatchNorm might not have direct parameters 
            # in some architectures, but if their parent's parameters are frozen, 
            # we should technically freeze them too. A safer heuristic for encoders:
            # If a module is part of the encoders, check its parameters recursively.
            
        # Explicitly protect the encoders
        for encoder_name in ['audio_encoder', 'score_encoder']:
            if hasattr(self, encoder_name):
                encoder = getattr(self, encoder_name)
                for name, module in encoder.named_modules():
                    # If this specific module block has NO trainable parameters 
                    # anywhere functionally below it, force it to evaluate.
                    if not any(p.requires_grad for p in module.parameters(recurse=True)):
                        module.eval()
                        
        # Ensure top-level BN stays frozen if initialized from CCA
        if hasattr(self, 'audio_bn') and getattr(self.audio_bn, 'weight', None) is not None and getattr(self.audio_bn, 'weight').requires_grad is False:
            self.audio_bn.eval()
            self.score_bn.eval()
                        
        return self

    def _unfreeze_last_n_layers(self, encoder, n: int, name: str):
        """Unfreeze the last n transformer blocks / conv stages of an encoder."""
        # Collect all named children blocks in order
        children = list(encoder.named_modules())
        
        # Try to identify the main sequential block list for common architectures
        # For wav2vec2/HuBERT/MuQ style: encoder.encoder.layers or encoder.layers
        # For ConvNext style: encoder.stages
        layer_list = None
        for attr in ['encoder.layers', 'layers', 'model.encoder.layers',
                     'model.stages', 'stages']:
            obj = encoder
            try:
                for part in attr.split('.'):
                    obj = getattr(obj, part)
                if hasattr(obj, '__len__') and len(obj) > 0:
                    layer_list = obj
                    print(f"[Unfreeze] {name}: found layer list at '{attr}' with {len(layer_list)} items")
                    break
            except AttributeError:
                continue
        
        if layer_list is not None:
            total = len(layer_list)
            unfreeze_from = max(0, total - n)
            for i, layer in enumerate(layer_list):
                if i >= unfreeze_from:
                    for p in layer.parameters():
                        p.requires_grad = True
            n_trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
            print(f"[Unfreeze] {name}: unfroze last {n}/{total} layers → {n_trainable:,} trainable params")
        else:
            # Fallback: unfreeze the last n% of all parameters by position
            all_params = list(encoder.parameters())
            cutoff = max(0, len(all_params) - n * 10)  # rough heuristic
            for p in all_params[cutoff:]:
                p.requires_grad = True
            print(f"[Unfreeze] {name}: fallback - unfroze last {len(all_params) - cutoff} param tensors")

    def _init_mtl_heads(self, config):
        """Instantiate linear classification and regression heads for all MTL tasks."""
        self.audio_key_head = nn.Linear(self.audio_dim, config.num_key_classes)
        self.score_key_head = nn.Linear(self.score_dim, config.num_key_classes)
        self.audio_tempo_head = nn.Linear(self.audio_dim, 1)
        self.audio_polyphony_head = nn.Linear(self.audio_dim, config.num_polyphony_classes)
        self.audio_register_head = nn.Linear(self.audio_dim, 1)
        self.audio_density_head = nn.Linear(self.audio_dim, 1)
        self.audio_num_notes_head = nn.Linear(self.audio_dim, 1)
        self.audio_num_barlines_head = nn.Linear(self.audio_dim, 1)
        self.score_polyphony_head = nn.Linear(self.score_dim, config.num_polyphony_classes)
        self.score_meter_head = nn.Linear(self.score_dim, config.num_meter_classes)
        self.score_register_head = nn.Linear(self.score_dim, 1)
        self.score_density_head = nn.Linear(self.score_dim, 1)
        self.score_num_notes_head = nn.Linear(self.score_dim, 1)
        self.score_num_barlines_head = nn.Linear(self.score_dim, 1)

    def freeze_normalization(self):
        """Freeze BN layers to act as fixed scalers from CCA."""
        self.audio_bn.eval()
        self.score_bn.eval()
        for p in self.audio_bn.parameters():
            p.requires_grad = False
        for p in self.score_bn.parameters():
            p.requires_grad = False

    def init_from_cca_weights(self, dct):
        print("[Model] 🚀 Injecting CCA...")
        
        projector_type = getattr(self.config, 'projector_type', 'residual')
        if projector_type == 'mlp':
            print("[Model] ⚠️ Projector is 'mlp'. CCA injection is disabled for the projector due to architecture mismatch.")
            with torch.no_grad():
                self.audio_bn.running_mean.copy_(dct['mean_audio'])
                self.audio_bn.running_var.copy_(dct['var_audio'])
                self.score_bn.running_mean.copy_(dct['mean_score'])
                self.score_bn.running_var.copy_(dct['var_score'])
                if self.audio_bn.affine:
                    self.audio_bn.weight.fill_(1.0)
                    self.audio_bn.bias.fill_(0.0)
                    self.score_bn.weight.fill_(1.0)
                    self.score_bn.bias.fill_(0.0)
                self.freeze_normalization()
                self.logit_scale.fill_(3.0)
            print("[Model] ✅ Normalization injected. Logit scale reset. MLP projector kept randomly initialized.")
            return

        with torch.no_grad():
            if projector_type == 'residual':
                a_proj_weight = self.audio_projection.linear_base.weight
                s_proj_weight = self.score_projection.linear_base.weight
            elif projector_type == 'linear':
                a_proj_weight = self.audio_projection.weight
                s_proj_weight = self.score_projection.weight

            if dct['w_audio'].shape == a_proj_weight.shape:
                a_proj_weight.copy_(dct['w_audio'])
                s_proj_weight.copy_(dct['w_score'])
                
                self.audio_bn.running_mean.copy_(dct['mean_audio'])
                self.audio_bn.running_var.copy_(dct['var_audio'])
                self.score_bn.running_mean.copy_(dct['mean_score'])
                self.score_bn.running_var.copy_(dct['var_score'])
                
                if self.audio_bn.affine:
                    self.audio_bn.weight.fill_(1.0)
                    self.audio_bn.bias.fill_(0.0)
                    self.score_bn.weight.fill_(1.0)
                    self.score_bn.bias.fill_(0.0)
                
                # Reset gates to 0 to ensure we start EXACTLY at CCA performance
                # self.audio_projection.gate.fill_(0.0)
                # self.score_projection.gate.fill_(0.0)
                
                self.freeze_normalization()
                
                # CRITICAL: Conditional Freezing of Linear Base
                if hasattr(self.config, 'trainable_cca_projection') and self.config.trainable_cca_projection:
                    print("[Model] 🔓 Phase 2: Fine-Tuning Mode (Linear Base UN-FROZEN).")
                    if projector_type == 'residual':
                        self.audio_projection.linear_base.requires_grad_(True)
                        self.score_projection.linear_base.requires_grad_(True)
                    else:
                        self.audio_projection.requires_grad_(True)
                        self.score_projection.requires_grad_(True)
                else:
                    print("[Model] ❄️ Phase 1: Stabilization Mode (Linear Base FROZEN).")
                    if projector_type == 'residual':
                        self.audio_projection.linear_base.requires_grad_(False)
                        self.score_projection.linear_base.requires_grad_(False)
                    else:
                        self.audio_projection.requires_grad_(False)
                        self.score_projection.requires_grad_(False)
                
                # Force Logit Scale to moderate value (20 -> log(20) approx 3.0)
                # 100 was too aggressive and caused divergence (Val Loss 35).
                # 20 is strong enough to use the signal but safe for gradients.
                with torch.no_grad():
                    self.logit_scale.fill_(3.0)

                print(f"[Model] ✅ CCA Injected. BN Frozen. Linear Base Trainable: {getattr(self.config, 'trainable_cca_projection', False)}.")

    def _pool_visual(self, hidden):
        if self.visual_pooling_type == 'concat':
            if hidden.ndim == 4:
                return torch.cat([hidden.mean(dim=[2,3]), hidden.flatten(2).max(dim=2).values], dim=1)
            return torch.cat([hidden.mean(dim=1), hidden.max(dim=1).values], dim=1)
        elif self.visual_pooling_type == 'gem':
            return self.visual_gem(hidden) if hidden.ndim == 4 else hidden.mean(dim=1)
        return hidden.mean(dim=[2,3]) if hidden.ndim == 4 else hidden.mean(dim=1)

    def forward(self, audio_input, score_input):
        """
        Encode raw audio waveform and score image into normalized shared embeddings.

        Both encoders run under ``torch.no_grad()`` (they are frozen); only the projection
        heads and MTL heads receive gradients.
        """
        with torch.no_grad():
            audio_seq = self.audio_encoder(audio_input, output_hidden_states=True).last_hidden_state
            
            score_out = self.score_encoder(pixel_values=score_input)
            if isinstance(score_out, torch.Tensor):
                score_seq = score_out
            elif hasattr(score_out, 'last_hidden_state'):
                score_seq = score_out.last_hidden_state
            elif hasattr(score_out, 'pooler_output'):
                score_seq = score_out.pooler_output.unsqueeze(1)
            else:
                score_seq = score_out[0]
            
            score_feat = self._pool_visual(score_seq)
            
            if isinstance(self.audio_pooling, AttentionPooling):
                audio_feat = self.audio_pooling(audio_seq)
            else:
                audio_feat = audio_seq.mean(dim=1)

        # Apply BN (Frozen) -> Projection (Residual)
        a_emb = self.audio_projection(self.audio_bn(audio_feat))
        s_emb = self.score_projection(self.score_bn(score_feat))
        
        return {
            "audio_emb": F.normalize(a_emb, p=2, dim=1),
            "score_emb": F.normalize(s_emb, p=2, dim=1),
            "logit_scale": torch.clamp(self.logit_scale, max=4.6).exp(),
            
            "audio_features": audio_feat,
            "score_features": score_feat,
            
            "gate_audio": getattr(self.audio_projection, 'gate', torch.tensor(0.0)),
            "gate_score": getattr(self.score_projection, 'gate', torch.tensor(0.0)),
            
            # MTL Heads
            "key_pred_audio": self.audio_key_head(audio_feat),
            "key_pred_score": self.score_key_head(score_feat),
            "tempo_pred_audio": self.audio_tempo_head(audio_feat),
            "polyphony_pred_audio": self.audio_polyphony_head(audio_feat),
            "register_pred_audio": self.audio_register_head(audio_feat),
            "density_pred_audio": self.audio_density_head(audio_feat),
            "num_barlines_pred_audio": self.audio_num_barlines_head(audio_feat),
            "num_notes_pred_audio": self.audio_num_notes_head(audio_feat),
            
            "polyphony_pred_score": self.score_polyphony_head(score_feat),
            "meter_pred_score": self.score_meter_head(score_feat),
            "register_pred_score": self.score_register_head(score_feat),
            "density_pred_score": self.score_density_head(score_feat),
            "num_barlines_pred_score": self.score_num_barlines_head(score_feat),
            "num_notes_pred_score": self.score_num_notes_head(score_feat),
        }

    def forward_from_features(self, audio_features, score_features):
        """Used when features are precomputed or during CCA warmup."""
        if audio_features.ndim == 3:
            if isinstance(self.audio_pooling, AttentionPooling):
                audio_features = self.audio_pooling(audio_features)
            else:
                audio_features = audio_features.mean(dim=1)
        
        if score_features.ndim == 3:
             # Handle 3D score features (check if already pooled or not)
             if self.visual_pooling_type == 'concat' and score_features.shape[1] > 2:
                 # If features are sequence, pool them
                 score_features = torch.cat([score_features.mean(dim=1), score_features.max(dim=1).values], dim=1)
             elif self.visual_pooling_type != 'concat' and score_features.shape[1] > 1:
                 score_features = score_features.mean(dim=1)

        if self.training and getattr(self.config, "input_feature_noise_std", 0.0) > 0:
            noise = self.config.input_feature_noise_std  # noqa: F841  (reserved for future augmentation)


        a_emb = self.audio_projection(self.audio_bn(audio_features))
        s_emb = self.score_projection(self.score_bn(score_features))
        
        return {
            "audio_emb": F.normalize(a_emb, p=2, dim=1),
            "score_emb": F.normalize(s_emb, p=2, dim=1),
            "logit_scale": torch.clamp(self.logit_scale, max=4.6).exp(),
            "audio_features": audio_features,
            "score_features": score_features,
            "gate_audio": getattr(self.audio_projection, 'gate', torch.tensor(0.0)),
            "gate_score": getattr(self.score_projection, 'gate', torch.tensor(0.0)),
            
            "key_pred_audio": self.audio_key_head(audio_features),
            "key_pred_score": self.score_key_head(score_features),
            "tempo_pred_audio": self.audio_tempo_head(audio_features),
            "polyphony_pred_audio": self.audio_polyphony_head(audio_features),
            "register_pred_audio": self.audio_register_head(audio_features),
            "density_pred_audio": self.audio_density_head(audio_features),
            "num_barlines_pred_audio": self.audio_num_barlines_head(audio_features),
            "num_notes_pred_audio": self.audio_num_notes_head(audio_features),
            
            "polyphony_pred_score": self.score_polyphony_head(score_features),
            "meter_pred_score": self.score_meter_head(score_features),
            "register_pred_score": self.score_register_head(score_features),
            "density_pred_score": self.score_density_head(score_features),
            "num_barlines_pred_score": self.score_num_barlines_head(score_features),
            "num_notes_pred_score": self.score_num_notes_head(score_features),
        }