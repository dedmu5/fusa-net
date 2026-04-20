"""
Training module for FUSA-Net.

Implements the full three-phase training pipeline:
  1. CCA warmup — fits canonical correlation analysis on frozen encoder features and injects
     the resulting projection weights into the model's linear base.
  2. Stabilization — trains only the non-linear residual correction while the linear base is frozen.
  3. Fine-tuning — optionally unfreezes the last encoder layers for end-to-end refinement.

Key design decisions documented inline: robust CCA fitting with jitter, Kendall uncertainty
weighting for MTL tasks, grouped batch sampling to maximise in-batch negatives, and early
stopping based on average R@1.
"""
import torch
import torch.optim as optim
import torch.cuda.amp as amp
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from accelerate import Accelerator, DistributedDataParallelKwargs
from pathlib import Path
from tqdm import tqdm
from dataclasses import asdict
import pandas as pd
import numpy as np
import os
import json
import subprocess
import importlib
from datetime import timedelta, datetime
import torch.nn.functional as F
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor
try:
    from safetensors.torch import load_file as load_safetensors
except ImportError:
    load_safetensors = None

from .config import FUSANetConfig
from .model import FUSANet
from .dataset import (
    FUSADataset,
    FUSANetCollator,
    PrecomputedEmbeddingsDataset,
    PrecomputedEmbeddingsCollator,
    GroupedBatchSampler
)
from .losses import calculate_symmetric_dcl_loss, calculate_mtl_losses
from .evaluation import evaluate_retrieval

class FUSANetTrainer:
    """
    End-to-end trainer for FUSA-Net.

    Orchestrates dataset loading, CCA-based projection warmup, optimizer setup, the
    train/validate loop, retrieval evaluation, checkpointing, and early stopping.
    All distributed operations are delegated to HuggingFace ``Accelerator``.
    """

    def __init__(self, config: FUSANetConfig):
        """
        Initialize the trainer, accelerator, and W&B tracker.

        Args:
            config: Full training configuration. All hyperparameters, paths, and flags
                    are read from this object — no other global state is used.
        """
        self.config = config
        try:
            default_timeout = int(os.environ.get("NCCL_TIMEOUT", "3600"))
        except:
            default_timeout = 3600
        os.environ.setdefault("NCCL_TIMEOUT", str(default_timeout))
        
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        self.accelerator = Accelerator(
            log_with="wandb", 
            kwargs_handlers=[ddp_kwargs],
            gradient_accumulation_steps=config.gradient_accumulation_steps
        )
        
        if self.accelerator.is_main_process:
            self._init_wandb()
            
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_loader = None
        self.val_loader = None
        self.global_step = 0
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        self.early_stopping_patience = getattr(config, 'early_stopping_patience', 15)
        self.early_stopping_counter = 0
        # Convergence tracking (ablation study)
        self.best_val_r1 = 0.0
        self.best_epoch = 0
        self.training_start_time = None

    def _init_wandb(self):
        try:
            self.accelerator.init_trackers(
                project_name=self.config.wandb_project,
                config=asdict(self.config),
                init_kwargs={"wandb": {"name": self.config.wandb_run_name or f"fusanet_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"}}
            )
            self.accelerator.print("✅ W&B tracker initialized")
        except Exception as e:
            self.accelerator.print(f"⚠️ W&B initialization failed: {e}")

    def _get_synced_processor(self):
        try:
            num_channels = self.model.score_encoder.config.num_channels
        except AttributeError:
            num_channels = 3
        self.accelerator.print(f"[Setup] Model expects input channels: {num_channels}")
        
        try:
            processor = AutoImageProcessor.from_pretrained(self.config.score_model_name)
        except (OSError, KeyError):
            self.accelerator.print(f"⚠️ Processor not found for {self.config.score_model_name}. Using generic ConvNeXt fallback.")
            processor = AutoImageProcessor.from_pretrained("facebook/convnext-base-224-22k")
            
        self.accelerator.print(f"[Setup] Processor normalization using model defaults.")
        return processor

    def _warmup_with_cca(self, dataset):
        """
        Checks for cached CCA weights. If not found, computes robust CCA and saves it.
        Then injects weights into the model.
        """
        cache_path = Path(self.config.cca_cache_path)
        
        # --- PHASE 1: COMPUTE (Rank 0 only) ---
        if self.accelerator.is_main_process and not cache_path.exists():
            self.accelerator.print("\n[CCA Warmup] 🧠 Starting CCA Computation...")
            safe_batch = self.config.generation_batch_size
            
            # Override for CCA speedup
            if safe_batch < 128: safe_batch = 128

            if isinstance(dataset, PrecomputedEmbeddingsDataset):
                safe_batch = self.config.batch_size
                
            self.accelerator.print(f"[CCA Warmup] Gathering data (batch={safe_batch})...")
            
            # Prepare temporary loader just for CCA
            # CRITICAL: Must shuffle to get a representative sample of the distribution!
            # Otherwise we might fit only on Baroque music (first 50k) and fail on Jazz.
            temp_loader = DataLoader(
                dataset, 
                batch_size=safe_batch, 
                shuffle=True, 
                num_workers=self.config.num_workers,
                collate_fn=PrecomputedEmbeddingsCollator() if isinstance(dataset, PrecomputedEmbeddingsDataset) else FUSANetCollator(self.config, self._get_synced_processor()),
                pin_memory=True
            )
            
            all_audio, all_score = [], []
            count = 0
            limit = getattr(self.config, 'cca_samples_limit', 150000)
            self.accelerator.print(f'[CCA Warmup] Sample limit: {limit}')
            
            self.model.eval() # Ensure model is in eval mode for feature extraction

            for batch in tqdm(temp_loader, desc="CCA Data Gather", total=min(len(temp_loader), limit // safe_batch)):
                aud, scr = None, None
                
                # CASE A: Precomputed Embeddings
                if "audio_features" in batch:
                    aud = batch["audio_features"]
                    scr = batch["score_features"]
                # CASE B: Raw Data
                elif "audio_inputs" in batch:
                    batch = {k: v.to(self.accelerator.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                    with torch.no_grad():
                        # Autocast for speed
                        with self.accelerator.autocast():
                            out = self.model(batch["audio_inputs"], batch["score_inputs"])
                            aud = out["audio_features"]
                            scr = out["score_features"]
                else:
                    continue

                # Pooling Logic match
                if aud.ndim == 3:
                    aud = aud.mean(dim=1)
                
                if scr.ndim == 3:
                    if self.config.pooling_type == 'concat':
                        avg_p = scr.mean(dim=1)
                        max_p = scr.max(dim=1).values
                        scr = torch.cat([avg_p, max_p], dim=1)
                    else:
                        scr = scr.mean(dim=1)

                all_audio.append(aud.float().cpu().numpy())
                all_score.append(scr.float().cpu().numpy())
                count += aud.shape[0]
                if count >= limit:
                    break
            
            if not all_audio:
                self.accelerator.print("[CCA Warmup] ⚠️ No data gathered. Skipping.")
            else:
                X_audio = np.concatenate(all_audio)[:limit]
                X_score = np.concatenate(all_score)[:limit]
                self.accelerator.print(f"[CCA Warmup] Fitting CCA on {X_audio.shape[0]} samples...")
                
                # Stability
                X_audio = np.nan_to_num(X_audio, nan=0.0)
                X_score = np.nan_to_num(X_score, nan=0.0)
                X_audio += 1e-6 * np.random.randn(*X_audio.shape)
                X_score += 1e-6 * np.random.randn(*X_score.shape)
                
                scaler_a = StandardScaler().fit(X_audio)
                scaler_v = StandardScaler().fit(X_score)
                X_audio_scaled = scaler_a.transform(X_audio)
                X_score_scaled = scaler_v.transform(X_score)
                
                # Robust CCA Fit Loop
                cca_success = False
                input_noise_levels = [1e-6, 1e-5, 1e-4, 1e-3]
                
                cca = None
                for i, jitter in enumerate(input_noise_levels):
                    self.accelerator.print(f"[CCA Warmup] Attempt {i+1}/4: Fitting with jitter={jitter}...")
                    X_a_jit = X_audio_scaled + jitter * np.random.randn(*X_audio_scaled.shape)
                    X_s_jit = X_score_scaled + jitter * np.random.randn(*X_score_scaled.shape)
                    
                    cca_run = CCA(n_components=self.config.shared_embedding_dim, max_iter=5000, tol=1e-6)
                    try:
                        cca_run.fit(X_s_jit, X_a_jit)
                        cca_success = True
                        cca = cca_run
                        self.accelerator.print(f"[CCA Warmup] ✅ Converged with jitter={jitter}")
                        break
                    except Exception as e:
                         self.accelerator.print(f"[CCA Warmup] ⚠️ Attempt {i+1} Failed: {e}")
                
                if cca_success:
                    try:
                        # Save weights for the Linear layer input
                        # FIX: Explicitly solve for the projection matrix to guarantee alignment
                        X_c, Y_c = cca.transform(X_score_scaled, X_audio_scaled)
                        
                        # --- ROBUSTNESS FIX: Weight components by Correlation ---
                        # CCA output components have unit variance. 
                        # This means noisy components (corr ~ 0.1) have equal magnitude to signal (corr ~ 0.9).
                        # This destroys Cosine Similarity. We must scale by correlation.
                        
                        # Calculate correlations for each component
                        corrs = [np.corrcoef(X_c[:, i], Y_c[:, i])[0, 1] for i in range(X_c.shape[1])]
                        corrs = np.array(corrs)
                        self.accelerator.print(f"[CCA Warmup] Top 5 Corrs: {corrs[:5]}")
                        self.accelerator.print(f"[CCA Warmup] Avg Corr (All): {np.mean(corrs):.4f}")
                        
                        # Scale factor: Square of correlation is simpler, or just correlation?
                        # If we scale both X_c and Y_c by R, dot product scales by R^2. 
                        # This is aggressive but good for noise suppression.
                        # Let's use R (correlation coefficient) as weight.
                        scale_vector = corrs
                        
                        # Apply scaling to targets
                        X_c_weighted = X_c * scale_vector[None, :]
                        Y_c_weighted = Y_c * scale_vector[None, :]
                        
                        # Solve for Audio Matrix targeting Weighted Common Space
                        M_audio, _, _, _ = np.linalg.lstsq(X_audio_scaled, Y_c_weighted, rcond=None)
                        
                        # Solve for Score Matrix targeting Weighted Common Space
                        M_score, _, _, _ = np.linalg.lstsq(X_score_scaled, X_c_weighted, rcond=None)

                        cca_dict = {
                            "w_audio": torch.tensor(M_audio).t().float(),
                            "w_score": torch.tensor(M_score).t().float(),
                            "mean_audio": torch.tensor(scaler_a.mean_).float(),
                            "var_audio": torch.tensor(scaler_a.scale_ ** 2).float(),
                            "mean_score": torch.tensor(scaler_v.mean_).float(),
                            "var_score": torch.tensor(scaler_v.scale_ ** 2).float()
                        }
                        torch.save(cca_dict, cache_path)
                        self.accelerator.print(f"[CCA Warmup] 💾 Saved CCA weights to {cache_path}")
                    except Exception as e:
                        self.accelerator.print(f"[CCA Warmup] ❌ Failed to save weights: {e}")
                else:
                     self.accelerator.print("[CCA Warmup] ❌ All CCA attempts failed. Skipping initialization.")

        # --- PHASE 2: SYNCHRONIZATION ---
        self.accelerator.wait_for_everyone()

        # --- PHASE 3: LOAD (All Ranks) ---
        if cache_path.exists():
            self.accelerator.print(f"[CCA Warmup] ♻️ Loading cached CCA weights from {cache_path}")
            try:
                # Map to CPU to avoid OOM on load
                cca_weights = torch.load(cache_path, map_location="cpu")
                unwrapped_model = self.accelerator.unwrap_model(self.model)
                unwrapped_model.init_from_cca_weights(cca_weights)
                self.accelerator.print("[CCA Warmup] ✅ Loaded successfully.")
            except Exception as e:
                self.accelerator.print(f"[CCA Warmup] ⚠️ Failed to load cache: {e}")
        else:
             self.accelerator.print("[CCA Warmup] ⚠️ Cache not found after waiting (Calculation failed?). Skipping CCA injection.")

    def _get_git_hash(self) -> str:
        """Return current git commit hash for reproducibility logging."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True
            )
            return result.stdout.strip() if result.returncode == 0 else "unknown"
        except Exception:
            return "unknown"

    def _save_config_to_disk(self):
        """Serialize current config + git hash to output_dir/run_metadata.json."""
        try:
            output_dir = Path(self.config.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            metadata = {
                "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
                "git_commit": self._get_git_hash(),
                "config": asdict(self.config),
            }
            with open(output_dir / "run_metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)
            self.accelerator.print(f"[Setup] Config saved to {output_dir / 'run_metadata.json'}")
        except Exception as e:
            self.accelerator.print(f"[Setup] ⚠️ Could not save config: {e}")

    def setup(self):
        """
        Build the model, datasets, data loaders, optimizer, and scheduler.

        If ``config.precomputed_embeddings_dir`` is set, embeddings are generated on demand
        and cached to disk; subsequent runs load directly from the cache.  CCA warmup is
        always executed to ensure the correct freezing state of the linear projection base
        before the optimizer is created.
        """
        self.accelerator.print("[Setup] Initializing FUSA-Net model...")
        if self.accelerator.is_main_process:
            self._save_config_to_disk()
        self.model = FUSANet(self.config)
        self.model = self.accelerator.prepare(self.model)
        
        use_precomputed = self.config.precomputed_embeddings_dir is not None
        
        if use_precomputed:
            precomp_dir = Path(self.config.precomputed_embeddings_dir)
            train_path = precomp_dir / "train_precomputed.pt"
            val_path = precomp_dir / "val_precomputed.pt"
            
            if not (train_path.exists() and val_path.exists()):
                if self.accelerator.is_main_process:
                    self.accelerator.print(f"\n[Cache] ⚠️ Cache miss at: {precomp_dir}")
                    self.accelerator.print(f"[Cache] 🚀 Auto-generating embeddings for {self.config.score_model_name}...")
                    self._generate_and_save_embeddings(precomp_dir)
                self.accelerator.wait_for_everyone()
                self.accelerator.print("[Cache] Generation complete.")
            
            self.accelerator.print(f"[Setup] Loading embeddings from {precomp_dir}")
            train_dataset = PrecomputedEmbeddingsDataset(str(train_path))
            val_dataset = PrecomputedEmbeddingsDataset(str(val_path))
            collator = PrecomputedEmbeddingsCollator()
            
            # CCA WARMUP: ALWAYS Run this to ensure freezing logic (linear_base frozen) is applied!
            # If we skip this, linear_base remains unfrozen, creating extra params for the optimizer,
            # which then crashes when loading the smaller optimizer state from checkpoint.
            self._warmup_with_cca(train_dataset)

        else:
            self.accelerator.print("[Setup] Using FULL pipeline (No cache)")
            image_processor = self._get_synced_processor()
            train_dataset = FUSADataset(self.config, split='train')
            val_dataset = FUSADataset(self.config, split='validation')
            collator = FUSANetCollator(self.config, image_processor)
            
            # CCA WARMUP: ALWAYS Run this to ensure freezing logic (linear_base frozen) is applied!
            self._warmup_with_cca(train_dataset)

        train_batch_sampler = GroupedBatchSampler(
            train_dataset, 
            batch_size=self.config.batch_size, 
            samples_per_piece=getattr(self.config, "samples_per_piece", 2),
            shuffle=True, 
            drop_last=True
        )
        val_batch_sampler = GroupedBatchSampler(
            val_dataset, 
            batch_size=self.config.batch_size, 
            samples_per_piece=getattr(self.config, "samples_per_piece", 2),
            shuffle=False, 
            drop_last=True
        )
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            num_workers=self.config.num_workers,
            pin_memory=True,
            collate_fn=collator
        )
        self.val_loader = DataLoader(
            val_dataset,
            batch_sampler=val_batch_sampler,
            num_workers=self.config.num_workers,
            pin_memory=True,
            collate_fn=collator
        )
        
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        self.accelerator.print(f"[Setup] Trainable params: {sum(p.numel() for p in trainable_params):,}")
        
        self.optimizer = optim.AdamW(trainable_params, lr=self.config.learning_rate, weight_decay=self.config.weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.2, patience=5)
        
        self.optimizer, self.train_loader, self.val_loader = self.accelerator.prepare(
            self.optimizer, self.train_loader, self.val_loader
        )
        self.accelerator.register_for_checkpointing(self.scheduler)
        
        if self.config.resume_from_checkpoint:
            self._resume_from_checkpoint()

    def _generate_and_save_embeddings(self, output_dir: Path):
        """
        Run both encoders over the full train and validation sets and persist the features.

        Saves ``train_precomputed.pt`` and ``val_precomputed.pt`` to ``output_dir``.
        Must be called only on the main process before ``accelerator.wait_for_everyone()``.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        image_processor = self._get_synced_processor()
        self.model.eval()
        
        # --- OPTIMIZED BATCH SIZE HANDLING ---
        gen_bs = self.config.generation_batch_size
        if gen_bs < 128: 
            self.accelerator.print(f"⚠️ Warning: generation_batch_size ({gen_bs}) is too small. Forcing to 256 for extraction.")
            gen_bs = self.config.generation_batch_size
            self.accelerator.print(f"[Cache] Generating embeddings with batch_size={gen_bs}")
            
        self.accelerator.print(f"[Cache] Generating embeddings with batch_size={gen_bs} (Autocast Enabled)...")
        
        for split in ['train', 'validation']:
            self.accelerator.print(f"[Cache] Processing {split}...")
            dataset = FUSADataset(self.config, split=split)
            # Ensure pin_memory=True for CPU->GPU speed
            collator = FUSANetCollator(self.config, image_processor)
            loader = DataLoader(
                dataset, batch_size=gen_bs, num_workers=self.config.num_workers, 
                collate_fn=collator, shuffle=False, pin_memory=True
            )
            loader = self.accelerator.prepare(loader)
            
            all_audio, all_score, all_pids, all_augs = [], [], [], []
            all_metadata = {}
            
            with torch.no_grad():
                for batch in tqdm(loader, disable=not self.accelerator.is_local_main_process):
                    # --- ENABLE AUTOCAST (FP16) FOR 2X SPEED ---
                    with self.accelerator.autocast():
                        outputs = self.model(audio_input=batch["audio_inputs"], score_input=batch["score_inputs"])
                        aud = outputs.get("audio_features_raw_sequence", outputs["audio_features"])
                        scr = outputs.get("score_features_raw_pooled", outputs["score_features"])
                    
                    # Move to CPU immediately, convert to float32 for safe saving
                    all_audio.append(aud.float().cpu())
                    all_score.append(scr.float().cpu())
                    all_pids.extend(batch["metadata"]["piece_ids"])
                    all_augs.extend(batch["metadata"]["augmentation_types"])
                    
                    for k, v in batch["metadata"].items():
                        if k.endswith("_label"):
                            if k not in all_metadata: all_metadata[k] = []
                            all_metadata[k].append(v.cpu())
            
            if len(all_audio) > 0:
                save_dict = {
                    "audio_embeddings": torch.cat(all_audio),
                    "score_embeddings": torch.cat(all_score),
                    "piece_ids": all_pids,
                    "augmentation_types": all_augs,
                    "metadata": {k: torch.cat(v) for k, v in all_metadata.items()}
                }
                file_split_name = "val" if split == "validation" else split
                save_path = output_dir / f"{file_split_name}_precomputed.pt"
                torch.save(save_dict, save_path)
                self.accelerator.print(f"[Cache] Saved {split} to {save_path}")

    def _resume_from_checkpoint(self):
        """
        Restore training state from ``config.resume_from_checkpoint``.

        Attempts a full accelerator state load first.  If that fails (e.g., optimizer
        parameter count mismatch after a CCA phase change), falls back to loading model
        weights only with a fresh optimizer.
        """
        try:
            self.accelerator.load_state(self.config.resume_from_checkpoint)
            self.start_epoch = int(Path(self.config.resume_from_checkpoint).name.split("epoch_")[1]) + 1
            self.global_step = self.start_epoch * len(self.train_loader)
            self.accelerator.print(f"✅ Resumed FULL STATE from {self.config.resume_from_checkpoint}")
        except Exception as e:
            self.accelerator.print(f"⚠️ Full resume failed (likely optimizer mismatch): {e}")
            self.accelerator.print("🔄 Attempting to load MODEL WEIGHTS ONLY (resetting optimizer)...")
            try:
                ckpt_path = Path(self.config.resume_from_checkpoint)
                weights_path = ckpt_path / "pytorch_model.bin"
                if not weights_path.exists():
                    weights_path = ckpt_path / "model.safetensors"
                
                if weights_path.exists():
                    if weights_path.suffix == ".safetensors":
                        if load_safetensors is None:
                            raise ImportError("safetensors not installed but checkpoint is .safetensors")
                        state_dict = load_safetensors(weights_path)
                    else:
                        # FIX: PyTorch 2.6 defaults weights_only=True which breaks on some legacy checkpoint structures.
                        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
                    
                    # Handle unwrapping
                    model = self.accelerator.unwrap_model(self.model)
                    model.load_state_dict(state_dict)
                    
                    # Recover epoch info
                    try:
                        self.start_epoch = int(ckpt_path.name.split("epoch_")[1]) + 1
                        self.global_step = self.start_epoch * len(self.train_loader)
                    except:
                        self.start_epoch = 0
                        self.global_step = 0
                        
                    self.accelerator.print(f"✅ Loaded WEIGHTS ONLY. Resuming from epoch {self.start_epoch} with FRESH optimizer.")
                else:
                    raise FileNotFoundError(f"No model weights found at {ckpt_path}")
            except Exception as e2:
                self.accelerator.print(f"❌ Failed to recover: {e2}")
                self.accelerator.print("Starting fresh (Warning: This might overwrite your progress if output_dir is same).")

    def train_epoch(self, epoch: int):
        """Run one training epoch and return averaged loss metrics."""
        self.model.train()
        metrics = {"train_loss": 0.0, "train_dcl": 0.0, "train_mtl": 0.0}
        
        progress = tqdm(self.train_loader, desc=f"Epoch {epoch+1}", disable=not self.accelerator.is_local_main_process)
        for batch in progress:
            with self.accelerator.accumulate(self.model):
                if "audio_features" in batch:
                    outputs = self.accelerator.unwrap_model(self.model).forward_from_features(
                        batch["audio_features"], batch["score_features"]
                    )
                else:
                    outputs = self.model(batch["audio_inputs"], batch["score_inputs"])

                logit_scale = outputs["logit_scale"]
                if getattr(self.config, 'clamp_logit_scale_max', None) is not None:
                    logit_scale = torch.clamp(logit_scale, max=self.config.clamp_logit_scale_max)

                dcl_loss, dcl_m = calculate_symmetric_dcl_loss(
                    outputs["audio_emb"], outputs["score_emb"], logit_scale,
                    batch["metadata"]["piece_ids"], batch["metadata"]["augmentation_types"],
                    self.config.dcl_weight_positive, self.config.dcl_weight_negative
                )
                
                # Pass mtl_log_vars to allow Kendall uncertainty weighting if enabled
                model_unwrapped = self.accelerator.unwrap_model(self.model)
                mtl_log_vars = getattr(model_unwrapped, 'mtl_log_vars', None)
                mtl_loss, mtl_m = calculate_mtl_losses(outputs, batch["metadata"], self.config, mtl_log_vars)
                
                total_loss = self.config.weight_dcl * dcl_loss + mtl_loss
                
                self.accelerator.backward(total_loss)

                # Capture gradient norm BEFORE clipping (informative for ablations)
                grad_norm = 0.0
                if self.accelerator.sync_gradients:
                    try:
                        all_params = [p for p in self.model.parameters() if p.grad is not None]
                        if all_params:
                            grad_norm = torch.nn.utils.clip_grad_norm_(
                                self.model.parameters(), 1.0
                            ).item()
                        else:
                            self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)
                    except Exception:
                        self.accelerator.clip_grad_norm_(self.model.parameters(), 1.0)

                self.optimizer.step()
                self.optimizer.zero_grad()
                
                metrics["train_loss"] += total_loss.item() if not torch.isnan(total_loss) else 0.0
                metrics["train_dcl"] += dcl_loss.item() if not torch.isnan(total_loss) else 0.0
                metrics["train_mtl"] += mtl_loss.item() if not torch.isnan(total_loss) else 0.0
                    
                if self.accelerator.is_main_process and self.global_step % self.config.log_interval == 0:
                    current_lr = self.optimizer.param_groups[0]["lr"]
                    gate_audio = outputs.get("gate_audio", torch.tensor(0.0)).item()
                    gate_score = outputs.get("gate_score", torch.tensor(0.0)).item()
                    logit_scale_val = outputs["logit_scale"].item() if isinstance(outputs["logit_scale"], torch.Tensor) else float(outputs["logit_scale"])
                    
                    log_dict = {
                        "train/total_loss": total_loss.item(),
                        "train/dcl_loss": dcl_loss.item(),
                        "train/mtl_loss": mtl_loss.item(),
                        "train/learning_rate": current_lr,
                        "train/logit_scale": logit_scale_val,
                        "train/gradient_norm": grad_norm,
                        "params/gate_audio": gate_audio,
                        "params/gate_score": gate_score,
                        # Legacy keys for backward compat w/ older W&B runs
                        "train/loss": total_loss.item(),
                        "train/dcl": dcl_loss.item(),
                        "train/mtl": mtl_loss.item(),
                        "train/lr": current_lr,
                    }

                    # ── Per-MTL-task losses (thesis Table logging) ────────────
                    _mtl_key_map = {
                        "mtl_key":          "mtl/key_loss",
                        "mtl_register":     "mtl/register_loss",
                        "mtl_polyphony":    "mtl/polyphony_loss",
                        "mtl_density":      "mtl/density_loss",
                        "mtl_num_notes":    "mtl/num_notes_loss",
                        "mtl_num_barlines": "mtl/num_barlines_loss",
                        "mtl_tempo":        "mtl/tempo_loss",
                        "mtl_meter":        "mtl/meter_loss",
                    }
                    for src_key, dst_key in _mtl_key_map.items():
                        if src_key in mtl_m:
                            log_dict[dst_key] = mtl_m[src_key]
                            
                    # Log effective MTL weights if learnable weights are active
                    for task_name in model_unwrapped._mtl_task_names:
                        weight_key = f"weight_eff/{task_name}"
                        if weight_key in mtl_m:
                            log_dict[weight_key] = mtl_m[weight_key]

                    if dcl_m:
                        for k, v in dcl_m.items():
                            if v is not None: log_dict[f"debug_dcl/{k}"] = v
                            
                    self.accelerator.log(log_dict, step=self.global_step)
                
                self.global_step += 1
                progress.set_postfix({"loss": total_loss.item()})
                    
        return {k: v / len(self.train_loader) for k, v in metrics.items()}

    def validate_epoch(self, epoch: int):
        """Evaluate the model on the validation set and return averaged loss metrics."""
        self.model.eval()
        metrics = {"val_loss": 0.0, "val_dcl": 0.0, "val_mtl": 0.0}
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Val", disable=not self.accelerator.is_local_main_process):
                if "audio_features" in batch:
                    outputs = self.accelerator.unwrap_model(self.model).forward_from_features(
                        batch["audio_features"], batch["score_features"]
                    )
                else:
                    outputs = self.model(batch["audio_inputs"], batch["score_inputs"])

                dcl_loss, _ = calculate_symmetric_dcl_loss(
                    outputs["audio_emb"], outputs["score_emb"], outputs["logit_scale"],
                    batch["metadata"]["piece_ids"], batch["metadata"]["augmentation_types"],
                    self.config.dcl_weight_positive, self.config.dcl_weight_negative
                )
                mtl_loss, _ = calculate_mtl_losses(outputs, batch["metadata"], self.config)
                
                total_loss = self.config.weight_dcl * dcl_loss + mtl_loss
                if not torch.isnan(total_loss):
                    metrics["val_loss"] += total_loss.item()
                    metrics["val_dcl"] += dcl_loss.item()
                    metrics["val_mtl"] += mtl_loss.item()
                    
        return {k: v / len(self.val_loader) for k, v in metrics.items()}

    def evaluate_downstream(self, epoch: int) -> dict:
        """
        Run optional downstream evaluation (retrieval, linear probe) and return metric dict.

        Retrieval is computed every ``config.save_interval`` epochs.  Results are also used
        to update the best R@1 tracker for early stopping.
        """
        downstream_metrics = {}
        if self.config.eval_retrieval and (epoch + 1) % self.config.save_interval == 0:
            self.accelerator.print("[Eval] Running retrieval evaluation...")
            try:
                raw_metrics = evaluate_retrieval(self.model, self.val_loader, self.accelerator)

                # ── Remap to thesis-standard naming ──────────────────────────
                # Original keys: retrieval_audio_to_score_r{k}, retrieval_score_to_audio_r{k}
                remapped = {}
                for k, v in raw_metrics.items():
                    if "audio_to_score" in k:
                        # e.g. retrieval_audio_to_score_r1 → val/a2s_R@1
                        rank = k.split("_r")[-1]
                        remapped[f"val/a2s_R@{rank}"] = v
                    elif "score_to_audio" in k:
                        rank = k.split("_r")[-1]
                        remapped[f"val/s2a_R@{rank}"] = v
                    else:
                        remapped[k] = v

                # Compute avg_R@1 across both retrieval directions
                a2s_r1 = remapped.get("val/a2s_R@1", 0.0)
                s2a_r1 = remapped.get("val/s2a_R@1", 0.0)
                remapped["val/avg_R@1"] = (a2s_r1 + s2a_r1) / 2.0

                downstream_metrics.update(remapped)

                # ── Convergence tracking ──────────────────────────────────────
                avg_r1 = remapped.get("val/avg_R@1", 0.0)
                if avg_r1 > self.best_val_r1:
                    self.best_val_r1 = avg_r1
                    self.best_epoch = epoch + 1
                    self.accelerator.print(
                        f"[Eval] 🏆 New best avg R@1: {avg_r1:.4f} at epoch {epoch+1}"
                    )

            except Exception as e:
                self.accelerator.print(f"⚠️ Retrieval evaluation failed: {e}")
                import traceback; traceback.print_exc()
        return downstream_metrics

    def save_checkpoint(self, epoch, val_loss):
        """Save full accelerator state for ``epoch``; also update ``best_model`` if ``val_loss`` improved."""
        if self.accelerator.is_main_process:
            path = Path(self.config.output_dir) / f"epoch_{epoch+1}"
            self.accelerator.save_state(str(path))
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.accelerator.save_state(str(Path(self.config.output_dir) / "best_model"))

    def train(self):
        """
        Run the full training loop from ``start_epoch`` to ``config.epochs``.

        Each epoch calls ``train_epoch``, ``validate_epoch``, and ``evaluate_downstream``
        in sequence, logs all metrics to W&B, saves checkpoints, and checks the early
        stopping criterion based on the best validation average R@1.
        """
        self.accelerator.print("🚀 Starting Training")
        self.training_start_time = datetime.now()
        if self.config.precomputed_embeddings_dir:
            self.accelerator.print(f"✅ Cache Active: {self.config.precomputed_embeddings_dir}")
            
        for epoch in range(self.start_epoch, self.config.epochs):
            train_m = self.train_epoch(epoch)
            val_m = self.validate_epoch(epoch)
            downstream_m = self.evaluate_downstream(epoch)
            
            if self.accelerator.is_main_process:
                # Canonical epoch-level metrics with thesis-standard naming
                epoch_metrics = {
                    # Training losses
                    "train/total_loss": train_m.get("train_loss", 0.0),
                    "train/dcl_loss": train_m.get("train_dcl", 0.0),
                    "train/mtl_loss": train_m.get("train_mtl", 0.0),
                    # Validation losses
                    "val/total_loss": val_m.get("val_loss", 0.0),
                    "val/dcl_loss": val_m.get("val_dcl", 0.0),
                    "val/mtl_loss": val_m.get("val_mtl", 0.0),
                    "epoch": epoch + 1,
                    # Legacy keys
                    **train_m, **val_m,
                }
                epoch_metrics.update(downstream_m)
                self.accelerator.log(epoch_metrics, step=self.global_step)
                self.accelerator.print(
                    f"Epoch {epoch+1}/{self.config.epochs}: "
                    f"Train Loss {train_m['train_loss']:.4f}, Val Loss {val_m['val_loss']:.4f}"
                )
                if downstream_m:
                    self.accelerator.print("  Retrieval Metrics:")
                    for k, v in downstream_m.items():
                        self.accelerator.print(f"    {k}: {v:.4f}")
                        
            self.scheduler.step(val_m['val_loss'])
            self.save_checkpoint(epoch, val_m['val_loss'])

            # ── Early Stopping Check ──────────────────────────────────────────
            patience = getattr(self.config, 'early_stopping_patience', 0)
            if patience > 0 and self.best_epoch > 0:
                if (epoch + 1) - self.best_epoch >= patience:
                    if self.accelerator.is_main_process:
                        self.accelerator.print(
                            f"\n⏹️ Early stopping triggered! "
                            f"No improvement in val/avg_R@1 for {patience} epochs.\n"
                        )
                    break

        # ── End-of-training summary ───────────────────────────────────────────
        if self.accelerator.is_main_process:
            total_time = (datetime.now() - self.training_start_time).total_seconds() / 3600.0
            summary = {
                "summary/best_val_r1": self.best_val_r1,
                "summary/best_epoch": self.best_epoch,
                "summary/total_epochs_run": self.config.epochs - self.start_epoch,
                "summary/training_hours": total_time,
            }
            self.accelerator.log(summary, step=self.global_step)
            self.accelerator.print(
                f"\n{'='*60}\n"
                f"Training Complete\n"
                f"Best avg R@1 : {self.best_val_r1:.4f} (epoch {self.best_epoch})\n"
                f"Total time   : {total_time:.2f}h\n"
                f"{'='*60}"
            )
            
        self.accelerator.end_training()