"""
Configuration module for FUSA-Net training.
"""
from dataclasses import dataclass
from typing import Optional

@dataclass
class FUSANetConfig:
    """Configuration for the FUSA-Net training pipeline."""
    # Paths
    data_dir: str = "./pdmx_fusa"
    output_dir: str = "./fusa_checkpoints"
    resume_from_checkpoint: Optional[str] = None
    precomputed_embeddings_dir: Optional[str] = None
    cca_cache_path: str = "./cca_checkpoint.pt"
    
    # Models
    audio_model_name: str = "OpenMuQ/MuQ-large-msd-iter"
    score_model_name: str = "antoniorv6/smt-camera-grandstaff"
    
    # Dimensiones
    encoder_dim: int = 1024
    shared_embedding_dim: int = 256
    
    # Audio
    target_sample_rate: int = 24000
    audio_max_samples: int = 30 * target_sample_rate
    audio_pooling_type: str = 'mean' 
    pooling_type: str = 'concat'
    trainable_cca_projection: bool = False
    unfreeze_last_n_layers: int = 0  # Number of last encoder layers to unfreeze (0 = fully frozen)
    
    # MTL Classes
    num_key_classes: int = 15
    num_polyphony_classes: int = 6
    num_meter_classes: int = 10
    
    # Normalization Stats Defaults
    tempo_mean: float = 120.0; tempo_std: float = 40.0
    register_mean: float = 60.0; register_std: float = 15.0
    density_mean: float = 0.5; density_std: float = 0.3
    num_barlines_mean: float = 20.0; num_barlines_std: float = 10.0
    num_notes_mean: float = 200.0; num_notes_std: float = 100.0
    num_rests_mean: float = 30.0; num_rests_std: float = 20.0
    
    # Weights
    weight_dcl: float = 1.0
    weight_mtl_key: float = 0.5
    weight_mtl_register: float = 0.3
    weight_mtl_polyphony: float = 0.4
    weight_mtl_density: float = 0.3
    weight_mtl_num_notes: float = 0.2
    weight_mtl_num_barlines: float = 0.2
    weight_mtl_tempo: float = 0.3
    weight_mtl_meter: float = 0.4
    weight_mtl_num_rests: float = 0.0
    
    # DCL
    dcl_temperature: float = 0.15
    dcl_weight_positive: float = 1.0
    dcl_weight_negative: float = 1.0
    
    # Training Params
    epochs: int = 50
    batch_size: int = 1024
    generation_batch_size: int = 512
    learning_rate: float = 1e-4
    weight_decay: float = 0.1
    gradient_accumulation_steps: int = 1
    num_workers: int = 4
    early_stopping_patience: int = 15
    
    # Splits
    validation_split_size: float = 0.1
    test_split_size: float = 0.1
    dataset_percentage: float = 1.0
    min_group_size: int = 6
    random_seed: int = 42
    samples_per_piece: int = 2
    
    # Logging
    wandb_project: str = "fusa_contrastive_training"
    wandb_run_name: Optional[str] = None
    log_interval: int = 10
    eval_interval: int = 500
    save_interval: int = 5
    eval_retrieval: bool = True
    eval_linear_probe: bool = True
    eval_zero_shot: bool = False
    
    # Misc
    clamp_logit_scale_max: Optional[float] = 4.6
    save_full_state: bool = True
    clean_temp_after_save: bool = False
    adapter_dropout: float = 0.1
    adapter_norm_audio: str = 'batch'
    adapter_norm_score: str = 'layer'
    input_feature_noise_std: float = 0.0
    gem_p_init: float = 3.0
    attention_use_mlp: bool = False
    disable_cca: bool = False
    projector_type: str = 'residual'
    cca_samples_limit: int = 150000
    learnable_mtl_weights: bool = False   # If True, use Kendall uncertainty weighting
    mtl_audio_only: bool = False          # If True, only use MTL losses from audio encoder
    mtl_visual_only: bool = False         # If True, only use MTL losses from score encoder