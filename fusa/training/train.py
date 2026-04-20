""" FUSA-Net Training Entry Point. """
import argparse
import torch
from pathlib import Path
from fusa.model import FUSANetConfig, FUSANetTrainer

def parse_args():
    """Parse command-line arguments and return a Namespace object."""
    parser = argparse.ArgumentParser()
    # Paths
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--precomputed_dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--cca_cache_path", type=str, default="./cca_checkpoint.pt",
                        help="Shared path for the CCA warmup cache. Reuse across ablations to avoid recomputation.")

    # Models
    parser.add_argument("--audio_encoder", type=str, default="OpenMuQ/MuQ-large-msd-iter")
    parser.add_argument("--score_encoder", type=str, default="antoniorv6/smt-camera-grandstaff")

    # Dimensions and pooling
    parser.add_argument("--projection_dim", type=int, default=256)
    parser.add_argument("--audio_pooling_type", type=str, default="mean", help="'mean' recommended for CCA.")
    parser.add_argument("--pooling_type", type=str, default="concat", help="'concat' recommended for SMT.")

    # Training
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--generation_batch_size", type=int, default=32)

    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=1)

    # Dataset
    parser.add_argument("--dataset_pct", type=float, default=1.0)
    parser.add_argument("--min_group_size", type=int, default=6)
    parser.add_argument("--samples_per_piece", type=int, default=2)
    parser.add_argument("--use_precomputed", action="store_true")
    parser.add_argument("--trainable_cca_projection", action="store_true", help="If set, unfreezes CCA linear base weights.")
    parser.add_argument("--unfreeze_last_n_layers", type=int, default=0, help="Number of last encoder layers to unfreeze for fine-tuning (0=fully frozen).")
    parser.add_argument("--disable_cca", action="store_true", help="Skip CCA initialization (Cold Start).")
    parser.add_argument("--projector_type", type=str, default="residual", choices=["residual", "linear", "mlp"], help="Type of projector architecture.")
    parser.add_argument("--cca_samples_limit", type=int, default=150000,
                        help="Max samples to gather for CCA fitting. Reduce to 30000-50000 to speed up ablations.")

    # Loss parameters
    parser.add_argument("--dcl_weight", type=float, default=1.0)
    parser.add_argument("--dcl_temp", type=float, default=0.07)
    parser.add_argument("--clamp_logit_scale_max", type=float, default=4.6)

    # MTL Individual Weights (8 named fields, directly matching FUSANetConfig)
    # These are the canonical way to set MTL weights — each task is explicit.
    parser.add_argument("--weight_mtl_key",          type=float, default=0.5)
    parser.add_argument("--weight_mtl_register",     type=float, default=0.3)
    parser.add_argument("--weight_mtl_polyphony",    type=float, default=0.4)
    parser.add_argument("--weight_mtl_density",      type=float, default=0.3)
    parser.add_argument("--weight_mtl_num_notes",    type=float, default=0.2)
    parser.add_argument("--weight_mtl_num_barlines", type=float, default=0.2)
    parser.add_argument("--weight_mtl_tempo",        type=float, default=0.3)
    parser.add_argument("--weight_mtl_meter",        type=float, default=0.4)
    
    parser.add_argument("--adapter_dropout", type=float, default=0.0)
    parser.add_argument("--input_feature_noise_std", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learnable_mtl_weights", action="store_true",
                        help="Use learnable uncertainty-based MTL weights (Kendall 2018) instead of fixed scalar weights")

    # Logging
    parser.add_argument("--wandb_project", type=str, default="fusa_contrastive")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--save_interval", type=int, default=5)

    return parser.parse_args()

def create_config(args):
    """Build a FUSANetConfig from parsed command-line arguments."""
    return FUSANetConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        resume_from_checkpoint=args.resume,
        precomputed_embeddings_dir=args.precomputed_dir,
        
        audio_model_name=args.audio_encoder,
        score_model_name=args.score_encoder,
        shared_embedding_dim=args.projection_dim,
        
        epochs=args.epochs,
        batch_size=args.batch_size,
        generation_batch_size=args.generation_batch_size,
        
        learning_rate=args.lr,
        num_workers=args.num_workers,
        gradient_accumulation_steps=args.grad_accum_steps,
        dataset_percentage=args.dataset_pct,
        min_group_size=args.min_group_size,
        random_seed=args.seed,
        
        weight_dcl=args.dcl_weight,
        dcl_temperature=args.dcl_temp,

        # MTL weights: each task mapped explicitly to the correct config field
        weight_mtl_key=args.weight_mtl_key,
        weight_mtl_register=args.weight_mtl_register,
        weight_mtl_polyphony=args.weight_mtl_polyphony,
        weight_mtl_density=args.weight_mtl_density,
        weight_mtl_num_notes=args.weight_mtl_num_notes,
        weight_mtl_num_barlines=args.weight_mtl_num_barlines,
        weight_mtl_tempo=args.weight_mtl_tempo,
        weight_mtl_meter=args.weight_mtl_meter,
        
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        save_interval=args.save_interval,
        
        clamp_logit_scale_max=args.clamp_logit_scale_max,
        samples_per_piece=args.samples_per_piece,
        adapter_dropout=args.adapter_dropout,
        input_feature_noise_std=args.input_feature_noise_std,
        
        audio_pooling_type=args.audio_pooling_type,
        pooling_type=args.pooling_type,
        trainable_cca_projection=args.trainable_cca_projection,
        unfreeze_last_n_layers=args.unfreeze_last_n_layers,
        disable_cca=args.disable_cca,
        learnable_mtl_weights=args.learnable_mtl_weights,
        projector_type=args.projector_type,
        cca_cache_path=args.cca_cache_path,
        cca_samples_limit=args.cca_samples_limit
    )

def main():
    """Entry point: parse arguments, build config, and run training."""
    args = parse_args()
    if args.batch_size is None:
        args.batch_size = 32

    config = create_config(args)
    trainer = FUSANetTrainer(config)
    trainer.setup()
    trainer.train()
    print("\nTraining completed successfully.")

if __name__ == "__main__":
    main()