import argparse
import logging
import sys
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd
import numpy as np
import torch
import torchaudio
from torch.utils.data import DataLoader
from tqdm import tqdm
from accelerate import Accelerator

from .dataset import FusaAudioDataset
from .encoders import (
    get_all_encoder_configs,
    GeneralizedAudioEncoder,
    AudioEncoderConfig,
)
from .tasks import (
    evaluate_retrieval,
    evaluate_linear_probing,
    log_visualizations_wandb,
)

try:
    import wandb
except ImportError:
    print("Warning: 'wandb' module not found. Logging is disabled.")
    wandb = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore", message=".*PySoundFile failed. Trying audioread instead.*"
)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)


def extract_features(
    accelerator: Accelerator,
    dataset: FusaAudioDataset,
    encoder_configs: Dict[str, AudioEncoderConfig],
    batch_size: int,
    num_workers: int,
    output_dir: Path,
    max_audio_duration: float = 30.0,
) -> Dict[str, Tuple[Path, Path]]:
    """
    Phase 1: Iterate over all encoders, process the full dataset, and save
    embeddings to .npy files for downstream evaluation.
    Automatically skips encoders whose embeddings already exist on disk.
    """
    logger.info("--- Phase 1: Audio Feature Extraction ---")
    output_dir.mkdir(exist_ok=True)
    
    embedding_paths = {}

    for config_name, config in encoder_configs.items():
        output_path_npy = output_dir / f"embeddings_{config_name}.npy"
        output_path_names = output_dir / f"embeddings_{config_name}_names.txt"

        if output_path_npy.exists() and output_path_names.exists():
            accelerator.print(
                f"\n[SKIP] Embeddings for {config_name} already exist at {output_path_npy}. "
                "Skipping extraction."
            )
            embedding_paths[config_name] = (output_path_npy, output_path_names)
            continue

        accelerator.print(f"\nProcessing audio encoder: {config_name}")
        try:
            model = GeneralizedAudioEncoder(config)
        except Exception as e:
            accelerator.print(
                f"Error loading {config_name}. Skipping. Error: {e}"
            )
            accelerator.print(
                "Run 'fusa/evaluation/audio/precache.py' to pre-cache embeddings first."
            )
            continue

        def collate_fn(batch):
            batch = [item for item in batch if item is not None]
            if not batch:
                return None
            
            base_names = [item["base_name"] for item in batch]
            processed_audios = []

            for item in batch:
                waveform = item["audio"]
                sr = item["sample_rate"]

                # Stereo to Mono
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)

                # Resample if needed
                if sr != config.target_sample_rate:
                    resampler = torchaudio.transforms.Resample(
                        orig_freq=sr, new_freq=config.target_sample_rate
                    )
                    waveform = resampler(waveform)
                
                waveform = waveform.squeeze(0) 
                processed_audios.append(waveform)

            # Padding strategy
            max_length = max(audio.shape[0] for audio in processed_audios)
            global_max_length = int(config.target_sample_rate * max_audio_duration)
            max_length = min(max_length, global_max_length)

            if config.max_duration is not None:
                target_length = int(config.target_sample_rate * config.max_duration)
                max_length = min(max_length, target_length)

            normalized_audios = []
            for waveform in processed_audios:
                current_length = waveform.shape[0]
                if current_length > max_length:
                    waveform = waveform[:max_length]
                elif current_length < max_length:
                    padding = max_length - current_length
                    waveform = torch.nn.functional.pad(waveform, (0, padding))
                normalized_audios.append(waveform)

            audio_batch = torch.stack(normalized_audios)
            
            return {
                "audio": audio_batch,
                "base_names": base_names,
            }

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
        )

        model, dataloader = accelerator.prepare(model, dataloader)
        
        all_embeddings_list = []
        all_base_names_list = []

        pbar = tqdm(
            dataloader,
            desc=f"Extracting (Model: {config_name})",
            disable=not accelerator.is_local_main_process,
        )

        for batch in pbar:
            if batch is None:
                continue
            
            with torch.no_grad():
                embeddings = model.get_embedding(batch)
                gathered_embeddings = accelerator.gather(embeddings)
                gathered_base_names = accelerator.gather_for_metrics(batch["base_names"])

                all_embeddings_list.append(gathered_embeddings.cpu().numpy())
                all_base_names_list.extend(gathered_base_names)

        if not all_embeddings_list:
            accelerator.print(f"No embeddings generated for {config_name}")
            continue

        all_embeddings_np = np.concatenate(all_embeddings_list, axis=0)
        
        unique_names = []
        name_indices_in_batch_order = []
        seen_names = set()
        
        for i, name in enumerate(all_base_names_list):
            if name not in seen_names:
                unique_names.append(name)
                name_indices_in_batch_order.append(i)
                seen_names.add(name)
        
        all_embeddings_np = all_embeddings_np[name_indices_in_batch_order]
        all_base_names_list = unique_names
        
        if all_embeddings_np.shape[0] != len(all_base_names_list):
             accelerator.print(
                 f"Internal sync error for {config_name}. Skipping."
             )
             continue

        if accelerator.is_main_process:
            np.save(output_path_npy, all_embeddings_np)
            with open(output_path_names, 'w') as f:
                for name in all_base_names_list:
                    f.write(f"{name}\n")

            embedding_paths[config_name] = (output_path_npy, output_path_names)
            accelerator.print(
                f"Embeddings saved ({all_embeddings_np.shape}) to: {output_path_npy}"
            )
            accelerator.print(
                f"Embedding names saved ({len(all_base_names_list)}) to: {output_path_names}"
            )

    return embedding_paths


def _check_file_exists(base_name: str, audio_dir: Path) -> Optional[str]:
    """Helper function for ProcessPoolExecutor.map."""
    if (audio_dir / f"{base_name}.wav").exists():
        return base_name
    return None

def _load_features_loose(data_root: Path, num_workers: int) -> pd.DataFrame:
    """
    Flexible mode (default): loads all CSVs and filters by audio file existence.
    """
    logger.info("--- Loading Features (Flexible Mode) ---")
    try:
        all_csv_files = list(data_root.glob("*_features.csv"))
        if not all_csv_files:
            raise FileNotFoundError(f"No *_features.csv files found in {data_root}")
        
        logger.info(f"Loading {len(all_csv_files)} CSV files...")
        features_df = pd.concat(
            [pd.read_csv(f, sep=';') for f in tqdm(all_csv_files, desc="Loading CSVs")],
            ignore_index=True
        )
    except Exception as e:
        logger.error(f"Fatal error loading feature CSV files: {e}")
        sys.exit(1)

    audio_dir = data_root / "audio"
    all_base_names = features_df["output_base_name"].dropna().unique()
    
    logger.info(
        f"Verificando existencia de {len(all_base_names)} archivos de audio "
        f"en {audio_dir} (usando {num_workers} workers)..."
    )
    
    check_func = partial(_check_file_exists, audio_dir=audio_dir)
    
    valid_base_names = set()
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(
            executor.map(check_func, all_base_names, chunksize=1000),
            total=len(all_base_names),
            desc="Verifying audio files"
        ))
        valid_base_names = {name for name in results if name is not None}

    total_original = len(all_base_names)
    total_valid = len(valid_base_names)
    total_dropped = total_original - total_valid
    
    logger.info(
        f"Verification complete. Keeping {total_valid} unique samples. "
        f"Dropped {total_dropped} samples (listed in CSV but not found in audio/)."
    )

    if wandb is not None:
        try:
            wandb.log({
                "dataset_total_samples_in_csv": total_original,
                "dataset_valid_samples_found": total_valid,
                "dataset_missing_samples_dropped": total_dropped
            })
        except Exception:
            pass

    final_df = features_df[features_df['output_base_name'].isin(valid_base_names)].copy()
    final_df['key_signature_sharps'] = final_df['key_signature_sharps'].fillna("[0]").astype(str)
    final_df['pitch_mean'] = final_df['pitch_mean'].fillna(0.0)
    final_df['group_id'] = final_df['base_filename'] + "_" + final_df['fragment_index'].astype(str)
    
    logger.info(f"Total healthy rows loaded: {len(final_df)}")
    return final_df

def _check_all_files_exist_strict(df_group: pd.DataFrame, audio_dir: Path) -> bool:
    """All-or-nothing check for strict mode."""
    for base_name in df_group["output_base_name"].dropna().unique():
        if not (audio_dir / f"{base_name}.wav").exists():
            logger.warning(
                f"Dropping group '{df_group['base_filename'].iloc[0]}' "
                f"because audio is missing: {base_name}.wav"
            )
            return False
    return True

def _load_features_strict(data_root: Path) -> pd.DataFrame:
    """
    Strict mode: drops entire CSV groups with any missing audio or augmentation.
    """
    logger.info("--- Loading Features (Strict Mode) ---")
    all_csv_files = list(data_root.glob("*_features.csv"))
    if not all_csv_files:
        raise FileNotFoundError(f"No *_features.csv files found in {data_root}")

    audio_dir = data_root / "audio"
    healthy_dfs = []
    stats = {
        "total_csv": len(all_csv_files),
        "healthy_csv": 0,
        "corrupt_csv": 0,
        "missing_original": 0,
        "missing_audio": 0,
    }
    
    for csv_path in tqdm(all_csv_files, desc="Validating CSVs (strict mode)"):
        try:
            df = pd.read_csv(csv_path, sep=';')
        except Exception as e:
            logger.warning(f"Corrupt CSV: {csv_path.name}. Error: {e}")
            stats["corrupt_csv"] += 1
            continue

        if df.empty or "output_base_name" not in df.columns:
            logger.warning(f"Empty CSV or missing 'output_base_name' column: {csv_path.name}")
            stats["corrupt_csv"] += 1
            continue

        if "original" not in df["augmentation_type"].values:
            logger.warning(f"CSV missing 'original' row: {csv_path.name}")
            stats["missing_original"] += 1
            continue

        if not _check_all_files_exist_strict(df, audio_dir):
            stats["missing_audio"] += 1
            continue
        
        healthy_dfs.append(df)
        stats["healthy_csv"] += 1

    if not healthy_dfs:
        logger.error("No healthy CSV found in strict mode.")
        sys.exit(1)

    logger.info(
        f"Strict Mode - Summary:\n"
        f"  Total CSVs: {stats['total_csv']}\n"
        f"  Healthy: {stats['healthy_csv']}\n"
        f"  Corrupt: {stats['corrupt_csv']}\n"
        f"  Missing original row: {stats['missing_original']}\n"
        f"  Missing audio: {stats['missing_audio']}"
    )

    if wandb is not None:
        try:
            wandb.log({
                "strict_mode_total_csv": stats["total_csv"],
                "strict_mode_healthy_csv": stats["healthy_csv"],
                "strict_mode_corrupt_csv": stats["corrupt_csv"],
                "strict_mode_missing_original": stats["missing_original"],
                "strict_mode_missing_audio": stats["missing_audio"],
            })
        except Exception:
            pass

    features_df = pd.concat(healthy_dfs, ignore_index=True)
    features_df['key_signature_sharps'] = features_df['key_signature_sharps'].fillna("[0]").astype(str)
    features_df['pitch_mean'] = features_df['pitch_mean'].fillna(0.0)
    features_df['group_id'] = features_df['base_filename'] + "_" + features_df['fragment_index'].astype(str)
    
    logger.info(f"Total healthy rows loaded: {len(features_df)}")
    return features_df

def _create_comparative_visualizations(all_metrics_summary: Dict[str, Dict[str, Any]]):
    if wandb is None or not all_metrics_summary:
        return

    try:
        import plotly.graph_objects as go
    except ImportError:
        logger.warning("Plotly not available. Skipping comparative bar plots.")
        return

    models = list(all_metrics_summary.keys())
    
    metric_groups = {
        "Retrieval": [
            ("retrieval_top1_acc", "Top-1 Accuracy (%)", "higher_is_better"),
            ("retrieval_top3_acc", "Top-3 Accuracy (%)", "higher_is_better"),
            ("retrieval_top5_acc", "Top-5 Accuracy (%)", "higher_is_better"),
        ],
        "Classification (F1-Score)": [
            ("probe_augmentation_type_f1_macro", "Augmentation Type", "higher_is_better"),
            ("probe_key_signature_sharps_f1_macro", "Key Signature", "higher_is_better"),
            ("probe_time_signatures_f1_macro", "Time Signature", "higher_is_better"),
        ],
        "Classification (Accuracy)": [
            ("probe_augmentation_type_accuracy", "Augmentation Type", "higher_is_better"),
            ("probe_key_signature_sharps_accuracy", "Key Signature", "higher_is_better"),
            ("probe_time_signatures_accuracy", "Time Signature", "higher_is_better"),
        ],
        "Regression (R²)": [
            ("probe_max_polyphony_r2", "Max Polyphony", "higher_is_better"),
            ("probe_pitch_mean_r2", "Pitch Mean", "higher_is_better"),
            ("probe_pitch_range_semitones_r2", "Pitch Range", "higher_is_better"),
            ("probe_note_density_per_sec_r2", "Note Density", "higher_is_better"),
            ("probe_num_notes_r2", "Num Notes", "higher_is_better"),
            ("probe_num_rests_r2", "Num Rests", "higher_is_better"),
            ("probe_avg_melodic_interval_semitones_r2", "Avg Melodic Interval", "higher_is_better"),
            ("probe_avg_bpm_r2", "Avg BPM (Audio Only)", "higher_is_better"),
        ],
        "Regression (MSE)": [
            ("probe_max_polyphony_mse", "Max Polyphony", "lower_is_better"),
            ("probe_pitch_mean_mse", "Pitch Mean", "lower_is_better"),
            ("probe_pitch_range_semitones_mse", "Pitch Range", "lower_is_better"),
            ("probe_note_density_per_sec_mse", "Note Density", "lower_is_better"),
            ("probe_num_notes_mse", "Num Notes", "lower_is_better"),
            ("probe_num_rests_mse", "Num Rests", "lower_is_better"),
            ("probe_avg_melodic_interval_semitones_mse", "Avg Melodic Interval", "lower_is_better"),
            ("probe_avg_bpm_mse", "Avg BPM (Audio Only)", "lower_is_better"),
        ],
    }

    for group_name, metrics in metric_groups.items():
        for metric_key, metric_label, direction in metrics:
            values = []
            model_names = []
            for model in models:
                if metric_key in all_metrics_summary[model]:
                    values.append(all_metrics_summary[model][metric_key])
                    model_names.append(model)
            
            if not values:
                continue
            
            fig = go.Figure(data=[
                go.Bar(
                    x=model_names, 
                    y=values,
                    text=[f"{v:.4f}" if v < 10 else f"{v:.2f}" for v in values],
                    textposition='auto',
                    marker_color='indianred' if direction == 'lower_is_better' else 'lightseagreen'
                )
            ])
            fig.update_layout(
                title=f"{group_name}: {metric_label}",
                xaxis_title="Model",
                yaxis_title=metric_label,
                template="plotly_white",
                height=500,
                showlegend=False,
                xaxis={'tickangle': -45}
            )
            
            safe_group_name = group_name.replace(" ", "_").replace("(", "").replace(")", "").lower()
            safe_metric_name = metric_key.replace("probe_", "").replace("retrieval_", "")
            wandb.log({f"bar_plots/{safe_group_name}/{safe_metric_name}": fig})

    logger.info("Creating comprehensive summary table...")
    all_columns = set()
    for metrics in all_metrics_summary.values():
        all_columns.update(metrics.keys())
    all_columns.discard("model_name")
    all_columns = sorted(list(all_columns))
    
    table_columns = ["Model"] + all_columns
    summary_table = wandb.Table(columns=table_columns)
    
    for model_name, metrics in all_metrics_summary.items():
        row = [model_name]
        for col in all_columns:
            value = metrics.get(col, None)
            if value is None:
                row.append("N/A")
            elif isinstance(value, float):
                row.append(round(value, 4))
            else:
                row.append(value)
        summary_table.add_data(*row)
    
    wandb.log({"summary/complete_results_table": summary_table})
    logger.info("Comparative visualizations created")


def main(args):
    """Main entry point for audio encoder evaluation."""
    accelerator = Accelerator()
    
    if accelerator.is_main_process and wandb is not None:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            config=vars(args),
            name=f"audio_eval_{Path(args.data_dir).name}",
        )
    
    data_root = Path(args.data_dir).resolve()
    if not data_root.exists():
        logger.error(f"Data directory {data_root} does not exist.")
        sys.exit(1)
    
    logger.info(f"Data directory: {data_root}")

    if args.strict_check:
        features_df = _load_features_strict(data_root)
    else:
        features_df = _load_features_loose(data_root, args.num_workers)

    
    if args.subset < 1.0:
        logger.info(f"SUBSET MODE: Using {args.subset*100:.0f}% of audio samples.")
        try:
            # random_state=42 ensures consistency with visual evaluation
            features_df = features_df.sample(frac=args.subset, random_state=42).reset_index(drop=True)
        except ValueError as e:
            logger.error(f"Error creating subset: {e}")
            return
    
    encoder_configs = get_all_encoder_configs()
    logger.info(f"Evaluating {len(encoder_configs)} audio encoders.")

    output_dir = data_root / "audio_encoder_embeddings"
    embedding_paths = {}

    if not args.skip_extraction:
        dataset = FusaAudioDataset(data_root, features_df)
        embedding_paths = extract_features(
            accelerator=accelerator,
            dataset=dataset,
            encoder_configs=encoder_configs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            output_dir=output_dir,
            max_audio_duration=args.max_audio_duration,
        )
    else:
        logger.info("--- Skipping Phase 1: Loading pre-existing embeddings ---")
        if not output_dir.exists():
            logger.error(
                f"El directorio {output_dir} no existe. "
            "Cannot skip extraction without saved embeddings."
            )
            sys.exit(1)

        for config_name in encoder_configs.keys():
            path_npy = output_dir / f"embeddings_{config_name}.npy"
            path_names = output_dir / f"embeddings_{config_name}_names.txt"
            
            if path_npy.exists() and path_names.exists():
                embedding_paths[config_name] = (path_npy, path_names)
                logger.info(f"Embeddings found for: {config_name}")
            else:
                logger.warning(f"No embeddings found for: {config_name}")

    if not embedding_paths:
        logger.error("No embeddings generated or loaded. Exiting.")
        if wandb is not None:
            wandb.finish()
        return

    logger.info("
--- Phase 2: Downstream Evaluation ---")
    logger.info("
--- Phase 2: Downstream Evaluation ---")

    for model_name, path_tuple in embedding_paths.items():
        if not accelerator.is_main_process:
            continue
            
        try:
            path_npy, path_names = path_tuple
            logger.info(f"\nEvaluando modelo: {model_name} (desde {path_npy})")
            
            embeddings_np = np.load(path_npy)
            with open(path_names, 'r') as f:
                embeddings_names = [line.strip() for line in f.readlines()]
                
        except Exception as e:
            logger.error(f"Failed to load {path_npy} or {path_names}: {e}. Skipping.")
            continue

        if embeddings_np.shape[0] != len(embeddings_names):
            logger.error(
                f"Dimension mismatch for {model_name}: embeddings {embeddings_np.shape[0]} != names {len(embeddings_names)}. Skipping."
            )
            continue

        model_metrics = {"model_name": model_name}
        model_metrics["embedding_dim"] = embeddings_np.shape[1]
        
        retrieval_metrics = evaluate_retrieval(
            accelerator, features_df, embeddings_names, embeddings_np, model_name
        )
        model_metrics.update(retrieval_metrics)
        
        probe_metrics = evaluate_linear_probing(
            accelerator, features_df, embeddings_names, embeddings_np, model_name
        )
        model_metrics.update(probe_metrics)
        
        log_visualizations_wandb(
            accelerator, features_df, embeddings_names, embeddings_np, model_name
        )
        
        if wandb is not None:
            for key, value in model_metrics.items():
                if key != "model_name" and isinstance(value, (int, float)):
                    wandb.log({f"models/{model_name}/{key}": value})
        
        all_metrics_summary[model_name] = model_metrics

    if accelerator.is_main_process:
        logger.info("
--- Evaluation Complete. Generating Comparative Visualizations ---")
        logger.info("
--- Evaluation Complete. Generating Comparative Visualizations ---")
        
        print("\n" + "="*80)
        print("FINAL AUDIO ENCODER EVALUATION RESULTS")
        print("="*80)
        for model_name, metrics in all_metrics_summary.items():
            print(f"\nModelo: {model_name}")
            print(f" ├─ Dim: {metrics.get('embedding_dim')}")
            print(f" ├─ Retrieval Top-1: {metrics.get('retrieval_top1_acc', 0.0):.2f}%")
            print(f" ├─ Retrieval Top-3: {metrics.get('retrieval_top3_acc', 0.0):.2f}%")
            print(f" ├─ Retrieval Top-5: {metrics.get('retrieval_top5_acc', 0.0):.2f}%")
            print(f" ├─ Probe F1 (AugType): {metrics.get('probe_augmentation_type_f1_macro', 0.0):.4f}")
            print(f" └─ Probe MSE (PitchMean): {metrics.get('probe_pitch_mean_mse', 0.0):.4f}")
        print("="*80)
        
        if wandb is not None:
            wandb.finish()
        logger.info("Audio encoder evaluation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Audio encoder evaluation experiment for FUSA."
    )
    parser.add_argument(
        "data_dir", type=str, help="PDMX-FUSA dataset directory (containing 'audio/', 'images/', and '*_features.csv' files)."
    )
    parser.add_argument(
        "--batch_size", type=int, default=32, help="Batch size per GPU for feature extraction."
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="DataLoader workers and file verification workers."
    )
    parser.add_argument(
        "--skip_extraction", action="store_true", help="Skip Phase 1 (extraction) and load existing .npy files from 'data_dir/audio_encoder_embeddings/'."
    )
    parser.add_argument(
        "--wandb_project", type=str, default="fusa_audio_encoder_evaluation", help="W&B project name."
    )
    parser.add_argument(
        "--wandb_entity", type=str, default=None, help="W&B entity (username or team)."
    )
    parser.add_argument(
        "--strict_check", action="store_true", help="Enable strict mode: discard a full CSV if any audio is missing or the 'original' row is absent."
    )
    parser.add_argument(
        "--max_audio_duration", type=float, default=30.0, help="Maximum audio duration in seconds to avoid OOM (default: 30s)."
    )
    parser.add_argument(
        "--subset", type=float, default=1.0, help="Dataset fraction to use (0.0 to 1.0). E.g., 0.1 for 10%."
    )
    args = parser.parse_args()
    main(args)