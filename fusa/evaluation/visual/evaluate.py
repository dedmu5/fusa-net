import argparse
import logging
import sys
import json
import warnings
from pathlib import Path
from typing import Dict, Any, List, Optional
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F # <--- IMPORTANTE: Necesario para padding
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
from accelerate import Accelerator

from .dataset import FusaImageDataset
from .encoders import (
    get_all_encoder_configs,
    GeneralizedVisionEncoder
)
from .tasks import (
    evaluate_retrieval,
    evaluate_linear_probing,
    log_visualizations_wandb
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
    "ignore", message=".*Default grid_sample and affine_grid parameters.*"
)
logging.getLogger("transformers.modeling_utils").setLevel(logging.ERROR)

def extract_features(
    accelerator: Accelerator,
    dataset: FusaImageDataset,
    encoder_configs: Dict[str, Any],
    batch_size: int,
    num_workers: int,
    output_dir: Path,
) -> Dict[str, Path]:
    """
    Fase 1: Itera sobre todos los encoders, procesa el dataset completo y guarda
    embeddings to .npy files for downstream evaluation.
    Automatically skips encoders whose embeddings already exist on disk.
    """
    logger.info("--- Phase 1: Visual Feature Extraction ---")
    output_dir.mkdir(exist_ok=True)
    
    embedding_paths = {}

    for config_name, config in encoder_configs.items():
        output_path_npy = output_dir / f"embeddings_{config_name}.npy"
        output_path_names = output_dir / f"embeddings_{config_name}_names.txt"

        if output_path_npy.exists() and output_path_names.exists():
            accelerator.print(
                f"\n[SKIP] Los embeddings para {config_name} ya existen en {output_path_npy}. "
                "Skipping extraction."
            )
            embedding_paths[config_name] = (output_path_npy, output_path_names)
            continue

        accelerator.print(f"\nProcesando encoder: {config_name}")
        try:
            model = GeneralizedVisionEncoder(config)
            processor = config.processor_loader()
        except Exception as e:
            accelerator.print(
                f"Error loading {config_name}. Skipping. Error: {e}"
            )
            accelerator.print(
                "Run 'fusa/evaluation/visual/precache.py' to pre-cache models first."
            )
            continue

        def collate_fn(batch):
            batch = [item for item in batch if item is not None]
            if not batch:
                return None
            
            images = [item["image"] for item in batch]
            base_names = [item["base_name"] for item in batch]

            # 1. Detectar si es un procesador de Hugging Face (transformers)
            is_hf_processor = False
            if hasattr(processor, "__module__") and "transformers" in processor.__module__:
                is_hf_processor = True
            
            if is_hf_processor:
                # Camino para CLIP, DiT, TrOCR, DINOv2 (Hugging Face Standard)
                try:
                    inputs = processor(images=images, return_tensors="pt", padding=True)
                    return {
                        "pixel_values": inputs.pixel_values, 
                        "attention_mask": inputs.get("attention_mask"),
                        "base_names": base_names
                    }
                except Exception as e:
                    # Fallback
                    processed = [processor(img, return_tensors="pt")['pixel_values'][0] for img in images]
                    pixel_values = torch.stack(processed)
                    return {"pixel_values": pixel_values, "base_names": base_names}

            elif isinstance(processor, transforms.Compose) or callable(processor):
                # Camino para Zeus, SMT y Torchvision
                processed = [processor(img) for img in images]
                
                # Asegurar tensores
                processed = [torch.tensor(np.array(p)) if not torch.is_tensor(p) else p for p in processed]
                
                # --- FIX PARA ZEUS/SMT: PADDING DINÁMICO ---
                
                widths = [img.shape[-1] for img in processed]
                if len(set(widths)) > 1:
                    max_w = max(widths)
                    padded_processed = []
                    for img in processed:
                        current_w = img.shape[-1]
                        diff = max_w - current_w
                        if diff > 0:
                            # Pad (left, right, top, bottom). Rellenamos a la derecha con 0.
                            img = F.pad(img, (0, diff, 0, 0), value=0)
                        padded_processed.append(img)
                    processed = padded_processed
                
                pixel_values = torch.stack(processed)
                return {"pixel_values": pixel_values, "base_names": base_names}
            
            else:
                raise ValueError(f"Tipo de procesador desconocido: {type(processor)}")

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
            desc=f"Extrayendo (Modelo: {config_name})",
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
             accelerator.print(f"Internal sync error for {config_name}. Skipping.")
             continue

        if accelerator.is_main_process:
            np.save(output_path_npy, all_embeddings_np)
            with open(output_path_names, 'w') as f:
                for name in all_base_names_list:
                    f.write(f"{name}\n")
            
            embedding_paths[config_name] = (output_path_npy, output_path_names)
            accelerator.print(
                f"Embeddings guardados ({all_embeddings_np.shape}) en: {output_path_npy}"
            )
            accelerator.print(
                f"Nombres de Embeddings guardados ({len(all_base_names_list)}) en: {output_path_names}"
            )

    return embedding_paths

def _check_file_exists(base_name: str, images_dir: Path) -> Optional[str]:
    """Helper for ProcessPoolExecutor.map."""
    if (images_dir / f"{base_name}.png").exists():
        return base_name
    return None

def _load_features_loose(data_root: Path, num_workers: int) -> pd.DataFrame:
    """Modo Flexible (default)."""
    logger.info("--- Iniciando Carga de Features (Modo Flexible) ---")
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
        logger.error(f"Error fatal al cargar los archivos CSV de features: {e}")
        sys.exit(1)

    images_dir = data_root / "images"
    all_base_names = features_df["output_base_name"].dropna().unique()
    
    logger.info(
        f"Verificando existencia de {len(all_base_names)} archivos de imagen "
        f"en {images_dir} (usando {num_workers} workers)..."
    )
    
    check_func = partial(_check_file_exists, images_dir=images_dir)
    
    valid_base_names = set()
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(tqdm(
            executor.map(check_func, all_base_names, chunksize=1000),
            total=len(all_base_names),
            desc="Verificando archivos"
        ))
        valid_base_names = {name for name in results if name is not None}

    total_original = len(all_base_names)
    total_validos = len(valid_base_names)
    total_descartados = total_original - total_validos
    
    logger.info(
        f"Verification complete. Keeping {total_valid} unique samples. "
        f"Se descartaron {total_descartados} muestras (listadas en CSV pero no encontradas en images/)."
    )

    if wandb is not None:
        try:
            wandb.log({
                "dataset_total_samples_in_csv": total_original,
                "dataset_valid_samples_found": total_validos,
                "dataset_missing_samples_dropped": total_descartados
            })
        except Exception:
            pass

    final_df = features_df[features_df['output_base_name'].isin(valid_base_names)].copy()
    final_df['key_signature_sharps'] = final_df['key_signature_sharps'].fillna("[0]").astype(str)
    final_df['pitch_mean'] = final_df['pitch_mean'].fillna(0.0)
    final_df['group_id'] = final_df['base_filename'] + "_" + final_df['fragment_index'].astype(str)
    
    logger.info(f"Total de filas 'saludables' cargadas: {len(final_df)}")
    return final_df

def _check_all_files_exist_strict(df_group: pd.DataFrame, images_dir: Path) -> bool:
    """All-or-nothing check for strict mode."""
    for base_name in df_group["output_base_name"].dropna().unique():
        if not (images_dir / f"{base_name}.png").exists():
            logger.warning(
                f"Dropping group '{df_group['base_filename'].iloc[0]}' "
                f"porque falta la imagen: {base_name}.png"
            )
            return False
    return True

def _load_features_strict(data_root: Path) -> pd.DataFrame:
    """Modo Estricto (`--strict_check`)."""
    logger.info("--- Iniciando Carga de Features (Modo Estricto) ---")
    all_csv_files = list(data_root.glob("*_features.csv"))
    if not all_csv_files:
        raise FileNotFoundError(f"No *_features.csv files found in {data_root}")

    images_dir = data_root / "images"
    healthy_dfs = []
    stats = {
        "total_csv": len(all_csv_files),
        "healthy_csv": 0,
        "err_read": 0,
        "err_no_original": 0,
        "err_missing_img": 0,
    }

    required_cols = ['output_base_name', 'augmentation_type', 'base_filename', 'fragment_index']
    
    pbar = tqdm(all_csv_files, desc="Loading and validating CSVs (strict)")
    for csv_path in pbar:
        base_filename = csv_path.stem.replace('_features', '')
        pbar.set_postfix_str(f"Procesando: {base_filename}", refresh=True)
        
        try:
            df = pd.read_csv(csv_path, sep=';')
            if not all(col in df.columns for col in required_cols):
                raise ValueError("Faltan columnas esenciales (ej. 'output_base_name').")
        except Exception as e:
            logger.warning(f"Dropping {base_filename}: could not read or missing columns. Error: {e}")
            stats["err_read"] += 1
            continue

        if 'original' not in df['augmentation_type'].values:
            logger.warning(f"Dropping {base_filename}: missing 'original' row.")
            stats["err_no_original"] += 1
            continue

        if not _check_all_files_exist_strict(df, images_dir):
            stats["err_missing_img"] += 1
            continue
        
        healthy_dfs.append(df)
        stats["healthy_csv"] += 1

    logger.info("--- Strict CSV validation complete ---")
    logger.info(f"Total de .csv encontrados: {stats['total_csv']}")
    logger.info(f"DFs 'saludables' cargados: {stats['healthy_csv']}")
    logger.info(f"Descartados (error lectura/columnas): {stats['err_read']}")
    logger.info(f"Descartados (sin 'original'): {stats['err_no_original']}")
    logger.info(f"Dropped (missing images): {stats['err_missing_img']}")
    
    if wandb is not None:
        try:
            wandb.log({
                "dataset_csv_total_files": stats['total_csv'],
                "dataset_csv_healthy": stats['healthy_csv'],
                "dataset_csv_discarded_read_error": stats['err_read'],
                "dataset_csv_discarded_no_original": stats['err_no_original'],
                "dataset_csv_discarded_missing_images": stats['err_missing_img'],
            })
        except Exception:
            pass

    if not healthy_dfs:
        logger.error("No healthy DataFrames loaded. Exiting.")
        return pd.DataFrame()

    final_df = pd.concat(healthy_dfs, ignore_index=True)
    final_df['key_signature_sharps'] = final_df['key_signature_sharps'].fillna("[0]").astype(str)
    final_df['pitch_mean'] = final_df['pitch_mean'].fillna(0.0)
    final_df['group_id'] = final_df['base_filename'] + "_" + final_df['fragment_index'].astype(str)
    
    logger.info(f"Total de filas 'saludables' cargadas: {len(final_df)}")
    return final_df

def init_wandb(args, data_root):
    """Inicializa W&B."""
    global wandb
    
    generation_info = {}
    info_path = data_root / "dataset_info.json"
    if info_path.exists():
        logger.info(f"Encontrado archivo de metadata: {info_path}")
        try:
            with open(info_path, 'r') as f:
                gen_info_data = json.load(f)
            generation_info = {f"gen_{k}": v for k, v in gen_info_data.items()}
            logger.info(f"Loaded generation run metadata: {generation_info.get('gen_generation_run_id')}")
        except Exception as e:
            logger.warning(f"Error al leer dataset_info.json: {e}")

    eval_config = {
        "data_dir": str(data_root),
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "skip_extraction": args.skip_extraction,
        "strict_check": args.strict_check,
        "subset_fraction": args.subset
    }
    combined_config = {**eval_config, **generation_info}

    if wandb is None:
        logger.warning("--- [WARN] wandb not installed, skipping W&B logging.")
        class MockWandb:
            def init(self, *args, **kwargs): return self
            def finish(self, *args, **kwargs): pass
            def log(self, *args, **kwargs): pass
            plot = type('Plot', (object,), {'scatter': lambda *args, **kwargs: None})
            Table = lambda *args, **kwargs: None
        wandb = MockWandb()
        wandb.init(mode="disabled")
    else:
        try:
            wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                job_type="encoder_evaluation",
                config=combined_config,
            )
        except Exception as e:
            logger.warning(f"--- [WARN] Failed to initialize W&B: {e}. Logging disabled.")
            class MockWandb:
                def init(self, *args, **kwargs): return self
                def finish(self, *args, **kwargs): pass
                def log(self, *args, **kwargs): pass
                plot = type('Plot', (object,), {'scatter': lambda *args, **kwargs: None})
                Table = lambda *args, **kwargs: None
            wandb = MockWandb()
            wandb.init(mode="disabled")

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
        ],
        "Regression (MSE)": [
            ("probe_max_polyphony_mse", "Max Polyphony", "lower_is_better"),
            ("probe_pitch_mean_mse", "Pitch Mean", "lower_is_better"),
            ("probe_pitch_range_semitones_mse", "Pitch Range", "lower_is_better"),
            ("probe_note_density_per_sec_mse", "Note Density", "lower_is_better"),
            ("probe_num_notes_mse", "Num Notes", "lower_is_better"),
            ("probe_num_rests_mse", "Num Rests", "lower_is_better"),
            ("probe_avg_melodic_interval_semitones_mse", "Avg Melodic Interval", "lower_is_better"),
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

    logger.info("Creando tabla summary comprehensiva...")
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
    logger.info("✓ Visualizaciones comparativas creadas")

def main(args):
    """
    Orquesta todo el experimento.
    """
    accelerator = Accelerator()
    data_root = Path(args.data_dir).resolve()
    
    if not data_root.exists() or not (data_root / "images").exists():
        logger.error(f"Invalid data directory: {data_root}")
        logger.error("Ensure '--data_dir' points to the PDMX-FUSA output directory")
                     "salida de 'fusa' (ej. 'dataset_final/')")
        return

    # 1. CARGA DE DATOS
    if args.strict_check:
        features_df = _load_features_strict(data_root)
    else:
        features_df = _load_features_loose(data_root, args.num_workers)

    # --- MODO SUBSET ---
    if args.subset < 1.0:
        logger.info(f"⚠️ MODO SUBSET: Usando el {args.subset*100}% de los datos.")
        try:
            # random_state=42 ensures consistency with audio evaluation
            features_df = features_df.sample(frac=args.subset, random_state=42).reset_index(drop=True)
        except ValueError as e:
            logger.error(f"Error creating subset (dataset may be too small?): {e}")
            return
    # -------------------

    if features_df.empty:
        logger.error("No valid files found after filtering. Exiting.")
        return

    dataset = FusaImageDataset(data_root, features_df)
    encoder_configs = get_all_encoder_configs()
    
    init_wandb(args, data_root)
    total_samples_to_process = len(features_df["output_base_name"].dropna().unique())
    wandb.log({"dataset_samples_to_process": total_samples_to_process})

    embeddings_dir = data_root / "encoder_embeddings"
    
    if args.skip_extraction:
        logger.info(
            "Skipping Phase 1 (Extraction). "
            "Loading embeddings from disk..."
        )
        embedding_paths = {}
        for config_name in encoder_configs.keys():
            path_npy = embeddings_dir / f"embeddings_{config_name}.npy"
            path_names = embeddings_dir / f"embeddings_{config_name}_names.txt"
            
            if path_npy.exists() and path_names.exists():
                embedding_paths[config_name] = (path_npy, path_names)
            else:
                logger.warning(
                    f"No pre-computed embedding found for "
                    f"{config_name} at {path_npy} or {path_names}. Skipping."
                )
    else:
        embedding_paths = extract_features(
            accelerator, 
            dataset, 
            encoder_configs, 
            args.batch_size, 
            args.num_workers, 
            embeddings_dir
        )

    if not embedding_paths:
        logger.error("No embeddings generated or loaded. Exiting.")
        wandb.finish()
        return
    
    # --- MODIFICACIÓN: EXTRACT ONLY ---
    if args.extract_only:
        logger.info("✅ Modo --extract_only activado. Embeddings generados. Terminando script.")
        wandb.finish()
        return
    # ----------------------------------

    logger.info("
--- Phase 2: Downstream Evaluation ---")
    
    all_metrics_summary = {}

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
                f"Error de dimensiones en {model_name}: "
                f"Embeddings {embeddings_np.shape[0]} != "
                f"names {len(embeddings_names)}. Skipping."
            )
            continue

        model_metrics = {"model_name": model_name}
        model_metrics["embedding_dim"] = embeddings_np.shape[1]
        
        # Tarea A: Retrieval
        retrieval_metrics = evaluate_retrieval(
            accelerator, features_df, embeddings_names, embeddings_np, model_name
        )
        model_metrics.update(retrieval_metrics)
        
        # Tarea B: Probing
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
        _create_comparative_visualizations(all_metrics_summary)
        
        print("\n" + "="*80)
        print("RESULTADOS FINALES DE LA EVALUACIÓN DE ENCODERS VISUALES")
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
        
        wandb.finish()
        logger.info("Experimento finalizado.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visual encoder evaluation experiment for FUSA."
    )
    parser.add_argument(
        "data_dir", type=str, help="Directorio de salida del dataset 'fusa' "
        "(el que contiene 'images/', 'audio/' y los '..._features.csv')."
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size per GPU for feature extraction."
    )
    parser.add_argument(
        "--num_workers", type=int, default=4, help="DataLoader workers and file verification workers."
    )
    parser.add_argument(
        "--skip_extraction", action="store_true", help="Skip Phase 1 (extraction) and load "
        "los .npy de 'data_dir/encoder_embeddings/' si existen."
    )
    parser.add_argument(
        "--wandb_project", type=str, default="fusa_encoder_evaluation", help="Nombre del proyecto W&B."
    )
    parser.add_argument(
        "--wandb_entity", type=str, default=None, help="Entidad de W&B (usuario o equipo)."
    )
    parser.add_argument(
        "--strict_check", action="store_true", help="Activar el 'modo estricto': descartar un .csv completo si le falta alguna imagen o la fila 'original'."
    )
    parser.add_argument(
        "--subset", type=float, default=1.0, help="Dataset fraction to use (0.0 to 1.0). E.g., 0.1 for 10%."
    )
    parser.add_argument(
        "--extract_only", action="store_true", help="Only generate .npy embeddings and exit without evaluating metrics."
    )
    args = parser.parse_args()
    main(args)