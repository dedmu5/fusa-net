# fusa/evaluation/audio/tasks.py

import logging
import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from accelerate import Accelerator
import faiss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.metrics import f1_score, mean_squared_error, accuracy_score, r2_score
from sklearn.exceptions import ConvergenceWarning

try:
    import wandb
except ImportError:
    wandb = None

try:
    import umap.umap_ as umap
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

logger = logging.getLogger(__name__)



KEY_SIGNATURE_MAP = {
    "[0]":  "C Maj / A Min (0)",
    "[1]":  "G Maj / E Min (1#)",
    "[2]":  "D Maj / B Min (2#)",
    "[3]":  "A Maj / F# Min (3#)",
    "[4]":  "E Maj / C# Min (4#)",
    "[5]":  "B Maj / G# Min (5#)",
    "[6]":  "F# Maj / D# Min (6#)",
    "[-1]": "F Maj / D Min (1b)",
    "[-2]": "Bb Maj / G Min (2b)",
    "[-3]": "Eb Maj / C Min (3b)",
    "[-4]": "Ab Maj / F Min (4b)",
    "[-5]": "Db Maj / Bb Min (5b)",
    "[-6]": "Gb Maj / Eb Min (6b)",
}


def _map_key_signature_to_name(key_str: str) -> str:
    """Returns a human-readable key name."""
    return KEY_SIGNATURE_MAP.get(key_str, "Other / Mixed")


def _wandb_log_hparams(prefix: str, params: Dict[str, object]):
    """Logs hyperparameters to W&B if available."""
    if wandb is None:
        return
    try:
        wandb.log({f"{prefix}/{k}": v for k, v in params.items()})
    except Exception:
        pass


# =======================
#       TASK A: RETRIEVAL
# =======================
def evaluate_retrieval(
    accelerator: Accelerator,
    features_df: pd.DataFrame,
    embeddings_names: List[str],
    embeddings: np.ndarray,
    model_name: str,
) -> Dict[str, float]:
    """
    Retrieval evaluation: Top-K Accuracy for augmented vs. original sample retrieval.
    
    For each augmented sample, checks whether its original appears
    among the K nearest neighbors in embedding space.
    
    Args:
        accelerator: HuggingFace Accelerator.
        features_df: DataFrame with sample metadata.
        embeddings_names: Filenames corresponding to each embedding row.
        embeddings: Numpy array of shape (N, embedding_dim).
        model_name: Name of the model being evaluated.
        
    Returns:
        Dictionary with retrieval metrics (Top-1/3/5/10 accuracy).
    """
    if not accelerator.is_main_process:
        return {}

    logger.info(f"[{model_name}] --- Task A: Retrieval (Audio) ---")

    df = features_df.copy()
    name_to_idx_map = {name: i for i, name in enumerate(embeddings_names)}
    df = df[df['output_base_name'].isin(name_to_idx_map)]
    df['embedding_idx'] = df['output_base_name'].map(name_to_idx_map)
    df = df.dropna(subset=['embedding_idx'])

    
    original_df = df[df['augmentation_type'] == 'original'].drop_duplicates(subset=['group_id'])
    augmented_df = df[df['augmentation_type'] != 'original']

    if original_df.empty or augmented_df.empty:
        logger.warning(
            f"[{model_name}] Skipping retrieval: no original/augmented pairs found."
        )
        return {}

    dim = embeddings.shape[1]

    
    index_embeddings = embeddings[original_df['embedding_idx'].astype(int)].copy().astype(np.float32)
    index_pos_to_group_id = original_df['group_id'].values

    
    try:
        if accelerator.device.type == "cuda" and hasattr(faiss, "StandardGpuResources"):
            res = faiss.StandardGpuResources()
            index_flat = faiss.IndexFlatIP(dim)
            index = faiss.index_cpu_to_gpu(res, accelerator.device.index or 0, index_flat)
        else:
            if accelerator.device.type == "cuda":
                logger.warning(
                    f"[{model_name}] faiss-gpu not available. Using CPU for Faiss."
                )
            index = faiss.IndexFlatIP(dim)

        index.add(index_embeddings)
    except Exception as e:
        logger.error(f"[{model_name}] Error initializing Faiss: {e}")
        return {}

    
    query_embeddings = embeddings[augmented_df['embedding_idx'].astype(int)].copy().astype(np.float32)
    query_group_ids = augmented_df['group_id'].values

    K = 10
    _wandb_log_hparams(f"retrieval/{model_name}", {
        "K": K,
        "index_size": int(len(original_df)),
        "query_size": int(len(query_group_ids)),
        "faiss_metric": "inner_product",
    })

    
    try:
        _, I = index.search(query_embeddings, K)
    except Exception as e:
        logger.error(f"[{model_name}] Faiss search error: {e}")
        return {}

    
    hits_at_1 = hits_at_3 = hits_at_5 = hits_at_10 = 0
    for i, q_gid in enumerate(query_group_ids):
        res_ids = [index_pos_to_group_id[idx] for idx in I[i] if idx >= 0]
        if q_gid in res_ids[:1]:
            hits_at_1 += 1
        if q_gid in res_ids[:3]:
            hits_at_3 += 1
        if q_gid in res_ids[:5]:
            hits_at_5 += 1
        if q_gid in res_ids[:10]:
            hits_at_10 += 1

    total = len(query_group_ids)
    metrics = {
        "retrieval_top1_acc": (hits_at_1 / total) * 100,
        "retrieval_top3_acc": (hits_at_3 / total) * 100,
        "retrieval_top5_acc": (hits_at_5 / total) * 100,
        "retrieval_top10_acc": (hits_at_10 / total) * 100,
        "retrieval_index_size": len(original_df),
        "retrieval_query_size": total,
    }

    logger.info(
        f"[{model_name}] Retrieval Results: "
        f"Top-1: {metrics['retrieval_top1_acc']:.2f}%, "
        f"Top-3: {metrics['retrieval_top3_acc']:.2f}%, "
        f"Top-5: {metrics['retrieval_top5_acc']:.2f}%, "
        f"Top-10: {metrics['retrieval_top10_acc']:.2f}% "
        f"(Total queries: {total})"
    )
    return metrics


# =======================
#       TASK B: MLP PROBING (COMPREHENSIVE)
# =======================
def evaluate_linear_probing(
    accelerator: Accelerator,
    features_df: pd.DataFrame,
    embeddings_names: List[str],
    embeddings: np.ndarray,
    model_name: str,
) -> Dict[str, float]:
    """
    Comprehensive MLP probing on pre-computed embeddings.
    
    Classification tasks (MLPClassifier):
        - augmentation_type (semantic sensitivity)
        - key_signature_sharps (key detection)
        - time_signatures (time signature detection)
    
    Regression tasks (MLPRegressor):
        - max_polyphony
        - pitch_mean (registro)
        - pitch_range_semitones (registro)
        - note_density_per_sec (textura/densidad)
        - num_notes
        - num_rests
        - avg_melodic_interval_semitones
        - avg_bpm
    
    Args:
        accelerator: Accelerator de HuggingFace
        features_df: DataFrame with sample metadata.
        embeddings_names: Lista de nombres de archivos
        embeddings: Array numpy de embeddings
        model_name: Name of the model being evaluated.
        
    Returns:
        Dictionary with comprehensive probing metrics.
    """
    if not accelerator.is_main_process:
        return {}

    logger.info(f"[{model_name}] --- Task B: MLP Probing (Audio) ---")

    df = features_df.copy()
    name_to_idx_map = {name: i for i, name in enumerate(embeddings_names)}
    df = df[df['output_base_name'].isin(name_to_idx_map)]
    df['embedding_idx'] = df['output_base_name'].map(name_to_idx_map)
    df = df.dropna(subset=['embedding_idx'])

    X = embeddings[df['embedding_idx'].astype(int)]

    probe_params = {
        "sample_cap": 20000,
        "test_size": 0.2,
        "scaler": "StandardScaler",
        "classifier": "MLPClassifier(hidden_layer_sizes=(100,), max_iter=200)",
        "regressor": "MLPRegressor(hidden_layer_sizes=(100,), max_iter=200)",
        "random_state": 42,
    }

    
    if len(X) > 20000:
        logger.info(f"[{model_name}] Large dataset ({len(X)} samples), subsampling to 20000.")
        try:
            stratify_col = df['augmentation_type']
            sample_indices, _ = train_test_split(
                range(len(X)), train_size=20000, stratify=stratify_col, random_state=42
            )
        except ValueError:
            logger.warning(f"[{model_name}] Could not stratify; using random sampling.")
            sample_indices, _ = train_test_split(range(len(X)), train_size=20000, random_state=42)

        X = X[sample_indices]
        df = df.iloc[sample_indices].copy()

    _wandb_log_hparams(f"mlp_probe/{model_name}", probe_params)

    metrics: Dict[str, float] = {}

    # 
    indices = range(len(X))
    try:
        train_idx, test_idx = train_test_split(
            indices, test_size=0.2, random_state=42, stratify=df['group_id']
        )
    except Exception:
        logger.warning(f"[{model_name}] Could not stratify by group_id; using random split.")
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])

    # --- Classification tasks ---
    
    # 1. augmentation_type
    try:
        y_aug = LabelEncoder().fit_transform(df['augmentation_type'].values)
        y_train, y_test = y_aug[train_idx], y_aug[test_idx]

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            clf = MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, random_state=42, early_stopping=True)
            clf.fit(X_train, y_train)

        preds = clf.predict(X_test)
        f1_aug = f1_score(y_test, preds, average='macro')
        acc_aug = accuracy_score(y_test, preds)
        metrics["probe_augmentation_type_f1_macro"] = f1_aug
        metrics["probe_augmentation_type_accuracy"] = acc_aug
        logger.info(f"[{model_name}] Probing augmentation_type - F1: {f1_aug:.4f}, Acc: {acc_aug:.4f}")
    except Exception as e:
        logger.error(f"[{model_name}] Probing failed (augmentation_type): {e}")

    # 2. key_signature_sharps
    if 'key_signature_sharps' in df.columns:
        try:
            valid_mask = df['key_signature_sharps'].notna()
            df_key = df[valid_mask].copy()
            
            if len(df_key) > 100:
                y_key = LabelEncoder().fit_transform(df_key['key_signature_sharps'].astype(str).values)
                key_train_idx = [i for i in train_idx if i in df_key.index]
                key_test_idx = [i for i in test_idx if i in df_key.index]
                
                y_train_key = y_key[[df_key.index.get_loc(i) for i in key_train_idx]]
                y_test_key = y_key[[df_key.index.get_loc(i) for i in key_test_idx]]
                X_train_key = X_train[[list(train_idx).index(i) for i in key_train_idx]]
                X_test_key = X_test[[list(test_idx).index(i) for i in key_test_idx]]

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    clf_key = MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, random_state=42, early_stopping=True)
                    clf_key.fit(X_train_key, y_train_key)

                preds_key = clf_key.predict(X_test_key)
                f1_key = f1_score(y_test_key, preds_key, average='macro')
                acc_key = accuracy_score(y_test_key, preds_key)
                metrics["probe_key_signature_sharps_f1_macro"] = f1_key
                metrics["probe_key_signature_sharps_accuracy"] = acc_key
                logger.info(f"[{model_name}] Probing key_signature_sharps - F1: {f1_key:.4f}, Acc: {acc_key:.4f}")
        except Exception as e:
            logger.error(f"[{model_name}] Probing failed (key_signature_sharps): {e}")

    # 3. time_signatures
    if 'time_signatures' in df.columns:
        try:
            valid_mask = df['time_signatures'].notna()
            df_time = df[valid_mask].copy()
            
            if len(df_time) > 100:
                y_time = LabelEncoder().fit_transform(df_time['time_signatures'].astype(str).values)
                time_train_idx = [i for i in train_idx if i in df_time.index]
                time_test_idx = [i for i in test_idx if i in df_time.index]
                
                y_train_time = y_time[[df_time.index.get_loc(i) for i in time_train_idx]]
                y_test_time = y_time[[df_time.index.get_loc(i) for i in time_test_idx]]
                X_train_time = X_train[[list(train_idx).index(i) for i in time_train_idx]]
                X_test_time = X_test[[list(test_idx).index(i) for i in time_test_idx]]

                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=ConvergenceWarning)
                    clf_time = MLPClassifier(hidden_layer_sizes=(100,), max_iter=200, random_state=42, early_stopping=True)
                    clf_time.fit(X_train_time, y_train_time)

                preds_time = clf_time.predict(X_test_time)
                f1_time = f1_score(y_test_time, preds_time, average='macro')
                acc_time = accuracy_score(y_test_time, preds_time)
                metrics["probe_time_signatures_f1_macro"] = f1_time
                metrics["probe_time_signatures_accuracy"] = acc_time
                logger.info(f"[{model_name}] Probing time_signatures - F1: {f1_time:.4f}, Acc: {acc_time:.4f}")
        except Exception as e:
            logger.error(f"[{model_name}] Probing failed (time_signatures): {e}")

    # --- Regression tasks ---
    
    regression_tasks = [
        ('max_polyphony', 'Polyphony'),
        ('pitch_mean', 'Pitch Register'),
        ('pitch_range_semitones', 'Pitch Range'),
        ('note_density_per_sec', 'Note Density'),
        ('num_notes', 'Note Count'),
        ('num_rests', 'Rest Count'),
        ('avg_melodic_interval_semitones', 'Melodic Contour'),
        ('avg_bpm', 'Tempo (Audio Only)'),
    ]
    
    for task_col, task_desc in regression_tasks:
        if task_col not in df.columns:
            continue
            
        try:
            valid_mask = df[task_col].notna()
            if valid_mask.sum() < 100:
                logger.warning(f"[{model_name}] Too few valid samples for {task_col}, skipping.")
                continue
            
            y_reg = df[task_col].fillna(df[task_col].median()).values
            y_train_reg, y_test_reg = y_reg[train_idx], y_reg[test_idx]

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                reg = MLPRegressor(hidden_layer_sizes=(100,), max_iter=200, random_state=42, early_stopping=True)
                reg.fit(X_train, y_train_reg)

            preds_reg = reg.predict(X_test)
            mse = mean_squared_error(y_test_reg, preds_reg)
            r2 = r2_score(y_test_reg, preds_reg)
            
            metrics[f"probe_{task_col}_mse"] = mse
            metrics[f"probe_{task_col}_r2"] = r2
            logger.info(f"[{model_name}] Probing {task_col} ({task_desc}) - MSE: {mse:.4f}, R²: {r2:.4f}")
        except Exception as e:
            logger.error(f"[{model_name}] Probing failed ({task_col}): {e}")

    return metrics


# =======================
#   TASK C: VISUALIZATIONS
# =======================
def log_visualizations_wandb(
    accelerator: Accelerator,
    features_df: pd.DataFrame,
    embeddings_names: List[str],
    embeddings: np.ndarray,
    model_name: str,
) -> None:
    """
    Generates UMAP visualizations and logs them to W&B.
    
    Args:
        accelerator: Accelerator de HuggingFace
        features_df: DataFrame with sample metadata.
        embeddings_names: Lista de nombres
        embeddings: Array numpy de embeddings
        model_name: Nombre del modelo
    """
    if not accelerator.is_main_process:
        return
    
    if wandb is None or not PLOTLY_AVAILABLE:
        logger.warning(
            f"[{model_name}] W&B or Plotly not available. Skipping visualizations."
        )
        return

    logger.info(f"[{model_name}] --- Task C: UMAP Visualizations (Audio) ---")

    df = features_df.copy()
    name_to_idx_map = {name: i for i, name in enumerate(embeddings_names)}
    df = df[df['output_base_name'].isin(name_to_idx_map)]
    df['embedding_idx'] = df['output_base_name'].map(name_to_idx_map)
    df = df.dropna(subset=['embedding_idx'])

    
    if len(df) > 10000:
        logger.info(f"[{model_name}] Subsampling to 10000 samples for UMAP.")
        df = df.sample(n=10000, random_state=42)

    X_vis = embeddings[df['embedding_idx'].astype(int)]

    
    try:
        logger.info(f"[{model_name}] Running UMAP (may take several minutes)...")
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        embedding_2d = reducer.fit_transform(X_vis)
        
        vis_df = df.copy()
        vis_df['x'] = embedding_2d[:, 0]
        vis_df['y'] = embedding_2d[:, 1]
        
        
        vis_df['key_name'] = vis_df['key_signature_sharps'].apply(_map_key_signature_to_name)
        
        
        fig_aug = px.scatter(
            vis_df,
            x="x",
            y="y",
            color="augmentation_type",
            hover_data=["output_base_name", "pitch_mean", "key_name"],
            title=f"UMAP: {model_name} - By Augmentation Type",
        )
        fig_aug.update_traces(marker=dict(size=4, opacity=0.6))
        fig_aug.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        wandb.log({f"umap/{model_name}/by_augmentation_type": fig_aug})
        
        
        fig_key = px.scatter(
            vis_df,
            x="x",
            y="y",
            color="key_name",
            hover_data=["output_base_name", "pitch_mean", "augmentation_type"],
            title=f"UMAP: {model_name} - By Key Signature",
        )
        fig_key.update_traces(marker=dict(size=4, opacity=0.6))
        fig_key.update_layout(margin=dict(l=10, r=10, t=40, b=10))
        wandb.log({f"umap/{model_name}/by_key_signature": fig_key})
        
        logger.info(f"[{model_name}] UMAP visualizations complete and logged to W&B.")
        
    except Exception as e:
        logger.error(f"[{model_name}] Error generating UMAP visualizations: {e}")
