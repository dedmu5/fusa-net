import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import numpy as np
import pandas as pd
import faiss
from sklearn.cross_decomposition import CCA
from sklearn.preprocessing import StandardScaler

# Optional imports for visualization
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Logging disabled.")

try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("Warning: plotly not available. Visualizations will be limited.")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def discover_embeddings(embeddings_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Discover all embedding files (.npy and .txt pairs)."""
    if not embeddings_dir.exists():
        logger.warning(f"Directory not found: {embeddings_dir}")
        return []

    embeddings = []
    npy_files = list(embeddings_dir.glob("embeddings_*.npy"))

    for npy_file in npy_files:
        model_name = npy_file.stem.replace("embeddings_", "")
        txt_file = embeddings_dir / f"embeddings_{model_name}_names.txt"

        if txt_file.exists():
            embeddings.append((model_name, npy_file, txt_file))
            logger.info(f"Found embeddings for: {model_name}")
        else:
            logger.warning(f"Missing .txt file for: {model_name}")

    return embeddings


def load_embeddings(npy_path: Path, txt_path: Path) -> Tuple[np.ndarray, List[str]]:
    """Load embeddings and their corresponding names."""
    embeddings = np.load(npy_path).astype(np.float32)
    with open(txt_path, 'r') as f:
        names = [line.strip() for line in f.readlines()]
    return embeddings, names


def align_embeddings(
    visual_embeddings: np.ndarray,
    visual_names: List[str],
    audio_embeddings: np.ndarray,
    audio_names: List[str]
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Align two embedding arrays by finding common samples."""
    visual_set = set(visual_names)
    audio_set = set(audio_names)
    common_names = sorted(list(visual_set.intersection(audio_set)))

    if not common_names:
        raise ValueError("No common samples found!")

    visual_idx_map = {name: i for i, name in enumerate(visual_names)}
    audio_idx_map = {name: i for i, name in enumerate(audio_names)}

    visual_indices = [visual_idx_map[name] for name in common_names]
    audio_indices = [audio_idx_map[name] for name in common_names]

    aligned_visual = visual_embeddings[visual_indices]
    aligned_audio = audio_embeddings[audio_indices]

    return aligned_visual, aligned_audio, common_names


def learn_cca_alignment(
    visual_train: np.ndarray,
    audio_train: np.ndarray,
    n_components: Optional[int] = None,
    max_samples: int = 50000
) -> CCA:
    """
    Learn CCA alignment with robust error handling and data sanitization.
    """
    # --- 1. Robust Data Cleaning (Fixes 'SVD did not converge') ---
    # Replace NaNs and Infs with 0
    visual_train = np.nan_to_num(visual_train, nan=0.0, posinf=0.0, neginf=0.0)
    audio_train = np.nan_to_num(audio_train, nan=0.0, posinf=0.0, neginf=0.0)

    # Add jitter to avoid zero variance in edge cases
    # Helps SVD converge when columns are constant
    visual_train += 1e-6 * np.random.randn(*visual_train.shape)
    audio_train += 1e-6 * np.random.randn(*audio_train.shape)
    # -------------------------------------------------------------

    dim_v = visual_train.shape[1]
    dim_a = audio_train.shape[1]
    n_train = visual_train.shape[0]

    if n_train > max_samples:
        logger.warning(f"Subsampling CCA training from {n_train} to {max_samples}")
        indices = np.random.choice(n_train, size=max_samples, replace=False)
        visual_train = visual_train[indices]
        audio_train = audio_train[indices]
        n_train = max_samples

    if n_components is None:
        n_components = min(dim_v, dim_a, 64)

    logger.info(f"CCA Setup: {dim_v}v x {dim_a}a -> {n_components} components")

    scaler_v = StandardScaler()
    scaler_a = StandardScaler()

    try:
        visual_scaled = scaler_v.fit_transform(visual_train)
        audio_scaled = scaler_a.fit_transform(audio_train)
        
        # Additional safety check after scaling
        visual_scaled = np.nan_to_num(visual_scaled, nan=0.0)
        audio_scaled = np.nan_to_num(audio_scaled, nan=0.0)

        # Increase iterations for hard convergence cases
        cca = CCA(n_components=n_components, max_iter=5000, tol=1e-4)
        cca.fit(visual_scaled, audio_scaled)

        cca.scaler_v = scaler_v
        cca.scaler_a = scaler_a
        
        return cca

    except np.linalg.LinAlgError as e:
        logger.error(f"CRITICAL: SVD Convergence failed in CCA: {e}")
        raise e
    except Exception as e:
        logger.error(f"Error fitting CCA: {e}")
        raise e


def apply_cca_projection(
    visual: np.ndarray,
    audio: np.ndarray,
    cca: CCA
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply learned CCA projection safely."""
    # Sanitize inputs
    visual = np.nan_to_num(visual, nan=0.0, posinf=0.0, neginf=0.0)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    
    visual_scaled = cca.scaler_v.transform(visual)
    audio_scaled = cca.scaler_a.transform(audio)
    
    # Sanitize outputs
    visual_scaled = np.nan_to_num(visual_scaled, nan=0.0)
    audio_scaled = np.nan_to_num(audio_scaled, nan=0.0)
    
    visual_cca, audio_cca = cca.transform(visual_scaled, audio_scaled)
    return visual_cca.astype(np.float32), audio_cca.astype(np.float32)


def evaluate_cross_modal_retrieval_with_cca(
    visual_train: np.ndarray,
    audio_train: np.ndarray,
    visual_eval: np.ndarray,
    audio_eval: np.ndarray,
    visual_names_eval: List[str],
    audio_names_eval: List[str],
    use_gpu: bool = True,
    n_components: Optional[int] = None
) -> Dict[str, float]:
    """
    Evaluate alignment using EXPLICIT Train/Eval sets (No internal splitting).
    
    1. Fit CCA on (visual_train, audio_train)
    2. Apply Projection to (visual_eval, audio_eval)
    3. Compute Metrics on full Eval set
    """
    
    logger.info(f"CCA Fitting on: {len(visual_train)} samples")
    logger.info(f"CCA Evaluating on: {len(visual_eval)} samples")
    
    if len(visual_train) == 0 or len(visual_eval) == 0:
        logger.error("Empty train or eval set!")
        return {}

    # 1. CCA Fit (Train)
    cca = learn_cca_alignment(visual_train, audio_train, n_components=n_components)
    
    # 2. Transform (Eval) using FROZEN parameters
    visual_cca, audio_cca = apply_cca_projection(visual_eval, audio_eval, cca)
    
    # 3. Evaluate Retrieval (Global)
    img2aud = _evaluate_retrieval_faiss(visual_cca, audio_cca, "image_to_audio", use_gpu)
    aud2img = _evaluate_retrieval_faiss(audio_cca, visual_cca, "audio_to_image", use_gpu)

    # Correlation stats (on Eval set)
    correlations = [np.corrcoef(visual_cca[:, i], audio_cca[:, i])[0, 1] for i in range(cca.n_components)]

    return {
        **img2aud,
        **aud2img,
        'cca_mean_correlation': float(np.mean(correlations)),
        'cca_n_components': cca.n_components,
    }


def _evaluate_retrieval_faiss(query, index_emb, direction, use_gpu):
    """Helper for Faiss retrieval."""
    N, dim = query.shape
    faiss.normalize_L2(query)
    faiss.normalize_L2(index_emb)

    idx_objs = faiss.IndexFlatIP(dim)
    if use_gpu and hasattr(faiss, "StandardGpuResources"):
        try:
            res = faiss.StandardGpuResources()
            idx_objs = faiss.index_cpu_to_gpu(res, 0, idx_objs)
        except:
            pass
            
    idx_objs.add(index_emb)
    _, I = idx_objs.search(query, 10)

    # Metric calculation (Assumes aligned indices: query[i] matches index[i])
    hits_1 = sum([1 for i in range(N) if i in I[i, :1]])
    hits_5 = sum([1 for i in range(N) if i in I[i, :5]])
    hits_10 = sum([1 for i in range(N) if i in I[i, :10]])

    return {
        f"{direction}_top1": (hits_1 / N) * 100.0,
        f"{direction}_top5": (hits_5 / N) * 100.0,
        f"{direction}_top10": (hits_10 / N) * 100.0,
    }

# --- Visualization functions (kept for W&B) ---
def create_heatmap(results_df, metric_name, title):
    if not PLOTLY_AVAILABLE: return None
    pivot = results_df.pivot(index='visual_encoder', columns='audio_encoder', values=metric_name)
    fig = go.Figure(data=go.Heatmap(z=pivot.values, x=pivot.columns, y=pivot.index, colorscale='Viridis', text=np.round(pivot.values, 2), texttemplate='%{text}'))
    fig.update_layout(title=title)
    return fig

def log_to_wandb(results_df, run_config):
    if not WANDB_AVAILABLE: return
    wandb.init(project="fusa_alignment_test", config=run_config, name="robust_alignment_eval")
    wandb.log({"results_table": wandb.Table(dataframe=results_df)})
    fig = create_heatmap(results_df, 'image_to_audio_top1', "Visual -> Audio Top-1")
    if fig: wandb.log({"heatmap/top1": wandb.Plotly(fig)})
    wandb.finish()


def main(args):
    dataset_root = Path(args.dataset_dir)
    
    if not dataset_root.exists():
        sys.exit(f"Dataset dir not found: {dataset_root}")

    logger.info("--- Starting Robust Alignment Evaluation ---")
    logger.info(f"Dataset Dir: {dataset_root}")

    # Load file lists
    v_encs = discover_embeddings(dataset_root / "encoder_embeddings")
    a_encs = discover_embeddings(dataset_root / "audio_encoder_embeddings")
    
    if not v_encs or not a_encs:
        sys.exit("Missing embeddings in Dataset dir. Make sure encoder_embeddings and audio_encoder_embeddings exist.")

    all_results = []

    for v_name, v_npy, v_txt in v_encs:
        for a_name, a_npy, a_txt in a_encs:
            
            logger.info(f"Evaluating: {v_name} x {a_name}")
            try:
                # 1. Load & Align ALL available data
                v_emb_all, v_names_all = load_embeddings(v_npy, v_txt)
                a_emb_all, a_names_all = load_embeddings(a_npy, a_txt)
                v_aligned, a_aligned, common_names = align_embeddings(v_emb_all, v_names_all, a_emb_all, a_names_all)

                if len(v_aligned) == 0:
                    logger.warning("No common samples, skipping.")
                    continue
                    
                # 2. Split internally by Piece_ID to guarantee no leakage
                np.random.seed(args.seed)
                
                # Extract unique piece_ids
                piece_ids = np.array(list({name.split('_')[0] for name in common_names}))
                np.random.shuffle(piece_ids)
                
                # 10/90 train/eval split (User request: 10% is enough for CCA)
                split_idx = int(len(piece_ids) * 0.1)
                train_piece_ids = set(piece_ids[:split_idx])
                eval_piece_ids = set(piece_ids[split_idx:])
                
                # Limit the eval set as well to not explode memory, using 20% max for eval
                eval_piece_ids = set(list(eval_piece_ids)[:int(len(piece_ids) * 0.2)])
                
                logger.info(f"Pieces -> Train: {len(train_piece_ids)} (10%), Eval: {len(eval_piece_ids)} (20% sample)")
                
                # Filter arrays
                train_indices = [i for i, name in enumerate(common_names) if name.split('_')[0] in train_piece_ids]
                eval_indices = [i for i, name in enumerate(common_names) if name.split('_')[0] in eval_piece_ids]
                
                v_tr_aligned = v_aligned[train_indices]
                a_tr_aligned = a_aligned[train_indices]
                names_tr = [common_names[i] for i in train_indices]
                
                v_ev_aligned = v_aligned[eval_indices]
                a_ev_aligned = a_aligned[eval_indices]
                names_ev = [common_names[i] for i in eval_indices]


                if len(v_tr_aligned) < 50:
                    logger.warning("Too few TRAIN samples, skipping.")
                    continue
                if len(v_ev_aligned) < 10:
                    logger.warning("Too few EVAL samples, skipping.")
                    continue

                # 3. Evaluate (Strict Separation)
                metrics = evaluate_cross_modal_retrieval_with_cca(
                    v_tr_aligned, a_tr_aligned, 
                    v_ev_aligned, a_ev_aligned,
                    names_ev, names_ev,
                    use_gpu=args.use_gpu
                )

                if metrics:
                    res = {
                        'visual_encoder': v_name, 'audio_encoder': a_name,
                        'train_samples': len(v_tr_aligned),
                        'eval_samples': len(v_ev_aligned), 
                        **metrics
                    }
                    all_results.append(res)
                    logger.info(f"-> Result: Top-1 = {metrics['image_to_audio_top1']:.2f}%")

            except Exception as e:
                logger.error(f"Failed {v_name}x{a_name}: {e}")
                # import traceback; traceback.print_exc()

    if not all_results:
        sys.exit("No results generated.")

    df = pd.DataFrame(all_results)
    df.to_csv(dataset_root / "alignment_test_results.csv", index=False)
    
    print("\nTOP RESULTS (Avg Top-1):")
    df['avg'] = (df['image_to_audio_top1'] + df['audio_to_image_top1']) / 2
    print(df.nlargest(5, 'avg')[['visual_encoder', 'audio_encoder', 'avg']].to_string(index=False))

    if WANDB_AVAILABLE and not args.no_wandb:
        log_to_wandb(df, vars(args))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", type=str, required=True, help="Directory containing embeddings")
    parser.add_argument("--seed", type=int, default=42, help="Seed for Train/Eval split")
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--no_wandb", action="store_true")
    main(parser.parse_args())