""" Evaluation module for downstream tasks. """
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from accelerate import Accelerator
from tqdm import tqdm
from typing import Dict, List

def evaluate_retrieval(
    model: nn.Module,
    dataloader: DataLoader,
    accelerator: Accelerator,
    k_values: List[int] = [1, 5, 10]
) -> Dict[str, float]:
    """
    Evaluate audio-to-score and score-to-audio retrieval.
    FIXED: Uses accelerator.gather_for_metrics to prevent OOM bugs.
    """
    model.eval()
    all_audio_embs = []
    all_score_embs = []

    with torch.no_grad():
        for batch in tqdm(
            dataloader, 
            desc="Computing retrieval embeddings",
            disable=not accelerator.is_local_main_process
        ):
            if "audio_features" in batch:
                unwrapped_model = accelerator.unwrap_model(model)
                outputs = unwrapped_model.forward_from_features(
                    audio_features=batch["audio_features"],
                    score_features=batch["score_features"]
                )
            else:
                outputs = model(batch["audio_inputs"], batch["score_inputs"])
            
            all_audio_embs.append(outputs["audio_emb"].detach().cpu())
            all_score_embs.append(outputs["score_emb"].detach().cpu())

    if all_audio_embs:
        local_audio_embs = torch.cat(all_audio_embs, dim=0)
        local_score_embs = torch.cat(all_score_embs, dim=0)
    else:
        local_audio_embs = torch.zeros(0, 512)
        local_score_embs = torch.zeros(0, 512)

    try:
        local_audio_gpu = local_audio_embs.to(accelerator.device)
        local_score_gpu = local_score_embs.to(accelerator.device)
        
        all_audio_embs = accelerator.gather_for_metrics(local_audio_gpu)
        all_score_embs = accelerator.gather_for_metrics(local_score_gpu)
    except RuntimeError as e:
        if "out of memory" in str(e):
            accelerator.print("⚠️ OOM during retrieval gather. Computing metrics on local subset only.")
            all_audio_embs = local_audio_embs.to(accelerator.device)
            all_score_embs = local_score_embs.to(accelerator.device)
        else:
            raise e

    if all_audio_embs.size(0) > 20000:
        all_audio_embs = all_audio_embs.cpu()
        all_score_embs = all_score_embs.cpu()

    sim_matrix = torch.matmul(all_audio_embs, all_score_embs.t())

    metrics = {}
    for k in k_values:
        if k > len(sim_matrix): continue
        topk = torch.topk(sim_matrix, k, dim=1).indices
        correct = sum(i in topk[i] for i in range(len(sim_matrix)))
        metrics[f"retrieval_audio_to_score_r{k}"] = correct / len(sim_matrix)

    for k in k_values:
        if k > len(sim_matrix): continue
        topk = torch.topk(sim_matrix.t(), k, dim=1).indices
        correct = sum(i in topk[i] for i in range(len(sim_matrix)))
        metrics[f"retrieval_score_to_audio_r{k}"] = correct / len(sim_matrix)

    return metrics

def evaluate_linear_probe(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    accelerator: Accelerator,
    task: str = "key"
) -> Dict[str, float]:
    """
    Placeholder for linear probe evaluation.
    """
    return {}