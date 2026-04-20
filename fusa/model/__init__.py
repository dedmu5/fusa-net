"""
FUSA-Net — multimodal audio-score contrastive learning model.
"""

from .config import FUSANetConfig
from .model import FUSANet
from .dataset import FUSADataset, FUSANetCollator
from .losses import (
    calculate_symmetric_dcl_loss,
    calculate_mtl_losses,
    build_musical_target_matrix,
    decoupled_contrastive_loss
)
from .evaluation import evaluate_retrieval, evaluate_linear_probe
from .trainer import FUSANetTrainer

__all__ = [
    "FUSANetConfig",
    "FUSANet",
    "FUSADataset",
    "FUSANetCollator",
    "calculate_symmetric_dcl_loss",
    "calculate_mtl_losses",
    "build_musical_target_matrix",
    "decoupled_contrastive_loss",
    "evaluate_retrieval",
    "evaluate_linear_probe",
    "FUSANetTrainer",
]
