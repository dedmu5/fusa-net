"""
PDMX-FUSA dataset generation pipeline.
Handles fragmentation, augmentation, and rendering of musical scores.
"""

from .pipeline import Pipeline
from .worker import process_and_render_augmentation
from .validation import validate_score_on_load, prepare_score_for_processing
from .fragmentation import fragment_score_m21

__all__ = [
    'Pipeline',
    'process_and_render_augmentation',
    'validate_score_on_load',
    'prepare_score_for_processing',
    'fragment_score_m21'
]
