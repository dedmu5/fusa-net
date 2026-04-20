import logging
from fractions import Fraction  # <-- 1. Importar Fraction
from .pitch_shift import PitchShiftAugmentation
from .note_delete import NoteDeleteAugmentation
from .transpose import TransposeAugmentation
from .swing import SwingAugmentation

logger = logging.getLogger(__name__)

ALL_AUGMENTATIONS = [
    PitchShiftAugmentation(
        shift_range=[-7, -5, -3, -2, -1, 1, 2, 3, 5, 7],
        num_to_shift_options=[0.05, 0.1, 2, 3]
    ),
    NoteDeleteAugmentation(
        min_notes_to_remain=4,
        replace_with_rest=True,
        num_to_delete_options=[0.05, 0.1, 2, 3]
    ),
    TransposeAugmentation(semitones=[-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]),
    
    SwingAugmentation(
        swing_ratios_with_probs=[
            # --- 2. Usar Fraction(2, 3) en lugar de 2/3 ---
            (Fraction(2, 3), 0.5),  # Ratio 2:1 (Tresillo)
            (0.75, 0.5)             # Ratio 3:1 (Puntillo)
        ]
    )
]

logger.info(f"Loaded {len(ALL_AUGMENTATIONS)} music21-based augmentations: {[aug.name for aug in ALL_AUGMENTATIONS]}")

__all__ = ['ALL_AUGMENTATIONS', 'BaseAugmentation']