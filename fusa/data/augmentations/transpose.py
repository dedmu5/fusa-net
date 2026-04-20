import random 
import logging 
import music21 
from .base import BaseAugmentationM21 as BaseAugmentation 

class TransposeAugmentation(BaseAugmentation):
    """
    Transposes the entire piece by iterating over all notes and chords individually.
    More stable than calling score.transpose() directly.
    """ 
 
    def __init__(self, semitones: list[int] = [-3, -2, -1, 1, 2, 3]):
        """
        Args:
            semitones: List of possible semitone offsets. Filtered to [-7, 7] excluding 0.
        """
        super().__init__(name="transpose") 
 
        if not semitones: 
            raise ValueError("Original semitones list cannot be empty for TransposeAugmentation.") 
 
        filtered_semitones = [ 
            s for s in semitones if s != 0 and -7 <= s <= 7 
        ] 
        original_set = set(semitones) 
        filtered_set = set(filtered_semitones) 
        discarded = sorted(list(original_set - filtered_set)) 
 
        if discarded: 
            logging.warning(f"[TransposeAugmentation] Discarded values outside allowed range [-7, 7] (or 0): {discarded}. Original list: {semitones}") 
 
        if not filtered_semitones: 
            logging.error(f"[TransposeAugmentation] No valid semitones remain in range [-7, 7] from original list: {semitones}") 
            raise ValueError("No valid semitones available for TransposeAugmentation after filtering.") 
 
        self.semitones = filtered_semitones 
        logging.debug(f"TransposeAugmentation initialized with semitones: {self.semitones}") 
 
    def apply(self, score: music21.stream.Score) -> tuple[music21.stream.Score, dict] | None: 
        """
        Transposes by iterating over score elements. Input score is already a deep copy.
        """
        amount = random.choice(self.semitones) 
        logging.debug(f"Attempting to transpose by {amount} semitones (iterative method).") 
 
        try: 
            # 1. Transpose Notes and Chords 
            notes_and_chords_stream = score.recurse().getElementsByClass(['Note', 'Chord']).stream() 
            if not notes_and_chords_stream.elements: 
                logging.warning("[TransposeAugmentation] No notes or chords found in the score to transpose.") 
                return None 
 
            for element in notes_and_chords_stream: 
                element.transpose(amount, inPlace=True) 
 
            # 2. Transpose Key Signatures 
            key_signatures = score.recurse().getElementsByClass('KeySignature').stream() 
            for ks in key_signatures: 
                ks.transpose(amount, inPlace=True) 
 
            transposed_score = score 
 
        except Exception as e: 
            logging.error(f"[TransposeAugmentation] Failed to transpose score by {amount} (iterative): {e}", exc_info=True) 
            return None 
 
        metadata = { 
            "type": self.name, 
            "semitones_transposed": int(amount), 
            "_naming_value": int(amount), 
            "method": "iterative" 
        } 
        return transposed_score, metadata