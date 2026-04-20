import random 
import logging 
import music21 
import copy 
from .base import BaseAugmentationM21 as BaseAugmentation 
from typing import List, Tuple 
from fractions import Fraction 
 
class SwingAugmentation(BaseAugmentation):
    """
    Applies a rhythmic modification to a pair of consecutive notes
    based on a list of ratios (e.g., 0.75 for dotted rhythm).
    """ 
 
    def __init__(self, swing_ratios_with_probs: List[Tuple[float, float]] | None = None): 
        super().__init__(name="rhythm_ratio") 
 
        if swing_ratios_with_probs is None: 
            self.ratios = [0.75] 
            self.probs = [1.0] 
        else: 
            try: 
                ratios, probs = zip(*swing_ratios_with_probs) 
                self.ratios = [float(r) for r in ratios] 
                self.probs = list(probs) 
            except Exception as e: 
                logging.warning(f"[{self.name}] Failed to parse swing_ratios_with_probs: {e}. Using default.") 
                self.ratios = [0.75] 
                self.probs = [1.0] 
 
        logging.debug(f"[{self.name}] Initialized with ratios: {self.ratios} and probs: {self.probs}") 
 
    def apply(self, score: music21.stream.Score) -> tuple[music21.stream.Score, dict] | None: 
        """
        Applies the rhythmic change. The received score is already a deep copy.
        """ 
        try: 
            if not self.ratios: 
                logging.warning(f"[{self.name}] No ratios configured. Skipping.") 
                return None 
 
            selected_ratio = random.choices(self.ratios, weights=self.probs, k=1)[0] 
            ratio_float = float(selected_ratio) 
 
            changed = False 
            elements_from_first_part = [] 
 
            for part in score.parts: 
                elements = list(part.recurse().notesAndRests) 
                if not elements_from_first_part: 
                    elements_from_first_part = elements 
 
                if len(elements) < 1: 
                    continue 
 
                for i in range(len(elements) - 1): 
                    el1 = elements[i] 
                    el2 = elements[i + 1] 
 
                    # Check if they are in the same measure 
                    m1 = el1.getContextByClass('Measure') 
                    m2 = el2.getContextByClass('Measure') 
                    if m1 is None or m2 is None or m1 is not m2: 
                        continue 
 
                    total = float(el1.duration.quarterLength + el2.duration.quarterLength) 
                    if total <= 0: 
                        continue 
 
                    new1 = total * ratio_float 
                    new2 = total - new1 
 
                    if new1 <= 0 or new2 <= 0: 
                        continue 
 
                    el1.duration.quarterLength = new1 
                    el2.duration.quarterLength = new2 
                    changed = True 
                    logging.debug(f"[{self.name}] Applied ratio {ratio_float} to pair at offset {el1.offset}") 
                    break 
 
                if changed: 
                    break 
 
            # Fallback: if no pair was found but notes exist, just extend the first note 
            if not changed and elements_from_first_part: 
                logging.debug(f"[{self.name}] No valid pair found, applying fallback to first note.") 
                first = elements_from_first_part[0] 
                d = float(first.duration.quarterLength) 
                first.duration.quarterLength = max(d * 1.25, 0.25) 
                changed = True 
 
            if not changed: 
                logging.warning(f"[{self.name}] No notes found or no changes applied.") 
                return None 
 
            metadata = { 
                "type": self.name, 
                "selected_ratio": ratio_float, 
                "_naming_value": f"{ratio_float:.2f}".replace("0.", "."), 
            } 
 
            return score, metadata 
 
        except Exception as e: 
            logging.error(f"[{self.name}] Error applying rhythm change: {e}", exc_info=True) 
            return None