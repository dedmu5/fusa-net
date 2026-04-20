import random
import logging
import music21
from .base import BaseAugmentationM21 as BaseAugmentation
from typing import Union, List

class PitchShiftAugmentation(BaseAugmentation):
    """Shifts the pitch of a specified number or fraction of random notes/chords using music21."""

    def __init__(self, num_to_shift_options: List[Union[int, float]] = [1], shift_range: list[int] = [-2, -1, 1, 2]):
        super().__init__(name="pitch_shift")
        if not num_to_shift_options:
            raise ValueError("num_to_shift_options cannot be empty.")
        if not shift_range:
            raise ValueError("shift_range cannot be empty.")
        self.num_to_shift_options = num_to_shift_options
        self.shift_range = shift_range

    def apply(self, score: music21.stream.Score) -> tuple[music21.stream.Score, dict] | None:
        """Applies pitch shift directly to the music21 Score copy."""

        all_elements = list(score.recurse().getElementsByClass(['Note', 'Chord']))
        if not all_elements:
            logging.debug("No notes or chords found to shift.")
            return None

        selected_num_to_shift = random.choice(self.num_to_shift_options)
        num_elements_total = len(all_elements)

        if isinstance(selected_num_to_shift, float) and 0.0 < selected_num_to_shift < 1.0:
            k = max(1, int(num_elements_total * selected_num_to_shift))
        elif isinstance(selected_num_to_shift, int) and selected_num_to_shift > 0:
            k = int(selected_num_to_shift)
        else:
            logging.warning(f"Invalid num_to_shift_option: {selected_num_to_shift}. Defaulting to 1.")
            k = 1
        
        k = min(k, num_elements_total)

        if k == 0:
            logging.debug("Number of elements to shift is zero.")
            return None

        try:
            elements_to_change = random.sample(all_elements, k)
        except ValueError:
            logging.error(f"Could not sample {k} elements from {num_elements_total}. Check logic.")
            return None

        shifted_notes_details = []
        modified = False

        for element in elements_to_change:
            try:
                shift_amount = random.choice(self.shift_range)
                original_pitches_midi = []
                final_pitches_midi = []

                if element.isNote:
                    original_pitches_midi.append(element.pitch.midi)
                elif element.isChord:
                    original_pitches_midi = [p.midi for p in element.pitches]

                element.transpose(shift_amount, inPlace=True)
                modified = True

                if element.isNote:
                    final_pitches_midi.append(element.pitch.midi)
                elif element.isChord:
                    final_pitches_midi = [p.midi for p in element.pitches]

                if modified:
                    shifted_notes_details.append({
                        "original_pitches_midi": sorted(original_pitches_midi),
                        "final_pitches_midi": sorted(final_pitches_midi),
                        "shift_amount_semitones": shift_amount,
                        "element_offset": float(element.offset),
                    })
            except Exception as e:
                logging.warning(f"[PitchShift] Failed to shift element at offset {element.offset}: {e}")
                continue

        if not modified:
            logging.debug("Pitch shift applied, but no elements were actually modified.")
            return None

        metadata = {
            "type": self.name,
            "num_elements_shifted": len(shifted_notes_details),
            "selected_num_to_shift_param": selected_num_to_shift,
            "shift_range_used": self.shift_range,
            "shift_summary": shifted_notes_details,
        }
        return score, metadata