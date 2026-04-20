import random
import logging
import music21
from .base import BaseAugmentationM21 as BaseAugmentation
from typing import Union, List

class NoteDeleteAugmentation(BaseAugmentation):
    """
    Deletes a specified number or fraction of notes or chord pitches using music21.
    """
    def __init__(self,
                 num_to_delete_options: List[Union[int, float]] = [1],
                 min_notes_to_remain: int = 5,
                 replace_with_rest: bool = True):
        super().__init__(name="note_delete")
        if not num_to_delete_options:
            raise ValueError("num_to_delete_options cannot be empty.")
        self.num_to_delete_options = num_to_delete_options
        self.min_notes_to_remain = max(0, min_notes_to_remain)
        self.replace_with_rest = replace_with_rest

    def apply(self, score: music21.stream.Score) -> tuple[music21.stream.Score, dict] | None:
        """Applies note/pitch deletion directly to the music21 Score copy."""

        targets = list(score.recurse().getElementsByClass(['Note', 'Chord']))
        num_targets_initial = len(targets)

        if num_targets_initial <= self.min_notes_to_remain:
            logging.debug(f"Skipping deletion: Initial count ({num_targets_initial}) is not greater than min_notes_to_remain ({self.min_notes_to_remain}).")
            return None

        selected_num_to_delete = random.choice(self.num_to_delete_options)
        max_k_allowed = num_targets_initial - self.min_notes_to_remain

        if isinstance(selected_num_to_delete, float) and 0.0 < selected_num_to_delete < 1.0:
            k = min(max(1, int(num_targets_initial * selected_num_to_delete)), max_k_allowed)
        elif isinstance(selected_num_to_delete, int) and selected_num_to_delete > 0:
            k = min(int(selected_num_to_delete), max_k_allowed)
        else:
            logging.warning(f"Invalid num_to_delete_option: {selected_num_to_delete}. Defaulting to 1.")
            k = 1

        k = min(k, num_targets_initial - self.min_notes_to_remain) # Final check

        if k <= 0:
            logging.debug("Calculated number of elements to delete is zero or less.")
            return None

        try:
            elements_to_process = random.sample(targets, k)
        except ValueError:
            logging.error(f"Could not sample {k} elements from {num_targets_initial}. Check logic.")
            return None

        deleted_elements_details = []
        modified = False
        for element in elements_to_process:
            try:
                container = element.activeSite
                if not container:
                    logging.warning(f"Element {element} has no activeSite, cannot remove.")
                    continue
                
                element_offset = float(element.offset)
                element_duration = element.duration.quarterLength

                # Case 1: Chord with multiple notes -> remove one pitch
                if element.isChord and len(element.pitches) > 1:
                    pitch_to_remove = random.choice(element.pitches)
                    original_pitches_midi = sorted([p.midi for p in element.pitches])
                    element.remove(pitch_to_remove)
                    deleted_elements_details.append({
                        "type": "Pitch from Chord",
                        "removed_pitch_midi": pitch_to_remove.midi,
                        "original_chord_pitches_midi": original_pitches_midi,
                        "offset_ql": element_offset,
                        "duration_ql": element_duration,
                    })
                    modified = True

                # Case 2: Note or single-note Chord -> remove element
                elif element.isNote or (element.isChord and len(element.pitches) == 1):
                    original_pitches_midi = sorted([p.midi for p in element.pitches]) if element.pitches else []
                    element_type = "Note" if element.isNote else "Single-Note Chord"

                    if self.replace_with_rest:
                        rest = music21.note.Rest(quarterLength=element_duration)
                        container.replace(element, rest)
                        action = "Replaced with Rest"
                    else:
                        container.remove(element)
                        action = "Removed"
                    
                    deleted_elements_details.append({
                        "type": element_type,
                        "action": action,
                        "original_pitches_midi": original_pitches_midi,
                        "offset_ql": element_offset,
                        "duration_ql": element_duration,
                    })
                    modified = True

            except Exception as e:
                logging.warning(f"[NoteDelete] Failed to process element at offset {element.offset}: {e}")
                continue

        if not modified:
            logging.debug("Note deletion applied, but no elements were successfully processed.")
            return None

        # (makeNotation call removed from here, worker.py will handle it)

        metadata = {
            "type": self.name,
            "num_elements_processed": len(deleted_elements_details),
            "selected_num_to_delete_param": selected_num_to_delete,
            "replaced_with_rest": self.replace_with_rest,
            "min_notes_remaining_policy": self.min_notes_to_remain,
            "deleted_elements_summary": deleted_elements_details,
        }
        return score, metadata