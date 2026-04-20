import logging
import json
import copy
from pathlib import Path
import music21
import numpy as np
import re
import xml.etree.ElementTree as ET
from music21 import stream
import random
import time

from fusa.config import AppConfig
from .visual_renderer import VerovioRenderer
from .audio_renderer import FluidSynthRenderer
from fusa.exceptions import MusicProcessorError
from .validation import (
    prepare_score_for_processing,
    hide_instrument_names_in_score,
    write_and_validate_xml,
)
from .augmentations.base import BaseAugmentationM21 as BaseAugmentation
from .feature_extraction import extract_features_m21


class OriginalAugmentationM21(BaseAugmentation):
    """ Dummy augmentation representing the original fragment. """
    def __init__(self, **kwargs):
        super().__init__(name="original")

    def apply(self, score: music21.stream.Score) -> tuple[music21.stream.Score, dict] | None:
        return score, {"type": "original"}


def _get_xml_namespace(root_element: ET.Element) -> str:
    """Extract the XML namespace (e.g. {http://www.w3.org/2001/XMLSchema}) from the root tag."""
    tag = root_element.tag
    match = re.match(r'\{(.+)\}', tag)
    if match:
        return f"{{{match.group(1)}}}"
    return ""


def fix_beams_on_file(tree: ET.ElementTree, xml_path: Path):
    """
    Fix cross-barline beam markings in a pre-parsed ElementTree.

    Iterates over all parts and measures in the tree and corrects any beam
    segments that span a barline by setting the last note's beam to 'end'
    and the first note of the next measure to 'begin'.

    Args:
        tree: An already-parsed ElementTree for the MusicXML file.
        xml_path: Path to the on-disk MusicXML file (used for in-place rewriting
                  when fixes are made and for log messages).
    """
    try:
        root = tree.getroot()
    except Exception as e:
        logging.error(f"[BeamFixer] Could not obtain root from tree for {xml_path.name}: {e}")
        raise e

    ns = _get_xml_namespace(root)
    if ns:
        ET.register_namespace('', ns.strip('{}'))

    part_tag = f"{ns}part"; measure_tag = f"{ns}measure"; note_tag = f"{ns}note"; beam_tag = f"{ns}beam"
    fixes_made = 0

    for part in root.findall(f".//{part_tag}"):
        measures = part.findall(measure_tag)
        if not measures:
            continue
        
        for i in range(len(measures) - 1):
            current_measure = measures[i]; next_measure = measures[i+1]
            
            last_note_with_beam = None
            for note in reversed(current_measure.findall(note_tag)):
                if note.find(beam_tag) is not None:
                    last_note_with_beam = note; break
            
            first_note_with_beam = None
            for note in next_measure.findall(note_tag):
                if note.find(beam_tag) is not None:
                    first_note_with_beam = note; break

            if not last_note_with_beam or not first_note_with_beam:
                continue

            last_beams = {b.get('number'): b for b in last_note_with_beam.findall(beam_tag)}
            first_beams = {b.get('number'): b for b in first_note_with_beam.findall(beam_tag)}
            common_beam_numbers = set(last_beams.keys()) & set(first_beams.keys())

            for num in common_beam_numbers:
                last_beam = last_beams[num]; first_beam = first_beams[num]
                if last_beam.text == 'continue' and first_beam.text == 'continue':
                    last_beam.text = 'end'; first_beam.text = 'begin'; fixes_made += 1

    if fixes_made > 0:
        try:
            tree.write(str(xml_path), encoding='utf-8', xml_declaration=True)
            logging.debug(f"[BeamFixer] Fixed {fixes_made} beam(s) in {xml_path.name}")
        except Exception as e:
            logging.warning(f"[BeamFixer] Could not overwrite {xml_path.name} after fixing beams: {e}")
    else:
        logging.debug(f"[BeamFixer] No beam fixes needed for {xml_path.name}")


def process_and_render_augmentation(task_args: dict):
    """
    Worker function executed in a separate subprocess.
    Handles one (fragment, augmentation) pair: re-parses the source file,
    extracts the fragment by offset, applies the augmentation, writes MusicXML
    and MIDI, renders image and audio, and returns a JSON-encoded result dict.
    """
    original_file_path: Path = task_args["original_file_path"]
    start_offset: float = task_args["start_offset"]
    end_offset: float = task_args["end_offset"]
    aug_class = task_args["aug_class"]
    aug_params = task_args["aug_params"]
    base_filename = task_args["base_filename"]
    fragment_index = task_args["fragment_index"]
    config: AppConfig = task_args["config"]
    default_bpm: float = task_args["default_bpm"]
    task_seed: int = task_args["task_seed"]

    random.seed(task_seed)
    np.random.seed(task_seed)
    
    aug_instance = None; aug_name = aug_class.__name__
    m21_score_obj = None; m21_fragment_copy = None
    visual_renderer = None; audio_renderer = None; features = None

    try:
        # 1. Instantiate Augmentation
        try:
            aug_instance = aug_class(**aug_params); aug_name = aug_instance.name
        except Exception as e:
            logging.error(f"[Worker] Failed to instantiate augmentation {aug_class.__name__} for frag {fragment_index}: {e}", exc_info=True)
            failure_info = {"error": f"Augmentation instantiation failed: {e}", "fragment_index": fragment_index, "aug_type": aug_class.__name__}
            return json.dumps(failure_info)
        
        logging.info(f"Processing fragment {fragment_index} (offset {start_offset}-{end_offset}), augmentation '{aug_name}'...")

        # 2. Re-parse and extract fragment
        try:
            score_full = music21.converter.parse(str(original_file_path), forceSource=True)
            score_full.id = base_filename

            logging.debug(f"Extracting fragment {fragment_index} (offset {start_offset}-{end_offset}) using m21.getElementsByOffset...")
            extracted_stream_iterator = score_full.getElementsByOffset(
                start_offset,
                end_offset,
                includeEndBoundary=False,
                mustBeginInSpan=True,
                mustFinishInSpan=False
            )
            m21_fragment_extracted = copy.deepcopy(extracted_stream_iterator.stream()) # Use .deepcopy()
            m21_fragment_extracted.id = f"{base_filename}_frag_{fragment_index}"
            
            # Shift all elements to start at offset 0.0
            m21_fragment_extracted.offset = 0.0
            for el in m21_fragment_extracted.recurse():
                el.offset -= start_offset
            
            if not m21_fragment_extracted.getElementsByClass('Measure'):
                logging.debug("Fragment has no measures, running makeMeasures...")
                m21_fragment_extracted.makeMeasures(inPlace=True)
            
            if not m21_fragment_extracted.parts:
                logging.debug("Fragment has no Parts, wrapping elements in a new Part...")
                new_part = music21.stream.Part()
                elements_to_move = list(m21_fragment_extracted.elements)
                for el in elements_to_move:
                    m21_fragment_extracted.remove(el)
                    new_part.insert(el.offset, el)
                m21_fragment_extracted.insert(0, new_part)

            # --- Get context from original score ---
            key_context = score_full.recurse().getElementsByClass('KeySignature').stream().getElementAtOrBefore(start_offset)
            ts_context = score_full.recurse().getElementsByClass('TimeSignature').stream().getElementAtOrBefore(start_offset)
            tempo_context = score_full.recurse().getElementsByClass('MetronomeMark').stream().getElementAtOrBefore(start_offset)
            if not tempo_context:
                tempo_context = score_full.recurse().getElementsByClass('MetronomeMark').first()

            # Use efficient, direct queries to check for context at offset 0.0
            if not m21_fragment_extracted.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['KeySignature']):
                if key_context:
                    m21_fragment_extracted.insert(0, copy.deepcopy(key_context))
            
            if not m21_fragment_extracted.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['TimeSignature']):
                if ts_context:
                    m21_fragment_extracted.insert(0, copy.deepcopy(ts_context))
                else:
                    # Fallback if no context found (e.g., pickup measure)
                    ts_at_zero = score_full.recurse().getElementsByClass('TimeSignature').stream().getElementAtOrBefore(0.0)
                    if ts_at_zero:
                        m21_fragment_extracted.insert(0, copy.deepcopy(ts_at_zero))
                    else:
                        logging.warning(f"No TimeSignature found at offset {start_offset}. Using 4/4 fallback.")
                        m21_fragment_extracted.insert(0, music21.meter.TimeSignature('4/4'))

            if not m21_fragment_extracted.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['MetronomeMark']):
                if tempo_context:
                    m21_fragment_extracted.insert(0, copy.deepcopy(tempo_context))
                else:
                    logging.debug(f"No tempo context found, using default {default_bpm} bpm.")
                    m21_fragment_extracted.insert(0, music21.tempo.MetronomeMark(number=default_bpm))
            
            # --- Inject Part-level context (Clef, Instrument) ---
            for part in m21_fragment_extracted.parts:
                part_id = part.id
                original_part = score_full.getElementById(part_id)
                if not original_part:
                    logging.warning(f"Could not find original part {part_id} for context.")
                    continue
                
                if not part.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['Instrument']):
                    instr_context = original_part.recurse().getElementsByClass('Instrument').stream().getElementAtOrBefore(start_offset)
                    if instr_context:
                        part.insert(0, copy.deepcopy(instr_context))

                if not part.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['Clef']):
                    clef_context = original_part.recurse().getElementsByClass('Clef').stream().getElementAtOrBefore(start_offset)
                    if clef_context:
                        part.insert(0, copy.deepcopy(clef_context))

            # CRITICAL FIX: Run makeRests() to fill any rhythmic gaps after context injection
            # This prevents "Rhythm Error" during fragment preparation
            try:
                # Count notes BEFORE makeRests
                notes_before = len(list(m21_fragment_extracted.flatten().notesAndRests))
                logging.debug(f"Running makeRests() on fragment {fragment_index} after context injection... ({notes_before} notes/rests before)")
                
                for part in m21_fragment_extracted.parts:
                    part.makeRests(inPlace=True, fillGaps=True)
                
                # Verify makeRests didn't delete notes
                notes_after = len(list(m21_fragment_extracted.flatten().notesAndRests))
                if notes_after == 0 and notes_before > 0:
                    raise ValueError(f"makeRests() CORRUPTED fragment {fragment_index}! Notes before: {notes_before}, after: 0. Fragment is now unusable.")
                
                logging.debug(f"makeRests() completed for fragment {fragment_index}. Notes/rests: {notes_after}")
            except ValueError:
                raise  # Re-raise corruption error
            except Exception as rest_e:
                logging.warning(f"makeRests() failed for fragment {fragment_index}: {rest_e}. May cause rhythm errors.")

            if not m21_fragment_extracted.flatten().notesAndRests:
                raise ValueError(f"Extracted fragment (offset {start_offset}-{end_offset}) has no notes or rests.")

            m21_fragment_copy = copy.deepcopy(m21_fragment_extracted) # Use .deepcopy()
            del score_full, m21_fragment_extracted
            logging.debug(f"Reparsed and extracted fragment {fragment_index} (m21 method) successfully.")

        except Exception as e:
            logging.error(f"[Worker] Failed to re-parse or extract fragment {fragment_index} (offset {start_offset}-{end_offset}) from {original_file_path.name}: {e}", exc_info=True)
            failure_info = {"error": f"Fragment extraction failed: {e}", "fragment_index": fragment_index, "aug_type": aug_name}
            del aug_instance; return json.dumps(failure_info)


        # 3. Apply Augmentation
        aug_result = aug_instance(m21_fragment_copy)
        if not aug_result:
            logging.warning(f"Augmentation '{aug_name}' returned None for fragment {fragment_index}.")
            failure_info = {"error": "Augmentation returned None", "fragment_index": fragment_index, "aug_type": aug_name}
            del m21_fragment_copy, aug_instance; return json.dumps(failure_info)

        m21_score_obj, aug_details = aug_result; aug_type = aug_details.get("type", aug_name)
        
        # CRITICAL CHECK: Verify augmentation didn't corrupt the score
        post_aug_notes = list(m21_score_obj.flatten().notesAndRests)
        if not post_aug_notes:
            logging.error(f"[Worker] Augmentation '{aug_name}' produced a score with NO notes/rests for fragment {fragment_index}!")
            failure_info = {
                "error": f"Augmentation '{aug_name}' corrupted the score - all notes/rests removed",
                "fragment_index": fragment_index,
                "aug_type": aug_name
            }
            del m21_score_obj, m21_fragment_copy, aug_instance
            return json.dumps(failure_info)
        
        logging.debug(f"Post-augmentation: Score has {len(post_aug_notes)} notes/rests.")
        
        aug_type_with_value = aug_type
        if "_naming_value" in aug_details:
            aug_type_with_value = f"{aug_type}{aug_details['_naming_value']}"

        output_base_name = f"{base_filename}_frag-{fragment_index}_{aug_type_with_value}"
        xml_path = config.MUSICXML_DIR / f"{output_base_name}.musicxml"
        image_path = config.IMAGES_DIR / f"{output_base_name}.png"
        audio_path = config.AUDIO_DIR / f"{output_base_name}.wav"
        midi_path = config.AUDIO_DIR / f"{output_base_name}.mid"

        # 4. Prepare & Validate Score for output
        try:
            m21_score_obj = prepare_score_for_processing(m21_score_obj, default_bpm)
            logging.debug(f"Fragment validated and prepared successfully.")
        except MusicProcessorError as prep_e:
            logging.warning(f"[Worker] Fragment preparation failed for frag {fragment_index}, aug '{aug_type_with_value}': {prep_e}")
            failure_info = {"error": f"Fragment preparation failed: {prep_e}", "fragment_index": fragment_index, "aug_type": aug_type}
            del m21_score_obj, m21_fragment_copy, aug_instance; return json.dumps(failure_info)
        except Exception as e:
            logging.error(f"[Worker] Fragment preparation failed unexpectedly for frag {fragment_index}, aug '{aug_type_with_value}': {e}", exc_info=True)
            failure_info = {"error": f"Unexpected preparation error: {e}", "fragment_index": fragment_index, "aug_type": aug_type}
            del m21_score_obj, m21_fragment_copy, aug_instance; return json.dumps(failure_info)
        
        # 5. Hide Instrument Names (randomly)
        should_hide_this_time = not (random.random() < config.PROBABILITY_TO_SHOW_INSTRUMENT_NAME)
        is_instrument_name_visible = not should_hide_this_time

        if should_hide_this_time:
            hide_instrument_names_in_score(m21_score_obj)
            logging.debug(f"Instrument names hidden (visible={is_instrument_name_visible}).")
        else:
            logging.debug(f"Instrument names kept (visible={is_instrument_name_visible}).")
        
        # 6. Extract Features
        try:
            logging.debug(f"Extracting features for {output_base_name}...")
            features = extract_features_m21(
                m21_score_obj,
                base_filename,
                fragment_index,
                aug_details,
                aug_type,
                default_bpm,
                is_instrument_name_visible
            )
            features["output_base_name"] = output_base_name
            logging.debug(f"Features extracted successfully for {output_base_name}")
        except Exception as e:
            logging.error(f"[Worker] Feature extraction failed for frag {fragment_index}, aug '{aug_type_with_value}': {e}", exc_info=True)
            failure_info = {"error": f"Feature extraction failed: {e}", "fragment_index": fragment_index, "aug_type": aug_type}
            del m21_score_obj, m21_fragment_copy, aug_instance; return json.dumps(failure_info)

        # 7. Write MusicXML and MIDI
        try:
                # Capture the parsed XML tree returned by the validation function
            xml_tree = write_and_validate_xml(m21_score_obj, xml_path)
            logging.debug(f"XML written and validated successfully to {xml_path.name}")

            logging.debug(f"MusicXML written. Fixing beams...")
            # Pass the tree directly to avoid re-reading the file (and a potential race condition)
            fix_beams_on_file(xml_tree, xml_path)

            logging.debug(f"Writing MIDI for {output_base_name} from m21 object...")
            m21_score_obj.write('midi', fp=str(midi_path))
            
            if not midi_path.exists() or midi_path.stat().st_size == 0:
                logging.warning(f"Initial MIDI write failed for {midi_path}. Retrying with explicit tempo.")
                if not m21_score_obj.getElementsByClass('MetronomeMark').first():
                    logging.warning(f"m21_score_obj has no tempo, retrying with default {default_bpm} bpm.")
                    m21_score_obj.insert(0, music21.tempo.MetronomeMark(number=default_bpm))
                m21_score_obj.write('midi', fp=str(midi_path))
            
            if not midi_path.exists() or midi_path.stat().st_size == 0:
                raise FileNotFoundError(f"CRITICAL: music21 failed to write a valid MIDI even after retry: {midi_path}")

            logging.debug(f"MIDI written to {midi_path}")
        
        except Exception as e:
            logging.error(f"[Worker] Failed writing XML/MIDI for frag {fragment_index}, aug '{aug_type_with_value}': {e}", exc_info=True)
            failure_info = {"error": f"XML/MIDI write failed: {e}", "fragment_index": fragment_index, "aug_type": aug_type, "features": features}
            try: del m21_score_obj
            except NameError: pass
            try: del m21_fragment_copy
            except NameError: pass
            try: del aug_instance
            except NameError: pass
            return json.dumps(failure_info)
        
        # Sleep briefly to help with filesystem consistency in HPC environments
        time.sleep(0.1) 
        
        # 8. Render Image and Audio
        rendering_error_msg = None
        try:
            logging.debug(f"Rendering image for {output_base_name}...")
            visual_renderer = VerovioRenderer(config); visual_renderer.render(xml_path, image_path)
            logging.debug(f"Image rendered to {image_path}")

            logging.debug(f"Rendering audio for {output_base_name}...")
            audio_renderer = FluidSynthRenderer(config); audio_renderer.render(midi_path, audio_path)
            logging.debug(f"Audio rendered to {audio_path}")

        except Exception as e:
            logging.error(f"[Worker] Rendering failed for frag {fragment_index}, aug '{aug_type_with_value}': {e}", exc_info=True)
            rendering_error_msg = str(e)
        
        # 9. Prepare results
        image_rel_path = str(image_path.relative_to(config.OUTPUT_DIR)) if image_path.exists() else None
        audio_rel_path = str(audio_path.relative_to(config.OUTPUT_DIR)) if audio_path.exists() else None

        manifest_entry = {
            "musicxml": str(xml_path.relative_to(config.OUTPUT_DIR)),
            "image": image_rel_path,
            "audio_wav": audio_rel_path,
            "audio_mid": str(midi_path.relative_to(config.OUTPUT_DIR)),
        }
        if rendering_error_msg:
            manifest_entry["rendering_error"] = rendering_error_msg

        result_dict = {
            "features": features,
            "manifest_entry": manifest_entry,
            "aug_type": aug_type,
            "fragment_index": fragment_index,
        }

        logging.info(f"Successfully processed fragment {fragment_index}, augmentation '{aug_type_with_value}'.")
        del m21_score_obj, m21_fragment_copy, visual_renderer, audio_renderer, aug_instance

        try:
            return json.dumps(result_dict)
        except Exception as json_e:
            logging.error(f"[Worker] JSON DUMP FAILED for frag {fragment_index}, aug '{aug_type_with_value}': {json_e}", exc_info=True)
            failure_info = {"error": f"JSON Dump Failed: {json_e}", "fragment_index": fragment_index, "aug_type": aug_type}
            return json.dumps(failure_info)

    except Exception as e:
        logging.error(f"[Worker] UNHANDLED ERROR processing frag {fragment_index}, aug '{aug_name}': {e}", exc_info=True)
        # Cleanup
        try: del m21_score_obj
        except NameError: pass
        try: del m21_fragment_copy
        except NameError: pass
        try: del visual_renderer
        except NameError: pass
        try: del audio_renderer
        except NameError: pass
        try: del aug_instance
        except NameError: pass
        
        failure_info = {"error": f"Unhandled worker error: {e}", "fragment_index": fragment_index, "aug_type": aug_name}
        try:
            return json.dumps(failure_info)
        except Exception as final_json_e:
            logging.critical(f"[Worker] FINAL JSON DUMP FAILED for error report: {final_json_e}");
            return None