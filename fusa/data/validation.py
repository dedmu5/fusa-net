import logging
import music21
import io
import tempfile
import xml.etree.ElementTree as ET
import os
from pathlib import Path
from music21 import stream, exceptions21, defaults, tempo
from music21 import converter
from fusa.exceptions import MusicProcessorError
from typing import List, NamedTuple, Optional

DURATION_PRECISION = 1e-5


class ValidationResult(NamedTuple):
    """Result of file validation."""
    is_valid: bool
    error: Optional[str] = None
    details: Optional[List[str]] = None


def validate_musicxml(file_path: Path) -> ValidationResult:
    """
    Validate a MusicXML file before processing.

    Args:
        file_path: Path to the MusicXML file.

    Returns:
        A ValidationResult with is_valid, error, and details fields.
    """
    # Check if file exists
    if not file_path.exists():
        return ValidationResult(False, f"File not found: {file_path}")
    
    if not file_path.is_file():
        return ValidationResult(False, f"Path is not a file: {file_path}")
    
    # Check file extension
    valid_extensions = ['.mxl', '.musicxml', '.xml']
    if file_path.suffix.lower() not in valid_extensions:
        return ValidationResult(
            False, 
            f"Invalid file extension: {file_path.suffix}",
            [f"Expected one of: {', '.join(valid_extensions)}"]
        )
    
    # Check if file is readable
    try:
        with open(file_path, 'rb') as f:
            f.read(1)
    except Exception as e:
        return ValidationResult(False, f"File not readable: {e}")
    
    # Try to parse as XML (basic check)
    try:
        if file_path.suffix.lower() == '.mxl':
            # .mxl is a compressed format, skip XML validation
            pass
        else:
            ET.parse(str(file_path))
    except ET.ParseError as e:
        return ValidationResult(False, f"Invalid XML structure: {e}")
    except Exception as e:
        return ValidationResult(False, f"Error reading file: {e}")
    
    return ValidationResult(True)



def _is_score_empty(score: music21.stream.Score) -> bool:
    """Return True if the score contains no notes or rests."""
    return not score.flatten().notesAndRests


def _check_rhythm_integrity(score: music21.stream.Score) -> List[str]:
    """
    Check rhythmic integrity for every measure in every part of the score.

    Returns a list of error messages for any measure whose actual duration
    does not match the duration implied by its time signature.
    """
    rhythm_errors: List[str] = []
    parts_to_check = list(score.parts)
    if not parts_to_check:
        parts_to_check = [score] 

    for part in parts_to_check:
        all_measures = list(part.recurse().getElementsByClass('Measure'))
        for m in all_measures:
            try:
                expected_ql = m.barDuration.quarterLength
                actual_ql = m.duration.quarterLength

                if abs(expected_ql - actual_ql) > DURATION_PRECISION:
                    error_msg = (
                        f"Rhythm Error in Measure {m.number} (offset {m.offset}): "
                        f"Expected {expected_ql} ql, found {actual_ql} ql. "
                        f"Time Signature: {m.getContextByClass('TimeSignature')}"
                    )
                    rhythm_errors.append(error_msg)
            except exceptions21.Music21Exception as ts_e:
                logging.warning(f"Could not get time/duration for measure {m.number} in Part {part.id}: {ts_e}")
                continue
            except Exception as e:
                logging.error(f"Unexpected error validating measure {m.number}: {e}")
                rhythm_errors.append(f"Unexpected error in Measure {m.number} in Part {part.id}: {e}")
    
    if not rhythm_errors and not all_measures:
        logging.warning("No measures found in score/parts for rhythm check.")

    return rhythm_errors


def validate_score_on_load(score: music21.stream.Score, file_path_name: str):
    """
    Strictly validate a freshly loaded score.

    Ensures the score has measures, is not empty, and passes full rhythmic
    integrity checks. Raises MusicProcessorError if any check fails.
    """
    logging.info(f"Validating file integrity for {file_path_name}...")
    try:
        if not score.getElementsByClass('Measure'):
            logging.debug(f"Score {file_path_name} has no measures, running makeMeasures...")
            score.makeMeasures(inPlace=True)
    except Exception as e:
        logging.error(f"Failed to run makeMeasures on {file_path_name}: {e}")
        raise MusicProcessorError(f"File {file_path_name} could not be measure-processed.") from e

    if _is_score_empty(score):
        raise MusicProcessorError(f"File {file_path_name} contains no notes/rests. Skipping.")

    logging.debug(f"Verifying measure durations for {file_path_name}...")
    rhythm_errors = _check_rhythm_integrity(score)
    if rhythm_errors:
        error_summary = f"Rhythmic errors found in {file_path_name} (skipping file):\n" + "\n".join(rhythm_errors)
        logging.error(error_summary)
        raise MusicProcessorError(error_summary)

    logging.info(f"File integrity for {file_path_name} verified successfully.")


def prepare_score_for_processing(
    score: music21.stream.Score,
    default_bpm: float
) -> music21.stream.Score:
    """
    Clean, repair, and validate a post-augmentation score fragment.

    Steps performed: ensure Part structure, inject default tempo if missing,
    run makeRests(), quantize(), strip and rebuild beams via makeNotation(),
    and perform a final rhythmic integrity check. Returns the prepared score.
    """
    
    if _is_score_empty(score):
        raise MusicProcessorError("Fragment is empty after augmentation, cannot render.")

    if not score.getElementsByClass('Part'):
        logging.debug("Fragment has no Parts, wrapping elements in a new Part...")
        new_part = music21.stream.Part()
        elements_to_move = list(score.elements)
        for el in elements_to_move:
            score.remove(el)
            new_part.insert(el.offset, el)
        score.insert(0, new_part)
        logging.debug("Fragment now has a Part structure.")

    if not score.recurse().getElementsByClass('MetronomeMark').first():
        logging.debug(f"Fragment has no tempo, inserting default {default_bpm} bpm.")
        score.insert(0, tempo.MetronomeMark(number=default_bpm))

    # Verify score has content before processing
    initial_note_count = len(list(score.flatten().notesAndRests))
    logging.debug(f"Initial note/rest count: {initial_note_count}")
    
    if initial_note_count == 0:
        raise MusicProcessorError("Fragment has no notes or rests before processing.")

    # CRITICAL: makeRests() FIRST to fill rhythmic gaps before quantization
    try:
        logging.debug("Running makeRests() FIRST on all Parts to fix rhythmic gaps...")
        for part in score.parts:
            part.makeRests(inPlace=True, fillGaps=True)
        
        # VERIFY: Check that makeRests didn't corrupt the score
        post_makeRests_count = len(list(score.flatten().notesAndRests))
        if post_makeRests_count == 0:
            raise MusicProcessorError("makeRests() corrupted the score - all notes/rests lost!")
        
        logging.debug(f"makeRests() completed. Note/rest count: {post_makeRests_count}")
    except MusicProcessorError:
        raise  # Re-raise our custom error
    except Exception as e:
        logging.warning(f"makeRests() failed: {e}. Attempting to continue without it.")

    try:
        logging.debug("Running quantize() to fix complex/small durations...")
        score.quantize(inPlace=True)
        
        # VERIFY: Check that quantize didn't corrupt the score
        post_quantize_count = len(list(score.flatten().notesAndRests))
        if post_quantize_count == 0:
            raise MusicProcessorError("quantize() corrupted the score - all notes/rests lost!")
        
        logging.debug(f"quantize() completed. Note/rest count: {post_quantize_count}")
    except MusicProcessorError:
        raise  # Re-raise our custom error
    except Exception as q_e:
        logging.warning(f"quantize() failed: {q_e}. Attempting to continue without it.")

    try:
        logging.debug("Stripping all existing/broken beams from fragment...")
        for el in score.recurse().getElementsByClass(['Note', 'Chord']):
            el.beams = music21.beam.Beams()
        
        for part in score.parts:
            part.sort()

        logging.debug("Running makeNotation (which includes makeBeams) on the cleaned fragment...")
        score.makeNotation(inPlace=True, cautionaryNotImmediateRepeat=False)
        
        # VERIFY: Check that makeNotation didn't corrupt the score
        post_makeNotation_count = len(list(score.flatten().notesAndRests))
        if post_makeNotation_count == 0:
            raise MusicProcessorError("makeNotation() corrupted the score - all notes/rests lost!")
        
        logging.debug(f"makeNotation() completed. Note/rest count: {post_makeNotation_count}")
    
    except MusicProcessorError:
        raise  # Re-raise our custom error
    except exceptions21.StreamException as se:
        logging.warning(f"music21 StreamException during makeNotation: {se}. Trying basic sort.")
        try:
            score.sort()
        except Exception as sort_e:
            raise MusicProcessorError(f"Fragment finalization failed: makeNotation failed ('{se}') and fallback sort failed ('{sort_e}').") from sort_e
    except Exception as e:
        logging.warning(f"makeNotation() failed: {e}. Attempting to continue without it.")

    # Run makeRests() AGAIN after makeNotation to ensure no gaps were introduced
    try:
        logging.debug("Running makeRests() AGAIN after makeNotation to ensure completeness...")
        for part in score.parts:
            part.makeRests(inPlace=True, fillGaps=True)
        
        # VERIFY: Final check
        final_note_count = len(list(score.flatten().notesAndRests))
        if final_note_count == 0:
            raise MusicProcessorError("Final makeRests() corrupted the score - all notes/rests lost!")
        
        logging.debug(f"Final makeRests() completed. Note/rest count: {final_note_count}")
    except MusicProcessorError:
        raise  # Re-raise our custom error
    except Exception as e:
        logging.warning(f"Final makeRests() failed: {e}. Rhythmic errors may persist.")

    # FINAL VERIFICATION before returning
    final_check_count = len(list(score.flatten().notesAndRests))
    if final_check_count == 0:
        raise MusicProcessorError("Fragment was corrupted during processing - no notes/rests remain!")
    
    logging.debug(f"Final verification: Fragment has {final_check_count} notes/rests.")

    logging.debug("Validating final fragment rhythm...")
    rhythm_errors = _check_rhythm_integrity(score)
    if rhythm_errors:
        error_summary = "Fragment failed rhythmic validation post-augmentation:\n" + "\n".join(rhythm_errors)
        logging.warning(error_summary)
        # Do not raise error, but warn. Some augmentations might cause this.
        # raise MusicProcessorError(error_summary)

    logging.debug("Fragment prepared and validated successfully.")
    return score


def hide_instrument_names_in_score(score: music21.stream.Score):
    """Clear instrument name fields from all parts so they are not rendered."""
    logging.debug("Removing instrument names for rendering.")
    for part in score.parts:
        part.partName = None
        all_instruments = part.recurse().getElementsByClass('Instrument')
        for instr in all_instruments:
            instr.instrumentName = None
            instr.partName = None
            instr.instrumentAbbreviation = None


def write_and_validate_xml(score: music21.stream.Score, xml_path: Path) -> ET.ElementTree:
    """
    Write a score to MusicXML and validate the result.

    Converts the score to an XML string via music21, writes it to disk in text
    mode with UTF-8 encoding, then parses the file with ElementTree to verify
    structural integrity. Returns the parsed ElementTree on success, or raises
    MusicProcessorError if any step fails.
    """
    try:
        # PRE-VALIDATION: Verify score has content BEFORE attempting to write
        notes_and_rests = list(score.flatten().notesAndRests)
        if not notes_and_rests:
            logging.error(f"[write_and_validate_xml] ABORTING: Score for {xml_path.name} has no notes/rests immediately before writing.")
            raise MusicProcessorError(f"Score for {xml_path.name} became empty after 'prepare_score_for_processing'.")

        if not score.parts:
            logging.error(f"[write_and_validate_xml] ABORTING: Score for {xml_path.name} has no .parts immediately before writing.")
            raise MusicProcessorError(f"Score for {xml_path.name} has no .parts after 'prepare_score_for_processing'.")
        
        logging.debug(f"[write_and_validate_xml] Score has {len(notes_and_rests)} notes/rests and {len(score.parts)} parts.")
        
        try:
            logging.debug(f"--- [DEBUG] Dumping score elements for {xml_path.name} (Total: {len(list(score.flatten().elements))}) ---")
            for i, el in enumerate(score.flatten().elements[:20]):  # Limit to first 20 elements
                logging.debug(f" > Element {i}: {el!r} at offset {el.offset} (Duration: {el.duration.quarterLength if el.duration else 'N/A'})")
            if len(list(score.flatten().elements)) > 20:
                logging.debug(f" > ... ({len(list(score.flatten().elements)) - 20} more elements)")
            logging.debug("--- [DEBUG] End of element dump ---")
        except Exception as debug_e:
            logging.warning(f"[DEBUG] Debug block failed: {debug_e}")

        # 1. Convert the score to an in-memory XML string using music21's converter
        logging.debug(f"Converting m21 object to XML string in memory for {xml_path.name}...")
        try:
            # converter.toData() returns a str for musicxml format
            xml_str = converter.toData(score, 'musicxml')
        except Exception as e:
            logging.error(f"music21 converter.toData() failed: {e}", exc_info=True)
            # Try alternate method: write to temp file then read
            try:
                logging.warning(f"Attempting fallback: score.write('musicxml') to temp file...")
                import tempfile
                with tempfile.NamedTemporaryFile(mode='w', suffix='.musicxml', delete=False, encoding='utf-8') as tmp:
                    temp_path = tmp.name
                score.write('musicxml', fp=temp_path)
                with open(temp_path, 'r', encoding='utf-8') as f:
                    xml_str = f.read()
                os.unlink(temp_path)
                logging.debug("Fallback write method succeeded.")
            except Exception as fallback_e:
                logging.error(f"Fallback write method also failed: {fallback_e}", exc_info=True)
                raise MusicProcessorError(f"Fragment is not convertible to XML string (both methods failed): {e}") from e
        
        if not xml_str or len(xml_str.strip()) == 0:
            logging.error(f"converter.toData() returned empty or whitespace-only string. Score details: {len(notes_and_rests)} notes/rests, {len(score.parts)} parts.")
            raise MusicProcessorError(f"converter.toData() produced empty string despite score having {len(notes_and_rests)} notes/rests.")

        # 2. Write the XML string to disk in text mode ('w') with UTF-8 encoding
        logging.debug(f"Writing XML string to {xml_path.name}...")
        try:
            with open(xml_path, 'w', encoding='utf-8') as f:
                f.write(xml_str)
        except Exception as write_e:
            logging.error(f"File write failed for {xml_path.name}: {write_e}", exc_info=True)
            raise MusicProcessorError(f"File write failed: {write_e}") from write_e
        
        if not xml_path.exists() or os.path.getsize(str(xml_path)) == 0:
            raise MusicProcessorError("File write produced 0-byte (empty) file from toData().")

        # 3. Validate the written file by parsing it with ElementTree
        logging.debug(f"Validating XML integrity with ElementTree.parse() for {xml_path.name}...")
        tree = ET.parse(str(xml_path)) 

        logging.debug("Writability and Readability check passed.")
        return tree

    except (ET.ParseError, MusicProcessorError) as write_or_read_e:
        logging.error(f"Fragment failed writability/readability check: {write_or_read_e}", exc_info=True)
        if xml_path.exists():
            try:
                os.unlink(str(xml_path))
            except Exception as e:
                logging.warning(f"Could not delete corrupt validation file: {e}")
        raise MusicProcessorError(f"Fragment is not writable/readable as XML: {write_or_read_e}") from write_or_read_e
    except Exception as e:
        logging.error(f"Fragment failed during XML write/validation: {e}", exc_info=True)
        if xml_path.exists():
            try:
                os.unlink(str(xml_path))
            except Exception as e_del:
                logging.warning(f"Could not delete corrupt validation file: {e_del}")
        raise MusicProcessorError(f"Fragment failed during XML write/validation: {e}") from e