import logging
import copy
import music21
from music21 import stream
from music21 import meter


def fragment_score_m21(
    score: music21.stream.Score,
    target_duration_sec: float,
    default_bpm: float,
    default_instrument: music21.instrument.Instrument | None,
) -> list[tuple[music21.stream.Score, float, float]]:
    """
    Splits a music21 Score into musically coherent fragments based on measures,
    approximating a target duration. Assumes score rhythm has been verified.
    """
    logging.info(f"Fragmenting score '{getattr(score, 'id', 'untitled')}' by measures...")

    # FIX: Use only measures from the FIRST part to avoid counting duplicates
    # In multi-part scores, recurse() returns measures from ALL parts
    if score.parts:
        # Get measures from first part only
        reference_part = score.parts[0]
        all_measures = list(reference_part.getElementsByClass('Measure'))
        logging.debug(f"Using measures from first part '{reference_part.id}' as reference ({len(all_measures)} measures)")
    else:
        # Fallback for flat scores
        all_measures = list(score.getElementsByClass('Measure'))
        logging.debug(f"Using flat score measures ({len(all_measures)} measures)")
    
    if not all_measures:
        logging.warning("Score has no measures even after verification. Cannot fragment.")
        return []

    fragments_with_numbers = []

    # Get the first tempo, or use the default if none exists.
    last_tempo_mark = score.recurse().getElementsByClass('MetronomeMark').first()
    if last_tempo_mark is None:
        last_tempo_mark = music21.tempo.MetronomeMark(number=default_bpm)
        logging.warning(
            f"No tempo found for fragmentation duration calculation, using default {default_bpm} bpm."
        )

    fragment_definitions = []
    current_fragment_measures_indices = []
    current_fragment_duration = 0.0

    for i, measure in enumerate(all_measures):
        # Find new tempo if present
        current_tempo = measure.getElementsByClass('MetronomeMark').first()
        if current_tempo:
            last_tempo_mark = current_tempo

        measure_duration_sec = last_tempo_mark.durationToSeconds(measure.duration.quarterLength)
        
        is_last_measure = i == len(all_measures) - 1
        
        # Warning: if a single measure exceeds target_duration, log it
        if measure_duration_sec > target_duration_sec:
            logging.warning(
                f"Measure {measure.number} has duration {measure_duration_sec:.2f}s, "
                f"which exceeds target_duration_sec={target_duration_sec}s. "
                f"This measure will be SKIPPED to respect the duration limit."
            )
            # Option 1: Skip this problematic measure entirely
            # If measures are already accumulated, finalize a fragment before skipping
            if len(current_fragment_measures_indices) > 0:
                start_measure_idx = current_fragment_measures_indices[0]
                end_measure_idx = current_fragment_measures_indices[-1]
                
                start_measure_obj = all_measures[start_measure_idx]
                end_measure_obj = all_measures[end_measure_idx]

                start_offset = start_measure_obj.offset
                if end_measure_idx + 1 < len(all_measures):
                    end_offset = all_measures[end_measure_idx + 1].offset
                else:
                    end_offset = score.duration.quarterLength

                fragment_definitions.append(
                    (start_offset, end_offset, start_measure_obj.number, end_measure_obj.number)
                )
                
                logging.debug(
                    f"Fragment created before skipping long measure: "
                    f"measures {start_measure_obj.number}-{end_measure_obj.number}, "
                    f"duration: {current_fragment_duration:.2f}s (target: {target_duration_sec}s)"
                )
                
                current_fragment_measures_indices = []
                current_fragment_duration = 0.0
            
            # Skip this measure
            continue

        # Check whether appending this measure would exceed the duration limit
        would_exceed = (current_fragment_duration + measure_duration_sec) > target_duration_sec
        
        if would_exceed and len(current_fragment_measures_indices) > 0:
            # Crear fragmento con lo que tenemos hasta ahora (SIN incluir la medida actual)
            start_measure_idx = current_fragment_measures_indices[0]
            end_measure_idx = current_fragment_measures_indices[-1]
            
            start_measure_obj = all_measures[start_measure_idx]
            end_measure_obj = all_measures[end_measure_idx]

            start_offset = start_measure_obj.offset
            if end_measure_idx + 1 < len(all_measures):
                end_offset = all_measures[end_measure_idx + 1].offset
            else:
                end_offset = score.duration.quarterLength

            fragment_definitions.append(
                (start_offset, end_offset, start_measure_obj.number, end_measure_obj.number)
            )
            
            # Log a warning if the fragment significantly exceeds the target
            if current_fragment_duration > target_duration_sec * 1.1:  # 10% tolerance
                logging.warning(
                    f"Fragment created: measures {start_measure_obj.number}-{end_measure_obj.number}, "
                    f"duration: {current_fragment_duration:.2f}s EXCEEDS target ({target_duration_sec}s) by "
                    f"{current_fragment_duration - target_duration_sec:.2f}s"
                )
            else:
                logging.debug(
                    f"Fragment created: measures {start_measure_obj.number}-{end_measure_obj.number}, "
                    f"duration: {current_fragment_duration:.2f}s (target: {target_duration_sec}s)"
                )
            
            # Reset to start a new fragment
            current_fragment_measures_indices = []
            current_fragment_duration = 0.0

        # Append current measure to the active fragment
        current_fragment_measures_indices.append(i)
        current_fragment_duration += measure_duration_sec
        
        # If this is the last measure and we have content, finalize the fragment
        if is_last_measure and len(current_fragment_measures_indices) > 0:
            start_measure_idx = current_fragment_measures_indices[0]
            end_measure_idx = current_fragment_measures_indices[-1]
            
            start_measure_obj = all_measures[start_measure_idx]
            end_measure_obj = all_measures[end_measure_idx]

            start_offset = start_measure_obj.offset
            end_offset = score.duration.quarterLength

            fragment_definitions.append(
                (start_offset, end_offset, start_measure_obj.number, end_measure_obj.number)
            )
            
            # Log the last fragment
            if current_fragment_duration > target_duration_sec * 1.1:
                logging.warning(
                    f"Final fragment: measures {start_measure_obj.number}-{end_measure_obj.number}, "
                    f"duration: {current_fragment_duration:.2f}s EXCEEDS target ({target_duration_sec}s) by "
                    f"{current_fragment_duration - target_duration_sec:.2f}s"
                )
            else:
                logging.debug(
                    f"Final fragment: measures {start_measure_obj.number}-{end_measure_obj.number}, "
                    f"duration: {current_fragment_duration:.2f}s (target: {target_duration_sec}s)"
                )

    logging.info(f"Calculated {len(fragment_definitions)} fragment definitions.")

    # --- Cache context from offset 0.0 of the main score ---
    score_context_cache: dict[str, music21.Music21Object | list | None] = {}
    logging.debug("Building score-level context cache from offset 0.0...")
    k = score.recurse().getElementsByClass('KeySignature').stream().getElementAtOrBefore(0.0)
    ts = score.recurse().getElementsByClass('TimeSignature').stream().getElementAtOrBefore(0.0)
    t = score.recurse().getElementsByClass('MetronomeMark').stream().getElementAtOrBefore(0.0)
    if not t:
        t = score.recurse().getElementsByClass('MetronomeMark').first()
    if not t:
        t = music21.tempo.MetronomeMark(number=default_bpm)
        logging.debug(f"No tempo at offset 0, injecting default {default_bpm} bpm into cache.")

    if not ts:
        ts_default = music21.meter.TimeSignature('4/4')
        logging.warning("No TimeSignature found at offset 0.0. Injecting default 4/4 for fragments.")
        score_context_cache['time_sig'] = copy.deepcopy(ts_default)
    else:
        score_context_cache['time_sig'] = copy.deepcopy(ts) if ts else None
    score_context_cache['key'] = copy.deepcopy(k) if k else None
    score_context_cache['tempo'] = copy.deepcopy(t)

    part_context_cache: dict[str, dict] = {}
    logging.debug("Building part-level context cache from offset 0.0...")
    for i, original_part in enumerate(score.parts):
        part_id = original_part.id if original_part.id else f"part_{i}"
        original_part.id = part_id
        part_context_cache[part_id] = {}

        instr_stream = original_part.recurse().getElementsByClass('Instrument').stream()
        instr = instr_stream.getElementAtOrBefore(0.0)
        if instr is None and default_instrument is not None:
            logging.debug(f"Part {part_id} has no instrument. Caching default: {default_instrument.instrumentName}")
            instr = default_instrument
        part_context_cache[part_id]['instrument'] = copy.deepcopy(instr) if instr else None

        clef_stream = original_part.recurse().getElementsByClass('Clef').stream()
        clef = clef_stream.getElementAtOrBefore(0.0)
        if isinstance(clef, music21.base.Music21Object):
            part_context_cache[part_id]['clef'] = copy.deepcopy(clef)
        else:
            part_context_cache[part_id]['clef'] = None
        logging.debug(f"Cached context for {part_id}: Instr={instr}, Clef={clef}")
    
    part_id_order = list(part_context_cache.keys())


    for frag_idx, (start_offset, end_offset, start_num, end_num) in enumerate(fragment_definitions):
        try:
            # Extract fragment
            extracted_stream_iterator = score.getElementsByOffset(
                start_offset,
                end_offset,
                includeEndBoundary=False,
                mustBeginInSpan=True,
                mustFinishInSpan=False
            )
            
            # Use standard Python copy.deepcopy()
            new_fragment_score = copy.deepcopy(extracted_stream_iterator.stream())

            if not new_fragment_score.flatten().notesAndRests:
                logging.warning(f"Fragment starting at measure {start_num} has no notes/rests, skipping.")
                continue

            new_fragment_score.id = f"{getattr(score, 'id', 'score')}_frag_{frag_idx+1}"
            
            # Shift all elements to start at offset 0.0
            new_fragment_score.offset = 0.0
            for el in new_fragment_score.recurse():
                el.offset -= start_offset

            if not new_fragment_score.getElementsByClass('Measure'):
                new_fragment_score.makeMeasures(inPlace=True)
            
            # Ensure Part structure
            if not new_fragment_score.parts:
                logging.debug(f"Frag {frag_idx+1} has no Parts, wrapping...")
                new_part = music21.stream.Part()
                elements_to_move = list(new_fragment_score.elements)
                for el in elements_to_move:
                    new_fragment_score.remove(el)
                    new_part.insert(el.offset, el)
                new_fragment_score.insert(0, new_part)

            # Use efficient, direct queries to check for context at offset 0.0
            # Check for KeySignature
            if not new_fragment_score.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['KeySignature']):
                if score_context_cache['key']:
                    new_fragment_score.insert(0, copy.deepcopy(score_context_cache['key']))

            # Check for TimeSignature
            if not new_fragment_score.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['TimeSignature']):
                if score_context_cache['time_sig']:
                    new_fragment_score.insert(0, copy.deepcopy(score_context_cache['time_sig']))

            # Check for MetronomeMark
            if not new_fragment_score.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['MetronomeMark']):
                if score_context_cache['tempo']:
                    new_fragment_score.insert(0, copy.deepcopy(score_context_cache['tempo']))
            
            # Inject Part-level context (Clef, Instrument)
            if len(new_fragment_score.parts) != len(part_id_order):
                logging.warning(f"Fragment {frag_idx+1} has {len(new_fragment_score.parts)} parts, "
                              f"but original had {len(part_id_order)}. This can happen with getElementsByOffset. "
                              f"Will map context for available parts only.")
                # Map only the parts that exist, by position
                num_parts_to_map = min(len(new_fragment_score.parts), len(part_id_order))
                for i in range(num_parts_to_map):
                    part = new_fragment_score.parts[i]
                    original_part_id = part_id_order[i]
                    part.id = original_part_id
                    context_data = part_context_cache[original_part_id]
                    
                    if not part.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['Instrument']):
                        cached_instr = context_data.get('instrument')
                        if cached_instr:
                            part.insert(0, copy.deepcopy(cached_instr))
                    
                    if not part.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['Clef']):
                        cached_clef = context_data.get('clef')
                        if cached_clef:
                            part.insert(0, copy.deepcopy(cached_clef))
            else:
                for i, part in enumerate(new_fragment_score.parts):
                    original_part_id = part_id_order[i]
                    part.id = original_part_id
                    context_data = part_context_cache[original_part_id]
                    
                    if not part.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['Instrument']):
                        cached_instr = context_data.get('instrument')
                        if cached_instr:
                            part.insert(0, copy.deepcopy(cached_instr))
                    
                    if not part.getElementsByOffset(0.0, 0.0, includeEndBoundary=True, classList=['Clef']):
                        cached_clef = context_data.get('clef')
                        if cached_clef:
                            part.insert(0, copy.deepcopy(cached_clef))

            # CRITICAL FIX: Run makeRests() to fill any rhythmic gaps after context injection
            # This prevents "Rhythm Error" in Phase 1 validation
            try:
                # Count notes BEFORE makeRests
                notes_before = len(list(new_fragment_score.flatten().notesAndRests))
                logging.debug(f"Running makeRests() on fragment {frag_idx+1} after context injection... ({notes_before} notes/rests before)")
                
                for part in new_fragment_score.parts:
                    part.makeRests(inPlace=True, fillGaps=True)
                
                # Verify makeRests didn't delete notes
                notes_after = len(list(new_fragment_score.flatten().notesAndRests))
                if notes_after == 0 and notes_before > 0:
                    logging.error(f"makeRests() CORRUPTED fragment {frag_idx+1}! Notes before: {notes_before}, after: {notes_after}. SKIPPING fragment.")
                    continue  # Skip this corrupted fragment
                
                logging.debug(f"makeRests() completed for fragment {frag_idx+1}. Notes/rests: {notes_after}")
            except Exception as rest_e:
                logging.warning(f"makeRests() failed for fragment {frag_idx+1}: {rest_e}. May cause rhythm errors.")

            # CRITICAL VALIDATION: Verify fragment duration doesn't exceed target
            # Calculate actual fragment duration after extraction
            fragment_tempo = new_fragment_score.recurse().getElementsByClass('MetronomeMark').first()
            if not fragment_tempo:
                fragment_tempo = music21.tempo.MetronomeMark(number=default_bpm)
            
            actual_duration_qn = new_fragment_score.duration.quarterLength
            actual_duration_sec = fragment_tempo.durationToSeconds(actual_duration_qn)
            
            # Add a small tolerance (5%) for rounding errors
            tolerance = target_duration_sec * 0.05
            if actual_duration_sec > (target_duration_sec + tolerance):
                logging.error(
                    f"Fragment {frag_idx+1} EXCEEDS duration limit after extraction! "
                    f"Actual: {actual_duration_sec:.2f}s, Target: {target_duration_sec:.2f}s, "
                    f"Excess: {actual_duration_sec - target_duration_sec:.2f}s. "
                    f"SKIPPING this fragment to enforce duration limit."
                )
                continue  # Skip fragments that exceed the duration limit
            elif actual_duration_sec > target_duration_sec:
                logging.warning(
                    f"Fragment {frag_idx+1} slightly exceeds target (within tolerance): "
                    f"{actual_duration_sec:.2f}s vs {target_duration_sec:.2f}s"
                )
            else:
                logging.debug(
                    f"Fragment {frag_idx+1} duration OK: {actual_duration_sec:.2f}s "
                    f"(target: {target_duration_sec:.2f}s)"
                )

            fragments_with_numbers.append((new_fragment_score, start_offset, end_offset))

        except Exception as e:
            logging.error(f"Error extracting measures {start_num}-{end_num} using .getElementsByOffset: {e}", exc_info=True)

    logging.info(f"Fragmented into {len(fragments_with_numbers)} parts using m21.getElementsByOffset.")
    return fragments_with_numbers