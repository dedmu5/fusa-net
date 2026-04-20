import logging
import json
import music21
import numpy as np
from fractions import Fraction
from music21 import stream
from music21 import analysis

def make_serializable(obj):
    """Recursively converts an object to a JSON-serializable form."""
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.float32, np.float64, Fraction)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [make_serializable(item) for item in obj]
    return obj

def _get_standardized_instrument_name(instr: music21.instrument.Instrument) -> str | None:
    """Returns a standardized instrument name. Prioritizes class, then sound, then name."""
    if isinstance(instr, music21.instrument.Piano): return 'Piano'
    if isinstance(instr, music21.instrument.Vocalist): return 'Voice'
    if isinstance(instr, music21.instrument.Guitar): return 'Guitar'
    if isinstance(instr, music21.instrument.Violin): return 'Violin'
    
    sound = instr.instrumentSound
    if sound:
        sound_lower = sound.lower()
        if 'piano' in sound_lower: return 'Piano'
        if 'voice' in sound_lower or 'vocal' in sound_lower: return 'Voice'
        if 'guitar' in sound_lower: return 'Guitar'
        if 'violin' in sound_lower: return 'Violin'

    name = instr.instrumentName
    if name:
        name_lower = name.lower()
        if 'piano' in name_lower: return 'Piano'
        if ('voice' in name_lower or 'vocal' in name_lower or 
            'mujeres' in name_lower or 'soprano' in name_lower or 
            'alto' in name_lower or 'tenor' in name_lower or 
            'bass' in name_lower or 'baritone' in name_lower):
            return 'Voice'
        if 'guitar' in name_lower: return 'Guitar'
        if 'violin' in name_lower: return 'Violin'
        if name: return name

    if sound:
        return sound.split('.')[0].capitalize()
    return None


def extract_features_m21(
    m21_score_obj: music21.stream.Score,
    base_filename: str,
    fragment_index: int,
    aug_details: dict,
    aug_type: str,
    default_bpm: float,
    is_instrument_name_visible: bool
) -> dict:
    """Extracts features directly from a music21 Score object."""
    
    logging.debug(f"Extracting features for {base_filename}_frag-{fragment_index}_{aug_type}")
    
    parts_stream = m21_score_obj.parts.stream()
    notes_in_parts = list(parts_stream.recurse().notes)
    rests_in_parts = list(parts_stream.recurse().getElementsByClass('Rest'))
    num_notes = len(notes_in_parts)
    num_rests = len(rests_in_parts)
    notes_and_rests_list = notes_in_parts + rests_in_parts
    
    all_pitches_objects = []
    for el in notes_in_parts:
        if el.isNote:
            all_pitches_objects.append(el.pitch)
        elif el.isChord:
            all_pitches_objects.extend(el.pitches)
            
    flat_score_for_metadata = m21_score_obj.flatten()

    duration_ql = m21_score_obj.duration.quarterLength
    if duration_ql is None:
        logging.warning(f"Score {base_filename} frag {fragment_index} (aug: {aug_type}) has None duration.q_l. Defaulting to 0.0")
        duration_ql = 0.0

    duration_seconds = flat_score_for_metadata.seconds
    if duration_seconds is None:
        logging.warning(f"Score {base_filename} frag {fragment_index} (aug: {aug_type}) has None duration.seconds (missing tempo?). Defaulting to 0.0")
        duration_seconds = 0.0
    
    duration_seconds_safe = max(duration_seconds, 0.01)

    pitches_midi = [p.midi for p in all_pitches_objects] if all_pitches_objects else []
    pitch_min = min(pitches_midi) if pitches_midi else 0
    pitch_max = max(pitches_midi) if pitches_midi else 0
    pitch_mean = round(np.mean(pitches_midi), 2) if pitches_midi else 0.0
    pitch_range = pitch_max - pitch_min if pitches_midi else 0
    
    tempo_marks = list(flat_score_for_metadata.getElementsByClass('MetronomeMark'))
    if not tempo_marks:
        logging.debug(f"No tempo marks found for features, using default {default_bpm} bpm")
        tempos_qpm = [default_bpm]
    else:
        tempos_qpm = [tm.number for tm in tempo_marks if tm.number is not None]
        if not tempos_qpm:
            logging.debug(f"No valid tempo numbers found, using default {default_bpm} bpm")
            tempos_qpm = [default_bpm]
            
    avg_bpm = round(np.mean(tempos_qpm), 2)
    
    note_density = num_notes / duration_seconds_safe
    
    durations_ql = [nr.duration.quarterLength for nr in notes_and_rests_list]
    safe_durations_ql = [float(d) if isinstance(d, Fraction) else d for d in durations_ql]
    rhythmic_complexity = len(set(safe_durations_ql)) if safe_durations_ql else 0

    total_melodic_interval, num_intervals = 0, 0
    for part in m21_score_obj.parts:
        part_notes_and_chords = sorted(
            list(part.recurse().getElementsByClass(['Note', 'Chord'])),
            key=lambda x: x.offset
        )
        if len(part_notes_and_chords) > 1:
            last_pitch = None
            for i in range(len(part_notes_and_chords)):
                current_element = part_notes_and_chords[i]
                current_pitch = None
                
                if current_element.isNote:
                    current_pitch = current_element.pitch
                elif current_element.isChord:
                    current_pitch = current_element.root()
                
                if current_pitch is not None and last_pitch is not None:
                    if current_element.offset > part_notes_and_chords[i - 1].offset:
                        try:
                            mel_interval = music21.interval.Interval(last_pitch, current_pitch)
                            total_melodic_interval += abs(mel_interval.semitones)
                            num_intervals += 1
                        except Exception as e:
                            logging.debug(f"Could not calculate melodic interval: {e}")

                if current_pitch is not None:
                    last_pitch = current_pitch

    avg_melodic_interval = (total_melodic_interval / num_intervals) if num_intervals > 0 else 0.0

    max_polyphony = 0
    if num_notes > 0:
        max_polyphony = 1
    chords_in_parts = list(parts_stream.recurse().getElementsByClass('Chord'))
    if chords_in_parts:
        try:
            max_chord_size = max(len(c.pitches) for c in chords_in_parts)
            max_polyphony = max(1, max_chord_size)
        except Exception as e:
            logging.warning(f"Could not calculate max chord size: {e}. Defaulting to 1.")
            max_polyphony = 1

    diatonicity_score = 0.0
    if all_pitches_objects:
        try:
            key = m21_score_obj.analyze('key')
            key_scale = key.getScale()
            scale_pitches = set(p.name for p in key_scale.getPitches())
            diatonic_count = 0
            for p in all_pitches_objects:
                if p.name in scale_pitches:
                    diatonic_count += 1
            diatonicity_score = round(diatonic_count / len(all_pitches_objects), 4)
        except Exception as e:
            logging.warning(f"Could not calculate diatonicity: {e}")
            diatonicity_score = 0.0
            
    instrument_name_written = is_instrument_name_visible
    instruments_found = set()
    all_instrument_objects = list(flat_score_for_metadata.getElementsByClass('Instrument'))
    for instr in all_instrument_objects:
        standard_name = _get_standardized_instrument_name(instr)
        if standard_name:
            instruments_found.add(standard_name)
    
    if 'Voice' in instruments_found:
        names_to_remove = {'Mujeres', 'Soprano', 'Alto', 'Tenor', 'Bass', 'Vocal'}
        instruments_found.difference_update(names_to_remove)
        
    instruments = list(instruments_found) if instruments_found else None
    
    midi_programs = list(set([
        instr.midiProgram for instr in all_instrument_objects
        if hasattr(instr, 'midiProgram') and instr.midiProgram is not None
    ]))
    
    key_signatures_sharps = list(set([
        ks.sharps for ks in flat_score_for_metadata.getElementsByClass('KeySignature')
    ]))
    
    time_signatures = list(set([
        ts.ratioString for ts in flat_score_for_metadata.getElementsByClass('TimeSignature')
    ]))
    
    num_barlines = 0
    if m21_score_obj.parts:
        try:
            num_barlines = len(list(m21_score_obj.parts[0].getElementsByClass('Measure')))
        except Exception:
            logging.warning("Could not count measures in part 0.")
            num_barlines = 0
            
    num_annotations = len(parts_stream.recurse().getElementsByClass(['Expression', 'Articulation', 'Dynamic']))

    cleaned_aug_details = {k: v for k, v in aug_details.items() if not k.startswith('_')}
    serializable_details = make_serializable(cleaned_aug_details)

    features = {
        "source_file": base_filename + ".xml",
        "base_filename": base_filename,
        "fragment_index": fragment_index,
        "augmentation_type": aug_type,
        
        "num_notes": num_notes,
        "num_rests": num_rests,
        "duration_ql": round(float(duration_ql), 4),
        "duration_seconds": round(float(duration_seconds), 4),
        
        "instruments": instruments,
        "instrument_name_written": instrument_name_written,
        "midi_programs": midi_programs,
        
        "avg_bpm": avg_bpm,
        "key_signature_sharps": key_signatures_sharps if key_signatures_sharps else None,
        "time_signatures": time_signatures if time_signatures else None,
        
        "diatonicity": diatonicity_score,
        "pitch_min": pitch_min,
        "pitch_max": pitch_max,
        "pitch_mean": pitch_mean,
        "pitch_range_semitones": pitch_range,
        
        "note_density_per_sec": round(note_density, 4),
        "rhythmic_complexity_unique_durations": rhythmic_complexity,
        "avg_melodic_interval_semitones": round(avg_melodic_interval, 4),
        "max_polyphony": max_polyphony,
        
        "num_barlines": num_barlines,
        "num_annotations": num_annotations,
        
        "augmentation_details": json.dumps(serializable_details, allow_nan=False),
    }
    
    return features