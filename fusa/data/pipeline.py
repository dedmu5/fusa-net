import logging
import os
import json
from pathlib import Path
import concurrent.futures
import pandas as pd
import music21
import random
import math
from music21 import stream
from music21 import exceptions21
import music21.instrument as instrument
from fusa.config import AppConfig
from fusa.exceptions import MusicProcessorError
from fusa.utils.logging_config import setup_logging, get_logger
from fusa.utils.dataset_stats import DatasetStats
from .fragmentation import fragment_score_m21
from .validation import validate_score_on_load, validate_musicxml
from .worker import process_and_render_augmentation, OriginalAugmentationM21
from .augmentations import (
    PitchShiftAugmentation,
    NoteDeleteAugmentation,
    TransposeAugmentation,
    SwingAugmentation
)

# Optional wandb import
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

class Pipeline:
    def __init__(self, config: AppConfig, use_progress_bar: bool = True, use_wandb: bool = False, wandb_project: str = "fusa_dataset_generation"):
        self.config = config
        self.config.setup_directories()
        self.use_progress_bar = use_progress_bar
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        
        # Set up logging utilities
        setup_logging(
            log_file=self.config.OUTPUT_DIR / "pretrain_pipeline.log",
            log_level=os.environ.get("LOG_LEVEL", "INFO").upper()
        )
        self.logger = get_logger(__name__)
        
        # Silence noisy third-party loggers
        logging.getLogger("music21").setLevel(logging.WARNING)
        logging.getLogger("matplotlib").setLevel(logging.WARNING)
        
        # Wandb setup
        if self.use_wandb:
            if not WANDB_AVAILABLE:
                self.logger.warning("wandb requested but not installed. Install with: pip install wandb")
                self.use_wandb = False
            else:
                try:
                    wandb.init(
                        project=wandb_project,
                        name=f"pretrain-{self.config.OUTPUT_DIR.name}",
                        config={
                            "output_dir": str(self.config.OUTPUT_DIR),
                            "max_duration": self.config.MAX_DURATION_SECONDS,
                            "audio_sr": self.config.AUDIO_SAMPLE_RATE,
                            "bpm_range": self.config.DEFAULT_BPM_RANGE,
                        }
                    )
                    self.logger.info(f"✅ Wandb initialized: {wandb.run.url}")
                except Exception as e:
                    self.logger.warning(f"Failed to initialize wandb: {e}")
                    self.use_wandb = False
        
        # Statistics tracking
        self.stats = {
            "total_files": 0,
            "successful_files": 0,
            "failed_files": 0,
            "total_fragments": 0,
            "total_augmentations": 0,
            "instruments": {},
            "key_signatures": {},
            "bpm_values": [],
            "durations": [],
            "num_notes": [],
            "errors": {}
        }

    def run_for_file(self, file_path: Path, max_workers: int | None = None) -> None:
        """
        Process a single MusicXML file end-to-end: validate, parse, fragment,
        apply all configured augmentations in parallel, then save features CSV
        and a manifest JSON.
        """
        import time
        start_time = time.time()
        
        base_filename = file_path.stem
        self.logger.info(f"--- Starting processing for file: {file_path.name} ---")
        
        # Initialize file stats for wandb
        file_stats = {
            "filename": file_path.name,
            "status": "processing"
        }
        self.stats["total_files"] += 1
        
        # Validate input file
        validation_result = validate_musicxml(file_path)
        if not validation_result.is_valid:
            self.logger.error(f"Input file validation failed: {validation_result.error}")
            if validation_result.details:
                for detail in validation_result.details:
                    self.logger.error(f"  - {detail}")
            raise MusicProcessorError(f"Invalid MusicXML file: {file_path.name}")
        
        score = None
        try:
            self.logger.info(f"Parsing {file_path.name}...")
            try:
                score = music21.converter.parse(str(file_path), forceSource=True)
                score.id = base_filename
                self.logger.info(f"Successfully parsed {file_path.name}")
            except Exception as e:
                self.logger.error(f"music21 failed to parse {file_path.name}: {e}", exc_info=True)
                raise MusicProcessorError(f"music21 failed to parse {file_path.name}") from e

            validate_score_on_load(score, file_path.name)

            default_bpm_for_this_file: float
            first_tempo = score.recurse().getElementsByClass('MetronomeMark').first()
            if not first_tempo:
                random_bpm = random.randint(
                    self.config.DEFAULT_BPM_RANGE[0],
                    self.config.DEFAULT_BPM_RANGE[1]
                )
                default_bpm_for_this_file = float(random_bpm)
                self.logger.warning(f"File {file_path.name} has no tempo. Using a consistent random default: {default_bpm_for_this_file} BPM for all fragments.")
            else:
                default_bpm_for_this_file = float(first_tempo.number)
            
            file_stats["bpm"] = default_bpm_for_this_file
            self.stats["bpm_values"].append(default_bpm_for_this_file)

            default_instrument_for_this_file: instrument.Instrument | None = None
            all_instruments = list(score.recurse().getElementsByClass('Instrument'))
            if not all_instruments:
                instr_config = self.config.FALLBACK_INSTRUMENTS_WITH_PROBS
                if not instr_config:
                    self.logger.error("FALLBACK_INSTRUMENTS_WITH_PROBS is empty in config. Cannot assign default instrument.")
                else:
                    instr_objects = [item[0] for item in instr_config]
                    probs = [item[1] for item in instr_config]
                    if not math.isclose(sum(probs), 1.0, rel_tol=1e-5):
                        self.logger.error(f"Fallback instrument probabilities do not sum to 1.0 (sum={sum(probs)}). Using uniform distribution.")
                        probs = None
                    chosen_instrument = random.choices(instr_objects, weights=probs, k=1)[0]
                    default_instrument_for_this_file = chosen_instrument
                    self.logger.warning(f"File {file_path.name} has no instrument defined. Randomly assigning '{chosen_instrument.instrumentName}' as consistent default.")
            
            # Track instrument
            instrument_name = default_instrument_for_this_file.instrumentName if default_instrument_for_this_file else "Unknown"
            file_stats["instrument"] = instrument_name
            self.stats["instruments"][instrument_name] = self.stats["instruments"].get(instrument_name, 0) + 1
            
            # Track key signature
            key_sig = score.analyze('key')
            key_name = str(key_sig) if key_sig else "Unknown"
            file_stats["key_signature"] = key_name
            self.stats["key_signatures"][key_name] = self.stats["key_signatures"].get(key_name, 0) + 1
            
            # Track duration and notes
            duration = score.duration.quarterLength
            num_notes = len(score.flatten().notes)
            file_stats["duration"] = duration
            file_stats["num_notes"] = num_notes
            self.stats["durations"].append(duration)
            self.stats["num_notes"].append(num_notes)

            self.logger.info("Fragmenting score...")
            fragments_info = fragment_score_m21(
                score,
                self.config.MAX_DURATION_SECONDS,
                default_bpm_for_this_file,
                default_instrument_for_this_file
            )
            if not fragments_info:
                self.logger.warning(f"No fragments generated for {file_path.name}. Skipping file.")
                file_stats["status"] = "no_fragments"
                file_stats["error"] = "No fragments generated"
                self.stats["failed_files"] += 1
                
                if self.use_wandb:
                    wandb.log({
                        "file_status": wandb.Table(data=[[file_stats[k] for k in ["filename", "status", "error"]]], 
                                                    columns=["filename", "status", "error"])
                    })
                
                del score
                return
            
            file_stats["num_fragments"] = len(fragments_info)
            self.stats["total_fragments"] += len(fragments_info)

            tasks: list[dict] = []
            
            augmentation_configs = [
                (OriginalAugmentationM21, {}),
                (PitchShiftAugmentation, {"shift_range":[-7, -5, -3, -2, -1, 1, 2, 3, 5, 7], "num_to_shift_options":[0.05, 0.1, 2, 3]}),
                (NoteDeleteAugmentation, {"min_notes_to_remain":4, "replace_with_rest":True, "num_to_delete_options":[0.05, 0.1, 2, 3]}),
                (TransposeAugmentation, {"semitones":[-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]}),
                (TransposeAugmentation, {"semitones":[-5, -4, -3, -2, -1, 1, 2, 3, 4, 5]}),
                
                # Uses only ratio 0.75 (simple dotted rhythm).
                # (ratio, probability)
                (SwingAugmentation, {
                    "swing_ratios_with_probs": [
                        (0.75, 1.0) 
                    ]
                })
            ]

            file_stats["num_augmentations"] = len(augmentation_configs)
            total_tasks = len(fragments_info) * len(augmentation_configs)
            file_stats["total_tasks"] = total_tasks
            self.stats["total_augmentations"] += total_tasks
            
            logging.info(f"Preparing {len(fragments_info)} fragments for {len(augmentation_configs)} augmentations each...")
            for i, (unused_frag_score, start_offset, end_offset) in enumerate(fragments_info):
                fragment_index = i + 1
                for aug_idx, (aug_class, aug_params) in enumerate(augmentation_configs):
                    task_seed = random.randint(0, 2**32 - 1) 
                    tasks.append({
                        "original_file_path": file_path,
                        "start_offset": start_offset,
                        "end_offset": end_offset,
                        "aug_class": aug_class,
                        "aug_params": aug_params,
                        "base_filename": base_filename,
                        "fragment_index": fragment_index,
                        "config": self.config,
                        "default_bpm": default_bpm_for_this_file,
                        "task_seed": task_seed
                    })
                del unused_frag_score
            
            del score
            
            all_features_data = []
            manifest_data_by_fragment = {}
            num_cpus = os.cpu_count() or 1
            workers = min(max_workers, num_cpus) if max_workers else num_cpus

            logging.info(f"Starting parallel processing for {len(tasks)} tasks using {workers} workers...")
            results_json = []
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
                try:
                    from tqdm import tqdm
                    results_json = list(tqdm(
                        executor.map(process_and_render_augmentation, tasks),
                        total=len(tasks),
                        desc=f"Processing {base_filename}"
                    ))
                except ImportError:
                    results_json = list(executor.map(process_and_render_augmentation, tasks))

            logging.info("Parallel processing complete. Aggregating results...")
            
            successful_tasks = 0
            failed_tasks = 0
            error_summary = {}

            for task_data, result_json_str in zip(tasks, results_json):
                aug_class_from_task = task_data["aug_class"]
                try:
                    aug_name_from_task = aug_class_from_task(**task_data["aug_params"]).name
                except Exception:
                    aug_name_from_task = aug_class_from_task.__name__
                
                frag_idx_from_task = task_data["fragment_index"]

                if result_json_str:
                    try:
                        result_dict = json.loads(result_json_str)

                        if "error" in result_dict:
                            failed_tasks += 1
                            frag_idx = result_dict.get('fragment_index', frag_idx_from_task)
                            aug_name = result_dict.get('aug_type', aug_name_from_task)
                            error_key = f"Frag {frag_idx} - Aug '{aug_name}'"
                            error_summary[error_key] = error_summary.get(error_key, 0) + 1
                            logging.warning(f"Task failed (reported by worker): {error_key} - Error: {result_dict.get('error', 'Unknown worker error')}")

                        elif all(k in result_dict for k in ["features", "manifest_entry", "aug_type", "fragment_index"]):
                            all_features_data.append(result_dict["features"])
                            idx = result_dict["fragment_index"]
                            if idx not in manifest_data_by_fragment:
                                manifest_data_by_fragment[idx] = {"fragment_index": idx, "augmentations": {}}
                            if "augmentations" not in manifest_data_by_fragment[idx]:
                                manifest_data_by_fragment[idx]["augmentations"] = {}
                            
                            manifest_data_by_fragment[idx]["augmentations"][result_dict["aug_type"]] = result_dict["manifest_entry"]
                            successful_tasks += 1
                        else:
                            failed_tasks += 1
                            error_key = f"Frag {frag_idx_from_task} - Aug '{aug_name_from_task}' - Invalid Result Structure"
                            error_summary[error_key] = error_summary.get(error_key, 0) + 1
                            logging.error(f"Worker returned unexpected data structure for {error_key}. Raw JSON: {result_json_str}")

                    except json.JSONDecodeError as json_e:
                        failed_tasks += 1
                        error_key = f"Frag {frag_idx_from_task} - Aug '{aug_name_from_task}' - JSON Decode Error"
                        error_summary[error_key] = error_summary.get(error_key, 0) + 1
                        logging.error(f"Failed to decode JSON result for {error_key}: {json_e}. Raw result: {result_json_str}")
                    except Exception as e:
                        failed_tasks += 1
                        error_key = f"Frag {frag_idx_from_task} - Aug '{aug_name_from_task}' - Result Processing Error"
                        error_summary[error_key] = error_summary.get(error_key, 0) + 1
                        logging.error(f"Error processing result for {error_key}: {e}", exc_info=True)
                else:
                    failed_tasks += 1
                    error_key = f"Frag {frag_idx_from_task} - Aug '{aug_name_from_task}'"
                    error_summary[error_key] = error_summary.get(error_key, 0) + 1
                    logging.warning(f"Task failed (worker returned None): Fragment {frag_idx_from_task}, Augmentation '{aug_name_from_task}'")
            
            self.logger.info(f"Aggregation complete. Successful tasks: {successful_tasks}, Failed tasks: {failed_tasks}")
            
            # Update file stats
            file_stats["successful_tasks"] = successful_tasks
            file_stats["failed_tasks"] = failed_tasks
            file_stats["success_rate"] = successful_tasks / total_tasks if total_tasks > 0 else 0
            
            # Track errors
            for error_key, count in error_summary.items():
                self.stats["errors"][error_key] = self.stats["errors"].get(error_key, 0) + count
            
            if error_summary:
                self.logger.warning("Error Summary:")
                for key, count in sorted(error_summary.items()):
                    self.logger.warning(f" {key}: {count} failure(s)")

            if all_features_data:
                self.logger.info("Saving features CSV...")
                try:
                    df = pd.DataFrame(all_features_data)
                    cols = ['base_filename', 'fragment_index', 'augmentation_type', 'output_base_name']
                    other_cols = sorted([c for c in df.columns if c not in cols])
                    final_cols = [c for c in cols if c in df.columns] + [c for c in other_cols if c in df.columns]
                    df = df[final_cols]
                    output_csv_path = self.config.OUTPUT_DIR / f"{base_filename}_features.csv"
                    df.to_csv(output_csv_path, index=False, sep=';', encoding='utf-8')
                    self.logger.info(f"Features saved to {output_csv_path}")
                except Exception as e:
                    self.logger.error(f"Failed to save features CSV: {e}", exc_info=True)

                self.logger.info("Saving manifest JSON...")
                try:
                    if 'output_csv_path' in locals() and output_csv_path.exists():
                        relative_csv_path = output_csv_path.relative_to(self.config.OUTPUT_DIR)
                    else:
                        relative_csv_path = f"{base_filename}_features.csv"
                        self.logger.warning(f"CSV file path could not be confirmed, using default name in manifest: {relative_csv_path}")
                    
                    final_manifest = {
                        "source_file": str(file_path.resolve()),
                        "base_filename": base_filename,
                        "features_csv": str(relative_csv_path),
                        "fragments": sorted(manifest_data_by_fragment.values(), key=lambda x: x['fragment_index'])
                    }
                    output_manifest_path = self.config.OUTPUT_DIR / f"{base_filename}_manifest.json"
                    with open(output_manifest_path, 'w', encoding='utf-8') as f:
                        json.dump(final_manifest, f, indent=4, ensure_ascii=False)
                    self.logger.info(f"Manifest saved to {output_manifest_path}")
                except Exception as e:
                    self.logger.error(f"Failed to save manifest JSON: {e}", exc_info=True)
            else:
                self.logger.warning(f"No features were generated for {file_path.name}. No CSV or manifest saved.")
                file_stats["status"] = "no_features"

            # Finalize file stats
            processing_time = time.time() - start_time
            file_stats["processing_time"] = processing_time
            
            if file_stats.get("status") == "processing":
                file_stats["status"] = "success"
                self.stats["successful_files"] += 1
            
            # Log to wandb per file
            if self.use_wandb:
                # Log per-file metrics
                wandb.log({
                    "file/processing_time": processing_time,
                    "file/num_fragments": file_stats.get("num_fragments", 0),
                    "file/successful_tasks": successful_tasks,
                    "file/failed_tasks": failed_tasks,
                    "file/success_rate": file_stats.get("success_rate", 0),
                    "file/bpm": file_stats.get("bpm", 0),
                    "file/duration": file_stats.get("duration", 0),
                    "file/num_notes": file_stats.get("num_notes", 0),
                })
                
                # Log sample images (first fragment, first augmentation if available)
                if all_features_data and len(all_features_data) > 0:
                    first_output = all_features_data[0].get("output_base_name", "")
                    if first_output:
                        sample_png = self.config.OUTPUT_DIR / f"{first_output}.png"
                        if sample_png.exists():
                            wandb.log({"samples/rendering": wandb.Image(str(sample_png), caption=f"{base_filename} - Sample")})
            
            self.logger.info(f"--- Finished processing file: {file_path.name} in {processing_time:.2f}s ---")

        except MusicProcessorError as mpe:
            self.logger.critical(f"--- FAILED processing file {file_path.name}: {mpe} ---")
            file_stats["status"] = "failed"
            file_stats["error"] = str(mpe)
            file_stats["processing_time"] = time.time() - start_time
            self.stats["failed_files"] += 1
            
            if self.use_wandb:
                wandb.log({
                    "file/status": "failed",
                    "file/error": str(mpe),
                    "file/processing_time": file_stats["processing_time"]
                })
                
        except Exception as e:
            self.logger.critical(f"--- FATAL ERROR processing file {file_path.name}: {e} ---", exc_info=True)
            file_stats["status"] = "error"
            file_stats["error"] = str(e)
            file_stats["processing_time"] = time.time() - start_time
            self.stats["failed_files"] += 1
            
            if self.use_wandb:
                wandb.log({
                    "file/status": "error",
                    "file/error": str(e),
                    "file/processing_time": file_stats["processing_time"]
                })
            
            raise MusicProcessorError(f"Failed to process {file_path.name}") from e
        finally:
            try:
                del score
            except NameError:
                pass
    
    def log_summary_stats(self) -> None:
        """Log aggregate statistics to wandb at the end of processing."""
        if not self.use_wandb:
            return
        
        try:
            import numpy as np
            
            # Calculate aggregate metrics
            total_files = self.stats["total_files"]
            success_rate = self.stats["successful_files"] / total_files if total_files > 0 else 0
            
            # Log summary metrics
            wandb.log({
                "summary/total_files": total_files,
                "summary/successful_files": self.stats["successful_files"],
                "summary/failed_files": self.stats["failed_files"],
                "summary/success_rate": success_rate,
                "summary/total_fragments": self.stats["total_fragments"],
                "summary/total_augmentations": self.stats["total_augmentations"],
            })
            
            # Log distributions
            if self.stats["bpm_values"]:
                bpm_array = np.array(self.stats["bpm_values"])
                wandb.log({
                    "distribution/bpm_mean": np.mean(bpm_array),
                    "distribution/bpm_std": np.std(bpm_array),
                    "distribution/bpm_min": np.min(bpm_array),
                    "distribution/bpm_max": np.max(bpm_array),
                })
                
                # Histogram
                import matplotlib.pyplot as plt
                plt.figure(figsize=(10, 6))
                plt.hist(bpm_array, bins=50, edgecolor='black')
                plt.xlabel('BPM')
                plt.ylabel('Count')
                plt.title('BPM Distribution')
                plt.grid(True, alpha=0.3)
                wandb.log({"charts/bpm_distribution": wandb.Image(plt)})
                plt.close()
            
            if self.stats["durations"]:
                dur_array = np.array(self.stats["durations"])
                wandb.log({
                    "distribution/duration_mean": np.mean(dur_array),
                    "distribution/duration_std": np.std(dur_array),
                    "distribution/duration_min": np.min(dur_array),
                    "distribution/duration_max": np.max(dur_array),
                })
                
                # Histogram
                plt.figure(figsize=(10, 6))
                plt.hist(dur_array, bins=50, edgecolor='black')
                plt.xlabel('Duration (quarter lengths)')
                plt.ylabel('Count')
                plt.title('Duration Distribution')
                plt.grid(True, alpha=0.3)
                wandb.log({"charts/duration_distribution": wandb.Image(plt)})
                plt.close()
            
            if self.stats["num_notes"]:
                notes_array = np.array(self.stats["num_notes"])
                wandb.log({
                    "distribution/notes_mean": np.mean(notes_array),
                    "distribution/notes_std": np.std(notes_array),
                    "distribution/notes_min": np.min(notes_array),
                    "distribution/notes_max": np.max(notes_array),
                })
            
            # Instrument distribution
            if self.stats["instruments"]:
                instrument_data = [[k, v] for k, v in sorted(self.stats["instruments"].items(), key=lambda x: x[1], reverse=True)]
                wandb.log({
                    "tables/instrument_distribution": wandb.Table(
                        data=instrument_data,
                        columns=["Instrument", "Count"]
                    )
                })
                
                # Bar chart
                instruments, counts = zip(*instrument_data[:20])  # Top 20
                plt.figure(figsize=(12, 6))
                plt.bar(range(len(instruments)), counts)
                plt.xticks(range(len(instruments)), instruments, rotation=45, ha='right')
                plt.xlabel('Instrument')
                plt.ylabel('Count')
                plt.title('Top 20 Instruments Distribution')
                plt.tight_layout()
                wandb.log({"charts/instrument_distribution": wandb.Image(plt)})
                plt.close()
            
            # Key signature distribution
            if self.stats["key_signatures"]:
                key_data = [[k, v] for k, v in sorted(self.stats["key_signatures"].items(), key=lambda x: x[1], reverse=True)]
                wandb.log({
                    "tables/key_distribution": wandb.Table(
                        data=key_data,
                        columns=["Key", "Count"]
                    )
                })
            
            # Error summary
            if self.stats["errors"]:
                error_data = [[k, v] for k, v in sorted(self.stats["errors"].items(), key=lambda x: x[1], reverse=True)[:50]]
                wandb.log({
                    "tables/error_summary": wandb.Table(
                        data=error_data,
                        columns=["Error", "Count"]
                    )
                })
            
            self.logger.info("✅ Summary statistics logged to wandb")
            
        except Exception as e:
            self.logger.warning(f"Failed to log summary stats to wandb: {e}")
    
    def finish_wandb(self) -> None:
        """Finish wandb run and upload all pending data."""
        if self.use_wandb:
            try:
                self.log_summary_stats()
                wandb.finish()
                self.logger.info("✅ Wandb run finished")
            except Exception as e:
                self.logger.warning(f"Error finishing wandb run: {e}")