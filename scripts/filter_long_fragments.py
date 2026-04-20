#!/usr/bin/env python3
"""
Filter dataset to remove fragment groups that contain at least one audio >= threshold duration.

Usage:
    python filter_long_fragments.py <input_dir> <output_dir> --threshold 30.0 --workers 8
"""

import argparse
import json
import shutil
import csv
import sys
from pathlib import Path
from multiprocessing import Pool, cpu_count
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def get_durations_from_csv(csv_path: Path) -> dict:
    """Extract durations from features CSV file. Returns dict: output_base_name -> duration_seconds."""
    durations = {}
    try:
        # Increase csv field size limit to handle large json-like cells
        try:
            csv.field_size_limit(sys.maxsize)
        except Exception:
            pass

        with open(csv_path, 'r', encoding='utf-8', errors='replace') as f:
            reader = csv.DictReader(f, delimiter=';')
            for row in reader:
                output_name = row.get('output_base_name', '').strip()
                dur_str = (row.get('duration_seconds') or '').strip()
                dur_ql_str = (row.get('duration_ql') or '').strip()
                bpm_str = (row.get('avg_bpm') or '').strip()

                if not output_name:
                    continue

                dur = None
                # Try to parse the provided duration_seconds
                if dur_str:
                    try:
                        dur = float(dur_str)
                    except Exception:
                        dur = None

                # If parsed duration is missing or clearly invalid (very large), attempt recompute
                if dur is None or dur <= 0 or dur > 3600*4:  # >4 hours is suspicious
                    # try to recompute from duration_ql and avg_bpm
                    try:
                        dur_ql = float(dur_ql_str) if dur_ql_str else None
                        bpm = float(bpm_str) if bpm_str else None
                        if dur_ql is not None and bpm and bpm > 0.0:
                            recomputed = dur_ql * 60.0 / bpm
                            # if recomputed looks reasonable, use it
                            if 0 < recomputed < 3600*2:
                                dur = recomputed
                        elif dur_ql is not None:
                            # fallback default bpm 120
                            recomputed = dur_ql * 60.0 / 120.0
                            if 0 < recomputed < 3600*2:
                                dur = recomputed
                    except Exception:
                        dur = dur or 0.0

                # Final fallback
                if dur is None:
                    dur = 0.0

                durations[output_name] = float(dur)
    except Exception as e:
        logger.warning(f"Could not read CSV {csv_path}: {e}")
    return durations


def get_fragment_group_id(file_path: Path) -> str:
    """
    Extract the base fragment group ID from a file path.
    
    Example:
        QmfMMTHHB6rXk8FF84rYciBnHS6dhPwoSqJqrMnxYoPCPs_frag-1_original.mid
        -> QmfMMTHHB6rXk8FF84rYciBnHS6dhPwoSqJqrMnxYoPCPs
    """
    filename = file_path.stem
    # Remove fragment suffix and augmentation suffix
    # Pattern: <base_id>_frag-<N>_<augmentation>
    parts = filename.split('_frag-')
    if len(parts) >= 2:
        return parts[0]
    return filename


def analyze_fragment_group(args):
    """
    Analyze a fragment group to check if any audio exceeds threshold.
    
    Args:
        args: tuple of (base_id, json_files, threshold)
    
    Returns:
        tuple: (base_id, max_duration, exceeds_threshold)
    """
    # This function is no longer used in the hot path but kept for compatibility
    base_id, json_files, threshold = args
    max_duration = 0.0
    for json_file in json_files:
        duration = get_audio_duration_from_json(json_file)
        max_duration = max(max_duration, duration)

    exceeds = max_duration >= threshold
    return base_id, max_duration, exceeds


def copy_fragment_group(args):
    """
    Copy all files belonging to a fragment group to output directory.
    
    Args:
        args: tuple of (base_id, file_list, input_dir, output_dir)
    
    Returns:
        tuple: (base_id, success, num_files_copied)
    """
    base_id, file_list, input_dir, output_dir = args
    
    try:
        num_copied = 0
        for file_path in file_list:
            # Get relative path from input_dir
            rel_path = file_path.relative_to(input_dir)
            output_path = output_dir / rel_path
            
            # Create output directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Copy file
            shutil.copy2(file_path, output_path)
            num_copied += 1
        
        return base_id, True, num_copied
    except Exception as e:
        logger.error(f"Error copying fragment group {base_id}: {e}")
        return base_id, False, 0


def main():
    parser = argparse.ArgumentParser(
        description='Filter dataset by removing fragment groups with long audio durations'
    )
    parser.add_argument(
        'input_dir',
        type=Path,
        help='Input dataset directory'
    )
    parser.add_argument(
        'output_dir',
        type=Path,
        help='Output filtered dataset directory'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=30.0,
        help='Duration threshold in seconds (default: 30.0)'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=cpu_count(),
        help=f'Number of worker processes (default: {cpu_count()})'
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Only analyze without copying files'
    )
    
    args = parser.parse_args()
    
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return 1
    
    if output_dir.exists() and not args.dry_run:
        logger.warning(f"Output directory already exists: {output_dir}")
        response = input("Continue? (y/n): ")
        if response.lower() != 'y':
            logger.info("Aborted by user")
            return 0
    
    logger.info(f"Input directory: {input_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Duration threshold: {args.threshold}s")
    logger.info(f"Workers: {args.workers}")
    logger.info(f"Dry run: {args.dry_run}")
    
    # Step 1: Find all CSV feature files (they contain duration_seconds)
    logger.info("Scanning dataset for features CSV files...")
    csv_files = list(input_dir.rglob("*_features.csv"))
    logger.info(f"Found {len(csv_files)} CSV files")

    # Read all CSVs in parallel to extract durations
    logger.info(f"Reading durations from CSVs with {min(64, args.workers * 4)} threads...")
    all_durations = {}
    with ThreadPoolExecutor(max_workers=min(64, args.workers * 4)) as exe:
        futures = {exe.submit(get_durations_from_csv, cf): cf for cf in csv_files}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Reading CSV durations"):
            cf = futures[fut]
            try:
                csv_durations = fut.result()
                all_durations.update(csv_durations)
            except Exception as e:
                logger.warning(f"Error reading CSV {cf}: {e}")

    logger.info(f"Loaded durations for {len(all_durations)} fragments")

    # Group fragments by base_id (extract from output_base_name)
    logger.info("Grouping fragments by base ID...")
    fragment_groups = {}
    for output_name in tqdm(all_durations.keys(), desc="Grouping fragments"):
        base_id = get_fragment_group_id(Path(output_name))
        fragment_groups.setdefault(base_id, []).append(output_name)

    logger.info(f"Found {len(fragment_groups)} unique fragment groups")

    # Compute max duration per group (fast, in-memory)
    logger.info(f"Analyzing fragment groups (in-memory pass)...")
    groups_to_remove = []
    groups_to_keep = []

    # For augmentation completeness check, collect augmentation counts
    augment_counts = {}
    group_max_durations = {}

    for base_id, output_names in tqdm(list(fragment_groups.items()), desc="Computing group stats"):
        max_dur = 0.0
        aug_set = set()
        for output_name in output_names:
            d = all_durations.get(output_name, 0.0)
            max_dur = max(max_dur, d)
            # Derive augmentation suffix from output_name after '_frag-<N>_'
            if '_frag-' in output_name:
                try:
                    after = output_name.split('_frag-')[1]
                    # remove leading frag number
                    if '_' in after:
                        aug = after.split('_', 1)[1]
                    else:
                        aug = 'original'
                except Exception:
                    aug = 'original'
            else:
                aug = 'original'
            aug_set.add(aug)

        augment_counts[base_id] = len(aug_set)
        group_max_durations[base_id] = max_dur

    # Determine expected augmentations: either user-specified or the mode of observed counts
    if args.__dict__.get('expected_augmentations'):
        expected_augments = int(args.__dict__['expected_augmentations'])
    else:
        # compute mode
        from collections import Counter
        most_common = Counter(augment_counts.values()).most_common(1)
        expected_augments = most_common[0][0] if most_common else 1

    logger.info(f"Expected augmentations per group: {expected_augments}")

    # Decide which groups to remove: duration exceed OR missing augmentations
    for base_id, max_dur in group_max_durations.items():
        missing_aug = augment_counts.get(base_id, 0) != expected_augments
        exceeds = max_dur >= args.threshold
        if exceeds or missing_aug:
            groups_to_remove.append((base_id, max_dur, augment_counts.get(base_id, 0), missing_aug))
        else:
            groups_to_keep.append(base_id)
    
    # Statistics
    total_groups = len(fragment_groups)
    num_removed = len(groups_to_remove)
    num_kept = len(groups_to_keep)
    pct_removed = (num_removed / total_groups * 100) if total_groups > 0 else 0
    
    logger.info("=" * 80)
    logger.info("ANALYSIS RESULTS")
    logger.info("=" * 80)
    logger.info(f"Total fragment groups: {total_groups}")
    logger.info(f"Groups to REMOVE: {num_removed} ({pct_removed:.1f}%)")
    logger.info(f"Groups to KEEP: {num_kept} ({100-pct_removed:.1f}%)")
    
    if groups_to_remove:
        logger.info("\nTop 10 groups to be removed (by duration):")
        # groups_to_remove entries are (base_id, max_dur, aug_count, missing_flag)
        groups_to_remove.sort(key=lambda x: x[1], reverse=True)
        for i, (base_id, duration, aug_count, missing) in enumerate(groups_to_remove[:10], 1):
            reason = 'missing_augments' if missing else 'duration'
            logger.info(f"  {i}. {base_id}: {duration:.2f}s (augments={aug_count}) reason={reason}")
    
    if args.dry_run:
        logger.info("\nDry run mode - no files copied")
        return 0
    
    # Step 3: Copy files for groups to keep
    logger.info(f"\nCopying {num_kept} fragment groups to output directory...")

    # Build file lists for each group using indexed subdirectories (single-pass indexing)
    # This avoids repeated filesystem ops per group which were extremely slow.
    prefix_len = 8

    def index_folder(folder_path: Path, exts=None):
        stem_index = {}
        stems = []
        p = input_dir / folder_path
        if not p.exists():
            return stem_index, stems
        for f in p.iterdir():
            if not f.is_file():
                continue
            if exts and f.suffix.lower() not in exts:
                continue
            stem = f.stem
            stem_index.setdefault(stem, []).append(f)
            stems.append(stem)
        stems.sort()
        return stem_index, stems

    audio_stem_index, audio_stems_sorted = index_folder('audio', exts=None)
    musicxml_stem_index, musicxml_stems_sorted = index_folder('musicxml', exts=None)
    images_stem_index, images_stems_sorted = index_folder('images', exts=None)

    # map base_filename to its features CSV path (if present)
    features_index = {}
    for cf in csv_files:
        name = cf.name
        if name.endswith('_features.csv'):
            base = name[:-len('_features.csv')]
            features_index[base] = cf

    all_files_by_group = {}
    for base_id in tqdm(groups_to_keep, desc="Building copy list"):
        output_names = fragment_groups.get(base_id, [])
        collected = []

        # include the features CSV for the base (if exists)
        if base_id in features_index:
            collected.append(features_index[base_id])

        for out_name in output_names:
            # exact stem matches
            if out_name in musicxml_stem_index:
                collected.extend(musicxml_stem_index[out_name])
            if out_name in images_stem_index:
                collected.extend(images_stem_index[out_name])
            if out_name in audio_stem_index:
                collected.extend(audio_stem_index[out_name])

            # fallback: prefix-based search in audio using binary search over sorted stems
            if out_name not in audio_stem_index and audio_stems_sorted:
                import bisect
                lo = bisect.bisect_left(audio_stems_sorted, out_name)
                # collect consecutive stems that start with out_name
                i = lo
                while i < len(audio_stems_sorted) and audio_stems_sorted[i].startswith(out_name):
                    stem = audio_stems_sorted[i]
                    collected.extend(audio_stem_index.get(stem, []))
                    i += 1

        if collected:
            # deduplicate and keep stable ordering
            seen = set()
            uniq = []
            for p in collected:
                if p not in seen:
                    uniq.append(p)
                    seen.add(p)
            all_files_by_group[base_id] = uniq
    
    # Copy files in parallel
    copy_args = [
        (base_id, file_list, input_dir, output_dir)
        for base_id, file_list in all_files_by_group.items()
    ]

    total_files_copied = 0
    # Copy sequentially per group to avoid oversubscribing disk IO; use a small pool for parallelism
    copy_workers = max(1, min(8, args.workers))
    with Pool(copy_workers) as pool:
        for base_id, success, num_files in tqdm(pool.imap_unordered(copy_fragment_group, copy_args, chunksize=1), total=len(copy_args), desc="Copying files"):
            if success:
                total_files_copied += num_files
    
    logger.info("=" * 80)
    logger.info("FILTERING COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Total files copied: {total_files_copied}")
    logger.info(f"Output directory: {output_dir}")
    
    # Save removal statistics
    stats_file = output_dir / "filtering_stats.json"
    stats = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "threshold_seconds": args.threshold,
        "total_groups": total_groups,
        "groups_removed": num_removed,
        "groups_kept": num_kept,
        "percent_removed": pct_removed,
        "total_files_copied": total_files_copied,
        "removed_groups": [
            {"base_id": base_id, "max_duration_sec": max_dur, "augment_count": aug_count, "missing_augments": missing}
            for base_id, max_dur, aug_count, missing in groups_to_remove
        ]
    }
    
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"Statistics saved to: {stats_file}")
    
    return 0


if __name__ == "__main__":
    exit(main())
