#!/usr/bin/env python3
"""
Batch processing script for the PDMX-FUSA dataset.

Reads paths from a CSV file and processes each MusicXML file
using the FUSA data pipeline.
"""

import argparse
import sys
import csv
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp

from fusa.config import AppConfig
from fusa.utils.logging_config import setup_logging, get_logger
from fusa.utils.validators import validate_musicxml
from fusa.data import Pipeline


def parse_args():
    """Parse command-line arguments for batch processing."""
    parser = argparse.ArgumentParser(
        description="Batch process MusicXML files from CSV using the FUSA data pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all files from CSV
  python batch_pretrain.py dataset_scan/full_dataset_stats.csv
  
  # Process only first 100 files
  python batch_pretrain.py dataset_scan/full_dataset_stats.csv -n 100
  
  # Use 8 workers per file
  python batch_pretrain.py dataset_scan/full_dataset_stats.csv -w 8
  
  # Skip files that already have output
  python batch_pretrain.py dataset_scan/full_dataset_stats.csv --skip-existing
"""
    )
    
    parser.add_argument(
        "csv_file",
        type=Path,
        help="Path to the CSV file containing MusicXML file paths"
    )
    
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Output directory (default: from config)"
    )
    
    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=None,
        help="Number of workers per file (default: all cores)"
    )
    
    parser.add_argument(
        "-n", "--num-files",
        type=int,
        default=None,
        help="Maximum number of files to process (default: all)"
    )
    
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip files that already have output manifest"
    )
    
    parser.add_argument(
        "--start-from",
        type=int,
        default=0,
        help="Start processing from file index N (default: 0)"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bars"
    )
    
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue processing even if individual files fail"
    )
    
    return parser.parse_args()


def read_csv_paths(csv_file: Path, max_files: int = None, start_from: int = 0):
    """Read MusicXML file paths from a semicolon-delimited CSV file."""
    paths = []
    
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';')
        for i, row in enumerate(reader):
            if i < start_from:
                continue
            
            file_path = Path(row['path'])
            paths.append(file_path)
            
            if max_files and len(paths) >= max_files:
                break
    
    return paths


def process_file(file_path: Path, pipeline: Pipeline, logger, skip_existing: bool, output_dir: Path):
    """Process a single file."""
    base_name = file_path.stem
    manifest_path = output_dir / f"{base_name}_manifest.json"
    
    # Check if already processed
    if skip_existing and manifest_path.exists():
        logger.info(f"[SKIP] Skipping {file_path.name} (already processed)")
        return True, "skipped"

    # Validate file exists
    if not file_path.exists():
        logger.warning(f"[NOT FOUND] File not found: {file_path}")
        return False, "not_found"

    # Process
    try:
        pipeline.run_for_file(file_path, max_workers=None)
        logger.info(f"[OK] Successfully processed {file_path.name}")
        return True, "success"
    except Exception as e:
        logger.error(f"[FAIL] Failed to process {file_path.name}: {e}")
        return False, str(e)


def main():
    """Main entry point for batch processing."""
    args = parse_args()
    
    # Setup logging
    setup_logging(console_level=args.log_level)
    logger = get_logger(__name__)
    
    logger.info("=" * 70)
    logger.info("FUSA Batch Pretrain Dataset Processing")
    logger.info("=" * 70)
    
    # Validate CSV file
    if not args.csv_file.exists():
        logger.error(f"CSV file not found: {args.csv_file}")
        return 1
    
    # Load configuration
    try:
        config = AppConfig.from_env()
        
        if args.output:
            config.OUTPUT_DIR = args.output
            config.setup_directories()
        
        errors = config.validate()
        if errors:
            logger.error("Configuration validation failed:")
            for error in errors:
                logger.error(f"  - {error}")
            return 1
    except Exception as e:
        logger.error(f"Configuration error: {e}")
        return 1
    
    # Read file paths from CSV
    logger.info(f"Reading file paths from {args.csv_file}...")
    try:
        file_paths = read_csv_paths(
            args.csv_file,
            max_files=args.num_files,
            start_from=args.start_from
        )
    except Exception as e:
        logger.error(f"Failed to read CSV: {e}")
        return 1
    
    logger.info(f"Found {len(file_paths)} files to process")
    logger.info(f"Output directory: {config.OUTPUT_DIR}")
    logger.info(f"Workers per file: {args.workers or 'all cores'}")
    logger.info(f"Skip existing: {args.skip_existing}")
    logger.info("")
    
    # Create pipeline
    pipeline = Pipeline(config, use_progress_bar=not args.no_progress)
    
    # Process files
    stats = {
        "success": 0,
        "failed": 0,
        "skipped": 0,
        "not_found": 0
    }
    
    failed_files = []
    
    # Use tqdm for overall progress
    pbar = tqdm(file_paths, desc="Processing files", disable=args.no_progress)
    
    for file_path in pbar:
        pbar.set_description(f"Processing {file_path.name[:30]}...")
        
        success, reason = process_file(
            file_path,
            pipeline,
            logger,
            args.skip_existing,
            config.OUTPUT_DIR
        )
        
        if success:
            if reason == "skipped":
                stats["skipped"] += 1
            else:
                stats["success"] += 1
        else:
            if reason == "not_found":
                stats["not_found"] += 1
            else:
                stats["failed"] += 1
                failed_files.append((file_path, reason))
            
            if not args.continue_on_error:
                logger.error("Stopping due to error (use --continue-on-error to continue)")
                break
        
        # Update progress bar postfix
        pbar.set_postfix({
            "ok": stats["success"],
            "skip": stats["skipped"],
            "fail": stats["failed"],
            "missing": stats["not_found"]
        })
    
    # Summary
    logger.info("")
    logger.info("=" * 70)
    logger.info("PROCESSING COMPLETE")
    logger.info("=" * 70)
    logger.info(f"[OK]      Successful: {stats['success']}")
    logger.info(f"[SKIP]    Skipped:    {stats['skipped']}")
    logger.info(f"[FAIL]    Failed:     {stats['failed']}")
    logger.info(f"[MISSING] Not found:  {stats['not_found']}")
    logger.info(f"          Total:      {len(file_paths)}")
    
    if failed_files:
        logger.warning("")
        logger.warning("Failed files:")
        for file_path, reason in failed_files[:10]:  # Show first 10
            logger.warning(f"  {file_path.name}: {reason}")
        if len(failed_files) > 10:
            logger.warning(f"  ... and {len(failed_files) - 10} more")
    
    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
