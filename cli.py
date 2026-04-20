#!/usr/bin/env python3
"""
Improved command-line interface for FUSA pipeline.
Provides comprehensive options, validation, and interactive mode.
"""

import sys
import argparse
import logging
from pathlib import Path
from typing import Optional, List

from fusa.config import AppConfig
from fusa.data import Pipeline
from fusa.utils import (
    setup_logging,
    validate_musicxml_path,
    check_disk_space,
    analyze_dataset,
    generate_quality_report,
    ValidationError
)


def setup_argument_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description="FUSA - Music Information Retrieval Dataset Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process a single file
  %(prog)s process input.mxl
  
  # Process with custom output directory
  %(prog)s process input.mxl --output-dir ./my_dataset
  
  # Process multiple files
  %(prog)s process file1.mxl file2.mxl file3.mxl
  
  # Analyze existing dataset
  %(prog)s analyze ./augmented_dataset_output
  
  # Generate quality report
  %(prog)s report ./augmented_dataset_output --output report.json
  
  # Validate MusicXML file
  %(prog)s validate input.mxl

Environment Variables:
  FUSA_OUTPUT_DIR         Output directory path
  FUSA_BPM_MIN           Minimum BPM (default: 90)
  FUSA_BPM_MAX           Maximum BPM (default: 150)
  FUSA_MAX_DURATION      Max fragment duration in seconds (default: 50.0)
  FUSA_AUDIO_SAMPLE_RATE Audio sample rate (default: 24000)
  LOG_LEVEL              Logging level (DEBUG, INFO, WARNING, ERROR)
        """
    )
    
    # Global options
    parser.add_argument(
        '--log-level',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        default=None,
        help='Set logging level (default: INFO, or use LOG_LEVEL env var)'
    )
    
    parser.add_argument(
        '--log-file',
        type=Path,
        help='Write logs to file (in addition to console)'
    )
    
    parser.add_argument(
        '--no-color',
        action='store_true',
        help='Disable colored output'
    )
    
    # Subcommands
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Process command
    process_parser = subparsers.add_parser(
        'process',
        help='Process MusicXML files to generate dataset'
    )
    process_parser.add_argument(
        'input_files',
        type=Path,
        nargs='+',
        help='MusicXML files to process (.xml, .mxl, .musicxml)'
    )
    process_parser.add_argument(
        '--output-dir',
        type=Path,
        help='Output directory (default: augmented_dataset_output)'
    )
    process_parser.add_argument(
        '--workers',
        type=int,
        default=None,
        help='Number of parallel workers (default: CPU count)'
    )
    process_parser.add_argument(
        '--validate-first',
        action='store_true',
        help='Validate all input files before processing'
    )
    process_parser.add_argument(
        '--skip-errors',
        action='store_true',
        help='Continue processing even if some files fail'
    )
    process_parser.add_argument(
        '--check-space',
        type=float,
        default=1.0,
        help='Required free disk space in GB (default: 1.0)'
    )
    
    # Validate command
    validate_parser = subparsers.add_parser(
        'validate',
        help='Validate MusicXML files without processing'
    )
    validate_parser.add_argument(
        'input_files',
        type=Path,
        nargs='+',
        help='MusicXML files to validate'
    )
    validate_parser.add_argument(
        '--detailed',
        action='store_true',
        help='Show detailed validation results'
    )
    
    # Analyze command
    analyze_parser = subparsers.add_parser(
        'analyze',
        help='Analyze an existing dataset and show statistics'
    )
    analyze_parser.add_argument(
        'dataset_dir',
        type=Path,
        help='Dataset directory to analyze'
    )
    analyze_parser.add_argument(
        '--output',
        type=Path,
        help='Save statistics to JSON file'
    )
    
    # Report command
    report_parser = subparsers.add_parser(
        'report',
        help='Generate quality report for dataset'
    )
    report_parser.add_argument(
        'dataset_dir',
        type=Path,
        help='Dataset directory to report on'
    )
    report_parser.add_argument(
        '--output',
        type=Path,
        default='quality_report.json',
        help='Output file for report (default: quality_report.json)'
    )
    
    # Config command
    config_parser = subparsers.add_parser(
        'config',
        help='Show current configuration'
    )
    config_parser.add_argument(
        '--validate',
        action='store_true',
        help='Validate configuration'
    )
    
    return parser


def validate_files(input_files: List[Path], detailed: bool = False) -> bool:
    """
    Validate input MusicXML files.
    
    Returns:
        True if all files valid, False otherwise
    """
    logger = logging.getLogger(__name__)
    all_valid = True
    
    for file_path in input_files:
        logger.info(f"Validating: {file_path.name}")
        
        try:
            result = validate_musicxml_path(file_path, check_wellformed=True)
            
            if result.is_valid:
                logger.info(f"  ✓ Valid")
            else:
                logger.error(f"  ✗ Invalid")
                all_valid = False
            
            if detailed or not result.is_valid:
                print(result.summary())
                print()
            
        except Exception as e:
            logger.error(f"  ✗ Validation error: {e}")
            all_valid = False
    
    return all_valid


def process_files(
    input_files: List[Path],
    output_dir: Optional[Path] = None,
    workers: Optional[int] = None,
    validate_first: bool = False,
    skip_errors: bool = False,
    check_space: float = 1.0
) -> bool:
    """
    Process MusicXML files through the pipeline.
    
    Returns:
        True if successful, False otherwise
    """
    logger = logging.getLogger(__name__)
    
    # Validate files first if requested
    if validate_first:
        logger.info("Pre-validating input files...")
        if not validate_files(input_files, detailed=False):
            if not skip_errors:
                logger.error("Validation failed. Use --skip-errors to process anyway.")
                return False
            logger.warning("Some files failed validation, but continuing due to --skip-errors")
    
    # Create config
    config = AppConfig.from_env()
    if output_dir:
        # Need to recreate with custom output dir
        config = AppConfig(
            OUTPUT_DIR=output_dir,
            DEFAULT_BPM_RANGE=config.DEFAULT_BPM_RANGE,
            MAX_DURATION_SECONDS=config.MAX_DURATION_SECONDS
        )
    
    # Validate configuration
    config_errors = config.validate()
    if config_errors:
        logger.error("Configuration validation failed:")
        for error in config_errors:
            logger.error(f"  - {error}")
        return False
    
    # Check disk space
    if not check_disk_space(config.OUTPUT_DIR.parent, check_space):
        logger.error(f"Insufficient disk space (need {check_space} GB)")
        return False
    
    # Print config summary
    config.print_summary()
    
    # Create pipeline
    pipeline = Pipeline(config)
    
    # Process each file
    success_count = 0
    fail_count = 0
    
    for file_path in input_files:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing: {file_path.name}")
        logger.info(f"{'='*60}")
        
        try:
            pipeline.run_for_file(file_path, max_workers=workers)
            success_count += 1
            logger.info(f"✓ Successfully processed: {file_path.name}")
            
        except Exception as e:
            fail_count += 1
            logger.error(f"✗ Failed to process {file_path.name}: {e}")
            
            if not skip_errors:
                logger.error("Stopping due to error. Use --skip-errors to continue.")
                return False
    
    # Summary
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing Complete:")
    logger.info(f"  Success: {success_count}/{len(input_files)}")
    logger.info(f"  Failed: {fail_count}/{len(input_files)}")
    logger.info(f"  Output: {config.OUTPUT_DIR}")
    logger.info(f"{'='*60}")
    
    return fail_count == 0


def analyze_command(dataset_dir: Path, output_file: Optional[Path] = None) -> bool:
    """Analyze dataset and show statistics."""
    logger = logging.getLogger(__name__)
    
    try:
        stats = analyze_dataset(dataset_dir)
        stats.print_summary()
        
        if output_file:
            stats.to_json(output_file)
            logger.info(f"Statistics saved to: {output_file}")
        
        return True
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        return False


def report_command(dataset_dir: Path, output_file: Path) -> bool:
    """Generate quality report."""
    logger = logging.getLogger(__name__)
    
    try:
        report = generate_quality_report(dataset_dir, output_file)
        
        logger.info(f"\nQuality Report:")
        
        if report['issues']:
            logger.warning(f"Issues found ({len(report['issues'])}):")
            for issue in report['issues']:
                logger.warning(f"  - {issue}")
        
        if report['warnings']:
            logger.warning(f"\nWarnings ({len(report['warnings'])}):")
            for warning in report['warnings']:
                logger.warning(f"  - {warning}")
        
        if report['recommendations']:
            logger.info(f"\nRecommendations ({len(report['recommendations'])}):")
            for rec in report['recommendations']:
                logger.info(f"  - {rec}")
        
        logger.info(f"\nFull report saved to: {output_file}")
        return True
        
    except Exception as e:
        logger.error(f"Report generation failed: {e}")
        return False


def config_command(validate: bool = False) -> bool:
    """Show configuration."""
    logger = logging.getLogger(__name__)
    
    try:
        config = AppConfig.from_env()
        config.print_summary()
        
        if validate:
            errors = config.validate()
            if errors:
                logger.error("\nConfiguration errors:")
                for error in errors:
                    logger.error(f"  - {error}")
                return False
            else:
                logger.info("\n✓ Configuration is valid")
        
        return True
        
    except Exception as e:
        logger.error(f"Configuration check failed: {e}")
        return False


def main():
    """Main entry point."""
    parser = setup_argument_parser()
    args = parser.parse_args()
    
    # Setup logging
    log_level = args.log_level if hasattr(args, 'log_level') else None
    log_file = args.log_file if hasattr(args, 'log_file') else None
    use_colors = not args.no_color if hasattr(args, 'no_color') else True
    
    setup_logging(
        log_level=log_level,
        log_file=log_file,
        use_colors=use_colors
    )
    
    logger = logging.getLogger(__name__)
    
    # Handle commands
    if not args.command:
        parser.print_help()
        return 1
    
    try:
        if args.command == 'process':
            success = process_files(
                args.input_files,
                args.output_dir,
                args.workers,
                args.validate_first,
                args.skip_errors,
                args.check_space
            )
            return 0 if success else 1
        
        elif args.command == 'validate':
            success = validate_files(args.input_files, args.detailed)
            return 0 if success else 1
        
        elif args.command == 'analyze':
            success = analyze_command(args.dataset_dir, args.output)
            return 0 if success else 1
        
        elif args.command == 'report':
            success = report_command(args.dataset_dir, args.output)
            return 0 if success else 1
        
        elif args.command == 'config':
            success = config_command(args.validate)
            return 0 if success else 1
        
        else:
            logger.error(f"Unknown command: {args.command}")
            parser.print_help()
            return 1
    
    except KeyboardInterrupt:
        logger.warning("\nInterrupted by user")
        return 130
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
