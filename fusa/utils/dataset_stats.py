"""
Dataset statistics and quality metrics for FUSA pipeline.
Analyzes generated datasets and provides quality reports.
"""

import logging
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from collections import Counter, defaultdict
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class DatasetStats:
    """Statistics for a generated dataset."""
    total_fragments: int
    total_augmentations: int
    successful_renders: int
    failed_renders: int
    
    # File counts
    musicxml_files: int
    image_files: int
    audio_files: int
    
    # Audio statistics
    total_audio_duration_sec: float
    mean_audio_duration_sec: float
    min_audio_duration_sec: float
    max_audio_duration_sec: float
    
    # Augmentation distribution
    augmentation_counts: Dict[str, int]
    
    # Quality metrics
    success_rate: float
    completeness_rate: float  # Fragments with all 3 outputs
    
    # Size statistics
    total_size_mb: float
    images_size_mb: float
    audio_size_mb: float
    musicxml_size_mb: float
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self, file_path: Optional[Path] = None) -> str:
        """
        Convert to JSON string or save to file.
        
        Args:
            file_path: If provided, save to this file
        
        Returns:
            JSON string representation
        """
        data = self.to_dict()
        json_str = json.dumps(data, indent=2)
        
        if file_path:
            with open(file_path, 'w') as f:
                f.write(json_str)
            logger.info(f"Saved dataset statistics to: {file_path}")
        
        return json_str
    
    def print_summary(self):
        """Print a formatted summary of statistics."""
        print("\n" + "=" * 70)
        print("FUSA Dataset Statistics Summary")
        print("=" * 70)
        
        print("\n📊 Overall Metrics:")
        print(f"  Total fragments: {self.total_fragments}")
        print(f"  Total augmentations: {self.total_augmentations}")
        print(f"  Successful renders: {self.successful_renders}")
        print(f"  Failed renders: {self.failed_renders}")
        print(f"  Success rate: {self.success_rate:.1%}")
        print(f"  Completeness rate: {self.completeness_rate:.1%}")
        
        print("\n📁 File Counts:")
        print(f"  MusicXML files: {self.musicxml_files}")
        print(f"  Image files: {self.image_files}")
        print(f"  Audio files: {self.audio_files}")
        
        print("\n🎵 Audio Statistics:")
        print(f"  Total duration: {self.total_audio_duration_sec:.1f}s "
              f"({self.total_audio_duration_sec/3600:.2f} hours)")
        print(f"  Mean duration: {self.mean_audio_duration_sec:.2f}s")
        print(f"  Min duration: {self.min_audio_duration_sec:.2f}s")
        print(f"  Max duration: {self.max_audio_duration_sec:.2f}s")
        
        print("\n🔄 Augmentation Distribution:")
        for aug_type, count in sorted(
            self.augmentation_counts.items(), 
            key=lambda x: x[1], 
            reverse=True
        ):
            percentage = (count / self.total_augmentations * 100) if self.total_augmentations > 0 else 0
            print(f"  {aug_type}: {count} ({percentage:.1f}%)")
        
        print("\n💾 Storage Usage:")
        print(f"  Total size: {self.total_size_mb:.2f} MB")
        print(f"  Images: {self.images_size_mb:.2f} MB")
        print(f"  Audio: {self.audio_size_mb:.2f} MB")
        print(f"  MusicXML: {self.musicxml_size_mb:.2f} MB")
        
        print("=" * 70 + "\n")


def get_directory_size(directory: Path) -> float:
    """
    Calculate total size of all files in a directory.
    
    Args:
        directory: Directory to measure
    
    Returns:
        Size in megabytes
    """
    if not directory.exists():
        return 0.0
    
    total_size = sum(
        f.stat().st_size 
        for f in directory.rglob('*') 
        if f.is_file()
    )
    
    return total_size / (1024 * 1024)  # Convert to MB


def analyze_dataset(
    dataset_dir: Path,
    features_csv_pattern: str = "*_features.csv"
) -> DatasetStats:
    """
    Analyze a generated FUSA dataset and compute statistics.
    
    Args:
        dataset_dir: Root directory of the dataset
        features_csv_pattern: Glob pattern for feature CSV files
    
    Returns:
        DatasetStats object with comprehensive statistics
    """
    logger.info(f"Analyzing dataset at: {dataset_dir}")
    
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    
    images_dir = dataset_dir / "images"
    audio_dir = dataset_dir / "audio"
    musicxml_dir = dataset_dir / "musicxml"
    
    # Count files
    musicxml_files = len(list(musicxml_dir.glob("*.musicxml"))) if musicxml_dir.exists() else 0
    image_files = len(list(images_dir.glob("*.png"))) if images_dir.exists() else 0
    audio_files = len(list(audio_dir.glob("*.wav"))) if audio_dir.exists() else 0
    
    # Load all feature CSVs
    feature_files = list(dataset_dir.glob(features_csv_pattern))
    logger.info(f"Found {len(feature_files)} feature CSV files")
    
    all_data = []
    for csv_file in feature_files:
        try:
            df = pd.read_csv(csv_file)
            all_data.append(df)
        except Exception as e:
            logger.warning(f"Failed to load {csv_file}: {e}")
    
    if not all_data:
        logger.warning("No feature data found, using file counts only")
        # Return minimal stats based on file counts
        return DatasetStats(
            total_fragments=0,
            total_augmentations=max(musicxml_files, image_files, audio_files),
            successful_renders=min(musicxml_files, image_files, audio_files),
            failed_renders=0,
            musicxml_files=musicxml_files,
            image_files=image_files,
            audio_files=audio_files,
            total_audio_duration_sec=0.0,
            mean_audio_duration_sec=0.0,
            min_audio_duration_sec=0.0,
            max_audio_duration_sec=0.0,
            augmentation_counts={},
            success_rate=0.0,
            completeness_rate=0.0,
            total_size_mb=get_directory_size(dataset_dir),
            images_size_mb=get_directory_size(images_dir),
            audio_size_mb=get_directory_size(audio_dir),
            musicxml_size_mb=get_directory_size(musicxml_dir)
        )
    
    # Combine all dataframes
    combined_df = pd.concat(all_data, ignore_index=True)
    logger.info(f"Loaded {len(combined_df)} rows of feature data")
    
    # Calculate statistics
    total_augmentations = len(combined_df)
    
    # Fragment statistics
    unique_fragments = combined_df['fragment_index'].nunique() if 'fragment_index' in combined_df else 0
    
    # Success/failure counts
    # Assume if duration_sec exists and > 0, it was successful
    if 'duration_sec' in combined_df:
        successful = combined_df['duration_sec'].notna() & (combined_df['duration_sec'] > 0)
        successful_count = successful.sum()
        failed_count = len(combined_df) - successful_count
    else:
        successful_count = total_augmentations
        failed_count = 0
    
    # Augmentation distribution
    if 'augmentation_type' in combined_df:
        aug_counts = combined_df['augmentation_type'].value_counts().to_dict()
    else:
        aug_counts = {}
    
    # Audio duration statistics
    if 'duration_sec' in combined_df:
        durations = combined_df['duration_sec'].dropna()
        if len(durations) > 0:
            total_duration = float(durations.sum())
            mean_duration = float(durations.mean())
            min_duration = float(durations.min())
            max_duration = float(durations.max())
        else:
            total_duration = mean_duration = min_duration = max_duration = 0.0
    else:
        total_duration = mean_duration = min_duration = max_duration = 0.0
    
    # Quality metrics
    success_rate = successful_count / total_augmentations if total_augmentations > 0 else 0.0
    
    # Completeness: fragments with all 3 output types
    complete_count = min(musicxml_files, image_files, audio_files)
    completeness_rate = complete_count / total_augmentations if total_augmentations > 0 else 0.0
    
    # Size statistics
    total_size = get_directory_size(dataset_dir)
    images_size = get_directory_size(images_dir)
    audio_size = get_directory_size(audio_dir)
    musicxml_size = get_directory_size(musicxml_dir)
    
    stats = DatasetStats(
        total_fragments=unique_fragments,
        total_augmentations=total_augmentations,
        successful_renders=successful_count,
        failed_renders=failed_count,
        musicxml_files=musicxml_files,
        image_files=image_files,
        audio_files=audio_files,
        total_audio_duration_sec=total_duration,
        mean_audio_duration_sec=mean_duration,
        min_audio_duration_sec=min_duration,
        max_audio_duration_sec=max_duration,
        augmentation_counts=aug_counts,
        success_rate=success_rate,
        completeness_rate=completeness_rate,
        total_size_mb=total_size,
        images_size_mb=images_size,
        audio_size_mb=audio_size,
        musicxml_size_mb=musicxml_size
    )
    
    logger.info(f"Dataset analysis complete: {successful_count}/{total_augmentations} successful")
    
    return stats


def generate_quality_report(
    dataset_dir: Path,
    output_file: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Generate a comprehensive quality report for a dataset.
    
    Args:
        dataset_dir: Root directory of the dataset
        output_file: Optional file to save the report
    
    Returns:
        Dictionary with quality metrics and issues
    """
    logger.info("Generating quality report...")
    
    report = {
        'dataset_dir': str(dataset_dir),
        'issues': [],
        'warnings': [],
        'recommendations': []
    }
    
    # Analyze dataset
    stats = analyze_dataset(dataset_dir)
    report['statistics'] = stats.to_dict()
    
    # Check for issues
    if stats.failed_renders > 0:
        report['issues'].append(
            f"{stats.failed_renders} renders failed "
            f"({stats.failed_renders/stats.total_augmentations:.1%})"
        )
    
    if stats.completeness_rate < 0.95:
        report['warnings'].append(
            f"Low completeness rate: {stats.completeness_rate:.1%}. "
            "Some fragments may be missing outputs."
        )
    
    # Check for imbalanced augmentations
    if stats.augmentation_counts:
        counts = list(stats.augmentation_counts.values())
        if len(counts) > 1:
            ratio = max(counts) / min(counts)
            if ratio > 3:
                report['warnings'].append(
                    f"Imbalanced augmentation distribution (ratio: {ratio:.1f}x)"
                )
    
    # Storage recommendations
    if stats.total_size_mb > 10000:  # > 10 GB
        report['recommendations'].append(
            f"Large dataset size ({stats.total_size_mb/1024:.2f} GB). "
            "Consider compression or cleanup."
        )
    
    # Duration recommendations
    if stats.mean_audio_duration_sec < 5:
        report['warnings'].append(
            f"Very short audio fragments (mean: {stats.mean_audio_duration_sec:.1f}s)"
        )
    
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=2)
        logger.info(f"Quality report saved to: {output_file}")
    
    return report
