"""
Validation utilities for FUSA pipeline.
Provides comprehensive validation for MusicXML, audio, and image files.
"""

import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List, Tuple
import mimetypes
import xml.etree.ElementTree as ET

logger = logging.getLogger(__name__)


class ValidationError(Exception):
    """Raised when validation fails."""
    pass


@dataclass
class ValidationResult:
    """Result of a validation check."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    metadata: dict
    
    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0
    
    @property
    def has_warnings(self) -> bool:
        return len(self.warnings) > 0
    
    def summary(self) -> str:
        """Get a human-readable summary of the validation."""
        parts = []
        if self.is_valid:
            parts.append("✓ Validation PASSED")
        else:
            parts.append("✗ Validation FAILED")
        
        if self.errors:
            parts.append(f"\nErrors ({len(self.errors)}):")
            for err in self.errors:
                parts.append(f"  - {err}")
        
        if self.warnings:
            parts.append(f"\nWarnings ({len(self.warnings)}):")
            for warn in self.warnings:
                parts.append(f"  - {warn}")
        
        return "\n".join(parts)


def validate_file_exists(file_path: Path) -> Tuple[bool, Optional[str]]:
    """Check if file exists and is readable."""
    if not isinstance(file_path, Path):
        return False, "Path must be a Path object"
    
    if not file_path.exists():
        return False, f"File does not exist: {file_path}"
    
    if not file_path.is_file():
        return False, f"Path is not a file: {file_path}"
    
    if not file_path.stat().st_size > 0:
        return False, f"File is empty: {file_path}"
    
    try:
        with open(file_path, 'rb') as f:
            f.read(1)  # Try to read at least one byte
        return True, None
    except Exception as e:
        return False, f"File is not readable: {e}"


def validate_musicxml_path(
    file_path: Path,
    check_wellformed: bool = True,
    min_size_bytes: int = 100
) -> ValidationResult:
    """
    Validate a MusicXML file path.
    
    Args:
        file_path: Path to the MusicXML file
        check_wellformed: Whether to parse XML to check if well-formed
        min_size_bytes: Minimum expected file size
    
    Returns:
        ValidationResult with detailed validation information
    """
    errors = []
    warnings = []
    metadata = {}
    
    # Check file exists and is readable
    exists, error = validate_file_exists(file_path)
    if not exists:
        errors.append(error)
        return ValidationResult(False, errors, warnings, metadata)
    
    # Check file extension
    valid_extensions = {'.xml', '.musicxml', '.mxl', '.mxml'}
    if file_path.suffix.lower() not in valid_extensions:
        warnings.append(
            f"Unusual file extension '{file_path.suffix}'. "
            f"Expected one of: {', '.join(valid_extensions)}"
        )
    
    # Check file size
    file_size = file_path.stat().st_size
    metadata['file_size_bytes'] = file_size
    
    if file_size < min_size_bytes:
        warnings.append(f"File is very small ({file_size} bytes)")
    
    # Check MIME type
    mime_type, _ = mimetypes.guess_type(str(file_path))
    metadata['mime_type'] = mime_type
    
    # Check if XML is well-formed (for .xml/.musicxml files)
    if check_wellformed and file_path.suffix.lower() in {'.xml', '.musicxml', '.mxml'}:
        try:
            tree = ET.parse(str(file_path))
            root = tree.getroot()
            metadata['root_tag'] = root.tag
            
            # Check if it looks like MusicXML
            if 'score' not in root.tag.lower() and 'partwise' not in root.tag.lower():
                warnings.append(
                    f"Root tag '{root.tag}' does not appear to be MusicXML. "
                    "Expected 'score-partwise' or 'score-timewise'"
                )
            
            metadata['is_wellformed_xml'] = True
        except ET.ParseError as e:
            errors.append(f"XML parsing error: {e}")
            metadata['is_wellformed_xml'] = False
        except Exception as e:
            warnings.append(f"Could not parse XML: {e}")
            metadata['is_wellformed_xml'] = False
    
    # Check if compressed MusicXML (.mxl)
    if file_path.suffix.lower() == '.mxl':
        try:
            import zipfile
            if not zipfile.is_zipfile(file_path):
                errors.append("File has .mxl extension but is not a valid ZIP file")
            else:
                metadata['is_valid_mxl'] = True
        except Exception as e:
            warnings.append(f"Could not validate .mxl format: {e}")
    
    is_valid = len(errors) == 0
    return ValidationResult(is_valid, errors, warnings, metadata)


def validate_audio_file(
    file_path: Path,
    expected_sample_rate: Optional[int] = None,
    min_duration_sec: float = 0.1,
    max_duration_sec: Optional[float] = None
) -> ValidationResult:
    """
    Validate an audio file.
    
    Args:
        file_path: Path to the audio file
        expected_sample_rate: Expected sample rate (None to skip check)
        min_duration_sec: Minimum expected duration in seconds
        max_duration_sec: Maximum expected duration in seconds (None for no limit)
    
    Returns:
        ValidationResult with detailed validation information
    """
    errors = []
    warnings = []
    metadata = {}
    
    # Check file exists
    exists, error = validate_file_exists(file_path)
    if not exists:
        errors.append(error)
        return ValidationResult(False, errors, warnings, metadata)
    
    # Check extension
    valid_audio_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a', '.aac'}
    if file_path.suffix.lower() not in valid_audio_extensions:
        warnings.append(
            f"Unusual audio extension '{file_path.suffix}'. "
            f"Expected one of: {', '.join(valid_audio_extensions)}"
        )
    
    metadata['file_size_bytes'] = file_path.stat().st_size
    
    # Try to load with soundfile or wave for detailed validation
    try:
        import soundfile as sf
        info = sf.info(str(file_path))
        
        metadata['sample_rate'] = info.samplerate
        metadata['channels'] = info.channels
        metadata['duration_sec'] = info.duration
        metadata['format'] = info.format
        
        # Check sample rate
        if expected_sample_rate and info.samplerate != expected_sample_rate:
            warnings.append(
                f"Sample rate is {info.samplerate} Hz, expected {expected_sample_rate} Hz"
            )
        
        # Check duration
        if info.duration < min_duration_sec:
            errors.append(
                f"Audio is too short: {info.duration:.2f}s (minimum: {min_duration_sec}s)"
            )
        
        if max_duration_sec and info.duration > max_duration_sec:
            warnings.append(
                f"Audio is very long: {info.duration:.2f}s (maximum: {max_duration_sec}s)"
            )
        
        # Check channels
        if info.channels not in [1, 2]:
            warnings.append(f"Unusual number of channels: {info.channels}")
            
    except ImportError:
        warnings.append("soundfile not available, skipping detailed audio validation")
    except Exception as e:
        errors.append(f"Could not read audio file: {e}")
    
    is_valid = len(errors) == 0
    return ValidationResult(is_valid, errors, warnings, metadata)


def validate_image_file(
    file_path: Path,
    min_width: Optional[int] = None,
    min_height: Optional[int] = None,
    max_size_mb: Optional[float] = None
) -> ValidationResult:
    """
    Validate an image file.
    
    Args:
        file_path: Path to the image file
        min_width: Minimum expected width in pixels
        min_height: Minimum expected height in pixels
        max_size_mb: Maximum file size in megabytes
    
    Returns:
        ValidationResult with detailed validation information
    """
    errors = []
    warnings = []
    metadata = {}
    
    # Check file exists
    exists, error = validate_file_exists(file_path)
    if not exists:
        errors.append(error)
        return ValidationResult(False, errors, warnings, metadata)
    
    # Check extension
    valid_image_extensions = {'.png', '.jpg', '.jpeg', '.svg', '.pdf', '.bmp'}
    if file_path.suffix.lower() not in valid_image_extensions:
        warnings.append(
            f"Unusual image extension '{file_path.suffix}'. "
            f"Expected one of: {', '.join(valid_image_extensions)}"
        )
    
    file_size = file_path.stat().st_size
    metadata['file_size_bytes'] = file_size
    metadata['file_size_mb'] = file_size / (1024 * 1024)
    
    # Check file size
    if max_size_mb and metadata['file_size_mb'] > max_size_mb:
        warnings.append(
            f"Image file is large: {metadata['file_size_mb']:.2f} MB "
            f"(maximum: {max_size_mb} MB)"
        )
    
    # Try to get image dimensions
    try:
        from PIL import Image
        with Image.open(file_path) as img:
            metadata['width'] = img.width
            metadata['height'] = img.height
            metadata['format'] = img.format
            metadata['mode'] = img.mode
            
            # Check dimensions
            if min_width and img.width < min_width:
                errors.append(
                    f"Image width too small: {img.width}px (minimum: {min_width}px)"
                )
            
            if min_height and img.height < min_height:
                errors.append(
                    f"Image height too small: {img.height}px (minimum: {min_height}px)"
                )
            
            # Check if image is completely black or white
            if img.mode in ['L', 'RGB', 'RGBA']:
                extrema = img.getextrema()
                if img.mode == 'L':
                    if extrema == (0, 0):
                        warnings.append("Image appears to be completely black")
                    elif extrema == (255, 255):
                        warnings.append("Image appears to be completely white")
                        
    except ImportError:
        warnings.append("Pillow not available, skipping detailed image validation")
    except Exception as e:
        errors.append(f"Could not read image file: {e}")
    
    is_valid = len(errors) == 0
    return ValidationResult(is_valid, errors, warnings, metadata)


def validate_dataset_structure(
    dataset_dir: Path,
    expected_subdirs: Optional[List[str]] = None
) -> ValidationResult:
    """
    Validate the structure of a dataset directory.
    
    Args:
        dataset_dir: Path to the dataset directory
        expected_subdirs: List of expected subdirectories
    
    Returns:
        ValidationResult with structural validation information
    """
    errors = []
    warnings = []
    metadata = {}
    
    if not dataset_dir.exists():
        errors.append(f"Dataset directory does not exist: {dataset_dir}")
        return ValidationResult(False, errors, warnings, metadata)
    
    if not dataset_dir.is_dir():
        errors.append(f"Path is not a directory: {dataset_dir}")
        return ValidationResult(False, errors, warnings, metadata)
    
    # Check expected subdirectories
    if expected_subdirs is None:
        expected_subdirs = ['images', 'audio', 'musicxml']
    
    found_subdirs = []
    missing_subdirs = []
    
    for subdir_name in expected_subdirs:
        subdir_path = dataset_dir / subdir_name
        if subdir_path.exists() and subdir_path.is_dir():
            found_subdirs.append(subdir_name)
            # Count files in subdirectory
            file_count = len(list(subdir_path.iterdir()))
            metadata[f'{subdir_name}_file_count'] = file_count
        else:
            missing_subdirs.append(subdir_name)
    
    if missing_subdirs:
        warnings.append(f"Missing expected subdirectories: {', '.join(missing_subdirs)}")
    
    metadata['found_subdirs'] = found_subdirs
    metadata['missing_subdirs'] = missing_subdirs
    
    is_valid = len(errors) == 0
    return ValidationResult(is_valid, errors, warnings, metadata)
