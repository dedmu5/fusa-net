"""
File system utilities for safe file operations.
Provides atomic writes, temp file management, and directory utilities.
"""

import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional, List
from contextlib import contextmanager

logger = logging.getLogger(__name__)


def ensure_directory(directory: Path, permissions: int = 0o755) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        directory: Path to the directory
        permissions: Unix permissions for the directory
    
    Returns:
        Path object for the directory
    
    Raises:
        OSError: If directory cannot be created
    """
    directory = Path(directory)
    
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=permissions)
        logger.debug(f"Ensured directory exists: {directory}")
        return directory
    except Exception as e:
        logger.error(f"Failed to create directory {directory}: {e}")
        raise


def safe_file_write(
    file_path: Path,
    content: bytes,
    backup: bool = True
) -> bool:
    """
    Safely write content to a file with optional backup.
    
    Args:
        file_path: Destination file path
        content: Bytes to write
        backup: Create backup if file already exists
    
    Returns:
        True if successful, False otherwise
    """
    file_path = Path(file_path)
    
    try:
        # Ensure parent directory exists
        ensure_directory(file_path.parent)
        
        # Create backup if file exists
        if backup and file_path.exists():
            backup_path = file_path.with_suffix(file_path.suffix + '.backup')
            shutil.copy2(file_path, backup_path)
            logger.debug(f"Created backup: {backup_path}")
        
        # Write content
        with open(file_path, 'wb') as f:
            f.write(content)
        
        logger.debug(f"Successfully wrote to: {file_path}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to write file {file_path}: {e}")
        return False


@contextmanager
def atomic_write(
    file_path: Path,
    mode: str = 'wb',
    backup: bool = True,
    suffix: str = '.tmp'
):
    """
    Context manager for atomic file writes using a temporary file.
    
    The file is written to a temporary location first, then moved to
    the final destination only if the write was successful.
    
    Args:
        file_path: Final destination path
        mode: File open mode ('wb' for binary, 'w' for text)
        backup: Create backup of existing file
        suffix: Suffix for temporary file
    
    Usage:
        with atomic_write(Path('output.txt'), mode='w') as f:
            f.write("content")
    """
    file_path = Path(file_path)
    ensure_directory(file_path.parent)
    
    # Create temporary file in same directory for atomic move
    temp_fd, temp_path = tempfile.mkstemp(
        suffix=suffix,
        dir=file_path.parent,
        text='b' not in mode
    )
    
    try:
        with os.fdopen(temp_fd, mode) as temp_file:
            yield temp_file
        
        # Create backup if requested
        if backup and file_path.exists():
            backup_path = file_path.with_suffix(file_path.suffix + '.backup')
            shutil.copy2(file_path, backup_path)
            logger.debug(f"Created backup: {backup_path}")
        
        # Atomic move (on same filesystem)
        shutil.move(temp_path, file_path)
        logger.debug(f"Atomically wrote: {file_path}")
        
    except Exception as e:
        # Clean up temp file on error
        if os.path.exists(temp_path):
            os.remove(temp_path)
        logger.error(f"Atomic write failed for {file_path}: {e}")
        raise


def cleanup_temp_files(
    directory: Path,
    patterns: Optional[List[str]] = None,
    older_than_hours: Optional[float] = None
) -> int:
    """
    Clean up temporary files in a directory.
    
    Args:
        directory: Directory to clean
        patterns: List of glob patterns (e.g., ['*.tmp', '*.temp'])
        older_than_hours: Only delete files older than this many hours
    
    Returns:
        Number of files deleted
    """
    if patterns is None:
        patterns = ['*.tmp', '*.temp', '*.backup', '*~']
    
    directory = Path(directory)
    if not directory.exists():
        logger.warning(f"Directory does not exist: {directory}")
        return 0
    
    import time
    current_time = time.time()
    deleted_count = 0
    
    for pattern in patterns:
        for file_path in directory.glob(pattern):
            try:
                # Check age if specified
                if older_than_hours is not None:
                    file_age_hours = (current_time - file_path.stat().st_mtime) / 3600
                    if file_age_hours < older_than_hours:
                        continue
                
                file_path.unlink()
                deleted_count += 1
                logger.debug(f"Deleted temporary file: {file_path}")
                
            except Exception as e:
                logger.warning(f"Failed to delete {file_path}: {e}")
    
    if deleted_count > 0:
        logger.info(f"Cleaned up {deleted_count} temporary files from {directory}")
    
    return deleted_count


def get_disk_space(path: Path) -> dict:
    """
    Get disk space information for a path.
    
    Args:
        path: Path to check
    
    Returns:
        Dictionary with total, used, and free space in bytes
    """
    path = Path(path)
    
    try:
        stat = shutil.disk_usage(path)
        return {
            'total_bytes': stat.total,
            'used_bytes': stat.used,
            'free_bytes': stat.free,
            'total_gb': stat.total / (1024**3),
            'used_gb': stat.used / (1024**3),
            'free_gb': stat.free / (1024**3),
            'percent_used': (stat.used / stat.total) * 100 if stat.total > 0 else 0
        }
    except Exception as e:
        logger.error(f"Failed to get disk space for {path}: {e}")
        return {}


def check_disk_space(
    path: Path,
    required_gb: float,
    warn_threshold_gb: Optional[float] = None
) -> bool:
    """
    Check if sufficient disk space is available.
    
    Args:
        path: Path to check
        required_gb: Required free space in gigabytes
        warn_threshold_gb: Warn if free space below this threshold
    
    Returns:
        True if sufficient space available, False otherwise
    """
    space = get_disk_space(path)
    
    if not space:
        logger.warning(f"Could not check disk space for {path}")
        return True  # Proceed with caution
    
    free_gb = space['free_gb']
    
    if free_gb < required_gb:
        logger.error(
            f"Insufficient disk space at {path}: "
            f"{free_gb:.2f} GB available, {required_gb:.2f} GB required"
        )
        return False
    
    if warn_threshold_gb and free_gb < warn_threshold_gb:
        logger.warning(
            f"Low disk space at {path}: "
            f"{free_gb:.2f} GB available (threshold: {warn_threshold_gb:.2f} GB)"
        )
    
    logger.debug(f"Disk space OK at {path}: {free_gb:.2f} GB available")
    return True


def safe_remove(path: Path, missing_ok: bool = True) -> bool:
    """
    Safely remove a file or directory.
    
    Args:
        path: Path to remove
        missing_ok: Don't raise error if path doesn't exist
    
    Returns:
        True if removed successfully, False otherwise
    """
    path = Path(path)
    
    try:
        if not path.exists():
            if not missing_ok:
                raise FileNotFoundError(f"Path does not exist: {path}")
            return True
        
        if path.is_file():
            path.unlink()
            logger.debug(f"Removed file: {path}")
        elif path.is_dir():
            shutil.rmtree(path)
            logger.debug(f"Removed directory: {path}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to remove {path}: {e}")
        return False


def copy_file_safe(
    src: Path,
    dst: Path,
    overwrite: bool = False
) -> bool:
    """
    Safely copy a file with validation.
    
    Args:
        src: Source file path
        dst: Destination file path
        overwrite: Allow overwriting existing file
    
    Returns:
        True if copied successfully, False otherwise
    """
    src = Path(src)
    dst = Path(dst)
    
    try:
        if not src.exists():
            raise FileNotFoundError(f"Source file does not exist: {src}")
        
        if dst.exists() and not overwrite:
            raise FileExistsError(f"Destination exists and overwrite=False: {dst}")
        
        ensure_directory(dst.parent)
        shutil.copy2(src, dst)
        
        logger.debug(f"Copied {src} to {dst}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to copy {src} to {dst}: {e}")
        return False
