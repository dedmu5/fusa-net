"""
Progress tracking utilities for long-running FUSA operations.
Provides progress bars and status reporting with proper resource cleanup.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from enum import Enum
from contextlib import contextmanager

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    logging.warning("tqdm not installed. Progress bars will not be displayed.")


logger = logging.getLogger(__name__)


class TaskStatus(Enum):
    """Status of a task."""
    PENDING = "pending"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class TaskProgress:
    """Progress tracking for an individual task."""
    task_id: str
    description: str
    status: TaskStatus = TaskStatus.PENDING
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def start(self):
        """Mark task as started."""
        self.status = TaskStatus.RUNNING
        self.start_time = time.time()
    
    def complete(self, metadata: Optional[Dict[str, Any]] = None):
        """Mark task as successfully completed."""
        self.status = TaskStatus.SUCCESS
        self.end_time = time.time()
        if metadata:
            self.metadata.update(metadata)
    
    def fail(self, error_message: str):
        """Mark task as failed."""
        self.status = TaskStatus.FAILED
        self.end_time = time.time()
        self.error_message = error_message
    
    def skip(self, reason: str):
        """Mark task as skipped."""
        self.status = TaskStatus.SKIPPED
        self.end_time = time.time()
        self.error_message = reason
    
    @property
    def duration(self) -> Optional[float]:
        """Get task duration in seconds."""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        elif self.start_time:
            return time.time() - self.start_time
        return None
    
    @property
    def is_complete(self) -> bool:
        """Check if task is in a terminal state."""
        return self.status in {TaskStatus.SUCCESS, TaskStatus.FAILED, TaskStatus.SKIPPED}


class ProgressTracker:
    """
    Tracks progress of multiple tasks with progress bars and logging.
    Handles graceful degradation when tqdm is not available.
    """
    
    def __init__(
        self,
        total_tasks: int,
        description: str = "Processing",
        disable_progress_bar: bool = False,
        log_interval: int = 10
    ):
        """
        Initialize progress tracker.
        
        Args:
            total_tasks: Total number of tasks to track
            description: Description for the progress bar
            disable_progress_bar: Disable visual progress bar
            log_interval: Log progress every N tasks
        """
        self.total_tasks = total_tasks
        self.description = description
        self.disable_progress_bar = disable_progress_bar or not TQDM_AVAILABLE
        self.log_interval = log_interval
        
        self.tasks: Dict[str, TaskProgress] = {}
        self.completed_count = 0
        self.failed_count = 0
        self.skipped_count = 0
        self.start_time = time.time()
        
        self._pbar = None
        self._last_log_count = 0
        
        if not self.disable_progress_bar and TQDM_AVAILABLE:
            self._pbar = tqdm(
                total=total_tasks,
                desc=description,
                unit="task",
                dynamic_ncols=True
            )
    
    def add_task(self, task_id: str, description: str) -> TaskProgress:
        """Add a new task to track."""
        task = TaskProgress(task_id=task_id, description=description)
        self.tasks[task_id] = task
        return task
    
    def start_task(self, task_id: str):
        """Mark a task as started."""
        if task_id in self.tasks:
            self.tasks[task_id].start()
    
    def complete_task(
        self,
        task_id: str,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """Mark a task as successfully completed."""
        if task_id in self.tasks:
            self.tasks[task_id].complete(metadata)
            self.completed_count += 1
            self._update_progress()
    
    def fail_task(self, task_id: str, error_message: str):
        """Mark a task as failed."""
        if task_id in self.tasks:
            self.tasks[task_id].fail(error_message)
            self.failed_count += 1
            self._update_progress()
    
    def skip_task(self, task_id: str, reason: str):
        """Mark a task as skipped."""
        if task_id in self.tasks:
            self.tasks[task_id].skip(reason)
            self.skipped_count += 1
            self._update_progress()
    
    def _update_progress(self):
        """Update progress bar and logging."""
        if self._pbar:
            self._pbar.update(1)
            self._pbar.set_postfix({
                'success': self.completed_count,
                'failed': self.failed_count,
                'skipped': self.skipped_count
            })
        
        # Log progress at intervals
        total_processed = self.completed_count + self.failed_count + self.skipped_count
        if total_processed - self._last_log_count >= self.log_interval:
            self._log_progress(total_processed)
            self._last_log_count = total_processed
    
    def _log_progress(self, total_processed: int):
        """Log current progress."""
        elapsed = time.time() - self.start_time
        rate = total_processed / elapsed if elapsed > 0 else 0
        eta = (self.total_tasks - total_processed) / rate if rate > 0 else 0
        
        logger.info(
            f"{self.description}: {total_processed}/{self.total_tasks} tasks "
            f"({self.completed_count} success, {self.failed_count} failed, "
            f"{self.skipped_count} skipped) - "
            f"{rate:.1f} tasks/s - ETA: {eta:.0f}s"
        )
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all tasks."""
        elapsed = time.time() - self.start_time
        total_processed = self.completed_count + self.failed_count + self.skipped_count
        
        return {
            'total_tasks': self.total_tasks,
            'completed': self.completed_count,
            'failed': self.failed_count,
            'skipped': self.skipped_count,
            'total_processed': total_processed,
            'elapsed_seconds': elapsed,
            'tasks_per_second': total_processed / elapsed if elapsed > 0 else 0,
            'success_rate': self.completed_count / total_processed if total_processed > 0 else 0
        }
    
    def print_summary(self):
        """Print a formatted summary."""
        summary = self.get_summary()
        
        logger.info("=" * 60)
        logger.info(f"{self.description} Summary:")
        logger.info(f"  Total tasks: {summary['total_tasks']}")
        logger.info(f"  Completed successfully: {summary['completed']}")
        logger.info(f"  Failed: {summary['failed']}")
        logger.info(f"  Skipped: {summary['skipped']}")
        logger.info(f"  Total processed: {summary['total_processed']}")
        logger.info(f"  Time elapsed: {summary['elapsed_seconds']:.1f}s")
        logger.info(f"  Processing rate: {summary['tasks_per_second']:.2f} tasks/s")
        logger.info(f"  Success rate: {summary['success_rate']:.1%}")
        logger.info("=" * 60)
        
        # Log failed tasks
        if self.failed_count > 0:
            logger.warning(f"\nFailed tasks ({self.failed_count}):")
            for task_id, task in self.tasks.items():
                if task.status == TaskStatus.FAILED:
                    logger.warning(f"  - {task.description}: {task.error_message}")
    
    def close(self):
        """Close progress bar and cleanup resources."""
        if self._pbar:
            self._pbar.close()
            self._pbar = None
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit with cleanup."""
        self.close()
        if exc_type is None:
            self.print_summary()
        return False


@contextmanager
def track_progress(
    total_tasks: int,
    description: str = "Processing",
    disable_progress_bar: bool = False,
    log_interval: int = 10
):
    """
    Context manager for tracking progress.
    
    Usage:
        with track_progress(100, "Processing files") as tracker:
            for i in range(100):
                task = tracker.add_task(f"task_{i}", f"Processing file {i}")
                tracker.start_task(task.task_id)
                try:
                    # Do work
                    tracker.complete_task(task.task_id)
                except Exception as e:
                    tracker.fail_task(task.task_id, str(e))
    """
    tracker = ProgressTracker(
        total_tasks=total_tasks,
        description=description,
        disable_progress_bar=disable_progress_bar,
        log_interval=log_interval
    )
    
    try:
        yield tracker
    finally:
        tracker.close()
        tracker.print_summary()
