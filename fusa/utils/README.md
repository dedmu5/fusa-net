# `fusa/utils` — Shared Utilities

| Module | Contents |
|--------|----------|
| `validators.py` | `validate_musicxml_path`, `validate_musicxml`, `ValidationError` — input validation at system boundaries |
| `file_utils.py` | `check_disk_space`, atomic file writes, safe directory creation |
| `logging_config.py` | `setup_logging`, `get_logger` — structured logging with colored console output |
| `dataset_stats.py` | `analyze_dataset`, `generate_quality_report` — post-generation dataset statistics |
| `progress.py` | `ProgressTracker`, `TaskProgress` — progress tracking across pipeline workers |

All utilities are re-exported from `fusa.utils` for convenience:

```python
from fusa.utils import setup_logging, get_logger, validate_musicxml_path, check_disk_space
```
