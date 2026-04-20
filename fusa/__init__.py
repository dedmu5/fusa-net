"""
FUSA — Fine-Grained Unified Score-Audio Alignment
"""
__version__ = "1.0.0"

from .config import AppConfig
from .data import Pipeline
from .data.visual_renderer import VerovioRenderer
from .data.audio_renderer import FluidSynthRenderer
from .exceptions import (
    MusicProcessorError,
    VerovioError,
    VerovioNotFoundError,
    FluidSynthError,
    FluidSynthNotFoundError
)

__all__ = [
    "AppConfig",
    "Pipeline",
    "VerovioRenderer",
    "FluidSynthRenderer",
    "MusicProcessorError",
    "VerovioError",
    "VerovioNotFoundError",
    "FluidSynthError",
    "FluidSynthNotFoundError",
]