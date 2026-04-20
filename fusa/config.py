from pathlib import Path
from dataclasses import dataclass, field
import random
import os
import logging
from typing import Tuple, List, Optional
import music21.instrument as instrument

PROJECT_ROOT = Path(__file__).resolve().parent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AppConfig:
    """
    Immutable configuration for the FUSA music processing pipeline.
    
    Configuration can be set via:
    1. Direct instantiation with parameters
    2. Environment variables (prefixed with FUSA_)
    3. Default values
    
    Environment Variables:
        FUSA_BPM_MIN: Minimum BPM (default: 90)
        FUSA_BPM_MAX: Maximum BPM (default: 150)
        FUSA_MAX_DURATION: Maximum fragment duration in seconds (default: 50.0)
        FUSA_AUDIO_SAMPLE_RATE: Audio sample rate in Hz (default: 24000)
        FUSA_AUDIO_GAIN: Audio gain multiplier (default: 0.8)
        FUSA_OUTPUT_DIR: Output directory path
        FUSA_VEROVIO_PATH: Path to Verovio executable
        FUSA_FLUIDSYNTH_PATH: Path to FluidSynth executable
        FUSA_SOUNDFONT_PATH: Path to SoundFont file
    """
    
    # Tempo configuration
    DEFAULT_BPM_RANGE: Tuple[int, int] = (90, 150)

    # Instrument configuration
    # List of (instrument, probability) tuples. Probabilities should sum to 1.0
    FALLBACK_INSTRUMENTS_WITH_PROBS: List[Tuple[instrument.Instrument, float]] = (
        (instrument.Piano(), 0.4),
        (instrument.AcousticGuitar(), 0.4),
        (instrument.Violin(), 0.2)
    )
    
    # Fragment configuration
    MAX_DURATION_SECONDS: float = 30.0
    PROBABILITY_TO_SHOW_INSTRUMENT_NAME: float = 0.3
    
    # Rendering tool paths
    VEROVIO_EXECUTABLE: Path = field(
        default_factory=lambda: Path(
            os.getenv('FUSA_VEROVIO_PATH', 
                     'fusa/dependencies/verovio-version-5.6.0/build/verovio')
        )
    )
    VEROVIO_RESOURCE_PATH: Path = field(
        default_factory=lambda: Path(
            os.getenv('FUSA_VEROVIO_RESOURCE_PATH',
                     'fusa/dependencies/verovio-version-5.6.0/data')
        )
    )
    
    FLUIDSYNTH_EXECUTABLE: Path = field(
        default_factory=lambda: Path(
            os.getenv('FUSA_FLUIDSYNTH_PATH', 'fluidsynth')
        )
    )
    SOUNDFONT_FILE: Path = field(
        default_factory=lambda: Path(
            os.getenv('FUSA_SOUNDFONT_PATH',
                     'fusa/dependencies/GeneralUser-GS/GeneralUser-GS.sf2')
        )
    )
    
    # Audio rendering configuration
    AUDIO_GAIN: float = float(os.getenv('FUSA_AUDIO_GAIN', '0.8'))
    AUDIO_SAMPLE_RATE: int = int(os.getenv('FUSA_AUDIO_SAMPLE_RATE', '24000'))
    
    # Output directory
    OUTPUT_DIR: Path = field(
        default_factory=lambda: Path(
            os.getenv('FUSA_OUTPUT_DIR', 
                     str(PROJECT_ROOT / "augmented_dataset_output"))
        )
    )

    @property
    def IMAGES_DIR(self) -> Path:
        """Directory for rendered score images."""
        return self.OUTPUT_DIR / "images"

    @property
    def MUSICXML_DIR(self) -> Path:
        """Directory for processed MusicXML files."""
        return self.OUTPUT_DIR / "musicxml"

    @property
    def AUDIO_DIR(self) -> Path:
        """Directory for rendered audio files."""
        return self.OUTPUT_DIR / "audio"
    
    @property
    def LOGS_DIR(self) -> Path:
        """Directory for log files."""
        return self.OUTPUT_DIR / "logs"

    def setup_directories(self):
        """
        Creates all required output directories if they do not exist.
        
        Raises:
            OSError: If directories cannot be created
        """
        try:
            self.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            self.IMAGES_DIR.mkdir(exist_ok=True)
            self.MUSICXML_DIR.mkdir(exist_ok=True)
            self.AUDIO_DIR.mkdir(exist_ok=True)
            self.LOGS_DIR.mkdir(exist_ok=True)
            logger.debug(f"Output directories created/verified at: {self.OUTPUT_DIR}")
        except Exception as e:
            logger.error(f"Failed to create output directories: {e}")
            raise
    
    def validate(self) -> List[str]:
        """
        Validate configuration parameters.
        
        Returns:
            List of validation error messages (empty if valid)
        """
        errors = []
        
        # Validate BPM range
        min_bpm, max_bpm = self.DEFAULT_BPM_RANGE
        if min_bpm <= 0 or max_bpm <= 0:
            errors.append(f"BPM values must be positive: {self.DEFAULT_BPM_RANGE}")
        if min_bpm >= max_bpm:
            errors.append(f"Min BPM must be less than max BPM: {self.DEFAULT_BPM_RANGE}")
        
        # Validate duration
        if self.MAX_DURATION_SECONDS <= 0:
            errors.append(f"MAX_DURATION_SECONDS must be positive: {self.MAX_DURATION_SECONDS}")
        
        # Validate probability
        if not 0 <= self.PROBABILITY_TO_SHOW_INSTRUMENT_NAME <= 1:
            errors.append(
                f"PROBABILITY_TO_SHOW_INSTRUMENT_NAME must be between 0 and 1: "
                f"{self.PROBABILITY_TO_SHOW_INSTRUMENT_NAME}"
            )
        
        # Validate instrument probabilities
        total_prob = sum(prob for _, prob in self.FALLBACK_INSTRUMENTS_WITH_PROBS)
        if abs(total_prob - 1.0) > 0.01:
            errors.append(
                f"Instrument probabilities should sum to 1.0, got {total_prob:.3f}"
            )
        
        # Validate audio parameters
        if self.AUDIO_GAIN <= 0:
            errors.append(f"AUDIO_GAIN must be positive: {self.AUDIO_GAIN}")
        
        if self.AUDIO_SAMPLE_RATE <= 0:
            errors.append(f"AUDIO_SAMPLE_RATE must be positive: {self.AUDIO_SAMPLE_RATE}")
        
        # Check if required executables exist
        if not self.VEROVIO_EXECUTABLE.exists():
            errors.append(f"Verovio executable not found: {self.VEROVIO_EXECUTABLE}")
        
        if not self.VEROVIO_RESOURCE_PATH.exists():
            errors.append(f"Verovio resource path not found: {self.VEROVIO_RESOURCE_PATH}")
        
        if not self.SOUNDFONT_FILE.exists():
            errors.append(f"SoundFont file not found: {self.SOUNDFONT_FILE}")
        
        return errors
    
    def print_summary(self):
        """Print a summary of the current configuration."""
        print("=" * 60)
        print("FUSA Pipeline Configuration")
        print("=" * 60)
        print(f"Output Directory: {self.OUTPUT_DIR}")
        print(f"BPM Range: {self.DEFAULT_BPM_RANGE[0]} - {self.DEFAULT_BPM_RANGE[1]}")
        print(f"Max Fragment Duration: {self.MAX_DURATION_SECONDS}s")
        print(f"Audio Sample Rate: {self.AUDIO_SAMPLE_RATE} Hz")
        print(f"Audio Gain: {self.AUDIO_GAIN}")
        print(f"Verovio: {self.VEROVIO_EXECUTABLE}")
        print(f"FluidSynth: {self.FLUIDSYNTH_EXECUTABLE}")
        print(f"SoundFont: {self.SOUNDFONT_FILE}")
        print("=" * 60)
    
    @classmethod
    def from_env(cls) -> 'AppConfig':
        """
        Create configuration from environment variables.
        
        Returns:
            AppConfig instance with values from environment
        """
        # BPM range
        bpm_min = int(os.getenv('FUSA_BPM_MIN', '90'))
        bpm_max = int(os.getenv('FUSA_BPM_MAX', '150'))
        
        # Create config (field defaults will handle env vars)
        config = cls(
            DEFAULT_BPM_RANGE=(bpm_min, bpm_max),
            MAX_DURATION_SECONDS=float(os.getenv('FUSA_MAX_DURATION', '50.0')),
            PROBABILITY_TO_SHOW_INSTRUMENT_NAME=float(
                os.getenv('FUSA_SHOW_INSTRUMENT_PROB', '0.3')
            )
        )
        
        return config