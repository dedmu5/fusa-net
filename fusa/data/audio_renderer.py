import subprocess
from pathlib import Path
import os
import logging
import shutil

from fusa.config import AppConfig
from fusa.exceptions import FluidSynthError, FluidSynthNotFoundError


class FluidSynthRenderer:
    """Render MIDI to WAV using FluidSynth, with detailed logging."""

    def __init__(self, config: AppConfig):
        self.config = config
        self._check_executable()

    def _check_executable(self):
        """Verify that the FluidSynth executable exists."""
        exe = str(self.config.FLUIDSYNTH_EXECUTABLE)
        logging.debug(f"[FluidSynthRenderer] Checking FluidSynth at: {exe}")

        if os.path.isabs(exe) and os.path.isfile(exe) and os.access(exe, os.X_OK):
            logging.debug("[FluidSynthRenderer] Found FluidSynth as absolute file")
            return

        found = shutil.which(exe)
        if found:
            logging.debug(f"[FluidSynthRenderer] Found FluidSynth in PATH: {found}")
            return

        raise FluidSynthNotFoundError(
            f"FluidSynth executable not found at: '{self.config.FLUIDSYNTH_EXECUTABLE}' or in PATH"
        )

    def render(self, midi_path: Path, output_audio_path: Path):
        """Convert a .mid into .wav using parameters from AppConfig."""
        logging.info(f"[FluidSynthRenderer] Rendering WAV: {midi_path.name} -> {output_audio_path.name}")

        if not midi_path.exists() or midi_path.stat().st_size == 0:
            msg = f"Input MIDI file does not exist or is empty at: '{midi_path}'"
            logging.error(f"[FluidSynthRenderer] {msg}")
            raise FileNotFoundError(msg)
        
        if not self.config.SOUNDFONT_FILE.is_file():
            msg = f"SoundFont file not found at: '{self.config.SOUNDFONT_FILE}'"
            logging.error(f"[FluidSynthRenderer] {msg}")
            raise FileNotFoundError(msg)

        command = [
            str(self.config.FLUIDSYNTH_EXECUTABLE),
            "-F", str(output_audio_path),
            str(self.config.SOUNDFONT_FILE),
            str(midi_path),
            "-g", str(self.config.AUDIO_GAIN),
            "-r", str(self.config.AUDIO_SAMPLE_RATE)
        ]
        
        logging.debug(f"[FluidSynthRenderer] Executing command: {' '.join(command)}")

        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            
            logging.debug(f"[FluidSynthRenderer] Subprocess finished with exit code {result.returncode}.")
            if result.stdout:
                logging.debug(f"[FluidSynthRenderer] stdout:\n{result.stdout}")
            if result.stderr:
                logging.debug(f"[FluidSynthRenderer] stderr:\n{result.stderr}")

            if not output_audio_path.exists() or output_audio_path.stat().st_size == 0:
                raise FluidSynthError(
                    f"FluidSynth finished but WAV not created or empty: '{output_audio_path}'"
                )

            logging.debug(f"[FluidSynthRenderer] WAV written: {output_audio_path}")

        except subprocess.CalledProcessError as e:
            error_message = (
                f"[FluidSynthRenderer] FluidSynth failed for '{midi_path.name}'.\n"
                f"Exit Code: {e.returncode}\n"
                f"Stderr:\n{e.stderr}\n"
                f"Stdout:\n{e.stdout}"
            )
            logging.error(error_message)
            raise FluidSynthError(error_message) from e
            
        except subprocess.TimeoutExpired as e:
            logging.error(f"[FluidSynthRenderer] Timeout after {e.timeout}s for '{midi_path.name}'")
            raise FluidSynthError(
                f"FluidSynth timed out while processing '{midi_path.name}'."
            ) from e