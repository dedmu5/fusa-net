"""Custom exception hierarchy for the FUSA music processing pipeline."""


class MusicProcessorError(Exception):
    """Base exception class for all FUSA processing errors."""
    pass

class VerovioError(MusicProcessorError):
    """An error occurred while running the Verovio subprocess."""
    pass

class VerovioNotFoundError(VerovioError, FileNotFoundError):
    """The Verovio executable was not found."""
    pass

class FluidSynthError(MusicProcessorError):
    """An error occurred while running the FluidSynth subprocess."""
    pass

class FluidSynthNotFoundError(FluidSynthError, FileNotFoundError):
    """The FluidSynth executable was not found."""
    pass