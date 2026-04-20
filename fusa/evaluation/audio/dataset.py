# fusa/evaluation/audio/dataset.py

import logging
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd
import torch
import soundfile as sf
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class FusaAudioDataset(Dataset):
    """
    Lightweight dataset that loads audio files from the features list.
    Maps an integer index to an audio file path and its base name.

    Analogous to FusaImageDataset but for .wav audio files.
    """

    def __init__(self, data_root: Path, features_df: pd.DataFrame):
        """
        Initialize the audio dataset.

        Args:
            data_root: Path to the dataset root directory.
            features_df: Pre-filtered pandas DataFrame with sample metadata.
        """
        self.data_root = data_root
        self.audio_dir = self.data_root / "audio"

        # Accepts an already-filtered DataFrame
        self.samples = features_df["output_base_name"].dropna().unique().tolist()

        if not self.samples:
            raise ValueError(
                "Features DataFrame is empty (all rows may have been filtered out)."
            )

        self.base_name_to_idx = {name: i for i, name in enumerate(self.samples)}

        logger.info(
            f"Audio Dataset: initialized with {len(self.samples)} "
            f"unique audio files (pre-filtered)."
        )
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Optional[Dict[str, Any]]:
        """
        Load an audio file and return a dictionary with the waveform tensor.

        Args:
            idx: Sample index.

        Returns:
            Dictionary containing:
                - 'audio': Waveform tensor of shape (channels, samples).
                - 'sample_rate': Sample rate of the loaded audio.
                - 'base_name': Base filename (without extension).
            Returns None on a critical load error.
        """
        base_name = self.samples[idx]
        audio_path = self.audio_dir / f"{base_name}.wav"
        
        try:
            # Load audio directly with soundfile (avoids TorchCodec errors)
            data, sample_rate = sf.read(str(audio_path), dtype='float32')

            # Convert to PyTorch tensor
            waveform = torch.from_numpy(data)

            # Ensure shape is (channels, samples)
            if waveform.ndim == 1:
                # Mono audio: (samples,) -> (1, samples)
                waveform = waveform.unsqueeze(0)
            else:
                # Stereo audio: (samples, channels) -> (channels, samples)
                waveform = waveform.T

            return {
                "audio": waveform,
                "sample_rate": sample_rate,
                "base_name": base_name,
            }

        except Exception as e:
            # Critical: file passed the filter but cannot be loaded
            logger.error(
                f"CRITICAL ERROR: Failed to load audio {audio_path} "
                f"after passing the verification filter. Error: {e}"
            )
            # Return None so the collate_fn can skip this sample
            return None
