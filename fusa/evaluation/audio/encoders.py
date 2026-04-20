import logging
import sys
from dataclasses import dataclass
from typing import Dict, Any, Callable, Optional
import torch
import torch.nn.functional as F
import torchaudio

try:
    from transformers import (
        Wav2Vec2Model,
        Wav2Vec2Processor,
        AutoModel,
        AutoProcessor
    )
except ImportError:
    print("Error: 'transformers' is not installed. Run: pip install transformers")
    sys.exit(1)

try:
    from muq import MuQ
except ImportError:
    print("Error: 'muq' is not installed. Run: pip install muq")
    sys.exit(1)

logger = logging.getLogger(__name__)

@dataclass
class AudioEncoderConfig:
    name: str
    model_loader: Callable[[], torch.nn.Module]
    processor_loader: Optional[Callable[[], Any]] = None
    target_sample_rate: int = 16000
    embedding_strategy: str = "pool_last_hidden_state"
    max_duration: Optional[float] = None

class GeneralizedAudioEncoder(torch.nn.Module):
    """Unified audio encoder wrapper that supports multiple embedding strategies."""

    def __init__(self, config: AudioEncoderConfig):
        super().__init__()
        self.config = config
        logger.info(f"Loading audio model: {config.name}")
        self.model = config.model_loader()
        
        for param in self.model.parameters():
            param.requires_grad = False
            
        self.processor = None
        if config.processor_loader is not None:
            self.processor = config.processor_loader()

        if config.embedding_strategy == "pool_2d":
            # Standard MelSpectrogram config for AST/MAE-style models
            self.to_melspec = torchaudio.transforms.MelSpectrogram(
                sample_rate=config.target_sample_rate,
                n_fft=1024,
                win_length=1024,
                hop_length=160,
                n_mels=128,
                f_min=0,
                f_max=8000,
                power=2.0
            )
            self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)

        logger.info(
            f"Model {config.name} loaded. "
            f"Sample Rate: {config.target_sample_rate} Hz, "
            f"Strategy: {config.embedding_strategy}"
        )

    def forward(self, audio_tensor: torch.Tensor, **kwargs) -> torch.Tensor:
        strategy = self.config.embedding_strategy

        if strategy == "muq_last_hidden_state":
            outputs = self.model(audio_tensor)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            return embeddings

        elif strategy == "pool_last_hidden_state":
            outputs = self.model(audio_tensor)
            embeddings = outputs.last_hidden_state.mean(dim=1)
            return embeddings

        elif strategy == "pool_2d":
            with torch.no_grad():
                # 1. Generar Espectrograma: (B, Freq=128, Time)
                mel = self.to_melspec(audio_tensor)
                mel = self.to_db(mel)
                mel = (mel + 4.5) / 2.5

                if mel.ndim == 3:
                    mel = mel.unsqueeze(1) # (B, 1, 128, Time)

                # --- FIX: AudioMAE Specific Handling ---
                if self.config.name.startswith("audiomae"):
                    # The model expects (Batch, 1, Height=1024, Width=128)
                    # Height = Time, Width = Frequency (or vice versa depending on the model's internal config)
                    # The "Input height (128) doesn't match model (1024)" error indicates that
                    # timm sees dim 2 (128) as Height, but expects 1024.

                    target_frames = 1024
                    current_frames = mel.shape[-1]

                    # A. Adjust temporal length to exactly 1024 frames
                    if current_frames > target_frames:
                        mel = mel[..., :target_frames]
                    elif current_frames < target_frames:
                        pad_amount = target_frames - current_frames
                        # F.pad pads from the last dimension backwards (Left, Right, Top, Bottom...)
                        mel = F.pad(mel, (0, pad_amount))  # Pad the time dimension on the right

                    # B. Transpose so that Height=1024 (Time) and Width=128 (Frequency)
                    # Current shape: (B, 1, 128, 1024)
                    # Target shape:  (B, 1, 1024, 128)
                    mel = mel.transpose(2, 3)

                    # Call the encoder directly (bypassing the HuggingFace wrapper that expects strings)
                    if hasattr(self.model, "encoder"):
                        outputs = self.model.encoder(mel)
                    else:
                        outputs = self.model(mel)
                else:
                    # Otros modelos 2D
                    outputs = self.model(mel)
                
                # Extract embeddings from the model output
                if hasattr(outputs, "last_hidden_state"):
                    output_tensor = outputs.last_hidden_state
                else:
                    output_tensor = outputs
                
                if output_tensor.ndim == 3:
                    embeddings = output_tensor.mean(dim=1)
                else:
                    embeddings = output_tensor.mean(dim=[2, 3]) if output_tensor.ndim == 4 else output_tensor
                
                return embeddings

        elif strategy == "demucs_encoder":
            if audio_tensor.ndim == 2:
                audio_tensor = audio_tensor.unsqueeze(1).repeat(1, 2, 1)
            
            try:
                if hasattr(self.model, 'encoder'):
                    x = audio_tensor
                    for layer in self.model.encoder:
                        x = layer(x)
                    embeddings = x.mean(dim=[2, 3])
                    return embeddings
                else:
                    logger.warning("Demucs encoder access failed, returning zeros.")
                    return torch.zeros(audio_tensor.shape[0], 128).to(audio_tensor.device)
            except Exception as e:
                logger.error(f"Error procesando Demucs: {e}")
                return torch.zeros(audio_tensor.shape[0], 128).to(audio_tensor.device)
        
        else:
            raise ValueError(f"Unknown embedding strategy: {strategy}")

    def get_embedding(self, batch: Dict[str, Any]) -> torch.Tensor:
        audio_tensor = batch["audio"]
        embeddings = self(audio_tensor)
        embeddings_normalized = F.normalize(embeddings, p=2, dim=-1)
        return embeddings_normalized

def get_all_encoder_configs() -> Dict[str, AudioEncoderConfig]:
    """Return a dict of all available audio encoder configurations."""
    logger.info("Defining audio encoder configurations...")
    configs = {
        "muq_large": AudioEncoderConfig(
            name="muq-large-msd-iter",
            model_loader=lambda: MuQ.from_pretrained("OpenMuQ/MuQ-large-msd-iter"),
            processor_loader=None,
            target_sample_rate=24000,
            embedding_strategy="muq_last_hidden_state",
            max_duration=None,
        ),
        "mert_330m": AudioEncoderConfig(
            name="mert-v1-330m",
            model_loader=lambda: AutoModel.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True),
            processor_loader=lambda: AutoProcessor.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True),
            target_sample_rate=24000,
            embedding_strategy="pool_last_hidden_state",
            max_duration=None,
        ),
        "demucs_hdemucs": AudioEncoderConfig(
            name="demucs-hdemucs-high",
            model_loader=lambda: torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.get_model(),
            processor_loader=None,
            target_sample_rate=44100,
            embedding_strategy="demucs_encoder",
            max_duration=None,
        ),
        "audiomae_base": AudioEncoderConfig(
            name="audiomae-base",
            model_loader=lambda: AutoModel.from_pretrained("hance-ai/audiomae", trust_remote_code=True),
            processor_loader=None,
            target_sample_rate=16000,
            embedding_strategy="pool_2d",
            max_duration=10.24,  # Matches the 1024 frames required by AudioMAE
        ),
        "wav2vec2_base": AudioEncoderConfig(
            name="wav2vec2-base",
            model_loader=lambda: Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base"),
            processor_loader=lambda: Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base"),
            target_sample_rate=16000,
            embedding_strategy="pool_last_hidden_state",
            max_duration=None,
        ),
    }
    logger.info(f"Defined {len(configs)} audio encoder configurations.")
    return configs