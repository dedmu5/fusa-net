import logging
import sys
import os
import re
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, Callable
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    AutoModel,
    VisionEncoderDecoderModel,
    CLIPImageProcessor,
    CLIPVisionModel,
    ConvNextModel,
    ConvNextConfig
)
from huggingface_hub import hf_hub_download

try:
    import open_clip
except ImportError:
    print("Warning: open_clip_torch not installed.")

try:
    import timm
except ImportError:
    print("Warning: timm not installed.")

try:
    import tensorflow as tf
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    tf.get_logger().setLevel('ERROR')
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not installed. Zeus models will be unavailable.")

try:
    from safetensors.torch import load_file as load_safetensors
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False
    print("Warning: safetensors not installed. SMT models might fail loading.")

logger = logging.getLogger(__name__)

ZEUS_BASE_DIR = "/tmp0/rfpozo/pdmx/fusa/dependencies/zeus"

# ==========================================
# 1. ZEUS MODELS (TF -> Torch Wrapper)
# ==========================================

class ZeusConfigTF:
    """Configuration for the internal TF model"""
    def __init__(self):
        self.cnn_dim = 32
        self.cnn_resblocks = 2
        self.cnn_stages = 4
        self.rnn_dim = 192
        self.rnn_layers = 2
        self.dropout = 0.2
        self.height = 192
        self.timestep_width = 16

def build_zeus_tf_graph(args=ZeusConfigTF()):
    """Builds the TensorFlow Keras model graph (Functional API)"""
    if not TF_AVAILABLE:
        raise ImportError("TensorFlow is required for Zeus models.")
        
    inputs = tf.keras.layers.Input(shape=[args.height, None, 1], dtype=tf.float32, ragged=True)
    hidden = tf.keras.layers.Lambda(lambda x: x.to_tensor(), name="to_dense")(inputs)
    
    hidden = tf.keras.layers.Conv2D(args.cnn_dim, 3, 1, "same", use_bias=False)(hidden)
    for i in range(args.cnn_stages):
        filters = min(args.rnn_dim, args.cnn_dim * (1 << i))
        residual = tf.keras.layers.Conv2D(filters, 3, 2, "same", use_bias=False)(hidden)
        residual = tf.keras.layers.BatchNormalization()(residual)
        
        hidden = tf.keras.layers.Conv2D(filters, 3, 2, "same", use_bias=False)(hidden)
        hidden = tf.keras.layers.BatchNormalization()(hidden)
        hidden = tf.keras.layers.ReLU()(hidden)
        hidden = tf.keras.layers.Conv2D(filters, 3, 1, "same", use_bias=False)(hidden)
        hidden = tf.keras.layers.BatchNormalization()(hidden)
        hidden = tf.keras.layers.Add()([hidden, residual])
        hidden = tf.keras.layers.ReLU()(hidden)
        
        for _ in range(args.cnn_resblocks - 1):
            residual = hidden
            hidden = tf.keras.layers.Conv2D(filters, 3, 1, "same", use_bias=False)(hidden)
            hidden = tf.keras.layers.BatchNormalization()(hidden)
            hidden = tf.keras.layers.ReLU()(hidden)
            hidden = tf.keras.layers.Conv2D(filters, 3, 1, "same", use_bias=False)(hidden)
            hidden = tf.keras.layers.BatchNormalization()(hidden)
            hidden = tf.keras.layers.Add()([hidden, residual])
            hidden = tf.keras.layers.ReLU()(hidden)

    hidden = tf.transpose(hidden, [0, 2, 1, 3])
    shape = tf.shape(hidden)
    hidden = tf.reshape(hidden, [shape[0], shape[1], hidden.shape[2] * hidden.shape[3]])
    
    remaining = args.timestep_width // (1 << args.cnn_stages)
    
    def pad_func(x):
        pad = (-tf.shape(x)[1]) % remaining
        x_pad = tf.pad(x, [[0,0], [0, pad], [0,0]])
        return tf.reshape(x_pad, [tf.shape(x)[0], tf.shape(x_pad)[1]//remaining, x.shape[2]*remaining])

    if remaining > 1:
        hidden = tf.keras.layers.Lambda(pad_func)(hidden)

    hidden = tf.keras.layers.Dropout(args.dropout)(hidden)

    def mask_func(x):
        l = x.row_lengths(axis=2)[:, :1].to_tensor()[:, 0]
        return (l + args.timestep_width - 1) // args.timestep_width

    red_len = tf.keras.layers.Lambda(mask_func)(inputs)
    mask = tf.sequence_mask(red_len)

    for layer in range(args.rnn_layers):
        res_rnn = hidden
        rnn = tf.keras.layers.LSTM(args.rnn_dim, return_sequences=True)
        hidden = tf.keras.layers.Bidirectional(rnn, merge_mode="sum")(hidden, mask=mask)
        hidden = tf.keras.layers.Dropout(args.dropout)(hidden)
        if layer:
            hidden = tf.keras.layers.Add()([hidden, res_rnn])

    return tf.keras.Model(inputs=inputs, outputs=hidden, name="encoder")

class ZeusTorchWrapper(nn.Module):
    """
    PyTorch wrapper that internally calls the TensorFlow model.
    Handles Tensor conversion: Torch (GPU/CPU) -> Numpy -> TF -> Numpy -> Torch
    """
    def __init__(self, weights_filename):
        super().__init__()
        if not TF_AVAILABLE:
            raise ImportError("TensorFlow is required to use Zeus models.")
            
        self.weights_path = os.path.join(ZEUS_BASE_DIR, weights_filename, "weights.h5")
        if not os.path.exists(self.weights_path):
            if os.path.exists(weights_filename):
                self.weights_path = weights_filename
            else:
                raise FileNotFoundError(f"Zeus weights not found at: {self.weights_path}")

        logger.info(f"Initializing Zeus TF graph and loading weights from {self.weights_path}...")
        self.tf_encoder = build_zeus_tf_graph()
        
        # Load weights via a dummy pass to ensure graph is built
        inp = tf.keras.Input(shape=[192, None, 1], dtype=tf.float32, ragged=True)
        out = self.tf_encoder(inp)
        self.wrapper = tf.keras.Model(inputs=inp, outputs=out)
        self.wrapper.encoder = self.tf_encoder
        
        dummy = tf.zeros([1, 192, 100, 1])
        _ = self.wrapper(tf.RaggedTensor.from_tensor(dummy, ragged_rank=2))
        
        self.wrapper.load_weights(self.weights_path, by_name=True, skip_mismatch=True)
        logger.info("Zeus weights loaded successfully (TF).")
        
        self.dummy_param = nn.Parameter(torch.empty(0))

    def forward(self, pixel_values, **kwargs):
        # Convert Torch -> Numpy
        x_np = pixel_values.detach().cpu().numpy()
        
        # Adjust dimensions for TF input (B, H, W, C) or (B, H, W)
        if x_np.ndim == 4 and x_np.shape[1] == 1:
            x_np = x_np.transpose(0, 2, 3, 1) # (B, C, H, W) -> (B, H, W, C)
        elif x_np.ndim == 3:
            x_np = np.expand_dims(x_np, axis=-1)

        # Run TF Inference
        tf_input = tf.RaggedTensor.from_tensor(x_np, ragged_rank=2)
        tf_out = self.wrapper(tf_input, training=False)
        
        # Convert Numpy -> Torch
        out_np = tf_out.numpy()
        out_torch = torch.from_numpy(out_np).to(self.dummy_param.device)
        return out_torch

class ZeusPreprocessor:
    """Custom processor for Zeus: Resize to fixed height 192, Grayscale."""
    def __call__(self, image):
        if image.mode != 'L':
            image = image.convert('L')
        
        base_height = 192
        w_percent = (base_height / float(image.size[1]))
        h_size = int((float(image.size[0]) * float(w_percent)))
        image = image.resize((h_size, base_height), 1) # LANCZOS
        
        arr = np.array(image)
        tensor = torch.from_numpy(arr).float() / 255.0
        return tensor.unsqueeze(0)

# ==========================================
# 2. SMT MODELS (Sheet Music Transformer)
# ==========================================

class SMTWrapper(nn.Module):
    """
    Wrapper for Sheet Music Transformer (SMT) encoders.
    Performs auto-detection of architecture from weights and loads them into ConvNeXt.
    """
    def __init__(self, repo_id):
        super().__init__()
        self.repo_id = repo_id
        logger.info(f"Initializing SMT from {repo_id}...")
        
        if not SAFETENSORS_AVAILABLE:
            raise ImportError("safetensors is required for SMT.")
            
        try:
            weights_path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
            state_dict = load_safetensors(weights_path)
        except:
            logger.info("Safetensors not found, falling back to bin.")
            weights_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
            state_dict = torch.load(weights_path, map_location="cpu")

        config = self._detect_config(state_dict)
        self.config = config
        self.model = ConvNextModel(config)
        
        # Clean state dict keys
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("encoder."):
                new_state_dict[k.replace("encoder.", "", 1)] = v
            else:
                new_state_dict[k] = v
                
        self.model.load_state_dict(new_state_dict, strict=False)
        logger.info("SMT weights injected successfully.")

    def _detect_config(self, state_dict):
        all_keys = list(state_dict.keys())
        input_channels = 1
        for k in all_keys:
            if "patch_embeddings.weight" in k:
                input_channels = state_dict[k].shape[1]
                break

        stage_indices = set()
        for k in all_keys:
            match = re.search(r"stages\.(\d+)", k)
            if match:
                stage_indices.add(int(match.group(1)))
        
        sorted_stages = sorted(list(stage_indices))
        hidden_sizes = []
        depths = []
        
        for stage_idx in sorted_stages:
            stage_prefix = f"stages.{stage_idx}"
            dim = 96
            for k in all_keys:
                if stage_prefix in k and "norm.weight" in k:
                    dim = state_dict[k].shape[0]
                    break
            hidden_sizes.append(dim)
            
            max_block = -1
            for k in all_keys:
                if stage_prefix in k:
                    match = re.search(r"(blocks|layers)\.(\d+)", k)
                    if match and int(match.group(2)) > max_block:
                        max_block = int(match.group(2))
            depths.append(max_block + 1)
            
        return ConvNextConfig(
            num_channels=input_channels,
            hidden_sizes=hidden_sizes,
            depths=depths,
            num_stages=len(hidden_sizes),
            patch_size=4
        )

    def forward(self, pixel_values, **kwargs):
        outputs = self.model(pixel_values)
        return outputs.last_hidden_state

class SMTPreprocessor:
    """Processor for SMT: Grayscale conversion."""
    def __call__(self, image):
        if image.mode != 'L':
            image = image.convert('L')
        arr = np.array(image)
        tensor = torch.from_numpy(arr).float() / 255.0
        return tensor.unsqueeze(0)

# ==========================================
# 3. GENERALIZED ENCODER
# ==========================================

@dataclass
class EncoderConfig:
    name: str
    model_loader: Callable[[], torch.nn.Module]
    processor_loader: Callable[[], Any]
    embedding_key: str = "pooler_output"

class GeneralizedVisionEncoder(torch.nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config
        logger.info(f"Loading model: {config.name}")
        
        self.model = config.model_loader()
        
        # Freeze model
        for param in self.model.parameters():
            param.requires_grad = False

    def forward(self, pixel_values: torch.Tensor, **kwargs):
        """
        Forward pass unificado.
        Implementa 'Concat Pooling' (Avg + Max) para modelos secuenciales (Zeus/SMT).
        """
        model_args = {"pixel_values": pixel_values}
        
        # Handling masks for certain models
        if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
            if hasattr(self.model.config, "use_mask_token") or \
               self.config.name.startswith("clip-hf") or \
               self.config.name.startswith("trocr"):
                model_args["attention_mask"] = kwargs["attention_mask"]

        # 1. Raw Model Execution
        if self.config.name.startswith("zeus"):
            # Zeus returns just the tensor (B, T, D)
            outputs = self.model(pixel_values)
        elif self.config.embedding_key == "direct_openclip":
            return self.model.visual(pixel_values)
        elif self.config.embedding_key == "direct_timm":
            return self.model(pixel_values)
        else:
            # HF models return a class with last_hidden_state, pooler_output, etc.
            outputs = self.model(**model_args)

        # 2. Embedding Extraction Strategy
        
        # --- STRATEGY: CONCAT POOLING (The "Best of Both Worlds") ---
        # Usado para modelos que devuelven secuencias temporales o mapas espaciales
        # y no tienen un token [CLS] pre-entrenado fuerte.
        if self.config.embedding_key == "smt_time_pool" or \
           self.config.embedding_key == "last_hidden_state_mean":
            
            # Extraer el tensor raw
            if isinstance(outputs, torch.Tensor):
                hidden = outputs
            elif hasattr(outputs, "last_hidden_state"):
                hidden = outputs.last_hidden_state
            else:
                # Fallback si algo falla
                return outputs.pooler_output

            # Caso A: Secuencia Temporal (B, Time, Dim) -> Ej: Zeus, SMT
            if hidden.ndim == 3:

                avg_pool = hidden.mean(dim=1)

                max_pool = hidden.max(dim=1).values
                

                return torch.cat([avg_pool, max_pool], dim=1)

            # Caso B: Mapa Espacial (B, Channels, H, W) -> Ej: CNNs puras
            elif hidden.ndim == 4:
                avg_pool = hidden.mean(dim=[2, 3])
                # Flatten H*W para sacar max
                max_pool = hidden.flatten(2).max(dim=2).values
                return torch.cat([avg_pool, max_pool], dim=1)
                
            # Caso C: Ya es 2D (B, Dim)
            else:
                return hidden

        # --- STRATEGY: POOLER OUTPUT (Standard ViT/CLIP) ---
        elif self.config.embedding_key == "pooler_output":
            if not hasattr(outputs, "pooler_output") or outputs.pooler_output is None:
                return outputs.last_hidden_state[:, 0, :] # CLS token
            return outputs.pooler_output

        else:
            raise ValueError(f"Unknown embedding strategy: {self.config.embedding_key}")

    def get_embedding(self, batch):
        pixel_values = batch["pixel_values"]
        attention_mask = batch.get("attention_mask")
        
        embeddings = self(
            pixel_values=pixel_values,
            attention_mask=attention_mask
        )
        
        if embeddings.ndim > 2:
            if embeddings.ndim == 4:
                embeddings = embeddings.mean(dim=[2,3])
            else:
                embeddings = embeddings.mean(dim=1)
        
        return F.normalize(embeddings, p=2, dim=-1)

# ==========================================
# 4. CONFIGURATIONS
# ==========================================

def get_all_encoder_configs() -> Dict[str, EncoderConfig]:
    """ Define all encoders to evaluate. """
    logger.info("Defining encoder configurations...")
    
    configs = {
        "zeus_standard": EncoderConfig(
            name="zeus-standard",
            model_loader=lambda: ZeusTorchWrapper("zeus-grandstaff-lmx-1.0-2024-02-12.model"),
            processor_loader=lambda: ZeusPreprocessor(),
            embedding_key="last_hidden_state_mean", # uses concat pooling
        ),
        "zeus_camera": EncoderConfig(
            name="zeus-camera",
            model_loader=lambda: ZeusTorchWrapper("zeus-camera-grandstaff-lmx-1.0-2024-02-12.model"),
            processor_loader=lambda: ZeusPreprocessor(),
            embedding_key="last_hidden_state_mean", # uses concat pooling
        ),
        "smt_camera": EncoderConfig(
            name="smt-camera",
            model_loader=lambda: SMTWrapper("antoniorv6/smt-camera-grandstaff"),
            processor_loader=lambda: SMTPreprocessor(),
            embedding_key="smt_time_pool", # uses concat pooling
        ),
        "smt_standard": EncoderConfig(
            name="smt-standard",
            model_loader=lambda: SMTWrapper("antoniorv6/smt-grandstaff"),
            processor_loader=lambda: SMTPreprocessor(),
            embedding_key="smt_time_pool", # uses concat pooling
        ),
        "baseline_clip_b32": EncoderConfig(
            name="clip-hf-B-32",
            model_loader=lambda: CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32"),
            processor_loader=lambda: CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch32"),
            embedding_key="pooler_output",
        ),
        "dinov2_vitl14": EncoderConfig(
            name="dinov2-vitl14",
            model_loader=lambda: AutoModel.from_pretrained("facebook/dinov2-large"),
            processor_loader=lambda: AutoImageProcessor.from_pretrained("facebook/dinov2-large"),
            embedding_key="pooler_output",
        ),
        "clip_vit_base_patch16": EncoderConfig(
            name="clip-vit-base-patch16",
            model_loader=lambda: CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch16"),
            processor_loader=lambda: CLIPImageProcessor.from_pretrained("openai/clip-vit-base-patch16"),
            embedding_key="pooler_output",
        ),
        "darkhorse_trocr_base": EncoderConfig(
            name="trocr-base-encoder",
            model_loader=lambda: VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten").encoder,
            processor_loader=lambda: AutoImageProcessor.from_pretrained("microsoft/trocr-base-handwritten"),
            embedding_key="pooler_output",
        ),
        "rec_1_dit_base": EncoderConfig(
            name="dit-base",
            model_loader=lambda: AutoModel.from_pretrained("microsoft/dit-base"),
            processor_loader=lambda: AutoImageProcessor.from_pretrained("microsoft/dit-base"),
            embedding_key="pooler_output",
        ),
        "rec_2_openclip_l14": EncoderConfig(
            name="openclip-L-14",
            model_loader=lambda: open_clip.create_model_and_transforms("ViT-L-14", pretrained="laion2b_s32b_b82k")[0],
            processor_loader=lambda: open_clip.create_model_and_transforms("ViT-L-14", pretrained="laion2b_s32b_b82k")[2],
            embedding_key="direct_openclip",
        ),
    }
    return configs