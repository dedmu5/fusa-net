#!/usr/bin/env python3
import os
import time
import re
import numpy as np
import tensorflow as tf
import torch
from PIL import Image
from transformers import ConvNextModel, ConvNextConfig, AutoProcessor
from huggingface_hub import hf_hub_download, utils
from safetensors.torch import load_file as load_safetensors

# Configuración de Logs para que no molesten
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel('ERROR')

# ==========================================
# CONFIGURACIÓN GLOBAL
# ==========================================
IMAGE_PATH = "/tmp0/rfpozo/pdmx/datasets/dataset_FULL_filtered_30s_fast/images/Qma1ajMAiTnDeEy28EgDyqmqRSvPWmZoZayWa2duDKT7Qp_frag-1_note_delete.png"

# Rutas Locales para ZEUS
BASE_DIR = "/tmp0/rfpozo/pdmx/fusa/dependencies/zeus"
ZEUS_MODELS = {
    "Zeus Standard": os.path.join(BASE_DIR, "zeus-grandstaff-lmx-1.0-2024-02-12.model", "weights.h5"),
    "Zeus Camera":   os.path.join(BASE_DIR, "zeus-camera-grandstaff-lmx-1.0-2024-02-12.model", "weights.h5")
}

# Repositorios HuggingFace para SMT
SMT_MODELS = {
    "SMT Standard": "antoniorv6/smt-grandstaff",
    "SMT Camera":   "antoniorv6/smt-camera-grandstaff"
}

# ==========================================
# 1. MÓDULO ZEUS (TensorFlow)
# ==========================================
class ZeusConfig:
    def __init__(self):
        self.cnn_dim = 32
        self.cnn_resblocks = 2
        self.cnn_stages = 4
        self.rnn_dim = 192
        self.rnn_layers = 2
        self.dropout = 0.2
        self.height = 192
        self.timestep_width = 16

def build_zeus_encoder(args=ZeusConfig()):
    """Construye el Encoder de Zeus usando Functional API compatible con TF 2.15+"""
    inputs = tf.keras.layers.Input(shape=[args.height, None, 1], dtype=tf.float32, ragged=True)
    
    # Lambda para convertir Ragged a Dense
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
    
    # Lógica de padding
    remaining = args.timestep_width // (1 << args.cnn_stages)
    def pad_func(x):
        pad = (-tf.shape(x)[1]) % remaining
        x_pad = tf.pad(x, [[0,0], [0, pad], [0,0]])
        return tf.reshape(x_pad, [tf.shape(x)[0], tf.shape(x_pad)[1]//remaining, x.shape[2]*remaining])
    
    if remaining > 1:
        hidden = tf.keras.layers.Lambda(pad_func)(hidden)

    hidden = tf.keras.layers.Dropout(args.dropout)(hidden)
    
    # Lógica de máscara para RNN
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
        if layer: hidden = tf.keras.layers.Add()([hidden, res_rnn])

    return tf.keras.Model(inputs=inputs, outputs=hidden, name="encoder")

def get_zeus_features(weights_path, image_path):
    """Carga Zeus, procesa imagen y retorna features."""
    if not os.path.exists(weights_path):
        return None, f"Pesos no encontrados: {weights_path}"

    # 1. Build
    encoder = build_zeus_encoder()
    
    # 2. Wrapper para carga
    inp = tf.keras.Input(shape=[192, None, 1], dtype=tf.float32, ragged=True)
    out = encoder(inp)
    wrapper = tf.keras.Model(inputs=inp, outputs=out)
    wrapper.encoder = encoder 
    
    # 3. Init dummy
    dummy = tf.zeros([1, 192, 100, 1])
    _ = wrapper(tf.RaggedTensor.from_tensor(dummy, ragged_rank=2))
    
    # 4. Load
    try:
        wrapper.load_weights(weights_path, by_name=True, skip_mismatch=True)
    except Exception as e:
        return None, str(e)

    # 5. Process Image
    img = tf.io.read_file(image_path)
    img = tf.io.decode_png(img, channels=1)
    img = tf.image.convert_image_dtype(img, tf.float32)
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    scale = 192.0 / tf.cast(h, tf.float32)
    new_w = tf.cast(tf.cast(w, tf.float32) * scale, tf.int32)
    img = tf.image.resize(img, [192, new_w])
    input_tensor = tf.RaggedTensor.from_tensor(img[tf.newaxis, ...], ragged_rank=2)
    
    # 6. Inference
    features = wrapper(input_tensor, training=False)
    return features.numpy(), "OK"

# ==========================================
# 2. MÓDULO SMT (PyTorch / ConvNeXt)
# ==========================================
def detect_smt_config(state_dict):
    """Detecta configuración de ConvNeXt basada en los pesos."""
    all_keys = list(state_dict.keys())
    
    # Detectar canales (RGB=3 o Grayscale=1)
    input_channels = 3
    for k in all_keys:
        if "patch_embeddings.weight" in k:
            input_channels = state_dict[k].shape[1]
            break
            
    # Detectar Stages
    stage_indices = set()
    for k in all_keys:
        match = re.search(r"stages\.(\d+)", k)
        if match: stage_indices.add(int(match.group(1)))
    sorted_stages = sorted(list(stage_indices))
    
    hidden_sizes = []
    depths = []
    
    for stage_idx in sorted_stages:
        stage_prefix = f"stages.{stage_idx}"
        # Dimensión
        dim = 96 # default tiny
        for k in all_keys:
            if stage_prefix in k and "norm.weight" in k:
                dim = state_dict[k].shape[0]
                break
        hidden_sizes.append(dim)
        # Profundidad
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
        num_stages=len(hidden_sizes), # Crucial correction
        patch_size=4
    )

def get_smt_features(repo_id, image_path):
    """Descarga SMT, detecta config, procesa imagen y retorna features."""
    try:
        # 1. Descargar Pesos
        try:
            path = hf_hub_download(repo_id=repo_id, filename="model.safetensors")
            state_dict = load_safetensors(path)
        except:
            path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")
            state_dict = torch.load(path, map_location="cpu")
            
        # 2. Detectar Arquitectura
        config = detect_smt_config(state_dict)
        
        # 3. Crear Modelo
        model = ConvNextModel(config)
        
        # 4. Limpiar Keys
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("encoder."):
                new_state_dict[k.replace("encoder.", "", 1)] = v
            else:
                new_state_dict[k] = v
        
        model.load_state_dict(new_state_dict, strict=False)
        
        # 5. Procesar Imagen
        image = Image.open(image_path)
        if config.num_channels == 1:
            image = image.convert("L")
            arr = np.array(image)
            tensor = torch.tensor(arr).float() / 255.0
            inputs = tensor.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
        else:
            image = image.convert("RGB")
            processor = AutoProcessor.from_pretrained("facebook/convnext-tiny-224")
            inputs = processor(images=image, return_tensors="pt")["pixel_values"]
            
        # 6. Inferencia
        with torch.no_grad():
            outputs = model(inputs)
            feat = outputs.last_hidden_state.numpy() # [B, C, H, W]
            
        # 7. Post-proceso para alineación: [B, C, H, W] -> [B, Time, Features]
        # Colapsar altura (mean) y transponer
        aligned_feat = feat.mean(axis=2).transpose(0, 2, 1)
        
        return aligned_feat, "OK"
        
    except Exception as e:
        return None, str(e)

# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print("\n" + "="*60)
    print("         SUITE DE EXTRACCIÓN DE ENCODERS (FUSA)")
    print("="*60)
    
    if not os.path.exists(IMAGE_PATH):
        print("❌ Error Fatal: La imagen de prueba no existe.")
        exit(1)

    results = []

    # --- 1. EJECUTAR ZEUS ---
    for name, path in ZEUS_MODELS.items():
        print(f"\n🔵 Procesando {name}...")
        start = time.time()
        feat, msg = get_zeus_features(path, IMAGE_PATH)
        dur = time.time() - start
        
        if feat is not None:
            print(f"   ✅ Éxito ({dur:.2f}s)")
            print(f"   ➜ Shape Aligner: {feat.shape} (Batch, Time, Dim)")
            results.append((name, feat.shape))
        else:
            print(f"   ❌ Error: {msg}")

    # --- 2. EJECUTAR SMT ---
    for name, repo in SMT_MODELS.items():
        print(f"\n🟠 Procesando {name}...")
        start = time.time()
        feat, msg = get_smt_features(repo, IMAGE_PATH)
        dur = time.time() - start
        
        if feat is not None:
            print(f"   ✅ Éxito ({dur:.2f}s)")
            print(f"   ➜ Shape Aligner: {feat.shape} (Batch, Time, Dim)")
            results.append((name, feat.shape))
        else:
            print(f"   ❌ Error: {msg}")

    print("\n" + "="*60)
    print("RESUMEN FINAL")
    print("="*60)
    for name, shape in results:
        print(f"{name:<20} -> {shape}")
    print("="*60)