#!/usr/bin/env python3
import os
import time
import json
import re
import numpy as np
import tensorflow as tf
import torch
from PIL import Image
from transformers import ConvNextModel, ConvNextConfig
from huggingface_hub import hf_hub_download, utils
from safetensors.torch import load_file as load_safetensors

# Logs limpios
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3" 

IMAGE_PATH = "/tmp0/rfpozo/pdmx/datasets/dataset_FULL_filtered_30s_fast/images/Qma1ajMAiTnDeEy28EgDyqmqRSvPWmZoZayWa2duDKT7Qp_frag-1_note_delete.png"
REPO_ID = "antoniorv6/smt-camera-grandstaff"

def run_smt_final():
    print(f"\n🟠 EJECUCIÓN FINAL CORREGIDA PARA: {REPO_ID}")
    
    # 1. Descargar Pesos
    try:
        print("   Descargando model.safetensors...")
        weights_path = hf_hub_download(repo_id=REPO_ID, filename="model.safetensors")
        state_dict = load_safetensors(weights_path)
    except:
        print("   Safetensors no encontrado, probando bin...")
        weights_path = hf_hub_download(repo_id=REPO_ID, filename="pytorch_model.bin")
        state_dict = torch.load(weights_path, map_location="cpu")

    all_keys = list(state_dict.keys())
    
    # 2. RE-DETECCIÓN RÁPIDA (Ya sabemos los valores, pero hacemos dinámico)
    # Canales
    input_channels = 1 
    for k in all_keys:
        if "patch_embeddings.weight" in k:
            input_channels = state_dict[k].shape[1]
            break
    
    # Etapas
    stage_indices = set()
    for k in all_keys:
        match = re.search(r"stages\.(\d+)", k)
        if match: stage_indices.add(int(match.group(1)))
    sorted_stages = sorted(list(stage_indices))
    
    # Hidden Sizes y Depths
    hidden_sizes = []
    depths = []
    
    for stage_idx in sorted_stages:
        stage_prefix = f"stages.{stage_idx}"
        
        # Hidden Size (buscar cualquier tensor 'norm.weight' en esta etapa)
        dim = 64 # Fallback
        for k in all_keys:
            if stage_prefix in k and "norm.weight" in k:
                dim = state_dict[k].shape[0]
                break
        hidden_sizes.append(dim)
        
        # Depth (buscar bloque máximo)
        max_block = -1
        for k in all_keys:
            if stage_prefix in k:
                match = re.search(r"blocks\.(\d+)", k) or re.search(r"layers\.(\d+)", k)
                if match:
                    idx = int(match.group(1))
                    if idx > max_block: max_block = idx
        depths.append(max_block + 1)

    print(f"   ✅ Arquitectura Detectada:")
    print(f"      - Canales: {input_channels}")
    print(f"      - Stages:  {len(sorted_stages)}")
    print(f"      - Dims:    {hidden_sizes}")
    print(f"      - Depths:  {depths}")

    # 3. CONFIGURACIÓN CORREGIDA
    # Aquí estaba el error: por defecto num_stages=4. Lo forzamos a 3.
    config = ConvNextConfig(
        num_channels=input_channels,
        hidden_sizes=hidden_sizes,
        depths=depths,
        num_stages=len(hidden_sizes), # <--- CORRECCIÓN CLAVE
        patch_size=4
    )
    
    model = ConvNextModel(config)
    
    # 4. LIMPIEZA DE CLAVES
    new_state_dict = {}
    for k, v in state_dict.items():
        # Quitamos "encoder." inicial
        if k.startswith("encoder."):
            new_key = k.replace("encoder.", "", 1)
            new_state_dict[new_key] = v
        else:
            new_state_dict[k] = v
            
    # 5. CARGAR PESOS
    print("   Cargando pesos al modelo...")
    # strict=False es necesario porque ignoramos el decoder
    model.load_state_dict(new_state_dict, strict=False)
    print("   ✅ Pesos cargados.")
    
    # 6. INFERENCIA
    # Procesamiento manual (Grayscale)
    image = Image.open(IMAGE_PATH).convert("L") 
    
    # Convertir a tensor [1, 1, H, W]
    img_arr = np.array(image)
    img_tensor = torch.tensor(img_arr).float() / 255.0
    inputs = img_tensor.unsqueeze(0).unsqueeze(0)
    
    t0 = time.time()
    with torch.no_grad():
        outputs = model(inputs)
        feat = outputs.last_hidden_state
        
    dt = time.time() - t0
    feat_np = feat.numpy()
    
    print(f"   ✅ ÉXITO. Shape de salida: {feat_np.shape}")
    print(f"   (Batch, Channels, Height, Width)")
    
    if len(feat_np.shape) == 4:
        # [Batch, Channels, H, W] -> [Batch, W, Channels]
        # Promediamos en altura para tener secuencia temporal
        aligned = feat_np.mean(axis=2).transpose(0, 2, 1)
        print(f"   ➜ Shape final para Alineación: {aligned.shape} (Batch, Time, Features)")

if __name__ == "__main__":
    if not os.path.exists(IMAGE_PATH):
        print("❌ Imagen no encontrada")
        exit(1)
    run_smt_final()