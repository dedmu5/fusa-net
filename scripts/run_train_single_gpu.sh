#!/bin/bash

#############################################
# CONFIGURACIÓN GENERAL
#############################################

# Rutas
TRAIN_SCRIPT="/tmp0/rfpozo/pdmx/fusa/training/train.py"
DATA_DIR="/tmp0/rfpozo/pdmx/datasets/dataset_FULL_filtered_30s_fast"
OUTPUT_DIR="./outputs/clsmart_full_robust_v2_fixed"
PRECOMPUTED_DIR="./precomputed_full_2"

# Parámetros de entrenamiento
WANDB_NAME="clsmart_full_robust_v2_fixed"
DATASET_PCT=1.0
EPOCHS=100
BATCH_SIZE=1024        # Batch para el entrenamiento (backprop)
GEN_BATCH_SIZE=32    # Batch para la extracción (cache) - AUMENTADO
GRAD_ACCUM=2
NUM_WORKERS=16        # Sube esto si tienes muchos cores (ej. 24)
SAVE_INTERVAL=5
LR=5e-5
CLAMP_MAX=4.6
SAMPLES_PER_PIECE=1
ADAPTER_DROPOUT=0.2
NOISE_STD=0.02

#############################################
# CONFIGURACIÓN NCCL 
#############################################
export NCCL_BLOCKING_WAIT=1
export TORCH_NCCL_BLOCKING_WAIT=1
export NCCL_TIMEOUT=3600
export NCCL_DEBUG=INFO
export PYTHONFAULTHANDLER=1

#############################################
# EJECUCIÓN
#############################################

echo "========================================"
echo "  FUSA Training Launcher (Optimized)"
echo "========================================"

python "$TRAIN_SCRIPT" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --wandb_run_name "$WANDB_NAME" \
    --use_precomputed \
    --precomputed_dir "$PRECOMPUTED_DIR" \
    --dataset_pct "$DATASET_PCT" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --generation_batch_size "$GEN_BATCH_SIZE" \
    --grad_accum_steps "$GRAD_ACCUM" \
    --num_workers "$NUM_WORKERS" \
    --save_interval "$SAVE_INTERVAL" \
    --lr "$LR" \
    --clamp_logit_scale_max "$CLAMP_MAX" \
    --samples_per_piece "$SAMPLES_PER_PIECE" \
    --adapter_dropout "$ADAPTER_DROPOUT" \
    --input_feature_noise_std "$NOISE_STD"

echo
echo "========================================"
echo " Entrenamiento Finalizado"
echo " Logs y checkpoints en: $OUTPUT_DIR"
echo "========================================"