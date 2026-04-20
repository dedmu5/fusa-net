#!/bin/bash

#############################################
# CONFIGURACIÓN GENERAL
#############################################

# Rutas (MANTENER IGUAL QUE EL RUN ANTERIOR)
TRAIN_SCRIPT="/tmp0/rfpozo/pdmx/fusa/training/train.py"
DATA_DIR="/tmp0/rfpozo/pdmx/datasets/dataset_FULL_filtered_30s_fast"
OUTPUT_DIR="./outputs/clsmart_residual_frozen_bn" # Directorio del run actual
PRECOMPUTED_DIR="./precomputed_full"

# === INTERVENCIÓN MANUAL (SNIPER STRATEGY) ===
# 1. Bajamos el LR de 1e-3 a 2e-4 (factor de 0.2, como el Scheduler)
LR=2e-4

# 2. Apuntamos al último checkpoint exitoso
RESUME_FROM="$OUTPUT_DIR/epoch_25"

# Parámetros de entrenamiento
WANDB_NAME="clsmart_batchnorm_fix_PHASE2" # Nuevo nombre para el tramo de fine-tuning
EPOCHS=150 # Para darle margen

# Configuración de Hardware (Mantener igual para resume)
BATCH_SIZE=1024
GRAD_ACCUM=1
NUM_WORKERS=8 

# ... (Resto de flags de arquitectura) ...
PROJECTION_DIM=1024
CLAMP_MAX=4.6
SAMPLES_PER_PIECE=1
ADAPTER_DROPOUT=0.0
NOISE_STD=0.0

#############################################
# CONFIGURACIÓN GPU
#############################################

export CUDA_VISIBLE_DEVICES=0
unset NCCL_BLOCKING_WAIT

#############################################
# EJECUCIÓN
#############################################

echo "========================================"
echo "  FUSA Training: PHASE 2 (LR DROP)"
echo "========================================"
echo "  > Récord Batido: 50%"
echo "  > Nuevo Learning Rate: $LR"
echo "  > Resuming from: $RESUME_FROM"
echo "========================================"

# Verificación de seguridad
if [ ! -d "$RESUME_FROM" ]; then
  echo "ERROR: No encuentro el checkpoint en $RESUME_FROM"
  echo "Asegúrate que la carpeta 'epoch_25' existe dentro de $OUTPUT_DIR"
  exit 1
fi

python "$TRAIN_SCRIPT" \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --wandb_run_name "$WANDB_NAME" \
    --use_precomputed \
    --precomputed_dir "$PRECOMPUTED_DIR" \
    --dataset_pct 1.0 \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --grad_accum_steps "$GRAD_ACCUM" \
    --num_workers "$NUM_WORKERS" \
    --save_interval 5 \
    --lr "$LR" \
    --projection_dim "$PROJECTION_DIM" \
    --clamp_logit_scale_max "$CLAMP_MAX" \
    --samples_per_piece "$SAMPLES_PER_PIECE" \
    --adapter_dropout "$ADAPTER_DROPOUT" \
    --input_feature_noise_std "$NOISE_STD" \
    --resume "$RESUME_FROM"