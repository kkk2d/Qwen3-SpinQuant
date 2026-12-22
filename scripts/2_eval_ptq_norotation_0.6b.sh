#!/bin/bash

set -e

# ============================================================
# Qwen3-0.6B: GPTQ without rotation
# ============================================================

MODEL_PATH="/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

# Quantization configuration
W_BITS=4
A_BITS=8
KV_BITS=16

# Output directory
OUTPUT_DIR="./outputs/quantized/qwen3-0.6b-no-rotation-w${W_BITS}a${A_BITS}kv${KV_BITS}"

mkdir -p "$OUTPUT_DIR"

echo "================================================"
echo "Qwen3-0.6B GPTQ without rotation"
echo "================================================"
echo "Model: $MODEL_PATH"
echo "Weight bits: $W_BITS"
echo "Activation bits: $A_BITS"
echo "KV bits: $KV_BITS"
echo "Rotation: Disabled"
echo "================================================"

torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --master_port=29501 \
    ptq.py \
    --input_model "$MODEL_PATH" \
    --do_train False \
    --do_eval True \
    --per_device_eval_batch_size 4 \
    --model_max_length 2048 \
    --fp16 False \
    --bf16 True \
    --save_safetensors False \
    --w_bits "$W_BITS" \
    --a_bits "$A_BITS" \
    --k_bits "$KV_BITS" \
    --v_bits "$KV_BITS" \
    --w_clip \
    --a_asym \
    --k_asym \
    --v_asym \
    --k_groupsize 128 \
    --v_groupsize 128 \
    --output_dir "$OUTPUT_DIR"

echo "================================================"
echo "GPTQ evaluation finished."
echo "Output: $OUTPUT_DIR"
echo "================================================"
