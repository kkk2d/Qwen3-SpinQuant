CUDA_VISIBLE_DEVICES=2 torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    --master_port=29502 \
    ptq.py \
    --input_model /home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B \
    --output_dir outputs/fp_baseline/qwen3-0.6b \
    --bf16 True \
    --w_bits 16 \
    --a_bits 16 \
    --k_bits 16 \
    --v_bits 16 \
    --seed 0 \
    2>&1 | tee logs/qwen3_0.6b_bf16_ppl.log
