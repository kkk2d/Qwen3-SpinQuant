mkdir -p logs
mkdir -p outputs/quantized/qwen3-0.6b-gptq-test

torchrun \
    --nproc_per_node=1 \
    --master_port=29501 \
    ptq.py \
    --model /home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B \
    --output_dir outputs/quantized/qwen3-0.6b-gptq-test \
    --w_bits 4 \
    --a_bits 16 \
    --k_bits 16 \
    --v_bits 16 \
    --w_groupsize 128 \
    --nsamples 8 \
    --seed 0 \
    --percdamp 0.01 \
    --bf16 True \
    2>&1 | tee logs/qwen3_gptq_8samples.log
