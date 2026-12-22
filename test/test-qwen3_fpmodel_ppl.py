CUDA_VISIBLE_DEVICES=9 torchrun \
    --nnodes=1 \
    --nproc_per_node=1 \
    ptq.py \
    --input_model /home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B \
    --do_train False \
    --do_eval True \
    --per_device_eval_batch_size 4 \
    --model_max_length 2048 \
    --fp16 False \
    --bf16 True \
    --save_safetensors False \
    --w_bits 16 \
    --a_bits 16 \
    --k_bits 16 \
    --v_bits 16 \
    --seed 0
