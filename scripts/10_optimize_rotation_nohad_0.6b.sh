MODEL_PATH="$1"
W_BITS="$2"
A_BITS="$3"
KV_BITS="$4"

torchrun --nnodes=1 --nproc_per_node=8 optimize_rotation.py \
--input_model "$MODEL_PATH" \
--output_rotation_path "/home/xa00428/paper/spinquant-qwen3/outputs/rotation/qwen3-0.6b-w${W_BITS}a${A_BITS}kv${KV_BITS}-nohad" \
--output_dir "/home/xa00428/paper/spinquant-qwen3/logs/rotation_train/qwen3-0.6b-w${W_BITS}a${A_BITS}kv${KV_BITS}-nohad" \
--logging_dir "/home/xa00428/paper/spinquant-qwen3/logs/rotation/qwen3-0.6b-w${W_BITS}a${A_BITS}kv${KV_BITS}-nohad" \
--per_device_train_batch_size 1\
--model_max_length 2048 \
--fp16 False \
--bf16 True \
--log_on_each_node False \
--logging_steps 1 \
--learning_rate 1.5 \
--weight_decay 0. \
--lr_scheduler_type "cosin" \
--gradient_checkpointing True \
--save_safetensors False \
--max_steps 100 \
--w_bits $2 \
--a_bits $3 \
--k_bits $4 \
--v_bits $4 \
--w_clip \
--a_asym \
--k_asym \
--v_asym \
--k_groupsize 128 \
--v_groupsize 128 \
--nohad
