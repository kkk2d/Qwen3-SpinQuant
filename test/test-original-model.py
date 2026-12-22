cd /home/xa00428/paper/spinquant/SpinQuant

CUDA_VISIBLE_DEVICES=2 python - <<'PY'
import torch
from transformers import AutoModelForCausalLM

model_path = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)

print("\n========== Final RMSNorm ==========")

norm = model.model.norm

print("Module:", norm)
print("Class:", norm.__class__.__name__)
print("Weight shape:", norm.weight.shape)
print("Weight mean:", norm.weight.float().mean().item())
print("Weight std:", norm.weight.float().std().item())
print("Weight min:", norm.weight.float().min().item())
print("Weight max:", norm.weight.float().max().item())

print("\n========== LM Head ==========")
print("lm_head shape:", model.lm_head.weight.shape)

print("\n========== Embedding ==========")
print("Embedding shape:", model.model.embed_tokens.weight.shape)

print("==================================")
PY
