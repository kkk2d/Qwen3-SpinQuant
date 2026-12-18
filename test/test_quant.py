python - <<'PY'
import torch
from train_utils.modeling_qwen3_quant import Qwen3ForCausalLM
from utils import quant_utils

model_path = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

model = Qwen3ForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)

quant_utils.add_actquant(model)

layer = model.model.layers[0]

qlayers = quant_utils.find_qlayers(
    layer,
    layers=[torch.nn.Linear],
)

print("Model type:", model.config.model_type)
print("Head dim:", model.config.head_dim)
print("Number of decoder layers:", len(model.model.layers))

print("\nGPTQ target layers:")
for name in qlayers:
    print(name)

print("\nTotal Linear layers:", len(qlayers))

expected = [
    "self_attn.k_proj.module",
    "self_attn.v_proj.module",
    "self_attn.q_proj.module",
    "self_attn.o_proj.module",
    "mlp.up_proj.module",
    "mlp.gate_proj.module",
    "mlp.down_proj.module",
]

missing = [name for name in expected if name not in qlayers]

if missing:
    print("\nMissing layers:", missing)
else:
    print("\nAll expected GPTQ layers found.")
PY
