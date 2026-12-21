python - <<'PY'
import torch
from transformers import AutoConfig

from train_utils.modeling_qwen3_quant import Qwen3ForCausalLM
from train_utils.quant_linear import QuantizeLinear
from utils import quant_utils

model_path = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

model = Qwen3ForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
    device_map="cpu",
)

layers = model.model.layers
layer = layers[0]

qlayers = quant_utils.find_qlayers(
    layer,
    layers=[torch.nn.Linear, QuantizeLinear],
)

targets = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.up_proj",
    "mlp.gate_proj",
    "mlp.down_proj",
]

print("\nFirst decoder layer:")
for name in targets:
    matches = [
        (n, m) for n, m in qlayers.items()
        if n.endswith(name) or n.endswith(name + ".module")
    ]
    print(name, "FOUND" if matches else "NOT FOUND")
    for n, m in matches:
        print("  ", n, type(m).__name__, tuple(m.weight.shape))

print("\nTotal matched linear layers:", len(qlayers))

assert all(
    any(n.endswith(name) or n.endswith(name + ".module") for n in qlayers)
    for name in targets
), "Some GPTQ target layers are missing!"

print("\nGPTQ layer discovery: PASS")
PY
