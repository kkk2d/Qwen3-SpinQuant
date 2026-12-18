cd /home/xa00428/paper/spinquant/SpinQuant

source /home/xa00428/paper/spinquant-qwen3/py39-qwen3/bin/activate

python - <<'PY'
import torch
from transformers import AutoModelForCausalLM
from train_utils.quant_linear import QuantizeLinear
from utils import quant_utils

model_path = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
    trust_remote_code=True,
    local_files_only=True,
)

# 与 PTQ 流程一致：先添加 activation wrapper
quant_utils.add_actquant(model)

layer = model.model.layers[0]

full = quant_utils.find_qlayers(
    layer,
    layers=[
        torch.nn.Linear,
        QuantizeLinear,
    ],
)

print("\nGPTQ target layers:")
for name, module in full.items():
    print(
        name,
        type(module).__name__,
        tuple(module.weight.shape),
    )

expected = [
    "self_attn.k_proj.module",
    "self_attn.v_proj.module",
    "self_attn.q_proj.module",
    "self_attn.o_proj.module",
    "mlp.up_proj.module",
    "mlp.gate_proj.module",
    "mlp.down_proj.module",
]

missing = [name for name in expected if name not in full]

print("\nTotal Linear layers:", len(full))
print("Missing layers:", missing)

assert len(full) == 7, (
    f"Expected 7 target layers, but found {len(full)}"
)
assert not missing, f"Missing layers: {missing}"

print("\nGPTQ target layer check PASSED!")
PY
