python - <<'PY'
import torch
import torch.nn as nn

from train_utils.modeling_qwen3_quant import Qwen3ForCausalLM
from utils import quant_utils

model_path = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

print("=" * 70)
print("1. Load Qwen3")
print("=" * 70)

model = Qwen3ForCausalLM.from_pretrained(
    model_path,
    dtype=torch.bfloat16,
    local_files_only=True,
)

layer = model.model.layers[0]

print("\nModel class:", type(model))
print("Decoder layer class:", type(layer))

print("\n" + "=" * 70)
print("2. Check Linear layers BEFORE add_actquant")
print("=" * 70)

before = {
    name: module
    for name, module in layer.named_modules()
    if isinstance(module, nn.Linear)
}

print("Linear count:", len(before))

for name, module in before.items():
    print(name, type(module))

print("\n" + "=" * 70)
print("3. Run add_actquant")
print("=" * 70)

quant_utils.add_actquant(model)

layer = model.model.layers[0]

print("\n" + "=" * 70)
print("4. Check important modules AFTER add_actquant")
print("=" * 70)

target_names = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]

for name in target_names:
    module = layer

    try:
        for part in name.split("."):
            module = getattr(module, part)

        print("\n", name)
        print("  type:", type(module))
        print("  is nn.Linear:", isinstance(module, nn.Linear))

        if hasattr(module, "module"):
            print("  inner type:", type(module.module))
            print(
                "  inner is nn.Linear:",
                isinstance(module.module, nn.Linear),
            )

    except AttributeError:
        print("\n", name, "NOT FOUND")

print("\n" + "=" * 70)
print("5. Check find_qlayers")
print("=" * 70)

all_layers = quant_utils.find_qlayers(layer)

print("\nfind_qlayers(layer):", len(all_layers))

for name, module in all_layers.items():
    print(name, type(module))

linear_layers = quant_utils.find_qlayers(
    layer,
    layers=[nn.Linear],
)

print("\nfind_qlayers(layer, layers=[nn.Linear]):",
      len(linear_layers))

for name, module in linear_layers.items():
    print(name, type(module))

print("\n" + "=" * 70)
print("6. All modules containing proj")
print("=" * 70)

for name, module in layer.named_modules():
    if "proj" in name:
        print(name, type(module))

print("\nDiagnostic finished.")
PY
