python - <<'PY'
import torch
from transformers import AutoTokenizer

from train_utils.modeling_qwen3_quant import Qwen3ForCausalLM

model_path = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(
    model_path,
    local_files_only=True,
)

model = Qwen3ForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    local_files_only=True,
)

print("Model class:", type(model).__name__)
print("Model type:", model.config.model_type)
print("Hidden size:", model.config.hidden_size)
print("Number of layers:", len(model.model.layers))
print("Tokenizer:", type(tokenizer).__name__)

assert model.config.model_type == "qwen3"
assert len(model.model.layers) == 28
assert model.config.hidden_size == 1024

print("Qwen3 loading: PASS")
PY
