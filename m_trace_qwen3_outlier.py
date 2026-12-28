
# coding=utf-8
import os
import glob
import csv

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# Configuration
# ============================================================

MODEL_PATH = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

DATASET_DIR = "/home/xa00428/datasets/wikitext-2-raw-v1"

SEQ_LEN = 2048

# 固定使用第几个 2048-token 样本
SAMPLE_INDEX = 0

# 重点追踪的位置
TARGET_TOKEN = 0
TARGET_HIDDEN = 35

OUTPUT_DIR = "./outputs/outlier_trace"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# Load WikiText-2
# ============================================================

parquet_files = sorted(
    glob.glob(os.path.join(DATASET_DIR, "*.parquet"))
)

if not parquet_files:
    raise FileNotFoundError(
        f"No parquet files found in {DATASET_DIR}"
    )

# 使用 test 数据
test_files = [
    f for f in parquet_files
    if "test" in os.path.basename(f).lower()
]

if not test_files:
    raise FileNotFoundError(
        "Cannot find WikiText-2 test parquet file."
    )

df = pd.read_parquet(test_files[0])

if "text" not in df.columns:
    raise ValueError(f"Unexpected columns: {df.columns.tolist()}")

text = "\n\n".join(
    str(x) for x in df["text"].tolist()
    if x is not None
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
    trust_remote_code=True,
)

encoded = tokenizer(
    text,
    return_tensors="pt",
    add_special_tokens=False,
)

all_input_ids = encoded["input_ids"]

start = SAMPLE_INDEX * SEQ_LEN
end = start + SEQ_LEN

if end > all_input_ids.shape[1]:
    raise ValueError(
        f"Not enough tokens: total={all_input_ids.shape[1]}, "
        f"requested end={end}"
    )

input_ids = all_input_ids[:, start:end]

print("=" * 70)
print("Input sample information")
print("=" * 70)
print("Sample index:", SAMPLE_INDEX)
print("Input shape:", tuple(input_ids.shape))
print("Token 0 ID:", input_ids[0, 0].item())
print(
    "Token 0 decoded:",
    repr(tokenizer.decode([input_ids[0, 0].item()]))
)
print(
    "First 10 tokens:",
    tokenizer.convert_ids_to_tokens(
        input_ids[0, :10].tolist()
    )
)


# ============================================================
# Load Qwen3
# ============================================================

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map={"": "cuda:0"},
    local_files_only=True,
    trust_remote_code=True,
    attn_implementation="eager",
)

model.eval()

input_ids = input_ids.to("cuda:0")
attention_mask = torch.ones_like(input_ids)


# ============================================================
# Statistics
# ============================================================

records = {}


def get_tensor(output):
    """Extract tensor from module output."""
    if isinstance(output, torch.Tensor):
        return output

    if isinstance(output, (tuple, list)):
        for item in output:
            if isinstance(item, torch.Tensor):
                return item

    raise TypeError(
        f"Cannot extract tensor from output type: {type(output)}"
    )


def calculate_stats(x):
    """
    x shape: [batch, seq_len, hidden_size]
    """
    x = get_tensor(x).detach().float()

    if x.ndim != 3:
        raise ValueError(
            f"Expected 3D tensor, got shape={tuple(x.shape)}"
        )

    abs_x = x.abs()

    # Global maximum
    flat_idx = abs_x.reshape(-1).argmax().item()
    max_value = x.reshape(-1)[flat_idx].item()

    B, S, H = x.shape

    batch_idx = flat_idx // (S * H)
    token_idx = (flat_idx % (S * H)) // H
    hidden_idx = flat_idx % H

    # Fixed coordinate: batch 0, token 0, hidden 35
    target_value = x[
        0, TARGET_TOKEN, TARGET_HIDDEN
    ].item()

    # Maximum absolute value at token 0
    token0_max = abs_x[0, TARGET_TOKEN, :].max().item()

    # Maximum absolute value at hidden dimension 35
    hidden35_max = abs_x[:, :, TARGET_HIDDEN].max().item()

    return {
        "max_abs": abs(max_value),
        "max_signed": max_value,
        "max_batch": batch_idx,
        "max_token": token_idx,
        "max_hidden": hidden_idx,
        "token0_hidden35": target_value,
        "token0_max_abs": token0_max,
        "hidden35_max_abs": hidden35_max,
    }


# ============================================================
# Register hooks
# ============================================================

handles = []


def make_pre_hook(name):
    def hook(module, inputs):
        x = get_tensor(inputs)
        records[name + ".input"] = calculate_stats(x)

    return hook


def make_forward_hook(name):
    def hook(module, inputs, output):
        y = get_tensor(output)
        records[name + ".output"] = calculate_stats(y)

    return hook


layers = model.model.layers

print("\nNumber of decoder layers:", len(layers))

for layer_idx, layer in enumerate(layers):

    modules = {
        "input_layernorm": layer.input_layernorm,
        "post_attention_layernorm": layer.post_attention_layernorm,
    }

    for module_name, module in modules.items():

        name = f"layer_{layer_idx}.{module_name}"

        handles.append(
            module.register_forward_pre_hook(
                make_pre_hook(name)
            )
        )

        handles.append(
            module.register_forward_hook(
                make_forward_hook(name)
            )
        )


# Final norm
if hasattr(model.model, "norm"):
    final_norm = model.model.norm

    handles.append(
        final_norm.register_forward_pre_hook(
            make_pre_hook("final_norm")
        )
    )

    handles.append(
        final_norm.register_forward_hook(
            make_forward_hook("final_norm")
        )
    )


# ============================================================
# Forward
# ============================================================

print("\nRunning one fixed sample...")

with torch.inference_mode():
    _ = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )

for handle in handles:
    handle.remove()


# ============================================================
# Print results
# ============================================================

print("\n" + "=" * 110)
print("OUTLIER TRACE: FIXED SAMPLE")
print("=" * 110)

header = (
    f"{'Layer':<8}"
    f"{'Module':<28}"
    f"{'Stage':<8}"
    f"{'MaxAbs':>10}"
    f"{'MaxToken':>10}"
    f"{'MaxHidden':>11}"
    f"{'Token0-D35':>14}"
    f"{'Token0-Max':>12}"
    f"{'Hidden35-Max':>14}"
)

print(header)
print("-" * 110)

for layer_idx in range(len(layers)):

    for module_name in [
        "input_layernorm",
        "post_attention_layernorm",
    ]:

        name = f"layer_{layer_idx}.{module_name}"

        for stage in ["input", "output"]:

            key = name + "." + stage
            s = records[key]

            print(
                f"{layer_idx:<8}"
                f"{module_name:<28}"
                f"{stage:<8}"
                f"{s['max_abs']:>10.1f}"
                f"{s['max_token']:>10}"
                f"{s['max_hidden']:>11}"
                f"{s['token0_hidden35']:>14.1f}"
                f"{s['token0_max_abs']:>12.1f}"
                f"{s['hidden35_max_abs']:>14.1f}"
            )


# ============================================================
# Save CSV
# ============================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "fixed_sample_outlier_trace.csv"
)

with open(csv_path, "w", newline="") as f:

    fieldnames = [
        "layer",
        "module",
        "stage",
        "max_abs",
        "max_signed",
        "max_batch",
        "max_token",
        "max_hidden",
        "token0_hidden35",
        "token0_max_abs",
        "hidden35_max_abs",
    ]

    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for key, stats in records.items():

        parts = key.split(".")
        layer_name = parts[0]
        module_name = parts[1] if len(parts) == 3 else "final_norm"
        stage = parts[-1]

        row = {
            "layer": layer_name,
            "module": module_name,
            "stage": stage,
        }

        row.update(stats)
        writer.writerow(row)


print("\nSaved:", csv_path)
print("Done.")
