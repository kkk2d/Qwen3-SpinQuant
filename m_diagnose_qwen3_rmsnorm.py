# 这个脚本针对你的 Qwen3-0.6B，完成以下工作：
# 1. 加载本地原始 Qwen3-0.6B FP 模型。
# 2. 使用 WikiText-2 测试数据进行前向推理。
# 3. 通过 Hook 统计 28 层中两个 RMSNorm 的输入和输出最大绝对值。
# 4. 统计最后一个 RMSNorm 的输入和输出最大绝对值。
# 5. 输出每个位置的最大值、发生最大值的 Token 和 Hidden Dimension。
# 6. 保存统计结果为 CSV 文件。
# 这里先测试没有加载 R.bin 的原始 FP 模型，避免混淆旋转前后的结果。


# coding=utf-8
# Diagnose Qwen3 RMSNorm input/output activation outliers.
# Original FP model, without loading R.bin.

import os
import csv
import torch
import torch.nn as nn

from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Configuration
# ============================================================

MODEL_PATH = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

OUTPUT_DIR = "./outputs/rmsnorm_diagnosis"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "rmsnorm_max_stats.csv")

# Use a short sequence first; increase after verifying the script.
SEQ_LEN = 2048
NUM_SAMPLES = 8

DEVICE = "cuda"
DTYPE = torch.bfloat16

# Local WikiText-2 test file
DATASET_PATH = (
    "/home/xa00428/datasets/"
    "wikitext-2-raw-v1/test-00000-of-00001.parquet"
)


# ============================================================
# Load WikiText-2
# ============================================================

def load_calibration_data(tokenizer):
    import pandas as pd

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset file not found: {DATASET_PATH}"
        )

    df = pd.read_parquet(DATASET_PATH)

    text = "\n\n".join(
        str(x) for x in df["text"].tolist()
        if isinstance(x, str) and len(x.strip()) > 0
    )

    encoded = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    )

    input_ids = encoded.input_ids

    samples = []
    for i in range(NUM_SAMPLES):
        start = i * SEQ_LEN
        end = start + SEQ_LEN

        if end > input_ids.shape[1]:
            break

        samples.append(input_ids[:, start:end])

    if len(samples) == 0:
        raise RuntimeError(
            "No valid calibration samples were generated."
        )

    print(f"[Data] Number of samples: {len(samples)}")
    print(f"[Data] Sequence length: {SEQ_LEN}")

    return samples


# ============================================================
# RMSNorm Hook
# ============================================================

def register_rmsnorm_hooks(model):

    stats = {}
    handles = []

    def get_max_info(x):
        x = x.detach().float()

        abs_x = x.abs()
        flat_index = abs_x.argmax().item()

        max_value = abs_x.max().item()

        # Qwen3 RMSNorm input/output:
        # usually [batch, sequence, hidden_size]
        if x.ndim == 3:
            batch_size, seq_len, hidden_size = x.shape

            token_index = (
                flat_index // hidden_size
            ) % seq_len

            hidden_index = (
                flat_index % hidden_size
            )

            batch_index = (
                flat_index // (seq_len * hidden_size)
            )

        else:
            token_index = -1
            hidden_index = -1
            batch_index = -1

        return {
            "max_abs": max_value,
            "token_index": token_index,
            "hidden_index": hidden_index,
            "batch_index": batch_index,
            "shape": str(tuple(x.shape)),
        }

    def make_pre_hook(name):
        def hook(module, inputs):
            x = inputs[0]
            stats[name + ".input"] = get_max_info(x)
        return hook

    def make_forward_hook(name):
        def hook(module, inputs, output):
            y = output[0] if isinstance(output, tuple) else output
            stats[name + ".output"] = get_max_info(y)
        return hook

    # All decoder layers
    for layer_idx, layer in enumerate(model.model.layers):

        norm_names = [
            "input_layernorm",
            "post_attention_layernorm",
        ]

        for norm_name in norm_names:

            norm = getattr(layer, norm_name)

            name = f"layer_{layer_idx}.{norm_name}"

            handles.append(
                norm.register_forward_pre_hook(
                    make_pre_hook(name)
                )
            )

            handles.append(
                norm.register_forward_hook(
                    make_forward_hook(name)
                )
            )

    # Final RMSNorm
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

    return stats, handles


# ============================================================
# Update global maximum across samples
# ============================================================

def update_global_stats(global_stats, current_stats):

    for name, current in current_stats.items():

        if name not in global_stats:
            global_stats[name] = current.copy()

        elif current["max_abs"] > global_stats[name]["max_abs"]:
            global_stats[name] = current.copy()


# ============================================================
# Main
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 70)
    print("Qwen3-0.6B RMSNorm Activation Diagnosis")
    print("=" * 70)

    print(f"[Model] {MODEL_PATH}")
    print(f"[Device] {DEVICE}")
    print(f"[Dtype] {DTYPE}")

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=DTYPE,
        device_map={"": DEVICE},
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    model.eval()

    print("[Model] Loaded successfully.")
    print(f"[Model] Type: {model.__class__.__name__}")
    print(f"[Model] Layers: {len(model.model.layers)}")

    # --------------------------------------------------------
    # Register hooks
    # --------------------------------------------------------

    stats, handles = register_rmsnorm_hooks(model)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    samples = load_calibration_data(tokenizer)

    global_stats = {}

    # --------------------------------------------------------
    # Forward
    # --------------------------------------------------------

    print("\n[Forward] Starting inference...")

    with torch.inference_mode():

        for sample_idx, input_ids in enumerate(samples):

            input_ids = input_ids.to(DEVICE)

            model(
                input_ids=input_ids,
                use_cache=False,
            )

            update_global_stats(
                global_stats,
                stats,
            )

            print(
                f"[Forward] Sample "
                f"{sample_idx + 1}/{len(samples)} completed."
            )

    # --------------------------------------------------------
    # Remove hooks
    # --------------------------------------------------------

    for handle in handles:
        handle.remove()

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n")
    print("=" * 110)
    print("RMSNorm Maximum Absolute Activation Statistics")
    print("=" * 110)

    print(
        f"{'Module':48s} "
        f"{'Max Abs':>14s} "
        f"{'Token':>10s} "
        f"{'Hidden':>10s}"
    )

    print("-" * 110)

    for name in sorted(global_stats.keys()):

        item = global_stats[name]

        print(
            f"{name:48s} "
            f"{item['max_abs']:14.4f} "
            f"{item['token_index']:10d} "
            f"{item['hidden_index']:10d}"
        )

    print("=" * 110)

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "module",
            "max_abs",
            "token_index",
            "hidden_index",
            "batch_index",
            "shape",
        ])

        for name in sorted(global_stats.keys()):

            item = global_stats[name]

            writer.writerow([
                name,
                item["max_abs"],
                item["token_index"],
                item["hidden_index"],
                item["batch_index"],
                item["shape"],
            ])

    print(f"\n[Saved] {OUTPUT_CSV}")
    print("[Done]")


if __name__ == "__main__":
    main()
