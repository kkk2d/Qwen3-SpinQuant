
# coding=utf-8
# Qwen3-0.6B RMSNorm activation diagnosis
#
# Statistics:
# 1. RMSNorm input/output max absolute activation
# 2. Token index and hidden dimension of global maximum
# 3. Token 0, hidden dimension 35 activation
# 4. Maximum activation at token 0
# 5. Maximum activation of hidden dimension 35
#
# Original FP model. No R.bin is loaded.

import os
import csv
import torch
import pandas as pd

from transformers import AutoModelForCausalLM, AutoTokenizer


# ============================================================
# Configuration
# ============================================================

MODEL_PATH = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"

DATASET_PATH = (
    "/home/xa00428/datasets/"
    "wikitext-2-raw-v1/test-00000-of-00001.parquet"
)

OUTPUT_DIR = "./outputs/rmsnorm_diagnosis"

OUTPUT_CSV = os.path.join(
    OUTPUT_DIR,
    "rmsnorm_detailed_stats.csv"
)

SEQ_LEN = 2048
NUM_SAMPLES = 8

DEVICE = "cuda"
DTYPE = torch.bfloat16

TARGET_TOKEN = 0
TARGET_HIDDEN = 35


# ============================================================
# Load WikiText-2
# ============================================================

def load_calibration_data(tokenizer):

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_parquet(DATASET_PATH)

    text = "\n\n".join(
        str(x)
        for x in df["text"].tolist()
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

        samples.append(
            input_ids[:, start:end]
        )

    if len(samples) == 0:
        raise RuntimeError(
            "No valid samples generated."
        )

    print(f"[Data] Samples: {len(samples)}")
    print(f"[Data] Sequence length: {SEQ_LEN}")

    return samples


# ============================================================
# Activation statistics
# ============================================================

def calculate_stats(x):

    x = x.detach().float()

    abs_x = x.abs()

    flat_index = abs_x.argmax().item()

    max_abs = abs_x.max().item()

    if x.ndim == 3:

        batch_size, seq_len, hidden_size = x.shape

        batch_index = (
            flat_index // (seq_len * hidden_size)
        )

        token_index = (
            flat_index // hidden_size
        ) % seq_len

        hidden_index = (
            flat_index % hidden_size
        )

        # Token 0, hidden dimension 35
        if seq_len > TARGET_TOKEN and hidden_size > TARGET_HIDDEN:

            target_value = x[
                0, TARGET_TOKEN, TARGET_HIDDEN
            ].item()

            token0_max = x[
                0, TARGET_TOKEN, :
            ].abs().max().item()

            hidden35_max = x[
                :, :, TARGET_HIDDEN
            ].abs().max().item()

        else:

            target_value = float("nan")
            token0_max = float("nan")
            hidden35_max = float("nan")

    else:

        batch_index = -1
        token_index = -1
        hidden_index = -1

        target_value = float("nan")
        token0_max = float("nan")
        hidden35_max = float("nan")

    return {
        "max_abs": max_abs,
        "token_index": int(token_index),
        "hidden_index": int(hidden_index),
        "batch_index": int(batch_index),
        "token0_dim35": target_value,
        "token0_max": token0_max,
        "hidden35_max": hidden35_max,
        "shape": str(tuple(x.shape)),
    }


# ============================================================
# Hook registration
# ============================================================

def register_rmsnorm_hooks(model):

    stats = {}
    handles = []

    def make_pre_hook(name):

        def hook(module, inputs):

            x = inputs[0]

            stats[name + ".input"] = calculate_stats(x)

        return hook

    def make_forward_hook(name):

        def hook(module, inputs, output):

            y = output[0] if isinstance(output, tuple) else output

            stats[name + ".output"] = calculate_stats(y)

        return hook

    # Decoder layers
    for layer_idx, layer in enumerate(model.model.layers):

        for norm_name in [
            "input_layernorm",
            "post_attention_layernorm",
        ]:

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
# Merge statistics across samples
# ============================================================

def update_global_stats(global_stats, current_stats):

    for name, current in current_stats.items():

        if name not in global_stats:

            global_stats[name] = current.copy()

        else:

            # Update global maximum and its location
            if current["max_abs"] > global_stats[name]["max_abs"]:

                for key in [
                    "max_abs",
                    "token_index",
                    "hidden_index",
                    "batch_index",
                    "shape",
                ]:
                    global_stats[name][key] = current[key]

            # Maximum absolute value of token0/dim35
            for key in [
                "token0_max",
                "hidden35_max",
            ]:

                if current[key] > global_stats[name][key]:

                    global_stats[name][key] = current[key]

            # Keep target value from the sample with largest
            # absolute activation at token0/dim35
            if abs(current["token0_dim35"]) > abs(
                global_stats[name]["token0_dim35"]
            ):

                global_stats[name]["token0_dim35"] = (
                    current["token0_dim35"]
                )


# ============================================================
# Print statistics
# ============================================================

def print_results(global_stats):

    print("\n")
    print("=" * 145)
    print("Qwen3-0.6B RMSNorm Detailed Activation Statistics")
    print("=" * 145)

    header = (
        f"{'Module':48s}"
        f"{'MaxAbs':>12s}"
        f"{'Token':>9s}"
        f"{'Hidden':>9s}"
        f"{'Token0-D35':>14s}"
        f"{'Token0-Max':>14s}"
        f"{'Hidden35-Max':>15s}"
    )

    print(header)
    print("-" * 145)

    for name in sorted(global_stats.keys()):

        item = global_stats[name]

        print(
            f"{name:48s}"
            f"{item['max_abs']:12.2f}"
            f"{item['token_index']:9d}"
            f"{item['hidden_index']:9d}"
            f"{item['token0_dim35']:14.2f}"
            f"{item['token0_max']:14.2f}"
            f"{item['hidden35_max']:15.2f}"
        )

    print("=" * 145)


# ============================================================
# Save CSV
# ============================================================

def save_csv(global_stats):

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
            "token0_dim35",
            "token0_max",
            "hidden35_max",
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
                item["token0_dim35"],
                item["token0_max"],
                item["hidden35_max"],
                item["shape"],
            ])

    print(f"\n[Saved] {OUTPUT_CSV}")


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
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )

    # --------------------------------------------------------
    # Model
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
    # Hooks
    # --------------------------------------------------------

    stats, handles = register_rmsnorm_hooks(model)

    # --------------------------------------------------------
    # Dataset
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
                f"[Forward] "
                f"{sample_idx + 1}/{len(samples)} completed."
            )

    # --------------------------------------------------------
    # Remove hooks
    # --------------------------------------------------------

    for handle in handles:
        handle.remove()

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print_results(global_stats)

    save_csv(global_stats)

    print("\n[Done]")


if __name__ == "__main__":
    main()
