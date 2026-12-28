
# coding=utf-8
import os
import glob
import csv
import argparse
from types import SimpleNamespace

import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils.fuse_norm_utils import fuse_layer_norms
from eval_utils.rotation_utils import rotate_model


MODEL_PATH = "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"
DATASET_DIR = "/home/xa00428/datasets/wikitext-2-raw-v1"

LAYER_INDEX = 3
SEQ_LEN = 2048


def get_stats(x):
    """Calculate activation statistics."""

    x = x.detach().float()

    flat_min_idx = torch.argmin(x)
    flat_max_idx = torch.argmax(x)
    flat_abs_idx = torch.argmax(torch.abs(x))

    min_idx = torch.unravel_index(flat_min_idx, x.shape)
    max_idx = torch.unravel_index(flat_max_idx, x.shape)
    abs_idx = torch.unravel_index(flat_abs_idx, x.shape)

    return {
        "Min": x.min().item(),
        "Min_Batch": min_idx[0].item(),
        "Min_Token": min_idx[1].item(),
        "Min_Hidden": min_idx[2].item(),

        "Max": x.max().item(),
        "Max_Batch": max_idx[0].item(),
        "Max_Token": max_idx[1].item(),
        "Max_Hidden": max_idx[2].item(),

        "MaxAbs": x.abs().max().item(),
        "MaxAbs_Batch": abs_idx[0].item(),
        "MaxAbs_Token": abs_idx[1].item(),
        "MaxAbs_Hidden": abs_idx[2].item(),

        "Token0_Hidden35": x[0, 0, 35].item(),
    }


def register_hooks(model, model_name, results):

    layer = model.model.layers[LAYER_INDEX]

    def make_hook(norm_name):

        def hook(module, inputs):

            x = inputs[0]

            stats = get_stats(x)

            results.append({
                "Model": model_name,
                "Layer": LAYER_INDEX,
                "Norm": norm_name,
                **stats
            })

        return hook

    handles = []

    handles.append(
        layer.input_layernorm.register_forward_pre_hook(
            make_hook("input_layernorm.input")
        )
    )

    handles.append(
        layer.post_attention_layernorm.register_forward_pre_hook(
            make_hook("post_attention_layernorm.input")
        )
    )

    return handles


def load_wikitext_input(tokenizer, dataset_dir):

    parquet_files = glob.glob(
        os.path.join(dataset_dir, "**", "*.parquet"),
        recursive=True
    )

    if not parquet_files:
        raise FileNotFoundError(
            f"No parquet files found in {dataset_dir}"
        )

    # Prefer the test split, if available.
    test_files = [
        f for f in parquet_files
        if "test" in os.path.basename(f).lower()
    ]

    if test_files:
        parquet_files = test_files

    print("\nDataset files:")
    for f in parquet_files:
        print(f)

    frames = [pd.read_parquet(f) for f in parquet_files]
    df = pd.concat(frames, ignore_index=True)

    if "text" not in df.columns:
        raise ValueError(
            f"'text' column not found. Columns: {df.columns.tolist()}"
        )

    texts = df["text"].fillna("").astype(str).tolist()
    full_text = "\n\n".join(texts)

    # Tokenize without adding BOS/EOS automatically.
    encoded = tokenizer(
        full_text,
        return_tensors="pt",
        add_special_tokens=False
    )

    input_ids = encoded["input_ids"][:, :SEQ_LEN]

    if input_ids.shape[1] < SEQ_LEN:
        raise ValueError(
            f"Not enough tokens: {input_ids.shape[1]}"
        )

    print("\n========== Input Verification ==========")
    print("Input shape:", tuple(input_ids.shape))
    print("Token 0 ID:", input_ids[0, 0].item())
    print(
        "Token 0 decoded:",
        repr(tokenizer.decode([input_ids[0, 0].item()]))
    )

    if input_ids[0, 0].item() != 271:
        print(
            "[WARNING] Token 0 is not ID 271. "
            "This input may differ from your previous diagnosis."
        )

    return input_ids.cuda()


def load_model(model_name):

    print(f"\nLoading {model_name}...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    model = model.cuda()
    model.eval()

    return model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--rotation-path",
        type=str,
        required=True,
        help="Path to optimized R.bin"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs/activation_distribution"
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if not os.path.isfile(args.rotation_path):
        raise FileNotFoundError(args.rotation_path)

    torch.manual_seed(0)

    # --------------------------------------------------
    # 1. Load tokenizer and identical input
    # --------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True
    )

    input_ids = load_wikitext_input(
        tokenizer,
        DATASET_DIR
    )

    # --------------------------------------------------
    # 2. Load original FP model
    # --------------------------------------------------

    model_fp = load_model("Original FP")

    # --------------------------------------------------
    # 3. Load rotated FP model
    # --------------------------------------------------

    model_rotated = load_model("Rotated FP")

    print("\n========== Apply RMSNorm Fusion ==========")

    fuse_layer_norms(model_rotated)

    print("\n========== Load R1 + R2 Rotation ==========")

    rotation_args = SimpleNamespace(
        optimized_rotation_path=args.rotation_path,
        nohad=True,
    )

    rotate_model(model_rotated, rotation_args)

    model_rotated.eval()

    # --------------------------------------------------
    # 4. Register Layer 3 hooks
    # --------------------------------------------------

    activation_results = []

    hooks_fp = register_hooks(
        model_fp,
        "Original_FP",
        activation_results
    )

    hooks_rotated = register_hooks(
        model_rotated,
        "Rotated_FP_R1R2",
        activation_results
    )

    # --------------------------------------------------
    # 5. Forward original FP model
    # --------------------------------------------------

    print("\n========== Original FP Forward ==========")

    with torch.inference_mode():
        _ = model_fp(
            input_ids=input_ids,
            use_cache=False
        )

    # --------------------------------------------------
    # 6. Forward rotated FP model
    # --------------------------------------------------

    print("\n========== Rotated FP Forward ==========")

    with torch.inference_mode():
        _ = model_rotated(
            input_ids=input_ids,
            use_cache=False
        )

    # --------------------------------------------------
    # 7. Remove hooks
    # --------------------------------------------------

    for h in hooks_fp + hooks_rotated:
        h.remove()

    # --------------------------------------------------
    # 8. Save CSV
    # --------------------------------------------------

    csv_path = os.path.join(
        args.output_dir,
        "layer3_activation_comparison.csv"
    )

    fieldnames = [
        "Model",
        "Layer",
        "Norm",

        "Min",
        "Min_Batch",
        "Min_Token",
        "Min_Hidden",

        "Max",
        "Max_Batch",
        "Max_Token",
        "Max_Hidden",

        "MaxAbs",
        "MaxAbs_Batch",
        "MaxAbs_Token",
        "MaxAbs_Hidden",

        "Token0_Hidden35"
    ]

    with open(csv_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(activation_results)

    # --------------------------------------------------
    # 9. Print comparison
    # --------------------------------------------------

    print("\n")
    print("=" * 75)
    print("       LAYER 3 ACTIVATION DISTRIBUTION COMPARISON")
    print("=" * 75)

    for item in activation_results:

        print("\nModel:", item["Model"])
        print("Norm:", item["Norm"])

        print(
            f"Min: {item['Min']:.4f} "
            f"(Token={item['Min_Token']}, "
            f"Hidden={item['Min_Hidden']})"
        )

        print(
            f"Max: {item['Max']:.4f} "
            f"(Token={item['Max_Token']}, "
            f"Hidden={item['Max_Hidden']})"
        )

        print(
            f"MaxAbs: {item['MaxAbs']:.4f} "
            f"(Token={item['MaxAbs_Token']}, "
            f"Hidden={item['MaxAbs_Hidden']})"
        )

        print(
            "Token 0 / Hidden 35:",
            f"{item['Token0_Hidden35']:.4f}"
        )

    print("\nCSV saved to:", csv_path)

    # --------------------------------------------------
    # 10. Release GPU memory
    # --------------------------------------------------

    del model_fp
    del model_rotated
    torch.cuda.empty_cache()

    print("\nFinished.")


if __name__ == "__main__":
    main()
