
# coding=utf-8

import os
import glob
import csv
import argparse

import torch
import pandas as pd

from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# 1. Model paths
# ============================================================

MODEL_PATH_A = (
    "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"
)

# Change this path to compare another modified model.
MODEL_PATH_B = (
    "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"
)


# ============================================================
# 2. Dataset configuration
# ============================================================

DATASET_DIR = (
    "/home/xa00428/datasets/wikitext-2-raw-v1"
)

SEQ_LEN = 2048


# ============================================================
# 3. Activation configuration
# ============================================================

LAYER_INDEX = 3

OUTPUT_DIR = "./outputs/activation_distribution"


# ============================================================
# 4. Calculate activation statistics
# ============================================================

def get_activation_stats(x):

    x = x.detach().float()

    min_idx = torch.unravel_index(
        torch.argmin(x),
        x.shape
    )

    max_idx = torch.unravel_index(
        torch.argmax(x),
        x.shape
    )

    max_abs_idx = torch.unravel_index(
        torch.argmax(torch.abs(x)),
        x.shape
    )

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
        "MaxAbs_Batch": max_abs_idx[0].item(),
        "MaxAbs_Token": max_abs_idx[1].item(),
        "MaxAbs_Hidden": max_abs_idx[2].item(),

        "Token0_Hidden35": x[0, 0, 35].item(),

    }


# ============================================================
# 5. Register Layer 3 hooks
# ============================================================

def register_layer3_hooks(model, model_name, results):

    layer = model.model.layers[LAYER_INDEX]

    def make_hook(norm_name):

        def hook(module, inputs):

            x = inputs[0]

            stats = get_activation_stats(x)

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


# ============================================================
# 6. Load WikiText-2 input
# ============================================================

def load_wikitext_input(tokenizer):

    parquet_files = glob.glob(
        os.path.join(
            DATASET_DIR,
            "**",
            "*.parquet"
        ),
        recursive=True
    )

    if not parquet_files:

        raise FileNotFoundError(
            f"No parquet files found in {DATASET_DIR}"
        )

    test_files = [

        f for f in parquet_files

        if "test" in os.path.basename(f).lower()

    ]

    if test_files:
        parquet_files = test_files

    frames = [

        pd.read_parquet(f)

        for f in parquet_files

    ]

    df = pd.concat(
        frames,
        ignore_index=True
    )

    if "text" not in df.columns:

        raise ValueError(
            f"Dataset has no text column: {df.columns.tolist()}"
        )

    texts = df["text"].fillna("").astype(str).tolist()

    full_text = "\n\n".join(texts)

    encoded = tokenizer(

        full_text,

        return_tensors="pt",

        add_special_tokens=False

    )

    input_ids = encoded["input_ids"][:, :SEQ_LEN]

    if input_ids.shape[1] < SEQ_LEN:

        raise ValueError(
            "Not enough tokens in WikiText-2."
        )

    print("\n========== Input Verification ==========")

    print("Input shape:", tuple(input_ids.shape))

    token0_id = input_ids[0, 0].item()

    print("Token 0 ID:", token0_id)

    print(
        "Token 0 decoded:",
        repr(tokenizer.decode([token0_id]))
    )

    if token0_id != 271:

        print(
            "[WARNING] Token 0 is not ID 271. "
            "This differs from the previous diagnosis input."
        )

    return input_ids.cuda()


# ============================================================
# 7. Load model directly from path
# ============================================================

def load_model(model_path, model_name):

    print("\nLoading:", model_name)

    print("Path:", model_path)

    if not os.path.isdir(model_path):

        raise FileNotFoundError(model_path)

    model = AutoModelForCausalLM.from_pretrained(

        model_path,

        torch_dtype=torch.bfloat16,

        device_map={"": "cuda"},

        local_files_only=True,

        trust_remote_code=True,

        attn_implementation="eager"

    )

    model.eval()

    print("Model loaded successfully.")

    print(
        "Number of layers:",
        len(model.model.layers)
    )

    print(
        "Hidden size:",
        model.config.hidden_size
    )

    return model


# ============================================================
# 8. Main
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    if MODEL_PATH_A == MODEL_PATH_B:

        raise ValueError(
            "MODEL_PATH_A and MODEL_PATH_B are identical. "
            "Please set two different model paths."
        )

    # --------------------------------------------------------
    # Load tokenizer
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(

        MODEL_PATH_A,

        local_files_only=True,

        trust_remote_code=True

    )

    # --------------------------------------------------------
    # Load identical input
    # --------------------------------------------------------

    input_ids = load_wikitext_input(tokenizer)

    # --------------------------------------------------------
    # Load two models
    # --------------------------------------------------------

    model_a = load_model(
        MODEL_PATH_A,
        "Model A - Original FP"
    )

    model_b = load_model(
        MODEL_PATH_B,
        "Model B - Modified FP"
    )

    # --------------------------------------------------------
    # Register hooks
    # --------------------------------------------------------

    results = []

    hooks_a = register_layer3_hooks(
        model_a,
        "Model_A",
        results
    )

    hooks_b = register_layer3_hooks(
        model_b,
        "Model_B",
        results
    )

    # --------------------------------------------------------
    # Model A forward
    # --------------------------------------------------------

    print("\n========== Model A Forward ==========")

    with torch.inference_mode():

        _ = model_a(

            input_ids=input_ids,

            use_cache=False

        )

    # --------------------------------------------------------
    # Model B forward
    # --------------------------------------------------------

    print("\n========== Model B Forward ==========")

    with torch.inference_mode():

        _ = model_b(

            input_ids=input_ids,

            use_cache=False

        )

    # --------------------------------------------------------
    # Remove hooks
    # --------------------------------------------------------

    for h in hooks_a + hooks_b:

        h.remove()

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    csv_path = os.path.join(

        OUTPUT_DIR,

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

    with open(

        csv_path,

        "w",

        newline=""

    ) as f:

        writer = csv.DictWriter(

            f,

            fieldnames=fieldnames

        )

        writer.writeheader()

        writer.writerows(results)

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n")
    print("=" * 75)

    print("LAYER 3 ACTIVATION COMPARISON")

    print("=" * 75)

    for item in results:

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

    print("\nResults saved to:")
    print(csv_path)

    # --------------------------------------------------------
    # Release memory
    # --------------------------------------------------------

    del model_a
    del model_b

    del input_ids

    torch.cuda.empty_cache()

    print("\nFinished.")


if __name__ == "__main__":

    main()
