
# coding=utf-8

import os
import glob

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# 1. Model paths
# ============================================================

MODEL_PATH_A = (
    "/home/xa00428/model/Qwen3-0.6B/Qwen3-0.6B"
)

# Change this path to your rotated or modified model.
MODEL_PATH_B = (
    "/path/to/your/rotated_qwen3_model"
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

OUTPUT_DIR = "./outputs/3d_activation"

# Plot downsampling:
# Keep every 4th token and every 2nd hidden dimension.
TOKEN_STEP = 4
HIDDEN_STEP = 2


# ============================================================
# 4. Load WikiText-2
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
            f"No parquet files found: {DATASET_DIR}"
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

    texts = (
        df["text"]
        .fillna("")
        .astype(str)
        .tolist()
    )

    full_text = "\n\n".join(texts)

    encoded = tokenizer(
        full_text,
        return_tensors="pt",
        add_special_tokens=False
    )

    input_ids = encoded["input_ids"][:, :SEQ_LEN]

    if input_ids.shape[1] < SEQ_LEN:
        raise ValueError("Not enough tokens.")

    token0_id = input_ids[0, 0].item()

    print("\n========== Input Verification ==========")
    print("Input shape:", tuple(input_ids.shape))
    print("Token 0 ID:", token0_id)
    print(
        "Token 0 decoded:",
        repr(tokenizer.decode([token0_id]))
    )

    if token0_id != 271:
        raise ValueError(
            "Token 0 is not ID 271. "
            "Please use the same input sample as your previous diagnosis."
        )

    return input_ids.cuda()


# ============================================================
# 5. Load model
# ============================================================

def load_model(model_path, model_name):

    print(f"\nLoading {model_name}")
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

    return model


# ============================================================
# 6. Capture Layer 3 activations
# ============================================================

def capture_layer3_activations(model, model_name, input_ids):

    results = {}

    layer = model.model.layers[LAYER_INDEX]

    def make_hook(name):

        def hook(module, inputs):

            x = inputs[0]

            # Save complete activation tensor on CPU.
            results[name] = (
                x.detach()
                .float()
                .squeeze(0)
                .cpu()
                .numpy()
            )

            print(
                f"[Captured] {model_name} | "
                f"{name} | Shape: {results[name].shape}"
            )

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

    with torch.inference_mode():

        _ = model(
            input_ids=input_ids,
            use_cache=False
        )

    for handle in handles:
        handle.remove()

    return results


# ============================================================
# 7. Plot 3D activation distribution
# ============================================================

def plot_3d_activation(data_a, data_b, norm_name):

    fig = plt.figure(figsize=(18, 13))

    datasets = [
        (data_a, "Model A - Original FP"),
        (data_b, "Model B - Modified FP")
    ]

    for i, (data, title) in enumerate(datasets):

        # Select token and hidden dimensions for plotting.
        token_indices = np.arange(
            0, data.shape[0], TOKEN_STEP
        )

        # Ensure Hidden Dimension 35 is included.
        hidden_indices = np.arange(
            0, data.shape[1], HIDDEN_STEP
        )

        hidden_indices = np.unique(
            np.append(hidden_indices, 35)
        )

        sampled = data[
            token_indices[:, None],
            hidden_indices[None, :]
        ]

        X, Y = np.meshgrid(
            hidden_indices,
            token_indices
        )

        ax = fig.add_subplot(
            2, 1, i + 1,
            projection="3d"
        )

        surface = ax.plot_surface(
            X,
            Y,
            sampled,
            cmap="coolwarm",
            linewidth=0,
            antialiased=True,
            rstride=1,
            cstride=1
        )

        ax.set_title(
            title,
            fontsize=14,
            pad=15
        )

        ax.set_xlabel(
            "Hidden Dimension",
            labelpad=10
        )

        ax.set_ylabel(
            "Token Position",
            labelpad=10
        )

        ax.set_zlabel(
            "Activation Value",
            labelpad=10
        )

        # Symmetric logarithmic scale makes ordinary values
        # and extreme outliers easier to inspect together.
        ax.set_zscale(
            "symlog",
            linthresh=10
        )

        ax.view_init(
            elev=28,
            azim=-55
        )

        fig.colorbar(
            surface,
            ax=ax,
            shrink=0.55,
            pad=0.08,
            label="Activation Value"
        )

    fig.suptitle(
        f"Layer {LAYER_INDEX} | {norm_name}",
        fontsize=17,
        y=0.98
    )

    plt.tight_layout()

    filename = (
        norm_name.replace(".", "_")
        + "_3d_comparison.png"
    )

    save_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("[Saved]", save_path)


# ============================================================
# 8. Main
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    if not os.path.isdir(MODEL_PATH_A):
        raise FileNotFoundError(MODEL_PATH_A)

    if not os.path.isdir(MODEL_PATH_B):
        raise FileNotFoundError(MODEL_PATH_B)

    # --------------------------------------------------------
    # Tokenizer and input
    # --------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH_A,
        local_files_only=True,
        trust_remote_code=True
    )

    input_ids = load_wikitext_input(tokenizer)

    # --------------------------------------------------------
    # Model A
    # --------------------------------------------------------

    model_a = load_model(
        MODEL_PATH_A,
        "Model A"
    )

    activation_a = capture_layer3_activations(
        model_a,
        "Model A",
        input_ids
    )

    del model_a
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Model B
    # --------------------------------------------------------

    model_b = load_model(
        MODEL_PATH_B,
        "Model B"
    )

    activation_b = capture_layer3_activations(
        model_b,
        "Model B",
        input_ids
    )

    del model_b
    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # Save raw activation arrays
    # --------------------------------------------------------

    np.savez_compressed(
        os.path.join(
            OUTPUT_DIR,
            "layer3_activation_data.npz"
        ),
        model_a_input=activation_a["input_layernorm.input"],
        model_b_input=activation_b["input_layernorm.input"],
        model_a_post=activation_a["post_attention_layernorm.input"],
        model_b_post=activation_b["post_attention_layernorm.input"]
    )

    # --------------------------------------------------------
    # Plot input_layernorm
    # --------------------------------------------------------

    plot_3d_activation(
        activation_a["input_layernorm.input"],
        activation_b["input_layernorm.input"],
        "input_layernorm.input"
    )

    # --------------------------------------------------------
    # Plot post_attention_layernorm
    # --------------------------------------------------------

    plot_3d_activation(
        activation_a["post_attention_layernorm.input"],
        activation_b["post_attention_layernorm.input"],
        "post_attention_layernorm.input"
    )

    del input_ids
    torch.cuda.empty_cache()

    print("\n========== Finished ==========")
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
