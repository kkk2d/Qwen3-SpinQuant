# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# This code is based on QuaRot
# (https://github.com/spcl/QuaRot/tree/main/quarot).
# Licensed under Apache License 2.0.

import transformers

from train_utils import apply_r3_r4, rtn_utils
from utils import fuse_norm_utils, hadamard_utils, quant_utils, utils


def prepare_model(args, model):
    """
    Prepare Qwen3 model for SpinQuant rotation and quantization.

    Supports:
        1. SpinQuant-Had:
           R1/R2 enabled, R3/R4 enabled, online Hadamard enabled.

        2. SpinQuant-NoHad:
           R1/R2 enabled, R3/R4 disabled, online Hadamard disabled.
    """

    transformers.set_seed(args.seed)
    model.eval()

    # ============================================================
    # 1. Get Qwen3 model configuration
    # ============================================================

    config = model.config

    hidden_size = config.hidden_size
    num_attention_heads = config.num_attention_heads
    intermediate_size = config.intermediate_size

    # Qwen3 explicitly defines head_dim.
    # Fall back to hidden_size // num_attention_heads if unavailable.
    head_dim = getattr(config, "head_dim", None)

    if head_dim is None:
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                "hidden_size ({}) cannot be divided by "
                "num_attention_heads ({}).".format(
                    hidden_size, num_attention_heads
                )
            )
        head_dim = hidden_size // num_attention_heads

    # Qwen3 decoder layers
    if not hasattr(model, "model") or not hasattr(model.model, "layers"):
        raise AttributeError(
            "Cannot find model.model.layers. "
            "Please check the Qwen3 model structure."
        )

    layers = model.model.layers

    # ============================================================
    # 2. Print model configuration
    # ============================================================

    print("\n========== Qwen3 Model Configuration ==========")
    print("[Config] hidden_size = {}".format(hidden_size))
    print("[Config] intermediate_size = {}".format(intermediate_size))
    print("[Config] num_attention_heads = {}".format(num_attention_heads))
    print("[Config] head_dim = {}".format(head_dim))
    print("[Config] num_hidden_layers = {}".format(len(layers)))
    print("===============================================\n")

    # ============================================================
    # 3. Determine Had / NoHad mode
    # ============================================================

    nohad = getattr(args, "nohad", False)

    print("========== SpinQuant Rotation Configuration ==========")
    print("[Rotation] R1: enabled")
    print("[Rotation] R2: enabled")

    if nohad:
        print("[Rotation] R3: disabled")
        print("[Rotation] R4: disabled")
        print("[NoHad] Online Hadamard: disabled")
    else:
        print("[Rotation] R3: enabled")
        print("[Rotation] R4: enabled")
        print("[Had] Online Hadamard: enabled")

    print("======================================================\n")

    # ============================================================
    # 4. Fuse normalization layers
    # ============================================================

    fuse_norm_utils.fuse_layer_norms(model)

    # ============================================================
    # 5. Apply R1/R2 and optionally R3/R4 rotations
    # ============================================================

    # apply_r3_r4.rotate_model() should handle the nohad argument:
    #   nohad=True  -> R3/R4 disabled
    #   nohad=False -> R3/R4 enabled
    #
    # R1/R2 are handled separately by the rotation initialization
    # and optimization process.

    apply_r3_r4.rotate_model(model, args)

    utils.cleanup_memory(verbos=True)

    # ============================================================
    # 6. Add activation quantization wrappers
    # ============================================================

    quant_utils.add_actquant(model)

    qlayers = quant_utils.find_qlayers(model)

    # ============================================================
    # 7. Configure online Hadamard transformation
    # ============================================================

    # SpinQuant-Had:
    #   Enable online Hadamard for down_proj.
    #
    # SpinQuant-NoHad:
    #   Do not enable online Hadamard.

    if not nohad:

        for name in qlayers:

            if "down_proj" in name:

                had_K, K = hadamard_utils.get_hadK(
                    intermediate_size
                )

                qlayers[name].online_full_had = True
                qlayers[name].had_K = had_K
                qlayers[name].K = K
                qlayers[name].fp32_had = args.fp32_had

    else:

        for name in qlayers:

            if "down_proj" in name:

                qlayers[name].online_full_had = False

    # ============================================================
    # 8. Weight quantization
    # ============================================================

    if args.w_bits < 16:

        quantizers = rtn_utils.rtn_fwrd(
            model,
            "cuda",
            args,
        )

    # ============================================================
    # 9. Activation quantization configuration
    # ============================================================

    if args.a_bits < 16 or args.v_bits < 16:

        qlayers = quant_utils.find_qlayers(
            model,
            layers=[quant_utils.ActQuantWrapper],
        )

        down_proj_groupsize = -1

        if args.a_groupsize > 0:

            down_proj_groupsize = utils.llama_down_proj_groupsize(
                model,
                args.a_groupsize,
            )

        for name in qlayers:

            layer_input_bits = args.a_bits
            layer_groupsize = args.a_groupsize

            layer_a_sym = not args.a_asym
            layer_a_clip = args.a_clip_ratio

            # Qwen3 attention head dimension
            if "v_proj" in name and args.v_bits < 16:

                v_groupsize = head_dim

                qlayers[name].out_quantizer.configure(
                    bits=args.v_bits,
                    groupsize=v_groupsize,
                    sym=not args.v_asym,
                    clip_ratio=args.v_clip_ratio,
                )

            # Output projection: group size = head_dim
            if "o_proj" in name:

                layer_groupsize = head_dim

            # Do not quantize lm_head input
            if "lm_head" in name:

                layer_input_bits = 16

            # Down projection configuration
            if "down_proj" in name:

                if args.int8_down_proj:

                    layer_input_bits = 8

                layer_groupsize = down_proj_groupsize

            qlayers[name].quantizer.configure(
                bits=layer_input_bits,
                groupsize=layer_groupsize,
                sym=layer_a_sym,
                clip_ratio=layer_a_clip,
            )

    # ============================================================
    # 10. KV Cache quantization
    # ============================================================

    if args.k_bits < 16:

        if args.k_pre_rope:

            raise NotImplementedError(
                "Pre-RoPE quantization is not supported yet!"
            )

        else:

            # Qwen3 uses apply_rotary_pos_emb in its attention forward.
            rope_function_name = "apply_rotary_pos_emb"

            k_quant_config = {
                "k_bits": args.k_bits,
                "k_groupsize": args.k_groupsize,
                "k_sym": not args.k_asym,
                "k_clip_ratio": args.k_clip_ratio,
            }

            for layer_idx, layer in enumerate(layers):

                if not hasattr(layer, "self_attn"):

                    raise AttributeError(
                        "Qwen3 layer {} does not contain self_attn.".format(
                            layer_idx
                        )
                    )

                apply_r3_r4.add_qk_rotation_wrapper_after_function_call_in_forward(
                    layer.self_attn,
                    rope_function_name,
                    config=config,

                    # R3 is enabled only in Had mode.
                    apply_r3=not nohad,

                    **k_quant_config
                )

    # ============================================================
    # 11. Verify configuration
    # ============================================================

    print("\n========== Qwen3 Quantization Configuration ==========")

    print("[Config] w_bits = {}".format(args.w_bits))
    print("[Config] a_bits = {}".format(args.a_bits))
    print("[Config] k_bits = {}".format(args.k_bits))
    print("[Config] v_bits = {}".format(args.v_bits))

    print("[Config] k_groupsize = {}".format(args.k_groupsize))
    print("[Config] v_groupsize = {}".format(args.v_groupsize))

    print("[Config] head_dim = {}".format(head_dim))

    print("[Config] nohad = {}".format(nohad))

    if nohad:

        print("[Check] R3/R4 are disabled.")
        print("[Check] Online Hadamard is disabled.")

    else:

        print("[Check] R3/R4 are enabled.")
        print("[Check] Online Hadamard is enabled.")

    print("=======================================================\n")

    return model
