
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

import os

import torch
import transformers

from eval_utils import gptq_utils, rotation_utils
from utils import (
    data_utils,
    fuse_norm_utils,
    hadamard_utils,
    quant_utils,
    utils,
)
from utils.convert_to_executorch import (
    sanitize_checkpoint_from_spinquant,
    write_model_llama,
)


def ptq_model(args, model, model_args=None):

    transformers.set_seed(args.seed)
    model.eval()

    # ---------------------------------------------------------
    # 0. Debug: verify actual loaded files and arguments
    # ---------------------------------------------------------

    print("\n========== PTQ Runtime Debug ==========", flush=True)

    print(
        "[Debug] eval_utils/main.py:",
        os.path.abspath(__file__),
        flush=True,
    )

    print(
        "[Debug] rotation_utils.py:",
        os.path.abspath(rotation_utils.__file__),
        flush=True,
    )

    print(
        "[Debug] nohad:",
        getattr(args, "nohad", False),
        flush=True,
    )

    print(
        "[Debug] rotate:",
        args.rotate,
        flush=True,
    )

    print(
        "[Debug] w_bits:",
        args.w_bits,
        flush=True,
    )

    print(
        "[Debug] a_bits:",
        args.a_bits,
        flush=True,
    )

    print(
        "[Debug] k_bits:",
        args.k_bits,
        flush=True,
    )

    print(
        "[Debug] v_bits:",
        args.v_bits,
        flush=True,
    )

    print("=======================================\n", flush=True)

    # ---------------------------------------------------------
    # 1. Rotation
    # ---------------------------------------------------------

    if args.rotate:

        fuse_norm_utils.fuse_layer_norms(model)

        rotation_utils.rotate_model(model, args)

        utils.cleanup_memory(verbos=True)

        quant_utils.add_actquant(model)

        # -----------------------------------------------------
        # R4 Online Hadamard
        #
        # SpinQuant-Had:
        #   Enable online Hadamard on down_proj.
        #
        # SpinQuant-NoHad:
        #   Disable online Hadamard completely.
        # -----------------------------------------------------

        if not getattr(args, "nohad", False):

            qlayers = quant_utils.find_qlayers(
                model,
                layers=[quant_utils.ActQuantWrapper],
            )

            for name, layer in qlayers.items():

                if "down_proj" in name:

                    had_K, K = hadamard_utils.get_hadK(
                        model.config.intermediate_size
                    )

                    layer.online_full_had = True
                    layer.had_K = had_K
                    layer.K = K
                    layer.fp32_had = args.fp32_had

            print(
                "[Had] Online R4 Hadamard is enabled.",
                flush=True,
            )

        else:

            print(
                "[NoHad] Online R4 Hadamard is disabled.",
                flush=True=True if False else True,
            )

        # -----------------------------------------------------
        # Verify online_full_had status
        # -----------------------------------------------------

        qlayers = quant_utils.find_qlayers(
            model,
            layers=[quant_utils.ActQuantWrapper],
        )

        down_proj_count = 0

        for name, layer in qlayers.items():

            if "down_proj" in name:

                down_proj_count += 1

                print(
                    f"[Check] {name}: "
                    f"online_full_had="
                    f"{getattr(layer, 'online_full_had', 'NOT_FOUND')}",
                    flush=True,
                )

        print(
            f"[Check] Total down_proj wrappers: {down_proj_count}",
            flush=True,
        )

    else:

        # No rotation: add activation wrappers only.
        quant_utils.add_actquant(model)

    # ---------------------------------------------------------
    # 2. Weight quantization
    # ---------------------------------------------------------

    if args.w_bits < 16:

        save_dict = {}

        if args.load_qmodel_path:

            assert args.rotate, (
                "Model should be rotated to load a quantized model!"
            )

            assert not args.save_qmodel_path, (
                "Cannot save a quantized model if it is already loaded!"
            )

            print(
                "Load quantized model from ",
                args.load_qmodel_path,
                flush=True,
            )

            save_dict = torch.load(args.load_qmodel_path)

            model.load_state_dict(save_dict["model"])

        elif not args.w_rtn:

            # GPTQ Weight Quantization
            trainloader = data_utils.get_wikitext2(
                nsamples=args.nsamples,
                seed=args.seed,
                model=model_args.input_model,
                seqlen=2048,
                eval_mode=False,
            )

            if args.export_to_et:

                # Quantize embedding and lm_head with RTN.
                quantizers = gptq_utils.rtn_fwrd(
                    model,
                    "cuda",
                    args,
                    custom_layers=[
                        model.model.embed_tokens,
                        model.lm_head,
                    ],
                )

            # GPTQ for transformer layers.
            quantizers = gptq_utils.gptq_fwrd(
                model,
                trainloader,
                "cuda",
                args,
            )

            save_dict["w_quantizers"] = quantizers

        else:

            # RTN Weight Quantization
            quantizers = gptq_utils.rtn_fwrd(
                model,
                "cuda",
                args,
            )

            save_dict["w_quantizers"] = quantizers

        if args.save_qmodel_path:

            save_dict["model"] = model.state_dict()

            if args.export_to_et:

                save_dict = write_model_llama(
                    model.state_dict(),
                    model.config,
                    num_shards=1,
                )[0]

                save_dict = sanitize_checkpoint_from_spinquant(
                    save_dict,
                    group_size=args.w_groupsize,
                )

            torch.save(
                save_dict,
                args.save_qmodel_path,
            )

    # ---------------------------------------------------------
    # 3. Activation quantization
    # ---------------------------------------------------------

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

        for name, layer in qlayers.items():

            layer_input_bits = args.a_bits
            layer_groupsize = args.a_groupsize
            layer_a_sym = not args.a_asym
            layer_a_clip = args.a_clip_ratio

            num_heads = model.config.num_attention_heads
            model_dim = model.config.hidden_size

            # Qwen3 has an independent config.head_dim.
            head_dim = getattr(
                model.config,
                "head_dim",
                model_dim // num_heads,
            )

            if "v_proj" in name and args.v_bits < 16:

                v_groupsize = head_dim

                layer.out_quantizer.configure(
                    bits=args.v_bits,
                    groupsize=v_groupsize,
                    sym=not args.v_asym,
                    clip_ratio=args.v_clip_ratio,
                )

            if "o_proj" in name:

                layer_groupsize = head_dim

            if "lm_head" in name:

                layer_input_bits = 16

            if "down_proj" in name:

                if args.int8_down_proj:

                    layer_input_bits = 8

                layer_groupsize = down_proj_groupsize

            layer.quantizer.configure(
                bits=layer_input_bits,
                groupsize=layer_groupsize,
                sym=layer_a_sym,
                clip_ratio=layer_a_clip,
            )

    # ---------------------------------------------------------
    # 4. KV Cache quantization
    # ---------------------------------------------------------

    print("\n========== KV Cache Configuration ==========", flush=True)

    print(
        f"[Debug] k_bits = {args.k_bits}",
        flush=True,
    )

    print(
        f"[Debug] v_bits = {args.v_bits}",
        flush=True,
    )

    print(
        f"[Debug] nohad = {getattr(args, 'nohad', False)}",
        flush=True,
    )

    print(
        f"[Debug] k_pre_rope = {args.k_pre_rope}",
        flush=True,
    )

    # ---------------------------------------------------------
    # K Cache quantization and R3
    #
    # If k_bits < 16:
    #   Install QKRotationWrapper.
    #
    #   NoHad:
    #       use_r3=False
    #       K Cache quantization remains enabled.
    #
    #   Had:
    #       use_r3=True
    #
    # If k_bits >= 16:
    #   No K Cache quantization is required.
    #   QKRotationWrapper is not installed.
    #   Therefore R3 is not applied.
    # ---------------------------------------------------------

    if args.k_bits < 16:

        if args.k_pre_rope:

            raise NotImplementedError(
                "Pre-RoPE quantization is not supported yet!"
            )

        rope_function_name = "apply_rotary_pos_emb"

        layers = model.model.layers

        k_quant_config = {
            "k_bits": args.k_bits,
            "k_groupsize": args.k_groupsize,
            "k_sym": not args.k_asym,
            "k_clip_ratio": args.k_clip_ratio,
        }

        # -----------------------------------------------------
        # R3 control
        # -----------------------------------------------------

        use_r3 = not getattr(args, "nohad", False)

        print(
            f"[KV Cache] R3 Hadamard: "
            f"{'enabled' if use_r3 else 'disabled'}",
            flush=True,
        )

        print(
            f"[KV Cache] K Cache quantization: "
            f"{args.k_bits}-bit",
            flush=True,
        )

        for idx, layer in enumerate(layers):

            rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(
                layer.self_attn,
                rope_function_name,
                config=model.config,
                use_r3=use_r3,
                **k_quant_config,
            )

        print(
            f"[KV Cache] Installed QK wrappers: {len(layers)}",
            flush=True,
        )

    else:

        print(
            "[KV Cache] K Cache is 16-bit. "
            "No K Cache quantization wrapper is required.",
            flush=True,
        )

        print(
            "[KV Cache] R3 Hadamard is not applied "
            "because QKRotationWrapper is not installed.",
            flush=True,
        )

    # ---------------------------------------------------------
    # V Cache information
    # ---------------------------------------------------------

    if args.v_bits < 16:

        print(
            f"[KV Cache] V Cache quantization: "
            f"{args.v_bits}-bit",
            flush=True,
        )

    else:

        print(
            "[KV Cache] V Cache is 16-bit. "
            "No V Cache quantization is required.",
            flush=True,
        )

    print(
        "============================================\n",
        flush=True,
    )

    return model
