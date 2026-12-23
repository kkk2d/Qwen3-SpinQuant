# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# This code is based on QuaRot
# (https://github.com/spcl/QuaRot/tree/main/quarot).
# Licensed under Apache License 2.0.

import math

import torch
import tqdm

from utils import quant_utils, utils
from utils.hadamard_utils import (
    apply_exact_had_to_linear,
    is_pow2,
)
from utils.utils import HadamardTransform


# ============================================================
# R4: Rotate MLP down_proj weights
# ============================================================

def R4_rotate_down_proj_weights(layer):

    """
    Apply R4 rotation to Qwen3 MLP down_proj weights.
    """

    if not hasattr(layer, "mlp"):
        raise AttributeError(
            "Qwen3 decoder layer does not contain mlp."
        )

    if not hasattr(layer.mlp, "down_proj"):
        raise AttributeError(
            "Qwen3 MLP does not contain down_proj."
        )

    W = layer.mlp.down_proj

    if not isinstance(W, torch.nn.Linear):
        raise TypeError(
            "Expected down_proj to be torch.nn.Linear, "
            "got {}".format(type(W))
        )

    apply_exact_had_to_linear(
        W,
        had_dim=-1,
        output=False,
    )


# ============================================================
# R4: Apply rotation to the whole Qwen3 model
# ============================================================

@torch.inference_mode()
def rotate_model(model, args):

    """
    Apply R4 rotation to Qwen3.

    SpinQuant-Had:
        R4 enabled.

    SpinQuant-NoHad:
        R4 disabled.
    """

    if getattr(args, "nohad", False):

        print("[SpinQuant-NoHad] R4 is disabled.")

        return

    utils.cleanup_memory()

    if not hasattr(model, "model"):
        raise AttributeError(
            "Cannot find model.model in Qwen3 model."
        )

    if not hasattr(model.model, "layers"):
        raise AttributeError(
            "Cannot find model.model.layers in Qwen3 model."
        )

    layers = model.model.layers

    print("\n========== R4 Rotation Verification ==========")

    print("[R4] Mode: enabled")
    print("[R4] Number of decoder layers:", len(layers))

    for layer_idx, layer in enumerate(
        tqdm.tqdm(
            layers,
            unit="layer",
            desc="Applying R4 rotation to W_down",
        )
    ):

        R4_rotate_down_proj_weights(layer)

        if layer_idx == 0:

            print(
                "[R4 Debug] First layer down_proj weight shape:",
                tuple(layer.mlp.down_proj.weight.shape),
            )

    print(
        "[R4] Successfully processed {} layers.".format(
            len(layers)
        )
    )

    print("==============================================\n")


# ============================================================
# R3: QK Rotation + K Cache Quantization
# ============================================================

class QKRotationWrapper(torch.nn.Module):

    def __init__(
        self,
        func,
        config,
        *args,
        apply_r3=True,
        **kwargs,
    ):

        super().__init__()

        self.config = config
        self.apply_r3 = apply_r3

        # ----------------------------------------------------
        # Qwen3 attention configuration
        # ----------------------------------------------------

        self.num_attention_heads = config.num_attention_heads

        self.num_key_value_heads = getattr(
            config,
            "num_key_value_heads",
            config.num_attention_heads,
        )

        self.hidden_size = config.hidden_size

        self.head_dim = getattr(
            config,
            "head_dim",
            None,
        )

        if self.head_dim is None:

            if self.hidden_size % self.num_attention_heads != 0:

                raise ValueError(
                    "hidden_size cannot be divided by "
                    "num_attention_heads."
                )

            self.head_dim = (
                self.hidden_size // self.num_attention_heads
            )

        head_dim = self.head_dim

        if not is_pow2(head_dim):

            raise ValueError(
                "Only power-of-2 head_dim is supported "
                "for K-cache quantization. "
                "Got head_dim={}".format(head_dim)
            )

        # ----------------------------------------------------
        # Original RoPE function
        # ----------------------------------------------------

        self.func = func

        # ----------------------------------------------------
        # K-cache quantizer
        # ----------------------------------------------------

        self.k_quantizer = quant_utils.ActQuantizer()

        self.k_bits = 16
        self.k_groupsize = -1
        self.k_sym = True
        self.k_clip_ratio = 1.0

        if kwargs:

            required_keys = [
                "k_bits",
                "k_groupsize",
                "k_sym",
                "k_clip_ratio",
            ]

            for key in required_keys:

                if key not in kwargs:

                    raise ValueError(
                        "Missing K quantization argument: {}".format(
                            key
                        )
                    )

            self.k_bits = kwargs["k_bits"]
            self.k_groupsize = kwargs["k_groupsize"]
            self.k_sym = kwargs["k_sym"]
            self.k_clip_ratio = kwargs["k_clip_ratio"]

            if self.k_groupsize not in [-1, head_dim]:

                raise ValueError(
                    "Only token-wise or head-wise "
                    "K-cache quantization is supported. "
                    "Expected k_groupsize=-1 or {}, got {}.".format(
                        head_dim,
                        self.k_groupsize,
                    )
                )

            self.k_quantizer.configure(
                bits=self.k_bits,
                groupsize=-1,
                sym=self.k_sym,
                clip_ratio=self.k_clip_ratio,
            )

        # ----------------------------------------------------
        # Debug information
        # ----------------------------------------------------

        self._debug_printed = False

        print(
            "[QKRotationWrapper Init] "
            "apply_r3={}, "
            "head_dim={}, "
            "num_attention_heads={}, "
            "num_key_value_heads={}, "
            "k_bits={}, "
            "k_groupsize={}".format(
                self.apply_r3,
                self.head_dim,
                self.num_attention_heads,
                self.num_key_value_heads,
                self.k_bits,
                self.k_groupsize,
            )
        )

    # ========================================================
    # Forward
    # ========================================================

    def forward(self, *args, **kwargs):

        # ----------------------------------------------------
        # Original RoPE function
        # ----------------------------------------------------

        q, k = self.func(*args, **kwargs)

        dtype = q.dtype

        # ----------------------------------------------------
        # Verify Qwen3 Q/K shapes
        # ----------------------------------------------------

        if q.ndim != 4 or k.ndim != 4:

            raise ValueError(
                "Expected Q/K tensors to have 4 dimensions. "
                "Q shape: {}, K shape: {}".format(
                    tuple(q.shape),
                    tuple(k.shape),
                )
            )

        bsz, num_q_heads, q_seq_len, q_head_dim = q.shape

        k_bsz, num_kv_heads, k_seq_len, k_head_dim = k.shape

        if bsz != k_bsz:

            raise ValueError(
                "Q/K batch size mismatch."
            )

        if q_head_dim != self.head_dim:

            raise ValueError(
                "Unexpected Q head_dim: expected {}, got {}.".format(
                    self.head_dim,
                    q_head_dim,
                )
            )

        if k_head_dim != self.head_dim:

            raise ValueError(
                "Unexpected K head_dim: expected {}, got {}.".format(
                    self.head_dim,
                    k_head_dim,
                )
            )

        if num_q_heads != self.num_attention_heads:

            raise ValueError(
                "Unexpected Q head count: expected {}, got {}.".format(
                    self.num_attention_heads,
                    num_q_heads,
                )
            )

        if num_kv_heads != self.num_key_value_heads:

            raise ValueError(
                "Unexpected K head count: expected {}, got {}.".format(
                    self.num_key_value_heads,
                    num_kv_heads,
                )
            )

        # ----------------------------------------------------
        # R3: Hadamard rotation
        # ----------------------------------------------------

        if self.apply_r3:

            q = (
                HadamardTransform.apply(q.float())
                / math.sqrt(q.shape[-1])
            ).to(dtype)

            k = (
                HadamardTransform.apply(k.float())
                / math.sqrt(k.shape[-1])
            ).to(dtype)

        # ----------------------------------------------------
        # First forward debug output
        # ----------------------------------------------------

        if not self._debug_printed:

            print("\n========== R3 Forward Verification ==========")

            print("[R3 Debug] QKRotationWrapper.forward() executed")

            print(
                "[R3 Debug] Q shape:",
                tuple(q.shape),
            )

            print(
                "[R3 Debug] K shape:",
                tuple(k.shape),
            )

            print(
                "[R3 Debug] apply_r3:",
                self.apply_r3,
            )

            print(
                "[R3 Debug] K quantization bits:",
                self.k_bits,
            )

            print(
                "[R3 Debug] K groupsize:",
                self.k_groupsize,
            )

            print("=============================================\n")

            self._debug_printed = True

        # ----------------------------------------------------
        # K-cache quantization
        # ----------------------------------------------------

        if self.k_bits < 16:

            if self.k_groupsize == -1:

                # Token-wise quantization.
                #
                # [bsz, num_kv_heads, seq_len, head_dim]
                # ->
                # [bsz * seq_len, num_kv_heads * head_dim]

                token_wise_k = (
                    k.transpose(1, 2)
                    .reshape(
                        -1,
                        num_kv_heads * head_dim,
                    )
                )

                self.k_quantizer.find_params(
                    token_wise_k
                )

                k = (
                    self.k_quantizer(token_wise_k)
                    .reshape(
                        bsz,
                        k_seq_len,
                        num_kv_heads,
                        head_dim,
                    )
                    .transpose(1, 2)
                    .to(q)
                )

            else:

                # Head-wise quantization.
                #
                # [bsz, num_kv_heads, seq_len, head_dim]
                # ->
                # [bsz * num_kv_heads * seq_len, head_dim]

                per_head_k = k.reshape(
                    -1,
                    head_dim,
                )

                self.k_quantizer.find_params(
                    per_head_k
                )

                k = (
                    self.k_quantizer(per_head_k)
                    .reshape(
                        bsz,
                        num_kv_heads,
                        k_seq_len,
                        head_dim,
                    )
                    .to(q)
                )

            self.k_quantizer.free()

        return q, k


# ============================================================
# Add QK rotation wrapper after RoPE function call
# ============================================================

def add_qk_rotation_wrapper_after_function_call_in_forward(
    module,
    function_name,
    *args,
    **kwargs,
):

    """
    Add QKRotationWrapper after a function call in attention.forward.

    Qwen3:
        function_name = "apply_rotary_pos_emb"

    The wrapper:
        1. Applies R3 Hadamard rotation to Q/K when enabled.
        2. Quantizes K cache when k_bits < 16.
        3. Returns rotated/quantized Q and K.
    """

    import functools

    from utils import monkeypatch

    attr_name = (
        "{}_qk_rotation_wrapper".format(function_name)
    )

    if hasattr(module, attr_name):

        raise RuntimeError(
            "QK rotation wrapper already exists: {}".format(
                attr_name
            )
        )

    apply_r3 = kwargs.get(
        "apply_r3",
        True,
    )

    print("\n========== R3 Wrapper Installation ==========")

    print(
        "[R3 Debug] Attention module:",
        module.__class__.__name__,
    )

    print(
        "[R3 Debug] Target function:",
        function_name,
    )

    print(
        "[R3 Debug] apply_r3:",
        apply_r3,
    )

    wrapper = monkeypatch.add_wrapper_after_function_call_in_method(
        module,
        "forward",
        function_name,
        functools.partial(
            QKRotationWrapper,
            *args,
            **kwargs,
        ),
    )

    setattr(
        module,
        attr_name,
        wrapper,
    )

    print(
        "[R3 Debug] Wrapper installed successfully:",
        attr_name,
    )

    print("=============================================\n")

    return wrapper
