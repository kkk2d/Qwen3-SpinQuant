
# # coding=utf-8
# # Copyright (c) Meta Platforms, Inc. and affiliates.
# # All rights reserved.
# #
# # This source code is licensed under the license found in the
# # LICENSE file in the root directory of this source tree.
# #
# # This code is based on QuaRot:
# # https://github.com/spcl/QuaRot/tree/main/quarot
# # Licensed under Apache License 2.0.

# import functools
# import math

# import torch
# import tqdm

# from utils import monkeypatch, quant_utils, utils

# from utils.hadamard_utils import (
#     apply_exact_had_to_linear,
#     is_pow2,
#     random_hadamard_matrix,
# )

# from utils.utils import HadamardTransform


# # ============================================================
# # 1. Random orthogonal matrix generation
# # ============================================================

# def random_orthogonal_matrix(size, device="cuda"):
#     """
#     Generate a random orthogonal matrix using QR decomposition.

#     Args:
#         size: Matrix dimension.
#         device: Target device.

#     Returns:
#         Orthogonal matrix with shape [size, size].
#     """

#     random_matrix = torch.randn(
#         size,
#         size,
#         dtype=torch.float64,
#         device=device,
#     )

#     q, r = torch.linalg.qr(random_matrix)

#     # Fix the sign ambiguity of QR decomposition.
#     diag = torch.diag(r)

#     signs = torch.where(
#         diag >= 0,
#         torch.ones_like(diag),
#         -torch.ones_like(diag),
#     )

#     q = q * signs.unsqueeze(0)

#     return q


# def get_orthogonal_matrix(size, mode, device="cuda"):
#     """
#     Generate an orthogonal matrix according to mode.
#     """

#     if mode == "random":
#         return random_orthogonal_matrix(
#             size,
#             device=device,
#         )

#     elif mode == "hadamard":
#         return random_hadamard_matrix(
#             size,
#             device,
#         )

#     else:
#         raise ValueError(
#             f"Unknown rotation mode: {mode}"
#         )


# # ============================================================
# # 2. Qwen3 attention dimension helpers
# # ============================================================

# def get_model_head_dim(config):
#     """
#     Get the actual attention head dimension.

#     Important:
#         For Qwen3, head_dim may not equal
#         hidden_size // num_attention_heads.
#     """

#     head_dim = getattr(
#         config,
#         "head_dim",
#         None,
#     )

#     if head_dim is None:
#         head_dim = (
#             config.hidden_size
#             // config.num_attention_heads
#         )

#     return int(head_dim)


# def validate_attention_dimensions(model, config):
#     """
#     Validate Qwen3 attention dimensions.

#     Qwen3-0.6B:
#         hidden_size = 1024
#         num_attention_heads = 16
#         num_key_value_heads = 8
#         head_dim = 128
#     """

#     num_heads = config.num_attention_heads

#     num_kv_heads = config.num_key_value_heads

#     hidden_size = config.hidden_size

#     head_dim = get_model_head_dim(config)

#     if not hasattr(model, "model"):
#         raise AttributeError(
#             "Expected model.model for Qwen3."
#         )

#     if not hasattr(model.model, "layers"):
#         raise AttributeError(
#             "Expected model.model.layers for Qwen3."
#         )

#     if len(model.model.layers) == 0:
#         raise ValueError(
#             "The model has no transformer layers."
#         )

#     layer = model.model.layers[0]

#     attn = layer.self_attn

#     expected_q_out = num_heads * head_dim

#     expected_kv_out = num_kv_heads * head_dim

#     expected_o_in = num_heads * head_dim

#     actual_q_out = attn.q_proj.out_features

#     actual_k_out = attn.k_proj.out_features

#     actual_v_out = attn.v_proj.out_features

#     actual_o_in = attn.o_proj.in_features

#     checks = {
#         "q_proj.out_features": (
#             actual_q_out,
#             expected_q_out,
#         ),
#         "k_proj.out_features": (
#             actual_k_out,
#             expected_kv_out,
#         ),
#         "v_proj.out_features": (
#             actual_v_out,
#             expected_kv_out,
#         ),
#         "o_proj.in_features": (
#             actual_o_in,
#             expected_o_in,
#         ),
#     }

#     for name, (actual, expected) in checks.items():

#         if actual != expected:
#             raise ValueError(
#                 f"Invalid Qwen3 attention dimension: "
#                 f"{name}, expected {expected}, "
#                 f"got {actual}"
#             )

#     print("\n========== Qwen3 Attention Dimensions ==========")

#     print("hidden_size:", hidden_size)

#     print("num_attention_heads:", num_heads)

#     print("num_key_value_heads:", num_kv_heads)

#     print("head_dim:", head_dim)

#     print("q_proj.out_features:", actual_q_out)

#     print("k_proj.out_features:", actual_k_out)

#     print("v_proj.out_features:", actual_v_out)

#     print("o_proj.in_features:", actual_o_in)

#     print("================================================\n")

#     return (
#         num_heads,
#         num_kv_heads,
#         hidden_size,
#         head_dim,
#     )


# def validate_rotation_matrix(
#     matrix,
#     expected_shape,
#     matrix_name,
#     layer_idx=None,
# ):
#     """
#     Validate rotation matrix shape and finite values.
#     """

#     if not isinstance(matrix, torch.Tensor):
#         raise TypeError(
#             f"{matrix_name} must be a torch.Tensor."
#         )

#     if tuple(matrix.shape) != tuple(expected_shape):

#         raise ValueError(
#             f"Invalid {matrix_name} shape"
#             + (
#                 f" at layer {layer_idx}"
#                 if layer_idx is not None
#                 else ""
#             )
#             + f": expected {expected_shape}, "
#             + f"got {tuple(matrix.shape)}"
#         )

#     if not torch.isfinite(matrix).all():
#         raise ValueError(
#             f"{matrix_name} contains NaN or Inf."
#         )


# # ============================================================
# # 3. R1 transformations
# # ============================================================

# def rotate_embeddings(model, R1):
#     """
#     Apply R1 to token embeddings.
#     """

#     W = model.model.embed_tokens

#     dtype = W.weight.data.dtype

#     W_ = W.weight.data.to(
#         device="cuda",
#         dtype=torch.float64,
#     )

#     W.weight.data = torch.matmul(
#         W_,
#         R1,
#     ).to(
#         device="cpu",
#         dtype=dtype,
#     )


# def rotate_attention_inputs(layer, R1):
#     """
#     Apply R1 to Q/K/V projection input dimensions.
#     """

#     projections = [
#         layer.self_attn.q_proj,
#         layer.self_attn.k_proj,
#         layer.self_attn.v_proj,
#     ]

#     for W in projections:

#         dtype = W.weight.data.dtype

#         W_ = W.weight.data.to(
#             device="cuda",
#             dtype=torch.float64,
#         )

#         W.weight.data = torch.matmul(
#             W_,
#             R1,
#         ).to(
#             device="cpu",
#             dtype=dtype,
#         )


# def rotate_attention_output(layer, R1):
#     """
#     Apply inverse R1 to the output dimension of o_proj.
#     """

#     W = layer.self_attn.o_proj

#     dtype = W.weight.data.dtype

#     W_ = W.weight.data.to(
#         device="cuda",
#         dtype=torch.float64,
#     )

#     W.weight.data = torch.matmul(
#         R1.T,
#         W_,
#     ).to(
#         device="cpu",
#         dtype=dtype,
#     )

#     if W.bias is not None:

#         b = W.bias.data.to(
#             device="cuda",
#             dtype=torch.float64,
#         )

#         W.bias.data = torch.matmul(
#             R1.T,
#             b,
#         ).to(
#             device="cpu",
#             dtype=dtype,
#         )


# def rotate_mlp_input(layer, R1):
#     """
#     Apply R1 to MLP up_proj and gate_proj inputs.
#     """

#     mlp_inputs = [
#         layer.mlp.up_proj,
#         layer.mlp.gate_proj,
#     ]

#     for W in mlp_inputs:

#         dtype = W.weight.data.dtype

#         W_ = W.weight.data.to(
#             device="cuda",
#             dtype=torch.float64,
#         )

#         W.weight.data = torch.matmul(
#             W_,
#             R1,
#         ).to(
#             device="cpu",
#             dtype=dtype,
#         )


# def rotate_mlp_output(
#     layer,
#     R1,
#     use_r4=True,
# ):
#     """
#     Apply inverse R1 to MLP down_proj.

#     R4:
#         Optional exact Hadamard transformation
#         on down_proj.

#     For Random R1R2 NoHad:
#         use_r4=False.
#     """

#     W = layer.mlp.down_proj

#     dtype = W.weight.data.dtype

#     W_ = W.weight.data.to(
#         device="cuda",
#         dtype=torch.float64,
#     )

#     W.weight.data = torch.matmul(
#         R1.T,
#         W_,
#     ).to(
#         device="cpu",
#         dtype=dtype,
#     )

#     # R4: optional Hadamard transformation.
#     if use_r4:

#         apply_exact_had_to_linear(
#             W,
#             had_dim=-1,
#             output=False,
#         )

#     if W.bias is not None:

#         b = W.bias.data.to(
#             device="cuda",
#             dtype=torch.float64,
#         )

#         W.bias.data = torch.matmul(
#             R1.T,
#             b,
#         ).to(
#             device="cpu",
#             dtype=dtype,
#         )


# def rotate_head(model, R1):
#     """
#     Apply R1 to lm_head.
#     """

#     W = model.lm_head

#     dtype = W.weight.data.dtype

#     W_ = W.weight.data.to(
#         device="cuda",
#         dtype=torch.float64,
#     )

#     W.weight.data = torch.matmul(
#         W_,
#         R1,
#     ).to(
#         device="cpu",
#         dtype=dtype,
#     )


# # ============================================================
# # 4. R2 transformation
# # ============================================================

# def rotate_ov_proj(
#     layer,
#     head_num,
#     head_dim,
#     R2=None,
# ):
#     """
#     Apply R2 to V and O projections.

#     Supports GQA.

#     Qwen3-0.6B:
#         Q heads = 16
#         KV heads = 8
#         head_dim = 128

#     R2 is shared across heads within one layer.
#     """

#     if R2 is None:
#         raise ValueError(
#             "R2 cannot be None."
#         )

#     validate_rotation_matrix(
#         R2,
#         (head_dim, head_dim),
#         "R2",
#     )

#     v_proj = layer.self_attn.v_proj

#     o_proj = layer.self_attn.o_proj

#     # R2 on V projection output head dimensions.
#     apply_exact_had_to_linear(
#         v_proj,
#         had_dim=head_dim,
#         output=True,
#         R2=R2,
#     )

#     # Inverse R2 on O projection input head dimensions.
#     apply_exact_had_to_linear(
#         o_proj,
#         had_dim=head_dim,
#         output=False,
#         R2=R2,
#     )


# # ============================================================
# # 5. Main rotation function
# # ============================================================

# @torch.inference_mode()
# def rotate_model(model, args):
#     """
#     Apply R1 and R2 rotations to Qwen3.

#     args.nohad:
#         False:
#             Enable R4 in down_proj.

#         True:
#             Disable R3/R4 in this module's rotation path.
#             Keep R1 and R2 enabled.

#     Important:
#         R3 is applied by QKRotationWrapper when K-cache
#         quantization is enabled.

#         R4 also has an online activation-quantization
#         component configured outside this file.
#     """

#     config = model.config

#     # --------------------------------------------------------
#     # 1. Read R.bin once, if provided
#     # --------------------------------------------------------

#     R_dict = None

#     if args.optimized_rotation_path is not None:

#         R_path = args.optimized_rotation_path

#         try:
#             R_dict = torch.load(
#                 R_path,
#                 map_location="cpu",
#                 weights_only=False,
#             )

#         except TypeError:
#             R_dict = torch.load(
#                 R_path,
#                 map_location="cpu",
#             )

#         if "R1" not in R_dict:
#             raise KeyError(
#                 f"R1 is missing from rotation file: {R_path}"
#             )

#         R1 = R_dict["R1"]

#     else:

#         R1 = get_orthogonal_matrix(
#             config.hidden_size,
#             args.rotate_mode,
#         )

#     # --------------------------------------------------------
#     # 2. Validate R1
#     # --------------------------------------------------------

#     expected_r1_shape = (
#         config.hidden_size,
#         config.hidden_size,
#     )

#     validate_rotation_matrix(
#         R1,
#         expected_r1_shape,
#         "R1",
#     )

#     R1 = R1.cuda().to(torch.float64)

#     # --------------------------------------------------------
#     # 3. Validate Qwen3 dimensions
#     # --------------------------------------------------------

#     (
#         num_heads,
#         num_kv_heads,
#         model_dim,
#         head_dim,
#     ) = validate_attention_dimensions(
#         model,
#         config,
#     )

#     # --------------------------------------------------------
#     # 4. R3/R4 switches
#     # --------------------------------------------------------

#     nohad = getattr(
#         args,
#         "nohad",
#         False,
#     )

#     use_r3 = not nohad

#     use_r4 = not nohad

#     print("========== Rotation Configuration ==========")

#     print("R1: enabled")

#     print("R2: enabled")

#     print("R3: ", "enabled" if use_r3 else "disabled")

#     print("R4: ", "enabled" if use_r4 else "disabled")

#     print("NoHad:", nohad)

#     print("R1 shape:", tuple(R1.shape))

#     print("R2 head_dim:", head_dim)

#     print("Number of layers:", len(model.model.layers))

#     print("=============================================\n")

#     # --------------------------------------------------------
#     # 5. Check all R2 keys before modifying the model
#     # --------------------------------------------------------

#     layers = model.model.layers

#     if R_dict is not None:

#         expected_r2_keys = [
#             f"model.layers.{idx}.self_attn.R2"
#             for idx in range(len(layers))
#         ]

#         missing_keys = [
#             key
#             for key in expected_r2_keys
#             if key not in R_dict
#         ]

#         if missing_keys:

#             raise KeyError(
#                 "Missing R2 matrices in rotation file: "
#                 + ", ".join(missing_keys)
#             )

#         # Validate every R2 before changing any model weights.
#         for idx, key in enumerate(expected_r2_keys):

#             validate_rotation_matrix(
#                 R_dict[key],
#                 (head_dim, head_dim),
#                 f"R2 ({key})",
#                 layer_idx=idx,
#             )

#     # --------------------------------------------------------
#     # 6. Apply R1 to embeddings and lm_head
#     # --------------------------------------------------------

#     print("Rotating embeddings...")

#     rotate_embeddings(
#         model,
#         R1,
#     )

#     print("Rotating lm_head...")

#     rotate_head(
#         model,
#         R1,
#     )

#     utils.cleanup_memory()

#     # --------------------------------------------------------
#     # 7. Apply R1/R2 to transformer layers
#     # --------------------------------------------------------

#     for idx, layer in enumerate(
#         tqdm.tqdm(
#             layers,
#             unit="layer",
#             desc="Rotating Qwen3",
#         )
#     ):

#         # ----------------------------------------------------
#         # Load layer-specific R2
#         # ----------------------------------------------------

#         if R_dict is not None:

#             key = f"model.layers.{idx}.self_attn.R2"

#             R2 = R_dict[key].cuda().to(torch.float64)

#         else:

#             R2 = get_orthogonal_matrix(
#                 head_dim,
#                 args.rotate_mode,
#             )

#         # ----------------------------------------------------
#         # R1 transformations
#         # ----------------------------------------------------

#         rotate_attention_inputs(
#             layer,
#             R1,
#         )

#         rotate_attention_output(
#             layer,
#             R1,
#         )

#         rotate_mlp_input(
#             layer,
#             R1,
#         )

#         # R1 + optional R4.
#         rotate_mlp_output(
#             layer,
#             R1,
#             use_r4=use_r4,
#         )

#         # ----------------------------------------------------
#         # R2 transformation
#         # ----------------------------------------------------

#         rotate_ov_proj(
#             layer,
#             num_heads,
#             head_dim,
#             R2=R2,
#         )

#         del R2

#     del R1

#     utils.cleanup_memory()

#     print("\nQwen3 rotation completed successfully.")


# # ============================================================
# # 6. R3: Q/K rotation wrapper
# # ============================================================

# class QKRotationWrapper(torch.nn.Module):
#     """
#     Wrapper applied after the RoPE function.

#     R3:
#         Hadamard rotation on Q and K.

#     When use_r3=False:
#         Skip the R3 transform, but retain K quantization.
#     """

#     def __init__(
#         self,
#         func,
#         config,
#         *args,
#         **kwargs,
#     ):

#         super().__init__()

#         self.config = config

#         self.num_heads = config.num_attention_heads

#         self.num_kv_heads = config.num_key_value_heads

#         self.head_dim = get_model_head_dim(config)

#         assert is_pow2(
#             self.head_dim
#         ), (
#             "Only power-of-two head_dim is supported "
#             "for K-cache quantization."
#         )

#         self.func = func

#         self.use_r3 = kwargs.get(
#             "use_r3",
#             True,
#         )

#         self.k_quantizer = quant_utils.ActQuantizer()

#         self.k_bits = kwargs.get(
#             "k_bits",
#             16,
#         )

#         self.k_groupsize = kwargs.get(
#             "k_groupsize",
#             -1,
#         )

#         self.k_sym = kwargs.get(
#             "k_sym",
#             True,
#         )

#         self.k_clip_ratio = kwargs.get(
#             "k_clip_ratio",
#             1.0,
#         )

#         if self.k_groupsize not in [
#             -1,
#             self.head_dim,
#         ]:

#             raise ValueError(
#                 f"Only token-wise or {self.head_dim}-group "
#                 "K-cache quantization is supported."
#             )

#         self.k_quantizer.configure(
#             bits=self.k_bits,
#             groupsize=-1,
#             sym=self.k_sym,
#             clip_ratio=self.k_clip_ratio,
#         )

#     def forward(
#         self,
#         *args,
#         **kwargs,
#     ):

#         q, k = self.func(
#             *args,
#             **kwargs,
#         )

#         dtype = q.dtype

#         # ----------------------------------------------------
#         # R3: optional Q/K Hadamard rotation
#         # ----------------------------------------------------

#         if self.use_r3:

#             q = (
#                 HadamardTransform.apply(
#                     q.float()
#                 )
#                 / math.sqrt(q.shape[-1])
#             ).to(dtype)

#             k = (
#                 HadamardTransform.apply(
#                     k.float()
#                 )
#                 / math.sqrt(k.shape[-1])
#             ).to(dtype)

#         # ----------------------------------------------------
#         # K-cache quantization
#         # ----------------------------------------------------

#         bsz, num_kv_heads, seq_len, head_dim = k.shape

#         if head_dim != self.head_dim:

#             raise ValueError(
#                 f"Unexpected K head_dim: expected "
#                 f"{self.head_dim}, got {head_dim}"
#             )

#         if self.k_groupsize == -1:

#             # Token-wise K quantization.
#             token_wise_k = (
#                 k.transpose(1, 2)
#                 .reshape(
#                     -1,
#                     num_kv_heads * head_dim,
#                 )
#             )

#             self.k_quantizer.find_params(
#                 token_wise_k
#             )

#             k = (
#                 self.k_quantizer(
#                     token_wise_k
#                 )
#                 .reshape(
#                     bsz,
#                     seq_len,
#                     num_kv_heads,
#                     head_dim,
#                 )
#                 .transpose(1, 2)
#                 .to(q)
#             )

#         else:

#             # Head-wise K quantization.
#             per_head_k = k.reshape(
#                 -1,
#                 head_dim,
#             )

#             self.k_quantizer.find_params(
#                 per_head_k
#             )

#             k = (
#                 self.k_quantizer(
#                     per_head_k
#                 )
#                 .reshape(
#                     bsz,
#                     num_kv_heads,
#                     seq_len,
#                     head_dim,
#                 )
#                 .to(q)
#             )

#         self.k_quantizer.free()

#         return q, k


# # ============================================================
# # 7. Install QK rotation wrapper
# # ============================================================

# def add_qk_rotation_wrapper_after_function_call_in_forward(
#     module,
#     function_name,
#     *args,
#     **kwargs,
# ):
#     """
#     Add QKRotationWrapper after a function call in forward.

#     For Qwen3, function_name is normally:
#         apply_rotary_pos_emb

#     To disable R3 while retaining K quantization:
#         pass use_r3=False.
#     """

#     attr_name = (
#         f"{function_name}_qk_rotation_wrapper"
#     )

#     if hasattr(module, attr_name):

#         raise AssertionError(
#             f"{attr_name} already exists."
#         )

#     wrapper = monkeypatch.add_wrapper_after_function_call_in_method(
#         module,
#         "forward",
#         function_name,
#         functools.partial(
#             QKRotationWrapper,
#             *args,
#             **kwargs,
#         ),
#     )

#     setattr(
#         module,
#         attr_name,
#         wrapper,
#     )

#     return wrapper



# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#
# This code is based on QuaRot:
# https://github.com/spcl/QuaRot/tree/main/quarot
# Licensed under Apache License 2.0.

import functools
import math
import hashlib
import os

import torch
import tqdm

from utils import monkeypatch, quant_utils, utils
from utils.hadamard_utils import (
    apply_exact_had_to_linear,
    is_pow2,
    random_hadamard_matrix,
)
from utils.utils import HadamardTransform


# ============================================================
# R.bin verification helper
# ============================================================

def get_file_sha256(path, chunk_size=1024 * 1024):
    """Return the SHA256 fingerprint of a file."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


# ============================================================
# 1. Random orthogonal matrix generation
# ============================================================

def random_orthogonal_matrix(size, device="cuda"):
    """
    Generate a random orthogonal matrix using QR decomposition.
    """
    random_matrix = torch.randn(
        size,
        size,
        dtype=torch.float64,
        device=device,
    )

    q, r = torch.linalg.qr(random_matrix)

    # Fix the sign ambiguity of QR decomposition.
    diag = torch.diag(r)
    signs = torch.where(
        diag >= 0,
        torch.ones_like(diag),
        -torch.ones_like(diag),
    )

    q = q * signs.unsqueeze(0)
    return q


def get_orthogonal_matrix(size, mode, device="cuda"):
    """Generate an orthogonal matrix according to mode."""

    if mode == "random":
        return random_orthogonal_matrix(size, device=device)

    elif mode == "hadamard":
        return random_hadamard_matrix(size, device)

    else:
        raise ValueError(f"Unknown rotation mode: {mode}")


# ============================================================
# 2. Qwen3 attention dimension helpers
# ============================================================

def get_model_head_dim(config):
    """
    Get the actual attention head dimension.

    For Qwen3, head_dim may not equal
    hidden_size // num_attention_heads.
    """
    head_dim = getattr(config, "head_dim", None)

    if head_dim is None:
        head_dim = (
            config.hidden_size
            // config.num_attention_heads
        )

    return int(head_dim)


def validate_attention_dimensions(model, config):
    """
    Validate Qwen3 attention dimensions.

    Qwen3-0.6B:
        hidden_size = 1024
        num_attention_heads = 16
        num_key_value_heads = 8
        head_dim = 128
    """
    num_heads = config.num_attention_heads
    num_kv_heads = config.num_key_value_heads
    hidden_size = config.hidden_size
    head_dim = get_model_head_dim(config)

    if not hasattr(model, "model"):
        raise AttributeError("Expected model.model for Qwen3.")

    if not hasattr(model.model, "layers"):
        raise AttributeError(
            "Expected model.model.layers for Qwen3."
        )

    if len(model.model.layers) == 0:
        raise ValueError("The model has no transformer layers.")

    layer = model.model.layers[0]
    attn = layer.self_attn

    expected_q_out = num_heads * head_dim
    expected_kv_out = num_kv_heads * head_dim
    expected_o_in = num_heads * head_dim

    actual_q_out = attn.q_proj.out_features
    actual_k_out = attn.k_proj.out_features
    actual_v_out = attn.v_proj.out_features
    actual_o_in = attn.o_proj.in_features

    checks = {
        "q_proj.out_features": (
            actual_q_out,
            expected_q_out,
        ),
        "k_proj.out_features": (
            actual_k_out,
            expected_kv_out,
        ),
        "v_proj.out_features": (
            actual_v_out,
            expected_kv_out,
        ),
        "o_proj.in_features": (
            actual_o_in,
            expected_o_in,
        ),
    }

    for name, (actual, expected) in checks.items():
        if actual != expected:
            raise ValueError(
                f"Invalid Qwen3 attention dimension: "
                f"{name}, expected {expected}, got {actual}"
            )

    print("\n========== Qwen3 Attention Dimensions ==========")
    print("hidden_size:", hidden_size)
    print("num_attention_heads:", num_heads)
    print("num_key_value_heads:", num_kv_heads)
    print("head_dim:", head_dim)
    print("q_proj.out_features:", actual_q_out)
    print("k_proj.out_features:", actual_k_out)
    print("v_proj.out_features:", actual_v_out)
    print("o_proj.in_features:", actual_o_in)
    print("================================================\n")

    return (
        num_heads,
        num_kv_heads,
        hidden_size,
        head_dim,
    )


def validate_rotation_matrix(
    matrix,
    expected_shape,
    matrix_name,
    layer_idx=None,
):
    """Validate rotation matrix shape and finite values."""

    if not isinstance(matrix, torch.Tensor):
        raise TypeError(
            f"{matrix_name} must be a torch.Tensor."
        )

    if tuple(matrix.shape) != tuple(expected_shape):
        raise ValueError(
            f"Invalid {matrix_name} shape"
            + (
                f" at layer {layer_idx}"
                if layer_idx is not None
                else ""
            )
            + f": expected {expected_shape}, "
            + f"got {tuple(matrix.shape)}"
        )

    if not torch.isfinite(matrix).all():
        raise ValueError(
            f"{matrix_name} contains NaN or Inf."
        )


# ============================================================
# 3. R1 transformations
# ============================================================

def rotate_embeddings(model, R1):
    """Apply R1 to token embeddings."""
    W = model.model.embed_tokens
    dtype = W.weight.data.dtype

    W_ = W.weight.data.to(
        device="cuda",
        dtype=torch.float64,
    )

    W.weight.data = torch.matmul(
        W_,
        R1,
    ).to(
        device="cpu",
        dtype=dtype,
    )


def rotate_attention_inputs(layer, R1):
    """Apply R1 to Q/K/V projection input dimensions."""
    projections = [
        layer.self_attn.q_proj,
        layer.self_attn.k_proj,
        layer.self_attn.v_proj,
    ]

    for W in projections:
        dtype = W.weight.data.dtype

        W_ = W.weight.data.to(
            device="cuda",
            dtype=torch.float64,
        )

        W.weight.data = torch.matmul(
            W_,
            R1,
        ).to(
            device="cpu",
            dtype=dtype,
        )


def rotate_attention_output(layer, R1):
    """Apply inverse R1 to the output dimension of o_proj."""
    W = layer.self_attn.o_proj
    dtype = W.weight.data.dtype

    W_ = W.weight.data.to(
        device="cuda",
        dtype=torch.float64,
    )

    W.weight.data = torch.matmul(
        R1.T,
        W_,
    ).to(
        device="cpu",
        dtype=dtype,
    )

    if W.bias is not None:
        b = W.bias.data.to(
            device="cuda",
            dtype=torch.float64,
        )

        W.bias.data = torch.matmul(
            R1.T,
            b,
        ).to(
            device="cpu",
            dtype=dtype,
        )


def rotate_mlp_input(layer, R1):
    """Apply R1 to MLP up_proj and gate_proj inputs."""
    mlp_inputs = [
        layer.mlp.up_proj,
        layer.mlp.gate_proj,
    ]

    for W in mlp_inputs:
        dtype = W.weight.data.dtype

        W_ = W.weight.data.to(
            device="cuda",
            dtype=torch.float64,
        )

        W.weight.data = torch.matmul(
            W_,
            R1,
        ).to(
            device="cpu",
            dtype=dtype,
        )


def rotate_mlp_output(layer, R1, use_r4=True):
    """
    Apply inverse R1 to MLP down_proj.

    R4:
        Optional exact Hadamard transformation
        on down_proj.

    For Random R1R2 NoHad:
        use_r4=False.
    """
    W = layer.mlp.down_proj
    dtype = W.weight.data.dtype

    W_ = W.weight.data.to(
        device="cuda",
        dtype=torch.float64,
    )

    W.weight.data = torch.matmul(
        R1.T,
        W_,
    ).to(
        device="cpu",
        dtype=dtype,
    )

    # R4: optional Hadamard transformation.
    if use_r4:
        apply_exact_had_to_linear(
            W,
            had_dim=-1,
            output=False,
        )

    if W.bias is not None:
        b = W.bias.data.to(
            device="cuda",
            dtype=torch.float64,
        )

        W.bias.data = torch.matmul(
            R1.T,
            b,
        ).to(
            device="cpu",
            dtype=dtype,
        )


def rotate_head(model, R1):
    """Apply R1 to lm_head."""
    W = model.lm_head
    dtype = W.weight.data.dtype

    W_ = W.weight.data.to(
        device="cuda",
        dtype=torch.float64,
    )

    W.weight.data = torch.matmul(
        W_,
        R1,
    ).to(
        device="cpu",
        dtype=dtype,
    )


# ============================================================
# 4. R2 transformation
# ============================================================

def rotate_ov_proj(layer, head_num, head_dim, R2=None):
    """
    Apply R2 to V and O projections.

    Supports GQA.

    Qwen3-0.6B:
        Q heads = 16
        KV heads = 8
        head_dim = 128

    R2 is shared across heads within one layer.
    """
    if R2 is None:
        raise ValueError("R2 cannot be None.")

    validate_rotation_matrix(
        R2,
        (head_dim, head_dim),
        "R2",
    )

    v_proj = layer.self_attn.v_proj
    o_proj = layer.self_attn.o_proj

    # R2 on V projection output head dimensions.
    apply_exact_had_to_linear(
        v_proj,
        had_dim=head_dim,
        output=True,
        R2=R2,
    )

    # Inverse R2 on O projection input head dimensions.
    apply_exact_had_to_linear(
        o_proj,
        had_dim=head_dim,
        output=False,
        R2=R2,
    )


# ============================================================
# 5. Main rotation function
# ============================================================

@torch.inference_mode()
def rotate_model(model, args):
    """
    Apply R1 and R2 rotations to Qwen3.

    args.nohad:
        False:
            Enable R4 in down_proj.

        True:
            Disable R3/R4 in this module's rotation path.
            Keep R1 and R2 enabled.

    Important:
        R3 is applied by QKRotationWrapper when K-cache
        quantization is enabled.

        R4 also has an online activation-quantization
        component configured outside this file.
    """
    config = model.config

    # --------------------------------------------------------
    # 1. Read and verify R.bin, if provided
    # --------------------------------------------------------

    R_dict = None

    if args.optimized_rotation_path is not None:
        R_path = os.path.realpath(
            os.path.expanduser(args.optimized_rotation_path)
        )

        print(
            "\n========== R.bin Loading Verification =========="
        )
        print(
            "[Rotation] Requested path:",
            args.optimized_rotation_path,
        )
        print("[Rotation] Resolved path:", R_path)

        if not os.path.isfile(R_path):
            raise FileNotFoundError(
                f"Rotation matrix file does not exist: {R_path}"
            )

        file_size = os.path.getsize(R_path)
        file_sha256 = get_file_sha256(R_path)

        print("[Rotation] File size:", file_size, "bytes")
        print("[Rotation] SHA256:", file_sha256)
        print("[Rotation] Loading R.bin...")

        try:
            R_dict = torch.load(
                R_path,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError:
            R_dict = torch.load(
                R_path,
                map_location="cpu",
            )

        if not isinstance(R_dict, dict):
            raise TypeError(
                f"Expected R.bin to contain a dict, "
                f"got {type(R_dict)}"
            )

        print("[Rotation] R.bin loaded successfully.")
        print("[Rotation] Stored keys:", len(R_dict))
        print(
            "[Rotation] R1 key present:",
            "R1" in R_dict,
        )

        if "R1" not in R_dict:
            raise KeyError(
                f"R1 is missing from rotation file: {R_path}"
            )

        R1 = R_dict["R1"]

        print("[Rotation] R1 shape:", tuple(R1.shape))
        print("[Rotation] R1 dtype:", R1.dtype)
        print(
            "[Rotation] R1 finite:",
            bool(torch.isfinite(R1).all()),
        )

        print("================================================\n")

    else:
        print(
            "[Rotation] No optimized_rotation_path was "
            "provided; R1 will be generated at runtime."
        )

        R1 = get_orthogonal_matrix(
            config.hidden_size,
            args.rotate_mode,
        )

    # --------------------------------------------------------
    # 2. Validate R1
    # --------------------------------------------------------

    expected_r1_shape = (
        config.hidden_size,
        config.hidden_size,
    )

    validate_rotation_matrix(
        R1,
        expected_r1_shape,
        "R1",
    )

    R1 = R1.cuda().to(torch.float64)

    # --------------------------------------------------------
    # 3. Validate Qwen3 dimensions
    # --------------------------------------------------------

    (
        num_heads,
        num_kv_heads,
        model_dim,
        head_dim,
    ) = validate_attention_dimensions(
        model,
        config,
    )

    # --------------------------------------------------------
    # 4. R3/R4 switches
    # --------------------------------------------------------

    nohad = getattr(
        args,
        "nohad",
        False,
    )

    use_r3 = not nohad
    use_r4 = not nohad

    print("========== Rotation Configuration ==========")
    print("R1: enabled")
    print("R2: enabled")
    print("R3: ", "enabled" if use_r3 else "disabled")
    print("R4: ", "enabled" if use_r4 else "disabled")
    print("NoHad:", nohad)
    print("R1 shape:", tuple(R1.shape))
    print("R2 head_dim:", head_dim)
    print("Number of layers:", len(model.model.layers))
    print("=============================================\n")

    # --------------------------------------------------------
    # 5. Check all R2 keys before modifying model weights
    # --------------------------------------------------------

    layers = model.model.layers

    if R_dict is not None:
        expected_r2_keys = [
            f"model.layers.{idx}.self_attn.R2"
            for idx in range(len(layers))
        ]

        missing_keys = [
            key
            for key in expected_r2_keys
            if key not in R_dict
        ]

        if missing_keys:
            raise KeyError(
                "Missing R2 matrices in rotation file: "
                + ", ".join(missing_keys)
            )

        # Validate every R2 before changing model weights.
        for idx, key in enumerate(expected_r2_keys):
            validate_rotation_matrix(
                R_dict[key],
                (head_dim, head_dim),
                f"R2 ({key})",
                layer_idx=idx,
            )

        first_r2 = R_dict[expected_r2_keys[0]]

        print("[Rotation] R2 source: loaded from R.bin")
        print(
            "[Rotation] Number of R2 matrices:",
            len(expected_r2_keys),
        )
        print(
            "[Rotation] First R2 key:",
            expected_r2_keys[0],
        )
        print(
            "[Rotation] First R2 shape:",
            tuple(first_r2.shape),
        )
        print(
            "[Rotation] First R2 dtype:",
            first_r2.dtype,
        )
        print(
            "[Rotation] All R2 matrices passed "
            "shape/finite validation."
        )

    # --------------------------------------------------------
    # 6. Apply R1 to embeddings and lm_head
    # --------------------------------------------------------

    print("Rotating embeddings...")
    rotate_embeddings(model, R1)

    print("Rotating lm_head...")
    rotate_head(model, R1)

    utils.cleanup_memory()

    # --------------------------------------------------------
    # 7. Apply R1/R2 to transformer layers
    # --------------------------------------------------------

    for idx, layer in enumerate(
        tqdm.tqdm(
            layers,
            unit="layer",
            desc="Rotating Qwen3",
        )
    ):
        # Load layer-specific R2.
        if R_dict is not None:
            key = f"model.layers.{idx}.self_attn.R2"
            R2 = R_dict[key].cuda().to(torch.float64)

        else:
            R2 = get_orthogonal_matrix(
                head_dim,
                args.rotate_mode,
            )

            if idx == 0:
                print(
                    "[Rotation] No R.bin R2 matrices found; "
                    "R2 is generated at runtime."
                )

        # R1 transformations.
        rotate_attention_inputs(
            layer,
            R1,
        )

        rotate_attention_output(
            layer,
            R1,
        )

        rotate_mlp_input(
            layer,
            R1,
        )

        # R1 + optional R4.
        rotate_mlp_output(
            layer,
            R1,
            use_r4=use_r4,
        )

        # R2 transformation.
        rotate_ov_proj(
            layer,
            num_heads,
            head_dim,
            R2=R2,
        )

        del R2

    del R1

    utils.cleanup_memory()

    print("\nQwen3 rotation completed successfully.")


# ============================================================
# 6. R3: Q/K rotation wrapper
# ============================================================

class QKRotationWrapper(torch.nn.Module):
    """
    Wrapper applied after the RoPE function.

    R3:
        Hadamard rotation on Q and K.

    When use_r3=False:
        Skip the R3 transform, but retain K quantization.
    """

    def __init__(
        self,
        func,
        config,
        *args,
        **kwargs,
    ):
        super().__init__()

        self.config = config
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = get_model_head_dim(config)

        assert is_pow2(self.head_dim), (
            "Only power-of-two head_dim is supported "
            "for K-cache quantization."
        )

        self.func = func

        self.use_r3 = kwargs.get(
            "use_r3",
            True,
        )

        self.k_quantizer = quant_utils.ActQuantizer()

        self.k_bits = kwargs.get(
            "k_bits",
            16,
        )

        self.k_groupsize = kwargs.get(
            "k_groupsize",
            -1,
        )

        self.k_sym = kwargs.get(
            "k_sym",
            True,
        )

        self.k_clip_ratio = kwargs.get(
            "k_clip_ratio",
            1.0,
        )

        if self.k_groupsize not in [
            -1,
            self.head_dim,
        ]:
            raise ValueError(
                f"Only token-wise or {self.head_dim}-group "
                "K-cache quantization is supported."
            )

        self.k_quantizer.configure(
            bits=self.k_bits,
            groupsize=-1,
            sym=self.k_sym,
            clip_ratio=self.k_clip_ratio,
        )

    def forward(self, *args, **kwargs):
        q, k = self.func(
            *args,
            **kwargs,
        )

        dtype = q.dtype

        # ----------------------------------------------------
        # R3: optional Q/K Hadamard rotation
        # ----------------------------------------------------

        if self.use_r3:
            q = (
                HadamardTransform.apply(q.float())
                / math.sqrt(q.shape[-1])
            ).to(dtype)

            k = (
                HadamardTransform.apply(k.float())
                / math.sqrt(k.shape[-1])
            ).to(dtype)

        # ----------------------------------------------------
        # K-cache quantization
        # ----------------------------------------------------

        bsz, num_kv_heads, seq_len, head_dim = k.shape

        if head_dim != self.head_dim:
            raise ValueError(
                f"Unexpected K head_dim: expected "
                f"{self.head_dim}, got {head_dim}"
            )

        if self.k_groupsize == -1:
            # Token-wise K quantization.
            token_wise_k = (
                k.transpose(1, 2)
                .reshape(
                    -1,
                    num_kv_heads * head_dim,
                )
            )

            self.k_quantizer.find_params(token_wise_k)

            k = (
                self.k_quantizer(token_wise_k)
                .reshape(
                    bsz,
                    seq_len,
                    num_kv_heads,
                    head_dim,
                )
                .transpose(1, 2)
                .to(q)
            )

        else:
            # Head-wise K quantization.
            per_head_k = k.reshape(
                -1,
                head_dim,
            )

            self.k_quantizer.find_params(per_head_k)

            k = (
                self.k_quantizer(per_head_k)
                .reshape(
                    bsz,
                    num_kv_heads,
                    seq_len,
                    head_dim,
                )
                .to(q)
            )

        self.k_quantizer.free()

        return q, k


# ============================================================
# 7. Install QK rotation wrapper
# ============================================================

def add_qk_rotation_wrapper_after_function_call_in_forward(
    module,
    function_name,
    *args,
    **kwargs,
):
    """
    Add QKRotationWrapper after a function call in forward.

    For Qwen3, function_name is normally:
        apply_rotary_pos_emb

    To disable R3 while retaining K quantization:
        pass use_r3=False.
    """

    attr_name = (
        f"{function_name}_qk_rotation_wrapper"
    )

    if hasattr(module, attr_name):
        raise AssertionError(
            f"{attr_name} already exists."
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

    return wrapper
