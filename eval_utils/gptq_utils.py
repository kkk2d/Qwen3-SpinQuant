
# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in
# the LICENSE file in the root directory of this source tree.

# This code is based on QuaRot
# (https://github.com/spcl/QuaRot/tree/main/quarot).
# Licensed under Apache License 2.0.

import copy
import logging
import math
import pprint
import time

import torch
import torch.nn as nn
import tqdm

from utils import quant_utils, utils


class GPTQ:
    def __init__(self, layer):
        self.layer = layer
        self.dev = self.layer.weight.device

        W = layer.weight.data.clone()

        self.rows = W.shape[0]
        self.columns = W.shape[1]

        self.H = torch.zeros(
            (self.columns, self.columns),
            device=self.dev,
        )

        self.nsamples = 0

    def add_batch(self, inp, out):
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)

        tmp = inp.shape[0]

        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))

        inp = inp.t()

        self.H *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp

        inp = math.sqrt(2 / self.nsamples) * inp.float()

        self.H += inp.matmul(inp.t())

    def fasterquant(
        self,
        blocksize=128,
        percdamp=0.01,
        groupsize=-1,
        actorder=False,
        static_groups=False,
        export_to_et=False,
    ):
        W = self.layer.weight.data.clone().float()
        Scale = self.layer.weight.data.clone().float()
        W_int = self.layer.weight.data.clone().float()

        tick = time.time()

        if not self.quantizer.ready():
            self.quantizer.find_params(W)

        H = self.H
        del self.H

        dead = torch.diag(H) == 0
        H[dead, dead] = 1
        W[:, dead] = 0

        if static_groups:
            groups = []

            for i in range(0, self.columns, groupsize):
                quantizer = copy.deepcopy(self.quantizer)

                quantizer.find_params(
                    W[:, i : (i + groupsize)]
                )

                groups.append(quantizer)

        if actorder:
            perm = torch.argsort(
                torch.diag(H),
                descending=True,
            )

            W = W[:, perm]
            H = H[perm][:, perm]

            invperm = torch.argsort(perm)

        Losses = torch.zeros_like(W)
        Q = torch.zeros_like(W)

        damp = percdamp * torch.mean(torch.diag(H))

        diag = torch.arange(
            self.columns,
            device=self.dev,
        )

        H[diag, diag] += damp

        H = torch.linalg.cholesky(H)
        H = torch.cholesky_inverse(H)
        H = torch.linalg.cholesky(H, upper=True)

        Hinv = H

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[:, i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            W_int1 = torch.zeros_like(W1)

            Scale1 = torch.zeros_like(W1).to(Scale.dtype)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)

            Hinv1 = Hinv[i1:i2, i1:i2]

            for i in range(count):
                w = W1[:, i]
                d = Hinv1[i, i]

                if groupsize != -1:
                    if not static_groups:
                        if (i1 + i) % groupsize == 0:
                            self.quantizer.find_params(
                                W[:, (i1 + i) : (i1 + i + groupsize)]
                            )

                    else:
                        idx = i1 + i

                        if actorder:
                            idx = perm[idx]

                        self.quantizer = groups[idx // groupsize]

                q, int_weight, scale = self.quantizer.fake_quantize(
                    w.unsqueeze(1)
                )

                Q1[:, i] = q.flatten()
                q = q.flatten()

                W_int1[:, i] = int_weight.flatten()
                Scale1[:, i] = scale.flatten()

                Losses1[:, i] = (w - q) ** 2 / d**2

                err1 = (w - q) / d

                W1[:, i:] -= err1.unsqueeze(1).matmul(
                    Hinv1[i, i:].unsqueeze(0)
                )

                Err1[:, i] = err1

            Q[:, i1:i2] = Q1
            W_int[:, i1:i2] = W_int1
            Scale[:, i1:i2] = Scale1
            Losses[:, i1:i2] = Losses1 / 2

            W[:, i2:] -= Err1.matmul(
                Hinv[i1:i2, i2:]
            )

        torch.cuda.synchronize()

        if actorder:
            Q = Q[:, invperm]

        if export_to_et:
            self.layer.register_buffer(
                "int_weight",
                W_int.reshape(self.layer.weight.shape),
            )

            self.layer.register_buffer(
                "scale",
                Scale,
            )

        self.layer.weight.data = Q.reshape(
            self.layer.weight.shape
        ).to(self.layer.weight.data.dtype)

        if torch.any(torch.isnan(self.layer.weight.data)):
            logging.warning("NaN in weights")

            pprint.pprint(
                (
                    self.quantizer.bits,
                    self.quantizer.scale,
                    self.quantizer.zero_point,
                )
            )

            raise ValueError("NaN in weights")

    def free(self):
        self.H = None
        self.Losses = None
        self.Trace = None

        torch.cuda.empty_cache()
        utils.cleanup_memory(verbos=False)


class CatcherStopForward(Exception):
    """Stop model forward after capturing the first decoder layer input."""
    pass


@torch.no_grad()
def gptq_fwrd(model, dataloader, dev, args):
    """
    GPTQ weight quantization.

    Adapted for Qwen3:
    - Capture all decoder-layer forward kwargs.
    - Preserve position_embeddings for Qwen3 RoPE.
    - Replay decoder layers with their original forward arguments.
    """

    logging.info("-----GPTQ Quantization-----")

    use_cache = model.config.use_cache
    model.config.use_cache = False

    layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)

    # Move the first decoder layer to GPU.
    layers[0] = layers[0].to(dev)

    dtype = next(iter(model.parameters())).dtype

    inps = torch.zeros(
        (
            args.nsamples,
            2048,
            model.config.hidden_size,
        ),
        dtype=dtype,
        device=dev,
    )

    cache = {
        "i": 0,
        "layer_args": None,
        "layer_kwargs": None,
    }

    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module

        def forward(self, inp, *layer_args, **layer_kwargs):

            if cache["i"] >= args.nsamples:
                raise CatcherStopForward()

            # GPTQ calibration currently assumes batch size = 1.
            if inp.shape[0] != 1:
                raise ValueError(
                    "GPTQ Catcher expects batch size 1, "
                    "but received {}".format(inp.shape[0])
                )

            if inp.shape[1] != 2048:
                raise ValueError(
                    "Expected sequence length 2048, "
                    "but received {}".format(inp.shape[1])
                )

            # Capture hidden states.
            inps[cache["i"]].copy_(inp[0])

            # Capture positional and attention arguments.
            if cache["layer_kwargs"] is None:
                cache["layer_args"] = layer_args
                cache["layer_kwargs"] = dict(layer_kwargs)

            cache["i"] += 1

            # Stop forward after first decoder layer.
            raise CatcherStopForward()

    # Replace the first decoder layer temporarily.
    original_layer0 = layers[0]
    layers[0] = Catcher(original_layer0)

    try:
        for batch in dataloader:
            try:
                model(batch[0].to(dev))
            except CatcherStopForward:
                pass

            if cache["i"] >= args.nsamples:
                break

    finally:
        # Always restore the original decoder layer.
        layers[0] = original_layer0

    if cache["i"] != args.nsamples:
        raise RuntimeError(
            "GPTQ calibration sample mismatch: "
            "expected {}, captured {}".format(
                args.nsamples,
                cache["i"],
            )
        )

    # Qwen3-specific important check.
    if (
        model.config.model_type == "qwen3"
        and "position_embeddings" not in cache["layer_kwargs"]
    ):
        raise RuntimeError(
            "Qwen3 GPTQ calibration did not capture "
            "position_embeddings. Check modeling_qwen3_quant.py "
            "and Qwen3 DecoderLayer.forward()."
        )

    logging.info(
        "Captured %d calibration samples.",
        cache["i"],
    )

    logging.info(
        "Captured decoder layer arguments: %s",
        list(cache["layer_kwargs"].keys()),
    )

    # Move the first layer and embedding-related modules to CPU.
    layers[0] = layers[0].cpu()

    model.model.embed_tokens = model.model.embed_tokens.cpu()
    model.model.norm = model.model.norm.cpu()

    torch.cuda.empty_cache()

    # Allocate output buffer.
    outs = torch.zeros_like(inps)

    # Save decoder layer forward arguments.
    layer_args = cache["layer_args"]
    layer_kwargs = cache["layer_kwargs"]

    quantizers = {}

    # Sequential GPTQ groups.
    sequential = [
        [
            "self_attn.k_proj.module",
            "self_attn.v_proj.module",
            "self_attn.q_proj.module",
        ],
        [
            "self_attn.o_proj.module",
        ],
        [
            "mlp.up_proj.module",
            "mlp.gate_proj.module",
        ],
        [
            "mlp.down_proj.module",
        ],
    ]

    # ---------------------------------------------------------
    # GPTQ layer-by-layer quantization
    # ---------------------------------------------------------
    for i in range(len(layers)):

        print(
            "\nLayer {}:".format(i),
            flush=True,
            end=" ",
        )

        layer = layers[i].to(dev)

        full = quant_utils.find_qlayers(
            layer,
            layers=[torch.nn.Linear],
        )

        for names in sequential:

            # Check that expected Qwen3 layers exist.
            missing = [
                name for name in names
                if name not in full
            ]

            if missing:
                raise RuntimeError(
                    "GPTQ could not find expected Linear layers "
                    "in decoder layer {}: {}. "
                    "Available layers: {}".format(
                        i,
                        missing,
                        list(full.keys()),
                    )
                )

            subset = {
                name: full[name]
                for name in names
            }

            gptq = {}

            for name in subset:

                print(
                    name,
                    end="  ",
                    flush=True,
                )

                layer_weight_bits = args.w_bits
                layer_weight_sym = not args.w_asym

                if "lm_head" in name:
                    layer_weight_bits = 16
                    continue

                if args.int8_down_proj and "down_proj" in name:
                    layer_weight_bits = 8

                gptq[name] = GPTQ(subset[name])

                gptq[name].quantizer = quant_utils.WeightQuantizer()

                gptq[name].quantizer.configure(
                    layer_weight_bits,
                    perchannel=True,
                    sym=layer_weight_sym,
                    mse=args.w_clip,
                )

            def add_batch(name):
                def tmp(_, inp, out):
                    gptq[name].add_batch(
                        inp[0].data,
                        out.data,
                    )

                return tmp

            handles = []

            for name in subset:
                handles.append(
                    subset[name].register_forward_hook(
                        add_batch(name)
                    )
                )

            try:
                # Replay the current decoder layer.
                for j in range(args.nsamples):

                    outputs = layer(
                        inps[j].unsqueeze(0),
                        *layer_args,
                        **layer_kwargs,
                    )

                    outs[j] = outputs[0].squeeze(0)

            finally:
                for handle in handles:
                    handle.remove()

            # Apply GPTQ quantization.
            for name in subset:

                layer_w_groupsize = args.w_groupsize

                gptq[name].fasterquant(
                    percdamp=args.percdamp,
                    groupsize=layer_w_groupsize,
                    actorder=args.act_order,
                    static_groups=False,
                    export_to_et=args.export_to_et,
                )

                quantizers[
                    "model.layers.{}.{}".format(i, name)
                ] = gptq[name].quantizer

                gptq[name].free()

        # Recompute outputs using quantized weights.
        for j in range(args.nsamples):

            outputs = layer(
                inps[j].unsqueeze(0),
                *layer_args,
                **layer_kwargs,
            )

            outs[j] = outputs[0].squeeze(0)

        layers[i] = layer.cpu()

        del layer
        del gptq

        torch.cuda.empty_cache()

        # Swap input/output buffers.
        inps, outs = outs, inps

    model.config.use_cache = use_cache

    utils.cleanup_memory(verbos=True)

    logging.info("-----GPTQ Quantization Done-----\n")

    return quantizers


@torch.no_grad()
def rtn_fwrd(model, dev, args, custom_layers=None):
    """
    RTN weight quantization.
    """

    if custom_layers:
        layers = custom_layers
    else:
        layers = model.model.layers

    torch.cuda.empty_cache()

    quantizers = {}

    for i in tqdm.tqdm(
        range(len(layers)),
        desc="(RtN Quant.) Layers",
    ):

        layer = layers[i].to(dev)

        subset = quant_utils.find_qlayers(
            layer,
            layers=[
                torch.nn.Linear,
                torch.nn.Embedding,
            ],
        )

        for name in subset:

            layer_weight_bits = args.w_bits
            w_groupsize = args.w_groupsize

            if "lm_head" in name:
                layer_weight_bits = 16
                continue

            if args.int8_down_proj and "down_proj" in name:
                layer_weight_bits = 8

            if args.export_to_et:
                layer_weight_bits = 8
                w_groupsize = -1

            quantizer = quant_utils.WeightQuantizer()

            quantizer.configure(
                layer_weight_bits,
                perchannel=True,
                sym=not args.w_asym,
                mse=args.w_clip,
                weight_groupsize=w_groupsize,
            )

            W = subset[name].weight.data

            quantizer.find_params(W)

            q, int_weight, scale = quantizer.fake_quantize(W)

            subset[name].weight.data = q.to(
                next(iter(layer.parameters())).dtype
            )

            if args.export_to_et:
                subset[name].register_buffer(
                    "int_weight",
                    int_weight,
                )

                subset[name].register_buffer(
                    "scale",
                    scale,
                )

            quantizers[
                "model.layers.{}.{}".format(i, name)
            ] = quantizer.cpu()

        layers[i] = layer.cpu()

        torch.cuda.empty_cache()

        del layer

    utils.cleanup_memory(verbos=True)

    return quantizers
