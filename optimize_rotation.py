
# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This code is based on the original SpinQuant implementation.

import datetime
import os
from logging import Logger

import datasets
import torch
import torch.distributed as dist
import transformers

from torch import nn
from transformers import AutoTokenizer, Trainer, default_data_collator

from train_utils.fsdp_trainer import FSDPTrainer
from train_utils.main import prepare_model
from train_utils.modeling_qwen3_quant import (
    Qwen3ForCausalLM as Qwen3ForCausalLMQuant,
)
from train_utils.optimizer import SGDG

from utils.data_utils import CustomJsonDataset
from utils.hadamard_utils import random_hadamard_matrix
from utils.process_args import process_args_ptq
from utils.utils import (
    get_local_rank,
    get_logger,
    pt_fsdp_state_dict,
)


log: Logger = get_logger("spinquant")


# ================================================================
# Rotation module
# ================================================================

class RotateModule(nn.Module):

    def __init__(self, R_init):

        super(RotateModule, self).__init__()

        self.weight = nn.Parameter(
            R_init.to(torch.float32).to(torch.device("cuda"))
        )

    def forward(self, x, transpose=False):

        if transpose:
            return x @ self.weight

        else:
            return self.weight @ x


# ================================================================
# Main training function
# ================================================================

def train() -> None:

    # ------------------------------------------------------------
    # 1. Initialize distributed training
    # ------------------------------------------------------------

    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(hours=8),
    )

    model_args, training_args, ptq_args = process_args_ptq()

    local_rank = get_local_rank()

    log.info("The rank is {}".format(local_rank))

    torch.distributed.barrier()

    # ------------------------------------------------------------
    # 2. Load Qwen3 configuration
    # ------------------------------------------------------------

    config = transformers.AutoConfig.from_pretrained(
        model_args.input_model,
        token=model_args.access_token,
    )

    log.info("Model type: {}".format(config.model_type))

    hidden_size = config.hidden_size
    num_layers = config.num_hidden_layers
    num_attention_heads = config.num_attention_heads

    # Qwen3 uses config.head_dim.
    # For Qwen3-0.6B, head_dim = 128.
    head_dim = getattr(config, "head_dim", None)

    if head_dim is None:

        raise ValueError(
            "Qwen3 config does not contain head_dim."
        )

    log.info("Hidden size: {}".format(hidden_size))
    log.info("Number of layers: {}".format(num_layers))
    log.info("Number of attention heads: {}".format(num_attention_heads))
    log.info("Attention head dimension: {}".format(head_dim))

    # ------------------------------------------------------------
    # 3. Handle tied word embeddings
    # ------------------------------------------------------------

    process_word_embeddings = False

    if config.tie_word_embeddings:

        log.info(
            "tie_word_embeddings=True. "
            "Clone lm_head from embed_tokens."
        )

        config.tie_word_embeddings = False

        process_word_embeddings = True

    # ------------------------------------------------------------
    # 4. Load Qwen3 quantized model
    # ------------------------------------------------------------

    dtype = (
        torch.bfloat16
        if training_args.bf16
        else torch.float16
    )

    model = Qwen3ForCausalLMQuant.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        config=config,
        torch_dtype=dtype,
        token=model_args.access_token,
    )

    if process_word_embeddings:

        model.lm_head.weight.data = (
            model.model.embed_tokens.weight.data.clone()
        )

    log.info("Qwen3 model loaded successfully.")

    # ------------------------------------------------------------
    # 5. Prepare model
    # ------------------------------------------------------------

    # Keep the original SpinQuant preparation procedure.
    #
    # NoHad/Had selection is controlled by ptq_args.nohad
    # inside prepare_model() and its rotation utilities.
    #
    # Do not hardcode the Had/NoHad behavior here.

    model = prepare_model(ptq_args, model)

    log.info("Model preparation completed.")

    if getattr(ptq_args, "nohad", False):

        log.info(
            "[Rotation Mode] NoHad: R3/R4 disabled."
        )

    else:

        log.info(
            "[Rotation Mode] Had: R3/R4 enabled."
        )

    # ------------------------------------------------------------
    # 6. Freeze original model parameters
    # ------------------------------------------------------------

    for param in model.parameters():

        param.requires_grad = False

    # ------------------------------------------------------------
    # 7. Initialize R1
    # ------------------------------------------------------------

    R1 = random_hadamard_matrix(
        hidden_size,
        "cuda",
    )

    model.R1 = RotateModule(R1)

    log.info(
        "[Rotation Init] R1 shape: {}".format(
            tuple(model.R1.weight.shape)
        )
    )

    # ------------------------------------------------------------
    # 8. Initialize R2 for each Qwen3 layer
    # ------------------------------------------------------------

    for i in range(num_layers):

        R2 = random_hadamard_matrix(
            head_dim,
            "cuda",
        )

        model.model.layers[i].self_attn.R2 = RotateModule(R2)

    log.info(
        "[Rotation Init] R2 initialized for {} layers.".format(
            num_layers
        )
    )

    log.info(
        "[Rotation Init] First R2 shape: {}".format(
            tuple(
                model.model.layers[0].self_attn.R2.weight.shape
            )
        )
    )

    # ------------------------------------------------------------
    # 9. Load tokenizer
    # ------------------------------------------------------------

    if local_rank == 0:

        log.info("Model initialization completed.")
        log.info("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
        token=model_args.access_token,
    )

    log.info("Tokenizer loaded successfully.")

    # ------------------------------------------------------------
    # 10. Disable KV cache
    # ------------------------------------------------------------

    model.config.use_cache = False

    # ------------------------------------------------------------
    # 11. Load local WikiText-2 dataset
    # ------------------------------------------------------------

    calibration_datasets = datasets.load_dataset(
        "parquet",
        data_files={
            "train": (
                "/home/xa00428/datasets/"
                "wikitext-2-raw-v1/"
                "train-00000-of-00001.parquet"
            ),
            "validation": (
                "/home/xa00428/datasets/"
                "wikitext-2-raw-v1/"
                "validation-00000-of-00001.parquet"
            ),
            "test": (
                "/home/xa00428/datasets/"
                "wikitext-2-raw-v1/"
                "test-00000-of-00001.parquet"
            ),
        },
    )

    log.info("WikiText-2 loaded successfully.")

    train_data = CustomJsonDataset(
        calibration_datasets["train"],
        tokenizer,
        block_size=min(
            training_args.model_max_length,
            2048,
        ),
    )

    log.info(
        "Training dataset size: {}".format(
            len(train_data)
        )
    )

    # ------------------------------------------------------------
    # 12. Set trainable parameters
    # ------------------------------------------------------------

    # Only R1 and R2 are optimized.
    # Original model parameters remain frozen.

    trainable_parameters = (
        [model.R1.weight]
        +
        [
            model.model.layers[i].self_attn.R2.weight
            for i in range(num_layers)
        ]
    )

    for param in trainable_parameters:

        param.requires_grad = True

    log.info(
        "Number of trainable rotation matrices: {}".format(
            len(trainable_parameters)
        )
    )

    # ------------------------------------------------------------
    # 13. Initialize SGDG optimizer
    # ------------------------------------------------------------

    model.seqlen = training_args.model_max_length

    optimizer = SGDG(
        trainable_parameters,
        lr=training_args.learning_rate,
        stiefel=True,
    )

    MyTrainer = Trainer

    # Use FSDP for distributed rotation training when configured.
    if (
        training_args.fsdp != ""
        and training_args.fsdp != []
    ):

        MyTrainer = FSDPTrainer

    # ------------------------------------------------------------
    # 14. Initialize Trainer
    # ------------------------------------------------------------

    trainer = MyTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=None,
        data_collator=default_data_collator,
        optimizers=(optimizer, None),
    )

    torch.distributed.barrier()

    # ------------------------------------------------------------
    # 15. Train R1 and R2
    # ------------------------------------------------------------

    if local_rank == 0:

        log.info("========================================")
        log.info("Starting rotation optimization")
        log.info("R1: enabled")
        log.info("R2: enabled")

        if getattr(ptq_args, "nohad", False):

            log.info("R3: disabled")
            log.info("R4: disabled")

        else:

            log.info("R3: enabled")
            log.info("R4: enabled")

        log.info("========================================")

    trainer.train()

    # ------------------------------------------------------------
    # 16. Collect model state
    # ------------------------------------------------------------

    if (
        training_args.fsdp != ""
        and training_args.fsdp != []
    ):

        cpu_state = pt_fsdp_state_dict(trainer.model)

    else:

        cpu_state = trainer.model.state_dict()

    # ------------------------------------------------------------
    # 17. Extract R1 and R2
    # ------------------------------------------------------------

    R_dict = {
        key.replace(".weight", ""): value
        for key, value in cpu_state.items()
        if (
            "R1.weight" in key
            or "self_attn.R2" in key
        )
    }

    # ------------------------------------------------------------
    # 18. Verify rotation matrices
    # ------------------------------------------------------------

    if local_rank == 0:

        expected_r2_keys = [
            "model.layers.{}.self_attn.R2".format(i)
            for i in range(num_layers)
        ]

        log.info("========== R.bin Verification ==========")

        log.info(
            "Total rotation keys: {}".format(
                len(R_dict)
            )
        )

        if "R1" not in R_dict:

            raise RuntimeError(
                "R1 is missing from R_dict."
            )

        log.info(
            "R1 shape: {}".format(
                tuple(R_dict["R1"].shape)
            )
        )

        missing_r2 = [
            key
            for key in expected_r2_keys
            if key not in R_dict
        ]

        if missing_r2:

            raise RuntimeError(
                "Missing R2 matrices: {}".format(
                    missing_r2
                )
            )

        log.info(
            "R2 matrices found: {}".format(
                len(expected_r2_keys)
            )
        )

        for key in expected_r2_keys:

            if tuple(R_dict[key].shape) != (
                head_dim,
                head_dim,
            ):

                raise RuntimeError(
                    "{} has unexpected shape: {}".format(
                        key,
                        tuple(R_dict[key].shape),
                    )
                )

        log.info(
            "All R1/R2 matrices passed shape verification."
        )

        # --------------------------------------------------------
        # 19. Save R.bin
        # --------------------------------------------------------

        os.makedirs(
            model_args.output_rotation_path,
            exist_ok=True,
        )

        path = os.path.join(
            model_args.output_rotation_path,
            "R.bin",
        )

        torch.save(
            R_dict,
            path,
        )

        log.info(
            "Rotation matrices saved to: {}".format(path)
        )

        log.info("========================================")

    dist.barrier()


if __name__ == "__main__":

    train()
