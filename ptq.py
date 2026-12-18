
# coding=utf-8
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in
# the LICENSE file in the root directory of this source tree.

import datetime
from logging import Logger

import torch
import torch.distributed as dist
import transformers
from transformers import AutoTokenizer

from eval_utils.main import ptq_model
from train_utils.modeling_qwen3_quant import Qwen3ForCausalLM
from utils import data_utils, eval_utils, utils
from utils.process_args import process_args_ptq


log: Logger = utils.get_logger("spinquant")


def train() -> None:
    # 1. Initialize distributed environment
    dist.init_process_group(
        backend="nccl",
        timeout=datetime.timedelta(hours=8),
    )

    model_args, training_args, ptq_args = process_args_ptq()
    local_rank = utils.get_local_rank()

    log.info("The rank is {}".format(local_rank))
    log.info("Input model: {}".format(model_args.input_model))

    torch.distributed.barrier()

    # 2. Load Qwen3 config
    config = transformers.AutoConfig.from_pretrained(
        model_args.input_model,
        token=model_args.access_token,
        local_files_only=True,
    )

    if config.model_type != "qwen3":
        raise ValueError(
            "Expected Qwen3 model, but got model_type={}".format(
                config.model_type
            )
        )

    log.info("Model type: {}".format(config.model_type))
    log.info("Hidden size: {}".format(config.hidden_size))
    log.info("Number of layers: {}".format(config.num_hidden_layers))
    log.info("Number of attention heads: {}".format(
        config.num_attention_heads
    ))
    log.info("Number of KV heads: {}".format(
        config.num_key_value_heads
    ))

    # 3. Handle tied word embeddings
    process_word_embeddings = False

    if config.tie_word_embeddings:
        log.info(
            "tie_word_embeddings=True. "
            "Untying lm_head and copying embedding weights."
        )
        config.tie_word_embeddings = False
        process_word_embeddings = True

    # 4. Select model dtype
    dtype = (
        torch.bfloat16
        if training_args.bf16
        else torch.float16
    )

    log.info("Loading model with dtype: {}".format(dtype))

    # 5. Load custom Qwen3 Quant model
    model = Qwen3ForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        config=config,
        torch_dtype=dtype,
        token=model_args.access_token,
        local_files_only=True,
    )

    # Restore the original embedding weights into lm_head
    if process_word_embeddings:
        model.lm_head.weight.data = (
            model.model.embed_tokens.weight.data.clone()
        )

    model.cuda()
    model.eval()

    log.info("Qwen3 model loaded successfully.")

    # 6. Run PTQ
    model = ptq_model(
        ptq_args,
        model,
        model_args,
    )

    model.seqlen = training_args.model_max_length

    if local_rank == 0:
        log.info("Model PTQ completed.")
        log.info("Start to load tokenizer...")

    # 7. Load Qwen3 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_args.input_model,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
        add_eos_token=False,
        add_bos_token=False,
        token=model_args.access_token,
        local_files_only=True,
    )

    log.info("Tokenizer loaded successfully.")
    log.info("Tokenizer class: {}".format(
        tokenizer.__class__.__name__
    ))

    # 8. Disable KV cache for PPL evaluation
    model.config.use_cache = False

    # 9. Load WikiText-2 evaluation dataset
    testloader = data_utils.get_wikitext2(
        seed=ptq_args.seed,
        seqlen=2048,
        tokenizer=tokenizer,
        eval_mode=True,
    )

    # 10. Evaluate WikiText-2 perplexity
    dataset_ppl = eval_utils.evaluator(
        model,
        testloader,
        utils.DEV,
        ptq_args,
    )

    log.info("WikiText-2 PPL: {}".format(dataset_ppl))

    dist.barrier()


if __name__ == "__main__":
    train()
