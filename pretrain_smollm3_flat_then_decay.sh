#!/bin/bash

# SmolLM3-3B partial pretraining, flat LR 2e-4 for 1000 steps, then linear decay
# to 0 over the next 1000 steps (2000 steps total).
# batch_size=2 x accum 64 x 4 GPUs = 512 seqs (~2.1M tokens) per step.

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run torchrun --nproc_per_node=4 train_llm_pretrain_1gpu.py \
     base_repo=HuggingFaceTB/SmolLM3-3B-checkpoints \
     revision=stage2-step-3800000 \
     optimizer_state_path=null \
     learning_rate=2e-4 \
     lr_schedule=flat_then_linear \
     lr_flat_steps=1000 \
     lr_decay_steps=1000 \
     lr_final_fraction=0.0 \
     batch_size=2 \
     gradient_accumulation_steps=64 \
     save_steps=200 \
     wandb_name=smollm3b-pretrain-flat-then-decay \
     output_dir=data/smollm3/flat-then-decay
