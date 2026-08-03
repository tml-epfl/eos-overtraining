#!/bin/bash

# Baseline evaluations for all models/revisions used in sweeps.
# Each block matches the batch_size from the corresponding sweep config.

# Run from the repo root so that `-m src.eval_llm_minimal` resolves the src package.
cd "$(dirname "$0")"

EVAL_SCRIPT="python -m src.eval_llm_minimal"
OUT_DIR=data/colm/baselines
mkdir -p $OUT_DIR

# =============================================================================
# sweeps_colm/main — final checkpoints (no revision)
# =============================================================================

# olmo12-1b.yaml: OLMo-1B + OLMo-2-1B, batch_size=16
uv run $EVAL_SCRIPT model_path=allenai/OLMo-1B-hf        batch_size=16 output_path=$OUT_DIR/OLMo-1B-hf.json
uv run $EVAL_SCRIPT model_path=allenai/OLMo-2-0425-1B    batch_size=16 output_path=$OUT_DIR/OLMo-2-0425-1B.json

# hubble-1b.yaml: batch_size=16
uv run $EVAL_SCRIPT model_path=allegrolab/hubble-1b-500b_toks-standard-hf batch_size=16 output_path=$OUT_DIR/hubble-1b.json

# gemma-1b.yaml: batch_size=8
uv run $EVAL_SCRIPT model_path=google/gemma-3-1b-pt batch_size=8 output_path=$OUT_DIR/gemma-3-1b-pt.json

# smollm-3.yaml: batch_size=4
uv run $EVAL_SCRIPT model_path=HuggingFaceTB/SmolLM3-3B-Base batch_size=4 output_path=$OUT_DIR/SmolLM3-3B-Base.json

# =============================================================================
# sweeps_main/exp1_big_training — developmental checkpoints
# =============================================================================

# olmo1.yaml: OLMo-1B-hf, batch_size not specified → use default (16)
for rev in \
    step10000-tokens41B \
    step117850-tokens494B \
    step358000-tokens1501B \
    step447000-tokens1874B \
    step561250-tokens2353B \
    step738000-tokens3094B; do
  uv run $EVAL_SCRIPT model_path=allenai/OLMo-1B-hf revision=$rev batch_size=16 output_path=$OUT_DIR/OLMo-1B-hf--${rev}.json
done

# olmo2.yaml: OLMo-2-0425-1B, batch_size not specified → use default (16)
for rev in \
    stage1-step20000-tokens42B \
    stage1-step390000-tokens818B \
    stage1-step770000-tokens1615B \
    stage1-step1150000-tokens2412B \
    stage1-step1530000-tokens3209B \
    stage1-step1907359-tokens4001B; do
  uv run $EVAL_SCRIPT model_path=allenai/OLMo-2-0425-1B revision=$rev batch_size=16 output_path=$OUT_DIR/OLMo-2-0425-1B--${rev}.json
done

# smollm.yaml: SmolLM3-3B-checkpoints, batch_size=4
for rev in \
    stage1-step-2600000 \
    stage1-step-3200000 \
    stage2-step-3800000 \
    stage3-step-4240000 \
    stage3-step-4520000 \
    stage3-step-4720000; do
  uv run $EVAL_SCRIPT model_path=HuggingFaceTB/SmolLM3-3B-checkpoints revision=$rev batch_size=4 output_path=$OUT_DIR/SmolLM3-3B-checkpoints--${rev}.json
done

# =============================================================================
# sweeps_colm/developmental — only Hubble (OLMo-1B & OLMo-2-1B already covered above)
# =============================================================================

# hubble-1b.yaml: batch_size=16
for rev in \
    step80000 \
    step112000 \
    step144000 \
    step174000 \
    step206000 \
    step238500; do
  uv run $EVAL_SCRIPT model_path=allegrolab/hubble-1b-500b_toks-standard-hf revision=$rev batch_size=16 output_path=$OUT_DIR/hubble-1b--${rev}.json
done

echo "All baseline evaluations completed!"
