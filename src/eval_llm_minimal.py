import json
import torch
import numpy as np
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
from scipy.special import softmax
from tqdm import tqdm

import lm_eval
from lm_eval.models.huggingface import HFLM

from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from src.utils import turn_tokenizer_to_instruct, load_custom_dataset, DataCollatorForCausalLM


def compute_correct_probs(samples, task_name):
    """Compute mean probability assigned to the correct answer from logged samples."""
    correct_probs = []
    for sample in samples:
        log_likelihoods = [r[0][0] for r in sample["resps"]]
        probs = softmax(log_likelihoods)
        target_idx = sample["target"]
        if isinstance(target_idx, str) and task_name != "winogrande":
            target_idx = ord(target_idx) - ord('A')
        elif isinstance(target_idx, str) and task_name == "winogrande":
            target_idx = int(sample["doc"]["answer"]) - 1
        correct_probs.append(probs[target_idx])
    return np.mean(correct_probs)


def load_model_and_tokenizer(cfg: DictConfig):
    revision = cfg.get("revision", None)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        revision=revision,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, revision=revision, trust_remote_code=True)

    if cfg.apply_chat_template and tokenizer.chat_template is None:
        tokenizer = turn_tokenizer_to_instruct(tokenizer)

    return model, tokenizer


def run_lm_eval(cfg: DictConfig, model, tokenizer):
    lm_eval_batch_size = cfg.get("lm_eval_batch_size") or cfg.batch_size
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=lm_eval_batch_size)

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=list(cfg.eval_tasks),
        batch_size=lm_eval_batch_size,
        log_samples=True,
        num_fewshot=cfg.num_fewshot,
        apply_chat_template=getattr(cfg, "apply_chat_template", True)
    )

    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    return_results = {}
    for task_name in cfg.eval_tasks:
        task_results = results["results"].get(task_name, {})
        acc = task_results.get("acc,none", task_results.get("acc", "N/A"))
        acc_norm = task_results.get("acc_norm,none", task_results.get("acc_norm", "N/A"))
        
        correct_prob = "N/A"
        if task_name in results.get("samples", {}):
            correct_prob = compute_correct_probs(results["samples"][task_name], task_name)
        
        return_results[task_name] = {
            "accuracy": acc,
            "accuracy_normalized": acc_norm,
            "probability_of_correct": correct_prob
        }
        print(f"{task_name}: acc={acc}, acc_norm={acc_norm}, correct_prob={correct_prob:.4f}" if correct_prob != "N/A" else f"{task_name}: acc={acc}, acc_norm={acc_norm}")
    print("=" * 60)

    return return_results


def run_sft_eval(cfg: DictConfig, model, tokenizer):
    test_dataset = load_custom_dataset(cfg.sft_dataset, "test")
    data_collator = DataCollatorForCausalLM(tokenizer, max_length=cfg.max_length)

    training_args = TrainingArguments(
        output_dir="/tmp/sft_eval",
        per_device_eval_batch_size=cfg.batch_size,
        remove_unused_columns=False,
        bf16=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=test_dataset,
        data_collator=data_collator,
    )

    metrics = trainer.evaluate()
    perplexity = np.exp(metrics["eval_loss"])

    print("\n" + "=" * 60)
    print("SFT Evaluation Results")
    print("=" * 60)
    print(f"Test Loss: {metrics['eval_loss']:.4f}")
    print(f"Test Perplexity: {perplexity:.4f}")
    print("=" * 60)

    return {"loss": metrics["eval_loss"], "perplexity": perplexity}



@hydra.main(config_path="../conf", config_name="eval_minimal", version_base=None)
def main(cfg: DictConfig):
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    logging.info(f"Running with config: {cfg_dict}")

    model, tokenizer = load_model_and_tokenizer(cfg)

    all_results = {}
    all_results["lm_eval"] = run_lm_eval(cfg, model, tokenizer)

    if cfg.get("sft_dataset"):
        all_results["sft_eval"] = run_sft_eval(cfg, model, tokenizer)

    if cfg.output_path:
        with open(cfg.output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        logging.info(f"Results saved to {cfg.output_path}")


if __name__ == "__main__":
    main()
