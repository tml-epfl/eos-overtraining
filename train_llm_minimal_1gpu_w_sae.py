import os

import gc

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
import wandb
import logging
import shutil

from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers import TrainerCallback, EarlyStoppingCallback

from src.utils import set_random_seed, load_custom_dataset, turn_tokenizer_to_instruct, DataCollatorForCausalLM
from src.eval_llm_minimal import run_lm_eval

from src.sae_token_diff import (
    load_sae,
    load_and_tokenize_dataset,
    run_pairwise_comparison,
    aggregate_metrics,
    JumpReLUSAE,
)
from src.repr_diff import (
    load_and_tokenize_dataset as repr_load_and_tokenize_dataset,
    run_pairwise_comparison as repr_run_pairwise_comparison,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Existing LM-eval callback (unchanged)
# ---------------------------------------------------------------------------

class StepLRCallback(TrainerCallback):
    """Drop the learning rate by a constant factor at a specified step (once)."""

    def __init__(self, step_at: int, factor: float):
        self.step_at = step_at
        self.factor = factor
        self._dropped = False

    def on_step_begin(self, args, state, control, **kwargs):
        if not self._dropped and state.global_step >= self.step_at:
            lr_scheduler = kwargs.get("lr_scheduler")
            optimizer = kwargs.get("optimizer")
            if lr_scheduler is None or optimizer is None:
                return
            lr_scheduler.base_lrs = [lr * self.factor for lr in lr_scheduler.base_lrs]
            for pg in optimizer.param_groups:
                pg["lr"] = pg["lr"] * self.factor
            self._dropped = True
            log.info(
                "StepLRCallback: dropped base LR by %.4f at step %d (new lr=%.2e)",
                self.factor, state.global_step, optimizer.param_groups[0]["lr"],
            )


class LMEvalCallback(TrainerCallback):
    def __init__(self, tokenizer, cfg):
        self.tokenizer = tokenizer
        self.cfg = cfg

    def on_evaluate(self, args, state, control, model, **kwargs):
        model.eval()
        results = run_lm_eval(self.cfg, model, self.tokenizer)

        if wandb.run:
            log_dict = {"train/global_step": state.global_step, "global_step": state.global_step}
            for task_name, task_results in results.items():
                for metric_name, value in task_results.items():
                    if isinstance(value, (int, float)):
                        log_dict[f"lm_eval/{task_name}/{metric_name}"] = value
            wandb.log(log_dict)


# ---------------------------------------------------------------------------
# SAE diff callback
# ---------------------------------------------------------------------------

class SAEDiffCallback(TrainerCallback):
    """
    At each eval step, computes token-level SAE feature-diff metrics between
    the frozen base model and the current (training) model, then logs to wandb.

    All heavy resources (base_model, saes) are kept resident in VRAM to avoid
    repeated loading overhead.
    """

    def __init__(
        self,
        base_model,                      # frozen base model, already on device
        saes: dict[int, JumpReLUSAE],   # {layer: sae}, already on device
        tokenized: dict,                 # CPU tokenized dataset for eval
        sae_layers: list[int],
        batch_size: int,
        device: str,
        sae_chunk_size: int = 2048,
    ):
        self.base_model = base_model
        self.saes = saes
        self.tokenized = tokenized
        self.sae_layers = sae_layers
        self.batch_size = batch_size
        self.device = device
        self.sae_chunk_size = sae_chunk_size

    @torch.no_grad()
    def on_evaluate(self, args, state, control, model, **kwargs):
        model.eval()
        log.info("SAEDiffCallback: computing token-level SAE diff metrics ...")

        results_by_layer = run_pairwise_comparison(
            self.base_model,
            model,
            self.saes,
            self.sae_layers,
            self.tokenized,
            self.batch_size,
            self.device,
            self.sae_chunk_size,
        )

        if not wandb.run:
            return

        log_dict = {
            "train/global_step": state.global_step,
            "global_step": state.global_step,
        }

        for layer, per_token_metrics in results_by_layer.items():
            agg = aggregate_metrics(per_token_metrics)
            for metric_name, stats in agg.items():
                # Log mean for all metrics; also p75/p90 for the key ones
                log_dict[f"sae_diff/layer{layer}/{metric_name}"] = stats["mean"]
                if metric_name in ("jaccard_dist", "cosine_dist", "relative_l2",
                                   "n_symmetric_diff", "born_rate", "killed_rate"):
                    log_dict[f"sae_diff/layer{layer}/{metric_name}_median"] = stats["median"]
                    log_dict[f"sae_diff/layer{layer}/{metric_name}_p90"]    = stats["p90"]

        wandb.log(log_dict)
        log.info(
            "SAEDiffCallback: logged %d metrics to wandb (step %d)",
            len(log_dict) - 2,
            state.global_step,
        )


# ---------------------------------------------------------------------------
# Repr-diff callback
# ---------------------------------------------------------------------------

class ReprDiffCallback(TrainerCallback):
    """
    At each eval step, computes CKA, principal angles, and effective rank
    between the frozen base model and the current (training) model, then
    logs scalar metrics to wandb.
    """

    def __init__(
        self,
        base_model,
        tokenized: dict,
        layers: list[int],
        batch_size: int,
        device: str,
        k_pca: int = 32,
        max_tokens: int = 8192,
    ):
        self.base_model = base_model
        self.tokenized  = tokenized
        self.layers     = layers
        self.batch_size = batch_size
        self.device     = device
        self.k_pca      = k_pca
        self.max_tokens = max_tokens

    @torch.no_grad()
    def on_evaluate(self, args, state, control, model, **kwargs):
        model.eval()
        log.info("ReprDiffCallback: computing repr-diff metrics ...")

        results = repr_run_pairwise_comparison(
            base_model = self.base_model,
            ft_model   = model,
            layers     = self.layers,
            tokenized  = self.tokenized,
            batch_size = self.batch_size,
            device     = self.device,
            k_pca      = self.k_pca,
            max_tokens = self.max_tokens,
        )

        if not wandb.run:
            return

        log_dict = {
            "train/global_step": state.global_step,
            "global_step":       state.global_step,
        }
        for layer, metrics in results.items():
            prefix = f"repr_diff/layer{layer}"
            log_dict[f"{prefix}/cka"]                    = metrics["cka"]
            log_dict[f"{prefix}/mean_principal_angle"]   = metrics["mean_principal_angle"]
            log_dict[f"{prefix}/mean_subspace_alignment"] = metrics["mean_subspace_alignment"]
            log_dict[f"{prefix}/eff_rank_base"]          = metrics["eff_rank_base"]
            log_dict[f"{prefix}/eff_rank_ft"]            = metrics["eff_rank_ft"]
            log_dict[f"{prefix}/eff_rank_ratio"]         = metrics["eff_rank_ratio"]

        wandb.log(log_dict)
        log.info(
            "ReprDiffCallback: logged %d metrics to wandb (step %d)",
            len(log_dict) - 2,
            state.global_step,
        )


# ---------------------------------------------------------------------------
# Resource loading
# ---------------------------------------------------------------------------

def load_frozen_base_model(cfg: DictConfig, device: str):
    """Load and freeze the base model. Shared between SAE and repr-diff callbacks."""
    log.info("Loading frozen base model: %s", cfg.base_repo)
    base_model = AutoModelForCausalLM.from_pretrained(
        cfg.base_repo,
        revision=cfg.revision,
        trust_remote_code=True,
    ).to(device).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    return base_model


def prepare_sae_resources(cfg: DictConfig, device: str, base_model=None) -> tuple[object, dict, dict]:
    """
    Load the frozen base model (or reuse a supplied one), all SAEs, and the
    tokenized eval dataset.

    Returns
    -------
    base_model  : frozen AutoModelForCausalLM on `device`
    saes        : {layer: JumpReLUSAE} on `device`
    tokenized   : CPU dict of input_ids / attention_mask
    """
    if base_model is None:
        base_model = load_frozen_base_model(cfg, device)

    log.info("Loading SAEs: repo=%s, layers=%s, width=%s, l0=%s",
             cfg.sae_repo, cfg.sae_layers, cfg.sae_width, cfg.sae_l0)
    saes = {}
    for layer in cfg.sae_layers:
        saes[layer] = load_sae(layer, cfg.sae_repo, cfg.sae_width, cfg.sae_l0, device)

    log.info("Tokenising SAE eval dataset (%d samples, max_len=%d) ...",
             cfg.sae_n_samples, cfg.sae_max_seq_len)
    tokenized = load_and_tokenize_dataset(
        cfg.base_repo,
        n_samples=cfg.sae_n_samples,
        max_seq_len=cfg.sae_max_seq_len,
    )

    return base_model, saes, tokenized


# ---------------------------------------------------------------------------
# Model + trainer construction (mirrors train_llm_minimal_1gpu.py)
# ---------------------------------------------------------------------------

def load_model_and_tokenizer(cfg: DictConfig):
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_repo,
        revision=cfg.revision,
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.base_repo,
        revision=cfg.revision,
        trust_remote_code=True,
    )

    tokenizer = turn_tokenizer_to_instruct(tokenizer)

    return model, tokenizer


def prepare_trainer(model, cfg: DictConfig, tokenizer, extra_callbacks=None):
    early_stopping = cfg.early_stopping_patience is not None

    if early_stopping:
        save_strategy = "steps"
        save_steps = cfg.eval_steps
    else:
        save_strategy = "no" if cfg.save_steps is None else "steps"
        save_steps = cfg.save_steps

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        eval_strategy="steps" if cfg.eval_steps is not None else "no",
        eval_steps=cfg.eval_steps,
        eval_on_start=cfg.eval_steps is not None and cfg.eval_on_start,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_steps=cfg.num_training_steps,
        logging_steps=cfg.logging_steps,
        save_strategy=save_strategy,
        save_steps=save_steps,
        save_total_limit=cfg.early_stopping_patience if early_stopping else 1,
        load_best_model_at_end=early_stopping,
        metric_for_best_model="eval_loss" if early_stopping else None,
        greater_is_better=False if early_stopping else None,
        seed=cfg.seed,
        remove_unused_columns=False,
        max_grad_norm=cfg.max_grad_norm,
        report_to="wandb" if cfg.use_wandb else "none",
        bf16=True,
        learning_rate=cfg.learning_rate,
        adam_beta1=cfg.adam_beta1,
        adam_beta2=cfg.adam_beta2,
        weight_decay=cfg.weight_decay,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type=cfg.scheduler_type,
        optim=cfg.optimizer,
        optim_args=f"momentum={cfg.sgd_momentum}" if cfg.optimizer == "sgd" else None,
    )

    data_collator = DataCollatorForCausalLM(tokenizer, max_length=cfg.max_length)

    callbacks = []
    if cfg.lr_step_at is not None:
        callbacks.append(StepLRCallback(step_at=cfg.lr_step_at, factor=cfg.lr_step_factor))
    if early_stopping:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=cfg.early_stopping_patience))
    if cfg.eval_steps is not None and cfg.eval_tasks:
        callbacks.append(LMEvalCallback(tokenizer, cfg))
    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=load_custom_dataset(cfg.dataset, "train"),
        eval_dataset=load_custom_dataset(cfg.dataset, "test"),
        data_collator=data_collator,
        callbacks=callbacks,
    )

    return trainer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@hydra.main(config_path="conf", config_name="training_minimal_sae", version_base=None)
def main(cfg: DictConfig):
    set_random_seed(cfg.seed)

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    logging.info(f"Running with config: {cfg_dict}")

    if cfg.early_stopping_patience is not None and cfg.eval_steps is None:
        raise ValueError("early_stopping_patience requires eval_steps to be set")
    if cfg.sae_callback and cfg.eval_steps is None:
        raise ValueError("sae_callback requires eval_steps to be set")
    if cfg.repr_diff_callback and cfg.eval_steps is None:
        raise ValueError("repr_diff_callback requires eval_steps to be set")

    if cfg.use_wandb:
        wandb.init(project="eos-overtraining", name=cfg.wandb_name, resume="allow")
        wandb.run.mark_preempting()
        wandb.config.update(cfg_dict, allow_val_change=True)
    else:
        logging.info("Wandb is disabled")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # --- Shared frozen base model (loaded once if any diff callback is enabled) ---
    shared_base_model = None
    if cfg.sae_callback or cfg.repr_diff_callback:
        shared_base_model = load_frozen_base_model(cfg, device)

    # --- SAE diff callback ---
    sae_callback = None
    if cfg.sae_callback:
        _, saes, sae_tokenized = prepare_sae_resources(cfg, device, base_model=shared_base_model)
        sae_callback = SAEDiffCallback(
            base_model=shared_base_model,
            saes=saes,
            tokenized=sae_tokenized,
            sae_layers=list(cfg.sae_layers),
            batch_size=cfg.sae_eval_batch_size,
            device=device,
            sae_chunk_size=cfg.sae_chunk_size,
        )
        log.info("SAEDiffCallback ready.")

    # --- Repr-diff callback ---
    repr_diff_callback = None
    repr_diff_tokenized = None
    if cfg.repr_diff_callback:
        log.info("Tokenising repr-diff eval dataset (%d samples, max_len=%d) ...",
                 cfg.repr_diff_n_samples, cfg.repr_diff_max_seq_len)
        repr_diff_tokenized = repr_load_and_tokenize_dataset(
            cfg.base_repo,
            n_samples   = cfg.repr_diff_n_samples,
            max_seq_len = cfg.repr_diff_max_seq_len,
            revision    = cfg.revision,
        )
        repr_diff_callback = ReprDiffCallback(
            base_model = shared_base_model,
            tokenized  = repr_diff_tokenized,
            layers     = list(cfg.repr_diff_layers),
            batch_size = cfg.repr_diff_batch_size,
            device     = device,
            k_pca      = cfg.repr_diff_k_pca,
            max_tokens = cfg.repr_diff_max_tokens,
        )
        log.info("ReprDiffCallback ready.")

    # --- Training ---
    final_model_path = f"{cfg.output_dir}/final_model"
    already_trained = os.path.exists(final_model_path)

    if not already_trained:
        last_checkpoint = None
        if os.path.isdir(cfg.output_dir):
            checkpoints = [d for d in os.listdir(cfg.output_dir) if d.startswith("checkpoint-")]
            if checkpoints:
                last_checkpoint = os.path.join(
                    cfg.output_dir,
                    max(checkpoints, key=lambda x: int(x.split("-")[-1])),
                )
                logging.info(f"Resuming from checkpoint: {last_checkpoint}")

        model, tokenizer = load_model_and_tokenizer(cfg)
        extra_callbacks = [cb for cb in [sae_callback, repr_diff_callback] if cb is not None]
        trainer = prepare_trainer(
            model, cfg, tokenizer,
            extra_callbacks=extra_callbacks or None,
        )
        trainer.train(resume_from_checkpoint=last_checkpoint)

        if cfg.save_in_the_end:
            model.save_pretrained(final_model_path)
            tokenizer.save_pretrained(final_model_path)
            logging.info(f"Model saved to {final_model_path}")

        del model, trainer
        torch.cuda.empty_cache()
        gc.collect()

        for d in os.listdir(cfg.output_dir):
            if d.startswith("checkpoint-"):
                shutil.rmtree(os.path.join(cfg.output_dir, d))
                logging.info(f"Removed checkpoint: {d}")
    else:
        logging.info(f"Training already complete, found {final_model_path}")

    # --- Clean up diff resources ---
    if shared_base_model is not None:
        to_del = [shared_base_model]
        if cfg.sae_callback:
            to_del += [saes, sae_tokenized, sae_callback]
        if cfg.repr_diff_callback:
            to_del += [repr_diff_tokenized, repr_diff_callback]
        del to_del
        torch.cuda.empty_cache()
        gc.collect()

    logging.info("Done!")

    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
