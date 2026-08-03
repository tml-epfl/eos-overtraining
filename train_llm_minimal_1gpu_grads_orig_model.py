import torch
import hydra
from omegaconf import DictConfig, OmegaConf, ListConfig
import os
import numpy as np

from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers import TrainerCallback
from datasets import load_dataset, load_from_disk

import logging
from pprint import pprint
import wandb
import json
import pandas as pd

from torch.utils.data import DataLoader
from src.utils import set_random_seed, load_custom_dataset, turn_tokenizer_to_instruct, DataCollatorForCausalLM
from src.eval_custom import get_grads_ll
from src.repr_diff import _collect_residuals, compute_layer_metrics, load_and_tokenize_dataset

SAVED_ADAM_STEP = None
SAVED_MODEL_WEIGHTS = None


def optimizer_params(optimizer):
    return [p for g in optimizer.param_groups for p in g["params"]]


def grads_to_vec(params, *, zero_like_on_none=True):
    return torch.nn.utils.parameters_to_vector([
        (p.grad if p.grad is not None else (torch.zeros_like(p) if zero_like_on_none else None))
        for p in params
    ])


def compute_adam_step(model: torch.nn.Module, optimizer: torch.optim.AdamW, training_grad: torch.Tensor) -> torch.Tensor:
    """Compute the Adam step direction given current optimizer state and training gradient."""
    steps = []
    grad_offset = 0
    
    for group in optimizer.param_groups:
        beta1, beta2 = group['betas']
        eps = group['eps']
        
        for p in group['params']:
            numel = p.numel()
            grad = training_grad[grad_offset:grad_offset + numel].view(p.shape)
            grad_offset += numel
            
            state = optimizer.state.get(p, {})
            if len(state) == 0:
                steps.append(grad.view(-1))
                continue
            
            exp_avg = state['exp_avg']
            exp_avg_sq = state['exp_avg_sq']
            step_num = state['step'].item() if isinstance(state['step'], torch.Tensor) else state['step']
            
            new_exp_avg = beta1 * exp_avg + (1 - beta1) * grad
            new_exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad.pow(2)
            
            bias_correction1 = 1 - beta1 ** (step_num + 1)
            bias_correction2 = 1 - beta2 ** (step_num + 1)
            
            step_dir = (new_exp_avg / bias_correction1) / (torch.sqrt(new_exp_avg_sq / bias_correction2) + eps)
            steps.append(step_dir.view(-1))
    
    return torch.cat(steps)


def compute_diff(optimizer):
    diff = []
    actual_step_flat = []
    adam_step_flat = []
    adam_offset = 0
    
    for i, p in enumerate(optimizer_params(optimizer)):
        numel = p.numel()
        actual_step = p.data - SAVED_MODEL_WEIGHTS[i]
        adam_step = SAVED_ADAM_STEP[adam_offset:adam_offset + numel].view(p.shape)
        diff.append((actual_step - adam_step).view(-1))
        actual_step_flat.append(actual_step.view(-1))
        adam_step_flat.append(adam_step.view(-1))
        adam_offset += numel
    
    actual_step_vec = torch.cat(actual_step_flat)
    adam_step_vec = torch.cat(adam_step_flat)
    cos_sim = torch.nn.functional.cosine_similarity(actual_step_vec.unsqueeze(0), adam_step_vec.unsqueeze(0)).item()
    
    return torch.cat(diff), cos_sim


class GradAlignmentCallback(TrainerCallback):
    def __init__(self, model, tokenizer, cfg: DictConfig, eval_dataset=None, data_collator=None):
        self.model = model
        self.tokenizer = tokenizer
        self.cfg = cfg
        self.eval_datasets = {}

        with open("data/eval_examples_5shot_reformatted.json", "r") as f:
            eval_json = json.load(f)
        self.eval_datasets = {}
        for dataset_name in cfg.grad_alignment_task_names:
            dataset_info = eval_json[dataset_name]
            df = pd.DataFrame({
                "prompt": el["input"],
                "choices": el["options"],
                "answer_key": el["answer_key"],
            } for el in dataset_info)
            self.eval_datasets[dataset_name] = {
                "dataframe": df,
                "column_name": "prompt",
            }

        self._accumulated_batches = []
        self._capturing = True
        model.register_forward_pre_hook(self._capture_batch_hook, with_kwargs=True)

        # Load original model and pile data for repr diff baseline
        repr_diff_layers = list(getattr(cfg, 'repr_diff_layers', None) or [])
        if len(repr_diff_layers) > 0:
            self.orig_model = AutoModelForCausalLM.from_pretrained(
                cfg.base_repo,
                revision=cfg.revision,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            ).to(next(model.parameters()).device).eval()
            pile_tokenized = load_and_tokenize_dataset(
                cfg.base_repo,
                n_samples=cfg.repr_diff_batch_size * cfg.repr_diff_n_batches,
                max_seq_len=cfg.max_length,
                revision=cfg.revision,
            )
            self._repr_diff_input_ids = pile_tokenized["input_ids"]
            self._repr_diff_attn_mask = pile_tokenized["attention_mask"]
        else:
            self.orig_model = None

        if eval_dataset is not None and data_collator is not None:
            self._eval_dataloader = DataLoader(
                eval_dataset,
                batch_size=cfg.grad_alignment_batch_size,
                collate_fn=data_collator,
                shuffle=False,
            )
        else:
            self._eval_dataloader = None

    def _capture_batch_hook(self, module, args, kwargs):
        if self.model.training and self._capturing:
            self._accumulated_batches.append({
                k: v.detach().clone() if isinstance(v, torch.Tensor) else v
                for k, v in kwargs.items()
            })

    def on_step_end(self, args, state, control, **kwargs):
        # check if the diff between computed adam step and the actual step is small
        if SAVED_ADAM_STEP is not None:
            diff, cos_sim = compute_diff(self.optimizer)
            print(diff.norm(), diff.abs().max(), diff.abs().mean(), cos_sim)
            print("--------------------------------")
            print(SAVED_ADAM_STEP.norm(), SAVED_ADAM_STEP.abs().max(), SAVED_ADAM_STEP.abs().mean())
            if wandb.run is not None:
                wandb.log({
                    "diff_norm": diff.norm(),
                    "diff_max": diff.abs().max(),
                    "diff_mean": diff.abs().mean(),
                    "cos_sim": cos_sim,
                    "adam_step_norm": SAVED_ADAM_STEP.norm(),
                })

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self._capturing = False
        self.optimizer = kwargs["optimizer"]
        training_grads = {
            n: p.grad.clone() for n, p in self.model.named_parameters()
        }

        training_grad = grads_to_vec(optimizer_params(self.optimizer))
        self.model.zero_grad()

        adam_step = compute_adam_step(self.model, self.optimizer, training_grad)

        # save the step to check the diff later when we learn the actual update
        if self.cfg.grad_alignment_check_diff:
            lr = self.optimizer.param_groups[0]['lr']
            global SAVED_ADAM_STEP
            SAVED_ADAM_STEP = -adam_step.clone() * lr  # negative because optimizer does param -= lr * step
        
        global SAVED_MODEL_WEIGHTS
        SAVED_MODEL_WEIGHTS = [p.data.clone() for p in optimizer_params(self.optimizer)]

        fake_lr = self.optimizer.param_groups[0]['lr'] if self.cfg.grad_alignment_fake_lr == -1 else self.cfg.grad_alignment_fake_lr

        steps = np.linspace(0, fake_lr * 1.1, self.cfg.grad_alignment_fake_n_points + 2)
        losses = {name: [] for name in self.cfg.grad_alignment_task_names}
        losses["eval_dataset"] = []
        losses["current_batch"] = []

        device = next(iter(self.model.parameters())).device

        # Repr diff setup
        repr_diff_layers = list(getattr(self.cfg, 'repr_diff_layers', None) or [])
        repr_diff_enabled = len(repr_diff_layers) > 0 and self.orig_model is not None
        if repr_diff_enabled:
            repr_input_ids = self._repr_diff_input_ids.to(device)
            repr_attn_mask = self._repr_diff_attn_mask.to(device)
            repr_n_total = repr_input_ids.shape[0]
            repr_bs = self.cfg.repr_diff_batch_size
            self.orig_model.to(device)
            base_acts_flat = {layer: [] for layer in repr_diff_layers}
            with torch.no_grad():
                for bi in range(0, repr_n_total, repr_bs):
                    batch_ids = repr_input_ids[bi:bi + repr_bs]
                    batch_mask = repr_attn_mask[bi:bi + repr_bs]
                    batch_residuals = _collect_residuals(
                        self.orig_model, repr_diff_layers, batch_ids, batch_mask)
                    mask_flat = batch_mask[:, 1:].bool().reshape(-1)
                    for layer in repr_diff_layers:
                        d = batch_residuals[layer].shape[-1]
                        base_acts_flat[layer].append(
                            batch_residuals[layer][:, 1:, :].reshape(-1, d)[mask_flat])
                    del batch_residuals
            for layer in repr_diff_layers:
                base_acts_flat[layer] = torch.cat(base_acts_flat[layer], dim=0)
            repr_results = {layer: [] for layer in repr_diff_layers}

        for step in steps:
            with torch.no_grad():
                param_idx = 0
                for j, p in enumerate(optimizer_params(self.optimizer)):
                    numel = p.numel()
                    p.data.copy_(SAVED_MODEL_WEIGHTS[j] - step * adam_step[param_idx:param_idx + numel].view(p.shape))
                    param_idx += numel

                for name, dataframe in self.eval_datasets.items():
                    losses[name].append(get_grads_ll(
                        self.model,
                        self.tokenizer,
                        dataframe["dataframe"],
                        "prompt",
                        batch_size=self.cfg.grad_alignment_batch_size,
                        n_batches=self.cfg.grad_alignment_n_batches
                    ))

                # eval dataset loss
                if self._eval_dataloader is not None:
                    eval_loss = 0.0
                    n_batches = 0
                    for batch_idx, batch in enumerate(self._eval_dataloader):
                        if batch_idx >= self.cfg.grad_alignment_n_batches:
                            break
                        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                        eval_loss += self.model(**batch).loss.item()
                        n_batches += 1
                    losses["eval_dataset"].append(eval_loss / n_batches if n_batches > 0 else 0.0)
                else:
                    losses["eval_dataset"].append(0.0)

                # current training batch loss (aggregated over all micro-batches)
                # if len(self._accumulated_batches) > 0:
                #     total_loss = 0.0
                #     for micro_batch in self._accumulated_batches:
                #         total_loss += self.model(**micro_batch).loss.item()
                #     losses["current_batch"].append(total_loss / len(self._accumulated_batches))
                # else:
                #     losses["current_batch"].append(0.0)

                # repr diff metrics
                if repr_diff_enabled:
                    ft_acts_flat = {layer: [] for layer in repr_diff_layers}
                    for bi in range(0, repr_n_total, repr_bs):
                        batch_ids = repr_input_ids[bi:bi + repr_bs]
                        batch_mask = repr_attn_mask[bi:bi + repr_bs]
                        ft_residuals = _collect_residuals(
                            self.model, repr_diff_layers, batch_ids, batch_mask)
                        batch_mask_flat = batch_mask[:, 1:].bool().reshape(-1)
                        for layer in repr_diff_layers:
                            d = ft_residuals[layer].shape[-1]
                            ft_acts_flat[layer].append(
                                ft_residuals[layer][:, 1:, :].reshape(-1, d)[batch_mask_flat])
                        del ft_residuals
                    for layer in repr_diff_layers:
                        ft_flat = torch.cat(ft_acts_flat[layer], dim=0)
                        metrics = compute_layer_metrics(
                            base_acts_flat[layer], ft_flat,
                            k_pca=int(getattr(self.cfg, 'repr_diff_k_pca', 32)),
                            device=str(device),
                        )
                        repr_results[layer].append(metrics)
                    del ft_acts_flat

        for j, p in enumerate(optimizer_params(self.optimizer)):
            p.data.copy_(SAVED_MODEL_WEIGHTS[j])

        print("Loss sweep along Adam step direction:")
        for name, loss_list in losses.items():
            print(f"  {name}: {[round(v, 4) for v in loss_list]}")

        if repr_diff_enabled:
            repr_metric_names = ['cka', 'mean_principal_angle', 'mean_subspace_alignment', 'eff_rank_ratio']
            print("Repr diff along Adam step direction:")
            for layer in repr_diff_layers:
                for mname in repr_metric_names:
                    vals = [r[mname] for r in repr_results[layer]]
                    print(f"  layer {layer} {mname}: {[round(v, 4) for v in vals]}")

        if wandb.run is not None:
            # columns = ["fake_lr"] + list(losses.keys())
            # data = [
            #     [float(steps[i])] + [losses[n][i] for n in losses]
            #     for i in range(len(steps))
            # ]
            # wandb.log({"loss_sweep_table": wandb.Table(columns=columns, data=data)})
            for name, loss_list in losses.items():
                for s, v in zip(steps, loss_list):
                    wandb.log({f"loss_sweep/{name}": v, "loss_sweep_fake_lr": float(s),
                    "loss_sweep_lr_proportion": float(s) /  (self.optimizer.param_groups[0]['lr'] + 1e-6)})

            if repr_diff_enabled:
                for layer in repr_diff_layers:
                    for mname in repr_metric_names:
                        vals = [r[mname] for r in repr_results[layer]]
                        for s, v in zip(steps, vals):
                            wandb.log({f"repr_diff/layer_{layer}/{mname}": v, "loss_sweep_fake_lr": float(s),
                            "loss_sweep_lr_proportion": float(s) /  (self.optimizer.param_groups[0]['lr'] + 1e-6)})

        for n, p in self.model.named_parameters():
            p.grad = training_grads[n]

        self._accumulated_batches.clear()
        self._capturing = True
        del training_grads, training_grad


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


def prepare_trainer(model, cfg: DictConfig, tokenizer):
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        eval_strategy="steps" if cfg.eval_steps is not None else "no",
        eval_steps=cfg.eval_steps,
        eval_on_start=cfg.eval_steps is not None,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_steps=cfg.num_training_steps,
        logging_steps=cfg.logging_steps,
        save_strategy="no" if cfg.save_steps is None else "steps",
        save_steps=cfg.save_steps,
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
        lr_scheduler_type="constant_with_warmup",
    )
    
    data_collator = DataCollatorForCausalLM(tokenizer, max_length=cfg.max_length)

    eval_dataset = load_custom_dataset(cfg.dataset, "test")
    callbacks = [GradAlignmentCallback(model, tokenizer, cfg,
                                       eval_dataset=eval_dataset,
                                       data_collator=data_collator)]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=load_custom_dataset(cfg.dataset, "train"),
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    return trainer


@hydra.main(config_path="conf", config_name="training_w_grads", version_base=None)
def main(cfg: DictConfig):
    set_random_seed(cfg.seed)

    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    logging.info(f"Running with config: {cfg_dict}")

    if cfg.use_wandb:
        wandb.init(project="eos-overtraining", name=cfg.wandb_name)
        wandb.run.mark_preempting()
        wandb.config.update(cfg_dict)
    else:
        logging.info("Wandb is disabled")

    model, tokenizer = load_model_and_tokenizer(cfg)
    trainer = prepare_trainer(model, cfg, tokenizer)
    trainer.train()

    if cfg.save_in_the_end:
        model.save_pretrained(f"{cfg.output_dir}/final_model")
        tokenizer.save_pretrained(f"{cfg.output_dir}/final_model")
        logging.info(f"Model saved to {cfg.output_dir}/final_model")

    logging.info("Done!")

    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
