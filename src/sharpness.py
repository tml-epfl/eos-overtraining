from __future__ import annotations
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn.functional as F
from typing import Dict, Any, Optional
from collections import defaultdict
from torch.utils.data import DataLoader
from datasets import load_dataset
import numpy as np
from tqdm import tqdm
import logging
from datasets import DatasetDict
from src.eigenvalues import FunctionalModel, SupervisedLossFunction, Examples, WarmStartEigSolver


def noise_parameters(parameters: Dict[str, torch.Tensor], noise_eps: float) -> Dict[str, torch.Tensor]:
    return {
        k: v + torch.randn_like(v) * noise_eps for k, v in parameters
    }


@torch.no_grad()
def get_logits(model: torch.nn.Module, inputs: Dict[str, torch.Tensor], noise_eps: float) -> torch.Tensor:
    parameters = noise_parameters(model.named_parameters(), noise_eps)
    return torch.func.functional_call(model, parameters, kwargs=inputs).logits


# logits_base: (batch_size, seq_len, vocab_size)
# logits_noisy: (n_trials, batch_size, seq_len, vocab_size)
# returns the losses base and noisy, the difference between the two (scaled by noise_eps), and kl divergence between the two (scaled by noise_eps)
@torch.no_grad()
def estimate_metrics(logits_base: torch.Tensor, logits_noisy: torch.Tensor, inputs: Dict[str, torch.Tensor], ignore_prefix: int) -> Dict[str, float]:
    logits_base_trimmed = logits_base[:, ignore_prefix:-1, :]
    logits_noisy_trimmed = logits_noisy[:, :, ignore_prefix:-1, :]
    # .bool() so `~mask` is a logical not; on the raw int attention_mask `~` is a bitwise
    # not (1 -> -2, 0 -> -1), which mis-indexes target_tokens and yields NaN losses.
    mask = inputs["attention_mask"][:, ignore_prefix + 1:].bool()
    target_tokens = inputs["input_ids"][:, ignore_prefix+1:].clone()
    target_tokens[~mask] = -100

    loss_base = F.cross_entropy(
        logits_base_trimmed.transpose(1, 2),
        target_tokens,
    ).item()

    loss_noisy = F.cross_entropy(
        logits_noisy_trimmed.permute(0, 3, 1, 2),
        target_tokens.unsqueeze(0).expand_as(logits_noisy_trimmed[:, :, :, 0]),
    ).mean().item()

    log_probs_base = F.log_softmax(logits_base_trimmed, dim=-1)
    log_probs_noisy = F.log_softmax(logits_noisy_trimmed, dim=-1)
    kl_per_token = F.kl_div(
        log_probs_noisy,
        log_probs_base.unsqueeze(0),
        log_target=True,
        reduction="none",
    ).sum(dim=-1)
    kl_value = (kl_per_token * mask.unsqueeze(0)).sum() / mask.sum()

    loss_diff_scaled = loss_noisy - loss_base
    kl_scaled = kl_value.item()  # keep parity with the other float metrics (JSON/wandb serializable)

    return {
        "loss_base": loss_base,
        "loss_noisy": loss_noisy,
        "loss_diff_scaled": loss_diff_scaled,
        "kl_scaled": kl_scaled,
    }


def just_loss(logits_base: torch.Tensor, inputs: Dict[str, torch.Tensor], ignore_prefix: int) -> Dict[str, float]:
    logits_base_trimmed = logits_base[:, ignore_prefix:-1, :]
    mask = inputs["attention_mask"][:, ignore_prefix + 1:]
    target_tokens = inputs["input_ids"][:, ignore_prefix+1:].clone()
    target_tokens[~mask] = -100

    return F.cross_entropy(
        logits_base_trimmed.transpose(1, 2),
        target_tokens,
    )


def batch2loss(model: torch.nn.Module, batch: Dict[str, torch.Tensor], ignore_prefix: int) -> float:
    logits_base = model(**batch).logits
    return just_loss(logits_base, batch, ignore_prefix)


def one_batch_test(model: torch.nn.Module, input_ids: torch.Tensor, noise_eps: float, n_trials: int, device: str = "cuda", ignore_prefix: int = 0) -> Dict[str, float]:
    input_ids = input_ids.to(device)
    logits_base = get_logits(model, input_ids, 0)
    logits_noisy = torch.zeros((n_trials, *logits_base.shape), device=logits_base.device, dtype=logits_base.dtype)
    for i in range(n_trials):
        logits_noisy[i] = get_logits(model, input_ids, noise_eps)
    return estimate_metrics(logits_base, logits_noisy, input_ids, ignore_prefix)


class Preconditioner:
    @classmethod
    def make_from_optimizer_state(cls, optimizer_state):
        optimizer_state, exp_avg_sq = optimizer_state
        
        step = optimizer_state["state"][0]["step"]
        beta1 = optimizer_state["param_groups"][0]["betas"][0]
        beta2 = optimizer_state["param_groups"][0]["betas"][1]
        eps = optimizer_state["param_groups"][0]["eps"]

        P = (1 - beta1 ** step) * (torch.sqrt(exp_avg_sq / (1 - beta2 ** step)) + eps)
        return cls(P)
    
    def __init__(self, P):
        self.P = P

    def __call__(self, v):
        return v * self.P

    def pow(self, power: float) -> Preconditioner:
        return Preconditioner(self.P**power)


def compute_top_eigenvalue(model: torch.nn.Module, dataloader: DataLoader, device: str = "cuda", ignore_prefix: int = 0, optimizer_state: Optional[Dict[str, Any]] = None) -> float:
    w, model_fn = FunctionalModel.make_functional(model)
    examples = [
        Examples(
            inputs=ex["input_ids"][:, :-1].to(device),
            labels=ex["input_ids"][:, 1:].to(device)
        )
        for ex in dataloader
    ]

    def ce_with_prefix(logits, labels):
        return torch.nn.functional.cross_entropy(
            logits[:, :, ignore_prefix:],
            labels[:, ignore_prefix:],
        )

    loss_fn = SupervisedLossFunction(model_fn, ce_with_prefix, examples)

    eig_solver = WarmStartEigSolver(loss_fn, w, initial_neigs=1)
    no_precond = eig_solver.update(w)[0].squeeze().item()

    if optimizer_state is not None:
        eig_solver = WarmStartEigSolver(loss_fn, w, initial_neigs=1)
        preconditioner = Preconditioner.make_from_optimizer_state(optimizer_state)
        precond = eig_solver.update(w, preconditioner)[0].squeeze().item()
    else:
        precond = None

    return no_precond, precond


def dataloader_test(model: torch.nn.Module, dataloader: DataLoader, noise_eps: float, n_trials: int, device: str = "cuda", ignore_prefix: int = 0, compute_eigenvalues: bool = False, compute_permutations: bool = False, optimizer_state: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
    agg_metrics = defaultdict(float)
    all_metrics = []

    result = {}

    if compute_permutations:
        for batch in tqdm(dataloader):
            metrics = one_batch_test(model, batch, noise_eps, n_trials, device, ignore_prefix)
            for k, v in metrics.items():
                agg_metrics[k] += v / len(dataloader)
            all_metrics.append(metrics)

        result.update(dict(agg_metrics))

    logging.info(f"Computing top eigenvalue")

    if compute_eigenvalues:
        result["top_eigenvalue"], result["top_eigenvalue_precond"] = compute_top_eigenvalue(model, dataloader, device, ignore_prefix, optimizer_state)

    return result, all_metrics


def prepare_toy_dataloader(dataset_name: str, num_samples: int, batch_size: int, max_length: int) -> DataLoader:
    dataset = DatasetDict.load_from_disk(dataset_name)["test"]
    dataset = dataset.select(range(num_samples))

    def collate_fn(batch):
        return {"input_ids": torch.LongTensor([example["input_ids"][:max_length] for example in batch])}

    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)


# this is a bit stupid but ok
def prepare_dataloader(dataset_name: str, tokenizer: AutoTokenizer, column: str, num_samples: int, batch_size: int, max_length: int, split: str = "train") -> DataLoader:
    dataset = load_dataset(dataset_name, split=split)
    samples_to_take = np.random.choice(len(dataset), size=num_samples, replace=False)
    dataset = dataset.select(samples_to_take)

    def collate_fn(batch):
        encoded = tokenizer(
            [example[column] for example in batch],
            max_length=max_length,
            truncation=True,
            padding=True,
            padding_side="right",
            return_tensors="pt",
        )
        return encoded

    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)
