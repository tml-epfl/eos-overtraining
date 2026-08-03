
import wandb

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging
from typing import Dict
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from datasets import load_dataset

from src.utils import set_random_seed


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
@torch.no_grad()
def estimate_kl(logits_base: torch.Tensor, logits_noisy: torch.Tensor) -> float:
    log_probs_base = F.log_softmax(logits_base, dim=-1)
    log_probs_noisy = F.log_softmax(logits_noisy, dim=-1)
    kl_per_token = F.kl_div(
        log_probs_noisy,
        log_probs_base.unsqueeze(0),
        log_target=True,
        reduction="none",
    ).sum(dim=-1)
    return kl_per_token.mean().item()


def one_batch_test(model: torch.nn.Module, inputs: Dict[str, torch.Tensor], noise_eps: float, n_trials: int) -> float:
    logits_base = get_logits(model, inputs, 0)
    logits_noisy = torch.zeros((n_trials, *logits_base.shape), device=logits_base.device, dtype=logits_base.dtype)

    for i in range(n_trials):
        logits_noisy[i] = get_logits(model, inputs, noise_eps)

    return estimate_kl(logits_base, logits_noisy)


def dataloader_test(model: torch.nn.Module, dataloader: DataLoader, noise_eps: float, n_trials: int) -> float:
    kl_value = 0
    for batch in tqdm(dataloader):
        batch = {k: v.to("cuda") for k, v in batch.items()}
        kl_value += one_batch_test(model, batch, noise_eps, n_trials) / len(dataloader)
    return kl_value


# this is a bit stupid but it's ok
def prepare_dataloader(dataset_name: str, tokenizer: AutoTokenizer, num_samples: int, batch_size: int, max_length: int, split: str = "train") -> DataLoader:
    dataset = load_dataset(dataset_name, split=split)

    # finds instances that are at least max_length long
    eligible_indices = []
    for idx in range(len(dataset)):
        length = len(tokenizer(dataset[idx]["text"])["input_ids"])
        if length >= max_length:
            eligible_indices.append(idx)
        if len(eligible_indices) >= num_samples:
            break

    if len(eligible_indices) < num_samples:
        raise ValueError("Not enough sequences meeting max_length requirement")

    dataset = dataset.select(eligible_indices[:num_samples])

    def collate_fn(batch):
        encoded = tokenizer(
            [example["text"] for example in batch],
            max_length=max_length,
            truncation=True,
            padding=False,
            return_tensors="pt",
        )
        return {"input_ids": encoded["input_ids"]}

    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn)


def load_model(cfg):
    device = "cuda"
    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_repo,
        revision=cfg.revision,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    ).to(device)

    try:
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_repo, revision=cfg.revision)
    except ValueError:
        logging.warning(
            f"No tokenizer found for {cfg.base_repo} (revision={cfg.revision}); "
            "falling back to allenai/OLMo-2-0425-1B tokenizer."
        )
        tokenizer = AutoTokenizer.from_pretrained("allenai/OLMo-2-0425-1B")

    return model, tokenizer


@hydra.main(config_path="conf", config_name="sharpness_minimal", version_base=None)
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

    model, tokenizer = load_model(cfg)
    dataloader = prepare_dataloader(
        dataset_name=cfg.dataset.name,
        tokenizer=tokenizer,
        num_samples=cfg.dataset.num_samples,
        batch_size=cfg.dataset.batch_size,
        max_length=cfg.dataset.max_length,
        split=cfg.dataset.split,
    )

    kl = dataloader_test(
        model,
        dataloader,
        noise_eps=cfg.noise_eps,
        n_trials=cfg.n_trials,
    )
    if cfg.use_wandb:
        wandb.log({"kl": kl})
    logging.info(f"KL: {kl}")

    if cfg.use_wandb:
        wandb.finish()

    logging.info("Done!")


if __name__ == "__main__":
    main()
