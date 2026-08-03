from src.sharpness import prepare_dataloader, dataloader_test, prepare_toy_dataloader

import json
import os
import wandb

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer
import logging

from src.utils import set_random_seed


def load_model(cfg, size: str, step: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir = cfg.model.cache_dir
    cache_path = None
    if cache_dir:
        cache_path = os.path.join(to_absolute_path(cache_dir), f"{cfg.model.base_repo}{size}", f"step{step}")

    model = AutoModelForCausalLM.from_pretrained(
        f"{cfg.model.base_repo}{size}",
        revision=f"step{step}",
        cache_dir=cache_path,
        dtype=torch.bfloat16 if cfg.model.bf16 else None,
        attn_implementation="eager" if cfg.compute_eigenvalues else None,
    ).to(device)

    tokenizer = AutoTokenizer.from_pretrained(f"{cfg.model.base_repo}{size}")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def load_toy_model(cfg, step: int):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        f"{cfg.model.base_repo}/checkpoint-{step}",
        dtype=torch.bfloat16 if cfg.model.bf16 else None,
        attn_implementation="eager" if cfg.compute_eigenvalues else None,
    ).to(device)

    optimizer_state = torch.load(f"{cfg.model.base_repo}/checkpoint-{step}/optimizer.pt")

    # huggingface shuffles parameters to make my life harder
    trainer = Trainer(model)

    trainer_decay_params = trainer.get_decay_parameter_names(model)
    decay_params = [name for name, _ in model.named_parameters() if name in trainer_decay_params]
    not_decay_params = [name for name, _ in model.named_parameters() if name not in trainer_decay_params]
    together = decay_params + not_decay_params

    def param_name2idx(name):
        return together.index(name)

    true_list = []
    for name, param in model.named_parameters():
        idx_in_opt = param_name2idx(name)
        true_list.append(optimizer_state["state"][idx_in_opt]["exp_avg_sq"].flatten())

    exp_avg_sq = torch.cat(true_list)

    return model, (optimizer_state, exp_avg_sq)


@hydra.main(config_path="conf", config_name="quick_sharpness", version_base=None)
def main(cfg: DictConfig):
    set_random_seed(cfg.seed)

    OmegaConf.update(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    logging.info(f"Running with config: {cfg_dict}")

    wandb.init(project="eos-overtraining", name=cfg.wandb_name)
    wandb.run.mark_preempting()
    wandb.config.update(cfg_dict)

    optimizer_state = None  # only the toy path warm-starts a preconditioner from Adam moments
    if cfg.toy:
        model, optimizer_state = load_toy_model(cfg, cfg.model.step)
        dataloader = prepare_toy_dataloader(
            dataset_name=cfg.dataset.name,
            num_samples=cfg.dataset.num_samples,
            batch_size=cfg.dataset.batch_size,
            max_length=cfg.dataset.max_length,
        )
    else:
        model, tokenizer = load_model(cfg, cfg.model.size, cfg.model.step)
        dataloader = prepare_dataloader(
            dataset_name=cfg.dataset.name,
            tokenizer=tokenizer,
            column="text",
            num_samples=cfg.dataset.num_samples,
            batch_size=cfg.dataset.batch_size,
            max_length=cfg.dataset.max_length,
            split=cfg.dataset.split,
        )

    os.makedirs(cfg.results_dir, exist_ok=True)

    metrics, all_metrics = dataloader_test(
        model,
        dataloader,
        noise_eps=cfg.noise_eps,
        n_trials=cfg.n_trials,
        device=cfg.device,
        ignore_prefix=cfg.ignore_prefix,
        compute_eigenvalues=cfg.compute_eigenvalues,
        compute_permutations=cfg.compute_permutations,
        optimizer_state=optimizer_state,
    )
    wandb.log(dict(step=cfg.model.step, noise_eps=cfg.noise_eps, **metrics))
    metrics["all_metrics"] = all_metrics
    with open(os.path.join(cfg.results_dir, f"{cfg.model.step}.json"), "w") as f:
        json.dump(metrics, f)

    logging.info(
        f"Size: {cfg.model.size}, Step: {cfg.model.step}, Noise Eps: {cfg.noise_eps}, kl_scaled: {metrics['kl_scaled']}"
    )

    del model
    torch.cuda.empty_cache()

    logging.info("Done!")
    wandb.finish()


if __name__ == "__main__":
    main()
