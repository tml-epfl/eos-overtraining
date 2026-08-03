import os
import json

import torch
import hydra
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import LambdaLR

from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from accelerate import skip_first_batches
from datasets import load_dataset

import logging
import wandb

from src.utils import set_random_seed

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset: stream DCLM-baseline and pack documents into fixed-length blocks.
# ---------------------------------------------------------------------------
class PackedStreamingDataset(torch.utils.data.IterableDataset):
    """Stream a text dataset from HF, tokenize, and yield contiguous blocks of
    `seq_len` tokens (documents separated by EOS). Labels == input_ids."""

    def __init__(self, repo, revision, split, text_field, tokenizer, seq_len, shuffle_buffer, seed):
        self.repo = repo
        self.revision = revision
        self.split = split
        self.text_field = text_field
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed

    def __iter__(self):
        ds = load_dataset(self.repo, revision=self.revision, split=self.split, streaming=True)
        if self.shuffle_buffer:
            ds = ds.shuffle(buffer_size=self.shuffle_buffer, seed=self.seed)

        # Shard the (identically shuffled) stream disjointly across all consumers:
        # one shard per (distributed rank x dataloader worker). Single-GPU/no-worker
        # collapses to a single shard. Requires accelerate batch-dispatch to be off
        # so each rank consumes its own shard rather than rank 0 feeding everyone.
        rank = int(os.environ.get("RANK", 0))
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        worker = torch.utils.data.get_worker_info()
        num_workers = worker.num_workers if worker is not None else 1
        worker_id = worker.id if worker is not None else 0
        num_shards = world_size * num_workers
        shard_id = rank * num_workers + worker_id

        eos_id = self.tokenizer.eos_token_id
        buffer = []
        for i, ex in enumerate(ds):
            if i % num_shards != shard_id:  # keep only this consumer's shard
                continue
            ids = self.tokenizer(ex[self.text_field], add_special_tokens=False)["input_ids"]
            ids.append(eos_id)
            buffer.extend(ids)
            while len(buffer) >= self.seq_len:
                block = buffer[: self.seq_len]
                del buffer[: self.seq_len]
                t = torch.tensor(block, dtype=torch.long)
                yield {
                    "input_ids": t,
                    "labels": t.clone(),
                    "attention_mask": torch.ones(self.seq_len, dtype=torch.long),
                }


def collate(features):
    return {
        "input_ids": torch.stack([f["input_ids"] for f in features]),
        "labels": torch.stack([f["labels"] for f in features]),
        "attention_mask": torch.stack([f["attention_mask"] for f in features]),
    }


# ---------------------------------------------------------------------------
# LR schedule. Multiplier on the peak LR (group initial_lr == cfg.learning_rate).
# ---------------------------------------------------------------------------
def make_lr_lambda(schedule, flat_steps, decay_steps, final_fraction):
    decay_steps = max(decay_steps, 1)

    def linear_decay(t):  # t = steps into the decay phase
        frac = min(max(t, 0) / decay_steps, 1.0)
        return 1.0 - (1.0 - final_fraction) * frac

    if schedule == "linear":
        return lambda step: linear_decay(step)
    elif schedule == "flat_then_linear":
        return lambda step: 1.0 if step < flat_steps else linear_decay(step - flat_steps)
    else:
        raise ValueError(f"Unknown lr_schedule: {schedule}")


def find_last_checkpoint(output_dir):
    """Path to the highest-numbered checkpoint-N dir in output_dir, or None.
    Its presence means we are resuming a preempted run rather than starting fresh."""
    if not output_dir or not os.path.isdir(output_dir):
        return None
    ckpts = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if not ckpts:
        return None
    return os.path.join(output_dir, max(ckpts, key=lambda x: int(x.split("-")[-1])))


def get_or_create_wandb_run_id(output_dir):
    """Stable wandb run id persisted in output_dir, so a preempted run resumes the same
    wandb run on restart. resume="allow" only resumes when given an explicit id — with
    just a name, every restart would create a brand-new run."""
    path = os.path.join(output_dir, "wandb_run_id.txt")
    if os.path.exists(path):
        with open(path) as f:
            return f.read().strip()
    run_id = wandb.util.generate_id()
    os.makedirs(output_dir, exist_ok=True)
    with open(path, "w") as f:
        f.write(run_id)
    return run_id


# ---------------------------------------------------------------------------
# Trainer that warm-starts the optimizer moments from a saved state and uses a
# custom LR schedule built from the config.
# ---------------------------------------------------------------------------
class PretrainTrainer(Trainer):
    def __init__(self, *args, cfg=None, **kwargs):
        self.cfg = cfg
        super().__init__(*args, **kwargs)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        # OLMo decays everything except the input embedding (decay_embeddings=false,
        # decay_norm_and_bias=true). lm_head ("ff_out") is decayed; weight tying is off.
        decay, no_decay = [], []
        for name, p in self.model.named_parameters():
            if not p.requires_grad:
                continue
            (no_decay if name == "model.embed_tokens.weight" else decay).append(p)

        groups = [
            {"params": decay, "weight_decay": self.args.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        self.optimizer = torch.optim.AdamW(
            groups,
            lr=self.args.learning_rate,
            betas=(self.cfg.adam_beta1, self.cfg.adam_beta2),
            eps=self.cfg.adam_eps,
            fused=True,
        )
        # Warm-start the Adam moments only on a genuine fresh start. When resuming from
        # a preemption checkpoint, HF's _load_optimizer_and_scheduler overwrites the whole
        # optimizer state (moments + step) from checkpoint-N right after this method runs,
        # so re-reading the warm-start state here is redundant — and would silently leak a
        # stale step / restart the LR schedule if that load were ever skipped.
        if find_last_checkpoint(self.args.output_dir) is not None:
            log.info("Resuming from checkpoint; optimizer state comes from checkpoint, skipping warm-start.")
        elif self.cfg.init_from_run_checkpoint:
            self._warm_start_from_run_checkpoint(self.cfg.init_from_run_checkpoint)
        elif self.cfg.optimizer_state_path:
            self._warm_start_optimizer()
        else:
            log.info("No optimizer state path given; starting with fresh Adam moments.")
        return self.optimizer

    def _warm_start_optimizer(self):
        state = torch.load(self.cfg.optimizer_state_path, map_location="cpu", weights_only=False)
        exp_avg, exp_avg_sq, step = state["exp_avg"], state["exp_avg_sq"], state["step"]
        name_by_param = {id(p): n for n, p in self.model.named_parameters()}

        loaded = 0
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                name = name_by_param[id(p)]
                assert name in exp_avg, f"param {name} missing from optimizer state"
                step_t = step.clone() if torch.is_tensor(step) else torch.tensor(float(step))
                self.optimizer.state[p] = {
                    "step": step_t.to(device=p.device, dtype=torch.float32),
                    "exp_avg": exp_avg[name].to(device=p.device, dtype=p.dtype),
                    "exp_avg_sq": exp_avg_sq[name].to(device=p.device, dtype=p.dtype),
                }
                loaded += 1
        assert loaded == len(exp_avg), f"loaded {loaded} params but state has {len(exp_avg)}"
        log.info("Warm-started optimizer for %d params (step=%s)", loaded, float(step))

    def _warm_start_from_run_checkpoint(self, ckpt_dir):
        # Load Adam moments from a previous run's Trainer checkpoint (optimizer.pt is a
        # torch optimizer state_dict: state keyed by param *index*, in the order the
        # optimizer enumerates params). We rebuilt the optimizer with the same grouping
        # as that run, so flattening our param_groups in order recovers the mapping.
        # The high Adam step is kept (bias-correction ~1); the LR schedule restarts at 0.
        sd = torch.load(os.path.join(ckpt_dir, "optimizer.pt"), map_location="cpu", weights_only=False)
        state = sd["state"]
        params_flat = [p for group in self.optimizer.param_groups for p in group["params"]]
        assert len(state) == len(params_flat), (
            f"checkpoint optimizer has {len(state)} params but current model has {len(params_flat)}; "
            "model architecture / param grouping must match the previous run"
        )
        for idx, p in enumerate(params_flat):
            s = state[idx]
            step = s["step"]
            step_t = step.clone() if torch.is_tensor(step) else torch.tensor(float(step))
            self.optimizer.state[p] = {
                "step": step_t.to(device=p.device, dtype=torch.float32),
                "exp_avg": s["exp_avg"].to(device=p.device, dtype=p.dtype),
                "exp_avg_sq": s["exp_avg_sq"].to(device=p.device, dtype=p.dtype),
            }
        any_step = float(next(iter(state.values()))["step"])
        log.info("Warm-started optimizer from %s for %d params (step=%s)", ckpt_dir, len(params_flat), any_step)

    def get_train_dataloader(self):
        # New-phase init from a previous run: fast-forward the (deterministic, fixed-seed)
        # stream past the micro-batches that run already consumed, so no data repeats.
        # global_step / LR restart at 0, but the stream picks up where the prior phase left
        # off. The Trainer's built-in resume-skip must stay OFF for these runs
        # (ignore_data_skip=True, set in main_train): accelerate's skip_first_batches
        # rebuilds the dataloader from the raw dataset, so applying it a second time
        # REPLACES this skip instead of composing with it. If THIS phase is resuming from
        # its own preemption checkpoint, we fold that progress into one combined skip here.
        dataloader = super().get_train_dataloader()
        ckpt_dir = self.cfg.init_from_run_checkpoint
        if not ckpt_dir:
            return dataloader
        with open(os.path.join(ckpt_dir, "trainer_state.json")) as f:
            prev_global_step = json.load(f)["global_step"]
        own_global_step = 0
        own_ckpt = find_last_checkpoint(self.args.output_dir)
        if own_ckpt is not None:
            with open(os.path.join(own_ckpt, "trainer_state.json")) as f:
                own_global_step = json.load(f)["global_step"]
        skip = (prev_global_step + own_global_step) * self.args.gradient_accumulation_steps
        log.info(
            "Fast-forwarding stream past %d micro-batches (prev run: %d steps, this run: %d steps). "
            "Requires the same seed / shuffle_buffer_size / batch_size / dataloader_num_workers / "
            "world size as the previous run.",
            skip, prev_global_step, own_global_step,
        )
        return skip_first_batches(dataloader, skip)

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is not None:
            return self.lr_scheduler
        optimizer = optimizer if optimizer is not None else self.optimizer
        lr_lambda = make_lr_lambda(
            self.cfg.lr_schedule,
            self.cfg.lr_flat_steps,
            self.cfg.lr_decay_steps,
            self.cfg.lr_final_fraction,
        )
        self.lr_scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return self.lr_scheduler


def load_model_and_tokenizer(cfg: DictConfig):
    dtype = getattr(torch, cfg.model_dtype)
    if dtype == torch.float32 and cfg.attn_implementation == "flash_attention_2":
        raise ValueError(
            "flash_attention_2 requires bf16/fp16. Set attn_implementation=sdpa for model_dtype=float32."
        )

    # Weights come from a previous run's checkpoint when continuing a new phase,
    # otherwise from the base repo at the pinned revision. The tokenizer always
    # comes from the base repo.
    model_source = cfg.init_from_run_checkpoint or cfg.base_repo
    model_revision = None if cfg.init_from_run_checkpoint else cfg.revision
    model = AutoModelForCausalLM.from_pretrained(
        model_source,
        revision=model_revision,
        trust_remote_code=True,
        attn_implementation=cfg.attn_implementation,
        torch_dtype=dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.base_repo,
        revision=cfg.revision,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def compute_max_steps(cfg: DictConfig) -> int:
    if cfg.lr_schedule == "flat_then_linear":
        return cfg.lr_flat_steps + cfg.lr_decay_steps
    return cfg.lr_decay_steps


def main_train(cfg: DictConfig):
    set_random_seed(cfg.seed)
    max_steps = compute_max_steps(cfg)

    model, tokenizer = load_model_and_tokenizer(cfg)

    train_dataset = PackedStreamingDataset(
        repo=cfg.dataset_repo,
        revision=cfg.dataset_revision,
        split=cfg.dataset_split,
        text_field=cfg.dataset_text_field,
        tokenizer=tokenizer,
        seq_len=cfg.max_length,
        shuffle_buffer=cfg.shuffle_buffer_size,
        seed=cfg.seed,
    )

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        max_steps=max_steps,
        logging_steps=cfg.logging_steps,
        save_strategy="steps" if cfg.save_steps is not None else "no",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        seed=cfg.seed,
        remove_unused_columns=False,
        max_grad_norm=cfg.max_grad_norm,
        gradient_checkpointing=cfg.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Each rank consumes its own stream shard (sharding done in the dataset);
        # disable accelerate's main-process batch dispatch so ranks don't duplicate.
        accelerator_config={"dispatch_batches": False},
        # For phases started from a previous run's checkpoint, get_train_dataloader applies
        # ONE combined stream skip (previous run + this run's own resume progress). The
        # Trainer's built-in resume-skip would replace that skip rather than compose with
        # it, so it must be off. Fresh phase-1 runs keep the normal Trainer resume-skip.
        ignore_data_skip=bool(cfg.init_from_run_checkpoint),
        report_to="wandb" if cfg.use_wandb else "none",
        bf16=True,
        learning_rate=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        dataloader_num_workers=cfg.dataloader_num_workers,
    )

    trainer = PretrainTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collate,
        cfg=cfg,
    )

    # Resume from the latest Trainer checkpoint after preemption: model + optimizer +
    # scheduler (incl. the Adam step and LR-schedule position) are restored from disk,
    # and the deterministic DCLM stream is fast-forwarded past the consumed batches.
    last_checkpoint = find_last_checkpoint(cfg.output_dir)
    if last_checkpoint:
        log.info(f"Resuming from checkpoint: {last_checkpoint}")

    trainer.train(resume_from_checkpoint=last_checkpoint)

    if cfg.save_in_the_end and trainer.is_world_process_zero():
        final_model_path = f"{cfg.output_dir}/final_model"
        model.save_pretrained(final_model_path)
        tokenizer.save_pretrained(final_model_path)
        log.info(f"Model saved to {final_model_path}")


@hydra.main(config_path="conf", config_name="pretrain_minimal", version_base=None)
def main(cfg: DictConfig):
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    logging.info(f"Running with config: {cfg_dict}")

    # Under DDP every rank runs main(); only initialize wandb on rank 0 so we
    # get a single run (the Trainer's WandbCallback also logs only on rank 0).
    is_main_process = int(os.environ.get("RANK", 0)) == 0
    use_wandb = cfg.use_wandb and is_main_process

    if use_wandb:
        run_id = get_or_create_wandb_run_id(cfg.output_dir)
        wandb.init(
            project="eos-overtraining", name=cfg.wandb_name, id=run_id, resume="allow"
        )
        wandb.run.mark_preempting()
        wandb.config.update(cfg_dict, allow_val_change=True)
    elif cfg.use_wandb:
        logging.info("Wandb enabled but logging only on rank 0")
    else:
        logging.info("Wandb is disabled")

    main_train(cfg)

    logging.info("Done!")
    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
