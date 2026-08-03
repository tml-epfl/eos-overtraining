#!/usr/bin/env python3
"""
sae_token_diff.py

Fine-grained, token-level SAE-based comparison between a base language model
and one or more fine-tuned variants.

Unlike aggregate-statistics approaches, this module computes per-token
metrics that measure how the *set* of active SAE features and the *strength*
of those activations changes for each individual token.  These are then
summarised across the dataset to give per-model estimates of divergence.

Metrics computed per token
--------------------------
Set-based (on active feature sets, threshold > 0):
  n_active_base     – # features active in base model
  n_active_ft       – # features active in fine-tuned model
  n_born            – # features newly active in ft (off in base, on in ft)
  n_killed          – # features deactivated in ft (on in base, off in ft)
  n_stable          – # features active in both
  n_symmetric_diff  – n_born + n_killed  (size of symmetric set difference)
  jaccard_dist      – 1 − |A ∩ B| / |A ∪ B|  (0 = identical sets)
  born_rate         – n_born / (n_active_base + ε)
  killed_rate       – n_killed / (n_active_base + ε)

Activation-strength-based:
  l1_diff           – ‖base_acts − ft_acts‖₁
  l2_diff           – ‖base_acts − ft_acts‖₂
  relative_l2       – l2_diff / (‖base_acts‖₂ + ε)
  cosine_dist       – 1 − cosine_similarity(base_acts, ft_acts)
  stable_l2_diff    – L2 diff restricted to features active in both models

Usage (standalone)
------------------
  python sae_token_diff.py

Importable API
--------------
  load_sae(layer, repo, width, l0, device)
  load_and_tokenize_dataset(tokenizer_id, n_samples, max_seq_len)
  compute_token_metrics(base_acts, ft_acts) -> dict[str, np.ndarray]
  run_pairwise_comparison(base_model, ft_model, saes, layers, tokenized,
                          batch_size, device) -> dict[int, dict[str, np.ndarray]]
  aggregate_metrics(per_token_metrics) -> dict[str, dict[str, float]]
  compare_all_models(base_path, ft_configs, ...) -> (all_results, all_agg)
  plot_token_diff_results(all_results, all_agg, ft_labels, layers, out_dir)
  save_summary_stats(all_agg, ft_labels, layers, out_dir)
"""

from __future__ import annotations

import gc
import json
import os
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# JumpReLU Sparse Autoencoder
# ---------------------------------------------------------------------------

class JumpReLUSAE(nn.Module):
    """JumpReLU Sparse Autoencoder as used in Gemma Scope 2."""

    def __init__(self, d_in: int, d_sae: int):
        super().__init__()
        self.w_enc = nn.Parameter(torch.zeros(d_in, d_sae))
        self.w_dec = nn.Parameter(torch.zeros(d_sae, d_in))
        self.threshold = nn.Parameter(torch.zeros(d_sae))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_in))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre_acts = x @ self.w_enc + self.b_enc
        mask = pre_acts > self.threshold
        return mask * torch.relu(pre_acts)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.w_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def load_sae(
    layer: int,
    repo: str = "google/gemma-scope-2-1b-pt",
    width: str = "16k",
    l0: str = "medium",
    device: str = "cuda",
) -> JumpReLUSAE:
    """Download and load a Gemma Scope 2 JumpReLU SAE for a given layer."""
    filename = f"resid_post/layer_{layer}_width_{width}_l0_{l0}/params.safetensors"
    print(f"  Fetching SAE layer {layer}: {filename}")
    path = hf_hub_download(repo_id=repo, filename=filename)
    params = load_file(path)
    d_model, d_sae = params["w_enc"].shape
    sae = JumpReLUSAE(d_model, d_sae)
    sae.load_state_dict(params)
    sae = sae.to(device).eval()
    print(f"  SAE layer {layer}: d_model={d_model}, d_sae={d_sae}")
    return sae


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def load_and_tokenize_dataset(
    tokenizer_id: str,
    n_samples: int = 512,
    max_seq_len: int = 128,
    dataset_name: str = "NeelNanda/pile-10k",
) -> dict:
    """Load pile-10k and tokenize.  Returns tokenized dict on CPU."""
    print(f"Loading {dataset_name} ...")
    dataset = load_dataset(dataset_name, split="train")
    texts = [ex["text"] for ex in dataset.select(range(n_samples))]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    print(f"Tokenizing {n_samples} texts (max_length={max_seq_len}) ...")
    tokenized = tokenizer(
        texts,
        max_length=max_seq_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    n_tok = tokenized["attention_mask"].sum().item() - n_samples
    print(f"Total valid (non-BOS) tokens: {n_tok:,}")
    return tokenized


# ---------------------------------------------------------------------------
# Activation collection
# ---------------------------------------------------------------------------

@torch.no_grad()
def _collect_residuals(
    model,
    layers: list[int],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> dict[int, torch.Tensor]:
    """
    Hook residual stream (resid_post) at multiple layers in one forward pass.
    Returns {layer: Tensor [batch, seq, d_model]} as float32 on CPU.
    """
    cache: dict[int, torch.Tensor] = {}
    handles = []

    for layer in layers:
        def hook_fn(mod, inp, out, _layer=layer):
            cache[_layer] = out[0].detach().cpu().float()
        handles.append(model.model.layers[layer].register_forward_hook(hook_fn))

    try:
        model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()

    return cache


# ---------------------------------------------------------------------------
# Per-token metrics
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_token_metrics(
    base_acts: torch.Tensor,  # [n_tokens, d_sae]  float32, on device
    ft_acts: torch.Tensor,    # [n_tokens, d_sae]  float32, on device
) -> dict[str, np.ndarray]:
    """
    Compute per-token comparison metrics between base and ft SAE activation vectors.

    Both tensors must be on the same device (GPU).  Returns a dict of 1-D
    numpy arrays of length n_tokens (moved to CPU only at the end).
    """
    eps = 1e-8

    base_on = base_acts > 0   # [n_tokens, d_sae]
    ft_on   = ft_acts > 0

    # --- set-based ---
    n_stable  = (base_on & ft_on).sum(dim=1).float()
    n_born    = (~base_on & ft_on).sum(dim=1).float()
    n_killed  = (base_on & ~ft_on).sum(dim=1).float()
    n_sym_diff = n_born + n_killed
    n_union    = (base_on | ft_on).sum(dim=1).float()
    n_active_base = base_on.sum(dim=1).float()
    n_active_ft   = ft_on.sum(dim=1).float()

    jaccard_dist = 1.0 - n_stable / (n_union + eps)
    born_rate    = n_born   / (n_active_base + eps)
    killed_rate  = n_killed / (n_active_base + eps)

    # --- activation-strength-based ---
    diff  = ft_acts - base_acts                                # [n_tokens, d_sae]
    l1    = diff.abs().sum(dim=1)
    l2    = diff.norm(dim=1)
    norm_base = base_acts.norm(dim=1)
    rel_l2    = l2 / (norm_base + eps)

    cos_sim    = F.cosine_similarity(base_acts, ft_acts, dim=1)
    cosine_dist = 1.0 - cos_sim

    # L2 diff restricted to features jointly active in both models
    stable_mask = (base_on & ft_on)                           # [n_tokens, d_sae]
    stable_diff_sq = (diff ** 2) * stable_mask                # zero out non-stable
    stable_l2 = stable_diff_sq.sum(dim=1).sqrt()

    return {
        "n_active_base":    n_active_base.cpu().numpy(),
        "n_active_ft":      n_active_ft.cpu().numpy(),
        "n_born":           n_born.cpu().numpy(),
        "n_killed":         n_killed.cpu().numpy(),
        "n_stable":         n_stable.cpu().numpy(),
        "n_symmetric_diff": n_sym_diff.cpu().numpy(),
        "jaccard_dist":     jaccard_dist.cpu().numpy(),
        "born_rate":        born_rate.cpu().numpy(),
        "killed_rate":      killed_rate.cpu().numpy(),
        "l1_diff":          l1.cpu().numpy(),
        "l2_diff":          l2.cpu().numpy(),
        "relative_l2":      rel_l2.cpu().numpy(),
        "cosine_dist":      cosine_dist.cpu().numpy(),
        "stable_l2_diff":   stable_l2.cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# Pairwise comparison
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_pairwise_comparison(
    base_model,
    ft_model,
    saes: dict[int, JumpReLUSAE],   # {layer: sae}  (already on device)
    layers: list[int],
    tokenized: dict,
    batch_size: int,
    device: str,
    sae_chunk_size: int = 2048,
) -> dict[int, dict[str, np.ndarray]]:
    """
    Run *both* models on the same token sequences and compute per-token SAE
    feature-difference metrics for each layer.

    Both models must already be loaded and on `device`.  `saes` must contain
    one JumpReLUSAE per layer in `layers`.

    Returns
    -------
    results : dict
        {layer: {metric_name: np.ndarray[n_valid_tokens]}}
    """
    input_ids     = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]
    n_total = len(input_ids)

    # Accumulate per-batch arrays
    layer_buffers: dict[int, dict[str, list[np.ndarray]]] = {
        layer: defaultdict(list) for layer in layers
    }

    n_batches = (n_total + batch_size - 1) // batch_size

    for batch_idx in range(n_batches):
        i = batch_idx * batch_size
        batch_ids  = input_ids[i:i+batch_size].to(device)
        batch_mask = attention_mask[i:i+batch_size].to(device)

        # Forward both models in one pass each
        base_cache = _collect_residuals(base_model, layers, batch_ids, batch_mask)
        ft_cache   = _collect_residuals(ft_model,   layers, batch_ids, batch_mask)

        # Build valid-token mask: skip BOS (position 0) and padding
        b, s = batch_mask.shape
        mask_nobos = batch_mask[:, 1:].cpu().bool()   # [batch, seq-1]
        mask_flat  = mask_nobos.reshape(-1)            # [batch*(seq-1)]

        for layer in layers:
            d_model = base_cache[layer].shape[-1]
            # Drop BOS, flatten to [batch*(seq-1), d_model], keep valid tokens
            base_flat = base_cache[layer][:, 1:, :].reshape(-1, d_model)[mask_flat]
            ft_flat   = ft_cache[layer][:, 1:, :].reshape(-1, d_model)[mask_flat]

            n_valid = base_flat.shape[0]
            if n_valid == 0:
                continue

            # SAE encode in chunks; everything stays on device
            sae = saes[layer]
            base_acts_list: list[torch.Tensor] = []
            ft_acts_list:   list[torch.Tensor] = []

            for j in range(0, n_valid, sae_chunk_size):
                ch_base = base_flat[j:j+sae_chunk_size].to(device)
                ch_ft   = ft_flat[j:j+sae_chunk_size].to(device)
                base_acts_list.append(sae.encode(ch_base))
                ft_acts_list.append(sae.encode(ch_ft))

            base_acts = torch.cat(base_acts_list, dim=0)  # [n_valid, d_sae] on device
            ft_acts   = torch.cat(ft_acts_list,   dim=0)  # [n_valid, d_sae] on device

            metrics = compute_token_metrics(base_acts, ft_acts)  # → numpy on cpu
            for name, arr in metrics.items():
                layer_buffers[layer][name].append(arr)

        if (batch_idx + 1) % 8 == 0 or batch_idx == n_batches - 1:
            print(f"  Batch {batch_idx+1}/{n_batches}")

    # Concatenate across batches
    return {
        layer: {
            name: np.concatenate(arrays)
            for name, arrays in buffers.items()
        }
        for layer, buffers in layer_buffers.items()
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate_metrics(
    per_token_metrics: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """
    Summarise per-token metric arrays with mean, std, median, p10, p25, p75, p90.

    Returns {metric_name: {stat_name: float}}.
    """
    agg = {}
    for name, vals in per_token_metrics.items():
        v = vals.astype(np.float64)
        agg[name] = {
            "mean":   float(np.mean(v)),
            "std":    float(np.std(v)),
            "median": float(np.median(v)),
            "p10":    float(np.percentile(v, 10)),
            "p25":    float(np.percentile(v, 25)),
            "p75":    float(np.percentile(v, 75)),
            "p90":    float(np.percentile(v, 90)),
        }
    return agg


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def compare_all_models(
    base_path: str,
    ft_configs: list[dict],          # [{"label": str, "path": str}, ...]
    sae_repo: str,
    sae_layers: list[int],
    sae_width: str,
    sae_l0: str,
    tokenized: dict,
    batch_size: int = 8,
    device: str | None = None,
    sae_chunk_size: int = 2048,
) -> tuple[dict, dict]:
    """
    Load the base model once, then for each ft model:
      1. Load ft model.
      2. Run run_pairwise_comparison over the tokenized dataset.
      3. Aggregate metrics.
      4. Unload ft model.

    SAEs are loaded once for all layers and kept in memory throughout.

    Returns
    -------
    all_results : dict
        {ft_label: {layer: {metric: np.ndarray[n_tokens]}}}
    all_agg : dict
        {ft_label: {layer: {metric: {stat: float}}}}
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --- Load all SAEs once ---
    print("\n=== Loading SAEs ===")
    saes: dict[int, JumpReLUSAE] = {}
    for layer in sae_layers:
        saes[layer] = load_sae(layer, sae_repo, sae_width, sae_l0, device)

    # --- Load base model (stays resident for all comparisons) ---
    print(f"\n=== Loading base model: {base_path} ===")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path, torch_dtype=torch.bfloat16
    ).to(device).eval()
    print(f"Base model loaded.")

    all_results: dict[str, dict] = {}
    all_agg:     dict[str, dict] = {}

    for cfg in ft_configs:
        label = cfg["label"]
        path  = cfg["path"]
        print(f"\n{'='*60}")
        print(f"Comparing base vs ft={label}  |  {path}")
        print(f"{'='*60}")

        ft_model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16
        ).to(device).eval()

        results_by_layer = run_pairwise_comparison(
            base_model, ft_model, saes, sae_layers,
            tokenized, batch_size, device, sae_chunk_size,
        )

        del ft_model
        torch.cuda.empty_cache()
        gc.collect()

        agg_by_layer = {
            layer: aggregate_metrics(metrics)
            for layer, metrics in results_by_layer.items()
        }

        all_results[label] = results_by_layer
        all_agg[label]     = agg_by_layer

        # Quick summary print
        for layer in sae_layers:
            agg = agg_by_layer[layer]
            print(
                f"  layer {layer}: "
                f"jaccard={agg['jaccard_dist']['mean']:.4f}  "
                f"cosine_dist={agg['cosine_dist']['mean']:.4f}  "
                f"rel_l2={agg['relative_l2']['mean']:.4f}  "
                f"n_sym_diff={agg['n_symmetric_diff']['mean']:.1f}"
            )

    del base_model
    torch.cuda.empty_cache()
    gc.collect()

    return all_results, all_agg


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

# Metrics to feature prominently
_SET_METRICS = ["jaccard_dist", "n_symmetric_diff", "born_rate", "killed_rate"]
_STR_METRICS = ["cosine_dist", "relative_l2", "l2_diff", "stable_l2_diff"]
_CORE_METRICS = ["jaccard_dist", "cosine_dist", "relative_l2", "n_symmetric_diff"]


def _metric_label(name: str) -> str:
    labels = {
        "jaccard_dist":     "Jaccard distance",
        "n_symmetric_diff": "# symmetric diff (|A Δ B|)",
        "born_rate":        "Born rate (new / base active)",
        "killed_rate":      "Killed rate (lost / base active)",
        "cosine_dist":      "Cosine distance",
        "relative_l2":      "Relative L2 (‖Δ‖₂ / ‖base‖₂)",
        "l2_diff":          "L2 diff (‖base − ft‖₂)",
        "stable_l2_diff":   "Stable-feature L2 diff",
        "n_active_base":    "# active features (base)",
        "n_active_ft":      "# active features (ft)",
        "n_born":           "# born features",
        "n_killed":         "# killed features",
    }
    return labels.get(name, name)


def plot_metric_trends(
    all_agg: dict,
    ft_labels: list[str],
    sae_layers: list[int],
    out_dir: str,
    metrics: list[str] | None = None,
) -> None:
    """
    For each metric: one subplot per layer, x-axis = ft model, y-axis = mean ± std.
    Shows how each metric scales with fine-tuning intensity across layers.
    Saves `metric_trends.png`.
    """
    if metrics is None:
        metrics = _CORE_METRICS

    n_met = len(metrics)
    n_lay = len(sae_layers)
    fig, axes = plt.subplots(
        n_met, n_lay,
        figsize=(3.5 * n_lay, 3.2 * n_met),
        squeeze=False,
    )

    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(ft_labels)))
    x = np.arange(len(ft_labels))

    for row, metric in enumerate(metrics):
        for col, layer in enumerate(sae_layers):
            ax = axes[row][col]
            means = [all_agg[lbl][layer][metric]["mean"] for lbl in ft_labels]
            stds  = [all_agg[lbl][layer][metric]["std"]  for lbl in ft_labels]
            ax.bar(x, means, yerr=stds, color=colors, edgecolor="black",
                   error_kw={"elinewidth": 1, "capsize": 3})
            ax.set_xticks(x)
            ax.set_xticklabels(ft_labels, rotation=30, ha="right", fontsize=8)
            if col == 0:
                ax.set_ylabel(_metric_label(metric), fontsize=8)
            if row == 0:
                ax.set_title(f"Layer {layer}", fontsize=10)
            ax.set_ylim(bottom=0)

    fig.suptitle("Token-level SAE diff metrics (mean ± std over tokens)", fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, "metric_trends.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_distributions(
    all_results: dict,
    ft_labels: list[str],
    sae_layers: list[int],
    out_dir: str,
    metrics: list[str] | None = None,
) -> None:
    """
    Violin plots of per-token metric distributions for each ft model.
    One row per metric, one column per layer.
    Saves `metric_distributions.png`.
    """
    if metrics is None:
        metrics = ["jaccard_dist", "cosine_dist", "relative_l2"]

    n_met = len(metrics)
    n_lay = len(sae_layers)
    fig, axes = plt.subplots(
        n_met, n_lay,
        figsize=(3.5 * n_lay, 3.2 * n_met),
        squeeze=False,
    )

    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(ft_labels)))
    x_pos  = np.arange(1, len(ft_labels) + 1)

    for row, metric in enumerate(metrics):
        for col, layer in enumerate(sae_layers):
            ax = axes[row][col]
            data = [all_results[lbl][layer][metric] for lbl in ft_labels]
            parts = ax.violinplot(
                data, positions=x_pos,
                showmedians=True, showextrema=False,
            )
            for pc, col_ in zip(parts["bodies"], colors):
                pc.set_facecolor(col_)
                pc.set_alpha(0.7)
            parts["cmedians"].set_color("black")
            parts["cmedians"].set_linewidth(1.5)

            ax.set_xticks(x_pos)
            ax.set_xticklabels(ft_labels, rotation=30, ha="right", fontsize=8)
            if col == 0:
                ax.set_ylabel(_metric_label(metric), fontsize=8)
            if row == 0:
                ax.set_title(f"Layer {layer}", fontsize=10)
            ax.set_ylim(bottom=0)

    fig.suptitle("Per-token metric distributions across fine-tuned models", fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, "metric_distributions.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_layer_profiles(
    all_agg: dict,
    ft_labels: list[str],
    sae_layers: list[int],
    out_dir: str,
    metrics: list[str] | None = None,
) -> None:
    """
    For each metric: one subplot, lines for each ft model showing metric vs layer.
    Shows which layers are most affected by fine-tuning.
    Saves `layer_profiles.png`.
    """
    if metrics is None:
        metrics = _CORE_METRICS

    n_met = len(metrics)
    n_cols = 2
    n_rows = (n_met + 1) // 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(10, 3.5 * n_rows), squeeze=False)

    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(ft_labels)))

    for idx, metric in enumerate(metrics):
        ax = axes[idx // n_cols][idx % n_cols]
        for lbl, col in zip(ft_labels, colors):
            means = [all_agg[lbl][layer][metric]["mean"] for layer in sae_layers]
            ax.plot(sae_layers, means, marker="o", label=lbl, color=col, linewidth=2)
        ax.set_xlabel("Layer", fontsize=9)
        ax.set_ylabel(_metric_label(metric), fontsize=9)
        ax.set_title(_metric_label(metric), fontsize=9)
        ax.set_xticks(sae_layers)
        ax.legend(fontsize=7, ncol=2)
        ax.set_ylim(bottom=0)

    # Hide unused subplots
    for idx in range(len(metrics), n_rows * n_cols):
        axes[idx // n_cols][idx % n_cols].set_visible(False)

    fig.suptitle("Metric vs. Layer depth (mean over tokens)", fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, "layer_profiles.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_set_vs_strength(
    all_results: dict,
    ft_labels: list[str],
    sae_layers: list[int],
    out_dir: str,
    layer: int | None = None,
    max_pts: int = 8000,
) -> None:
    """
    Scatter plot of jaccard_dist vs cosine_dist per token, coloured by ft model.
    Shows whether set-membership and activation-strength changes are correlated.
    Uses a single representative layer (default: middle layer).
    Saves `set_vs_strength_scatter.png`.
    """
    if layer is None:
        layer = sae_layers[len(sae_layers) // 2]

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(ft_labels)))

    for lbl, col in zip(ft_labels, colors):
        jd = all_results[lbl][layer]["jaccard_dist"]
        cd = all_results[lbl][layer]["cosine_dist"]
        # Subsample for readability
        if len(jd) > max_pts:
            idx = np.random.choice(len(jd), max_pts, replace=False)
            jd, cd = jd[idx], cd[idx]
        ax.scatter(jd, cd, s=4, alpha=0.3, color=col, label=lbl, rasterized=True)

    ax.set_xlabel("Jaccard distance (set-based)")
    ax.set_ylabel("Cosine distance (strength-based)")
    ax.set_title(f"Set- vs strength-based divergence — Layer {layer}")
    ax.legend(fontsize=8, markerscale=3)

    path = os.path.join(out_dir, "set_vs_strength_scatter.png")
    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_token_diff_results(
    all_results: dict,
    all_agg: dict,
    ft_labels: list[str],
    sae_layers: list[int],
    out_dir: str,
) -> None:
    """Convenience wrapper: call all plot functions."""
    os.makedirs(out_dir, exist_ok=True)
    plot_metric_trends(all_agg,    ft_labels, sae_layers, out_dir)
    plot_distributions(all_results, ft_labels, sae_layers, out_dir)
    plot_layer_profiles(all_agg,   ft_labels, sae_layers, out_dir)
    plot_set_vs_strength(all_results, ft_labels, sae_layers, out_dir)


# ---------------------------------------------------------------------------
# Summary stats
# ---------------------------------------------------------------------------

def save_summary_stats(
    all_agg: dict,
    ft_labels: list[str],
    sae_layers: list[int],
    out_dir: str,
) -> None:
    """
    Save a flat CSV with one row per (ft_label, layer, metric, stat) and
    a nested JSON for programmatic loading.
    """
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for lbl in ft_labels:
        for layer in sae_layers:
            for metric, stats in all_agg[lbl][layer].items():
                for stat_name, val in stats.items():
                    rows.append({
                        "ft_label": lbl,
                        "layer":    layer,
                        "metric":   metric,
                        "stat":     stat_name,
                        "value":    val,
                    })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "token_diff_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    json_path = os.path.join(out_dir, "token_diff_summary.json")
    with open(json_path, "w") as f:
        json.dump(all_agg, f, indent=2)
    print(f"Saved {json_path}")


# ---------------------------------------------------------------------------
# Entry point (standalone execution)
# ---------------------------------------------------------------------------

def main(ft_configs: list[dict], out_dir: str) -> None:
    torch.set_grad_enabled(False)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    BASE_MODEL_ID = "google/gemma-3-1b-pt"

    SAE_REPO   = "google/gemma-scope-2-1b-pt"
    SAE_LAYERS = [7, 13, 17, 22]
    SAE_WIDTH  = "16k"
    SAE_L0     = "medium"

    N_SAMPLES   = 512
    MAX_SEQ_LEN = 128
    BATCH_SIZE  = 32    # both models in VRAM simultaneously; reduce if OOM

    tokenized = load_and_tokenize_dataset(BASE_MODEL_ID, N_SAMPLES, MAX_SEQ_LEN)

    all_results, all_agg = compare_all_models(
        base_path   = BASE_MODEL_ID,
        ft_configs  = ft_configs,
        sae_repo    = SAE_REPO,
        sae_layers  = SAE_LAYERS,
        sae_width   = SAE_WIDTH,
        sae_l0      = SAE_L0,
        tokenized   = tokenized,
        batch_size  = BATCH_SIZE,
        device      = DEVICE,
    )

    ft_labels = [c["label"] for c in ft_configs]

    plot_token_diff_results(all_results, all_agg, ft_labels, SAE_LAYERS, out_dir)
    save_summary_stats(all_agg, ft_labels, SAE_LAYERS, out_dir)

    print(f"\nAll done. Results in {out_dir}/")


def main_base() -> None:
    """Original experiment: constant-LR-with-warmup, HH dataset, varying LR."""
    BASE_DIR = "data/new_dawn/constant_lr_with_warmup/google"
    ft_configs = [
        {"label": "1e-6", "path": f"{BASE_DIR}/gemma-3-1b-pt--1e-06--hh/final_model"},
        {"label": "5e-6", "path": f"{BASE_DIR}/gemma-3-1b-pt--5e-06--hh/final_model"},
        {"label": "1e-5", "path": f"{BASE_DIR}/gemma-3-1b-pt--1e-05--hh/final_model"},
        {"label": "5e-5", "path": f"{BASE_DIR}/gemma-3-1b-pt--5e-05--hh/final_model"},
        {"label": "1e-4", "path": f"{BASE_DIR}/gemma-3-1b-pt--0.0001--hh/final_model"},
    ]
    main(ft_configs, out_dir="sae_token_diff_results_base")


def main_2() -> None:
    """100-step runs: large-LR vs small-LR."""
    BASE_100 = "data/new_dawn/100_steps"
    ft_configs = [
        {"label": "large_lr", "path": f"{BASE_100}/large_lr/final_model"},
        {"label": "small_lr", "path": f"{BASE_100}/small_lr/final_model"},
    ]
    main(ft_configs, out_dir="sae_token_diff_results_100steps")


def main_500() -> None:
    """500-step runs: all LRs, HH and Tulu datasets compared separately."""
    BASE_500 = "data/new_dawn/500_steps/google"
    lrs = ["1e-06", "5e-06", "1e-05", "5e-05", "0.0001"]
    lr_labels = ["1e-6", "5e-6", "1e-5", "5e-5", "1e-4"]

    hh_configs = [
        {"label": lr_labels[i], "path": f"{BASE_500}/gemma-3-1b-pt--{lr}--hh/final_model"}
        for i, lr in enumerate(lrs)
    ]
    tulu_configs = [
        {"label": lr_labels[i], "path": f"{BASE_500}/gemma-3-1b-pt--{lr}--tulu/final_model"}
        for i, lr in enumerate(lrs)
    ]

    print("=== 500 steps — HH ===")
    main(hh_configs, out_dir="sae_token_diff_results_500steps_hh")

    print("=== 500 steps — Tulu ===")
    main(tulu_configs, out_dir="sae_token_diff_results_500steps_tulu")


if __name__ == "__main__":
    main_2()
    main_500()
