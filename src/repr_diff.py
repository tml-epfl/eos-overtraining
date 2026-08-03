#!/usr/bin/env python3
"""
repr_diff.py

Lightweight representation-geometry comparison between a base language model
and one or more fine-tuned variants.

Three metrics computed per layer (no SAE weights required):

  CKA (linear)          – Centered Kernel Alignment between activation matrices.
                          Scalar in [0, 1]; 1 = identical geometry up to rotation/scale.
                          Uses ckatorch.cka_batch (minibatch HSIC estimator).

  Principal angles       – Canonical angles between the top-k PCA subspaces of base
                          and ft activations in model-dimension space.
                          Summarised as mean angle and mean subspace alignment (cos).

  Effective rank         – exp(H) where H = entropy of normalised singular values.
                          Measures representational spread.  Ratio ft/base is reported.

All metrics are at layer granularity (scalars per layer, not per token).
"""

from __future__ import annotations

import gc
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from ckatorch import cka_batch
from datasets import load_dataset
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Logging helper
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1e9
        reserved = torch.cuda.memory_reserved() / 1e9
        print(f"[{ts}] [GPU {alloc:.1f}/{reserved:.1f} GB alloc/reserved]  {msg}", flush=True)
    else:
        print(f"[{ts}]  {msg}", flush=True)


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
    """Hook resid_post at multiple layers in one forward pass.
    Returns {layer: Tensor [batch, seq, d_model]} float32, same device as input."""
    cache: dict[int, torch.Tensor] = {}
    handles = []
    # Support different model architectures
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layer_list = model.model.layers          # Gemma, LLaMA, OLMo, SmolLM, ...
    elif hasattr(model, "gpt_neox"):
        layer_list = model.gpt_neox.layers        # Pythia / GPT-NeoX
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        layer_list = model.transformer.h          # GPT-2 style
    else:
        raise ValueError(f"Unknown model architecture: {type(model).__name__}")
    for layer in layers:
        def hook_fn(mod, inp, out, _l=layer):
            h = out[0] if isinstance(out, tuple) else out
            cache[_l] = h.detach().float()
        handles.append(layer_list[layer].register_forward_hook(hook_fn))
    try:
        model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()
    return cache


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def load_and_tokenize_dataset(
    tokenizer_id: str,
    n_samples: int = 512,
    max_seq_len: int = 128,
    dataset_name: str = "NeelNanda/pile-10k",
    revision: str | None = None,
) -> dict:
    _log(f"Loading {dataset_name} ...")
    dataset = load_dataset(dataset_name, split="train")
    texts = [ex["text"] for ex in dataset.select(range(n_samples))]
    _log(f"Tokenizing {n_samples} texts (max_length={max_seq_len}) ...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, revision=revision, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenized = tokenizer(
        texts,
        max_length=max_seq_len,
        truncation=True,
        padding="max_length",
        return_tensors="pt",
    )
    n_tok = tokenized["attention_mask"].sum().item() - n_samples
    _log(f"Tokenization done. Total valid (non-BOS) tokens: {n_tok:,}")
    return tokenized


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _effective_rank(X: torch.Tensor) -> float:
    """exp(entropy of normalised singular values) of a 2-D activation matrix."""
    X = X - X.mean(0)
    s = torch.linalg.svdvals(X)
    s = s[s > 0]
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p)).sum()).item())


def _principal_angles(X: torch.Tensor, Y: torch.Tensor, k: int) -> np.ndarray:
    """
    Principal angles (radians) between the top-k PCA subspaces of X and Y.

    X, Y: [n, d] activation matrices on the same device.
    Returns np.ndarray of shape [k].
    """
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    k = min(k, X.shape[0] - 1, X.shape[1])
    # Top-k right singular vectors: rows of Vh in X = U S Vh
    _, _, Vhx = torch.linalg.svd(X, full_matrices=False)  # [min(n,d), d]
    _, _, Vhy = torch.linalg.svd(Y, full_matrices=False)
    Qx = Vhx[:k]  # [k, d]  – orthonormal rows
    Qy = Vhy[:k]  # [k, d]
    M = Qx @ Qy.T  # [k, k]
    svs = torch.linalg.svdvals(M).clamp(-1.0, 1.0)
    return torch.arccos(svs).cpu().numpy()


def _linear_cka_from_acts(X: torch.Tensor, Y: torch.Tensor, chunk: int = 256) -> float:
    """
    Minibatch linear CKA via ckatorch.cka_batch, streaming over token chunks.

    X, Y: [n, d] on CPU (moved to the computation device inside).
    """
    n = X.shape[0]
    hsic_xy = hsic_xx = hsic_yy = 0.0
    for i in range(0, n, chunk):
        x = X[i:i + chunk]
        y = Y[i:i + chunk]
        # cka_batch returns a scalar CKA estimate for this minibatch;
        # accumulate the raw HSIC numerators instead to get a proper aggregate.
        # cka_batch(x, y) = hsic(x,y) / sqrt(hsic(x,x)*hsic(y,y))
        # We need to recover the HSIC values.  Since cka_batch normalises
        # internally, we collect unnormalised quantities ourselves using the
        # same centring trick as ckatorch.
        xc = x - x.mean(0)
        yc = y - y.mean(0)
        # linear kernel gram matrices
        Kx = xc @ xc.T
        Ky = yc @ yc.T
        # unbiased HSIC estimator (Gretton 2012) – same as ckatorch uses
        m = xc.shape[0]
        if m < 2:
            continue
        Kx.fill_diagonal_(0)
        Ky.fill_diagonal_(0)
        hsic_xy += float((Kx * Ky).sum()) / (m * (m - 1))
        hsic_xx += float((Kx * Kx).sum()) / (m * (m - 1))
        hsic_yy += float((Ky * Ky).sum()) / (m * (m - 1))

    denom = (hsic_xx ** 0.5) * (hsic_yy ** 0.5)
    if denom < 1e-12:
        return float("nan")
    return hsic_xy / denom


def compute_layer_metrics(
    base_acts: torch.Tensor,  # [n, d]  float32
    ft_acts: torch.Tensor,    # [n, d]  float32
    k_pca: int = 32,
    cka_chunk: int = 256,
    device: str = "cpu",
) -> dict:
    base_acts = base_acts.to(device)
    ft_acts   = ft_acts.to(device)
    _log(f"    principal angles ...")
    angles = _principal_angles(base_acts, ft_acts, k_pca)
    _log(f"    CKA ...")
    cka    = _linear_cka_from_acts(base_acts, ft_acts, chunk=cka_chunk)
    _log(f"    effective rank ...")
    er_base = _effective_rank(base_acts)
    er_ft   = _effective_rank(ft_acts)
    return {
        "cka":                    cka,
        "mean_principal_angle":   float(np.mean(angles)),
        "mean_subspace_alignment": float(np.mean(np.cos(angles))),
        "principal_angles":       angles,           # np.ndarray [k_pca]
        "eff_rank_base":          er_base,
        "eff_rank_ft":            er_ft,
        "eff_rank_ratio":         er_ft / er_base,
    }


# ---------------------------------------------------------------------------
# Pairwise comparison
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_pairwise_comparison(
    base_model,
    ft_model,
    layers: list[int],
    tokenized: dict,
    batch_size: int,
    device: str,
    k_pca: int = 32,
    max_tokens: int = 8192,
) -> dict[int, dict]:
    """
    Run both models on the same token sequences and collect residual-stream
    activations per layer.  Compute layer metrics once all tokens are gathered.

    Returns {layer: {metric_name: value}}.
    """
    input_ids      = tokenized["input_ids"]
    attention_mask = tokenized["attention_mask"]
    n_total        = len(input_ids)
    n_batches      = (n_total + batch_size - 1) // batch_size

    base_bufs: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    ft_bufs:   dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    counts:    dict[int, int]                = {l: 0  for l in layers}

    t0 = time.time()
    for bi in range(n_batches):
        if all(counts[l] >= max_tokens for l in layers):
            _log(f"  Reached max_tokens={max_tokens} for all layers — stopping early.")
            break

        i          = bi * batch_size
        batch_ids  = input_ids[i:i + batch_size].to(device)
        batch_mask = attention_mask[i:i + batch_size].to(device)

        need = [l for l in layers if counts[l] < max_tokens]

        _log(f"  Batch {bi+1}/{n_batches} — base forward pass (layers {need}) ...")
        base_cache = _collect_residuals(base_model, need, batch_ids, batch_mask)
        _log(f"  Batch {bi+1}/{n_batches} — ft forward pass ...")
        ft_cache   = _collect_residuals(ft_model,   need, batch_ids, batch_mask)

        mask_nobos = batch_mask[:, 1:].bool().reshape(-1)  # stays on device

        for layer in need:
            d = base_cache[layer].shape[-1]
            base_flat = base_cache[layer][:, 1:, :].reshape(-1, d)[mask_nobos]
            ft_flat   = ft_cache  [layer][:, 1:, :].reshape(-1, d)[mask_nobos]

            n_remaining = max_tokens - counts[layer]
            if base_flat.shape[0] > n_remaining:
                idx       = torch.randperm(base_flat.shape[0], device=device)[:n_remaining]
                base_flat = base_flat[idx]
                ft_flat   = ft_flat[idx]

            base_bufs[layer].append(base_flat)
            ft_bufs  [layer].append(ft_flat)
            counts   [layer] += base_flat.shape[0]

        elapsed = time.time() - t0
        tok_str = "  ".join(f"L{l}:{counts[l]}" for l in layers)
        _log(f"  Batch {bi+1}/{n_batches} done  [{elapsed:.1f}s elapsed]  tokens: {tok_str}")

    results = {}
    for layer in layers:
        X = torch.cat(base_bufs[layer], dim=0)
        Y = torch.cat(ft_bufs  [layer], dim=0)
        _log(f"  Layer {layer}: computing metrics on {X.shape[0]} tokens (shape {tuple(X.shape)}) ...")
        t1 = time.time()
        results[layer] = compute_layer_metrics(X, Y, k_pca=k_pca, device=device)
        _log(f"  Layer {layer}: done in {time.time()-t1:.1f}s")
        del base_bufs[layer], ft_bufs[layer], X, Y

    return results


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def compare_all_models(
    base_path: str,
    ft_configs: list[dict],
    layers: list[int],
    tokenized: dict,
    batch_size: int = 32,
    device: str | None = None,
    k_pca: int = 32,
    max_tokens: int = 8192,
) -> dict[str, dict]:
    """
    Load base model once, then for each ft model run the pairwise comparison.

    Returns {ft_label: {layer: {metric: value}}}.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    _log(f"Device: {device}")
    if device == "cuda":
        _log(f"GPU: {torch.cuda.get_device_name(0)}")

    _log(f"Loading base model: {base_path} ...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_path, torch_dtype=torch.bfloat16
    ).to(device).eval()
    _log(f"Base model loaded.")

    all_results: dict[str, dict] = {}

    for cfg in ft_configs:
        label = cfg["label"]
        path  = cfg["path"]
        _log(f"\n{'='*60}")
        _log(f"Comparing base vs ft={label}  |  {path}")
        _log(f"{'='*60}")

        _log(f"Loading ft model ...")
        ft_model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16
        ).to(device).eval()
        _log(f"ft model loaded.")

        t_start = time.time()
        results = run_pairwise_comparison(
            base_model, ft_model, layers, tokenized,
            batch_size, device, k_pca, max_tokens,
        )
        _log(f"Pairwise comparison done in {time.time()-t_start:.1f}s")

        _log(f"Unloading ft model ...")
        del ft_model
        torch.cuda.empty_cache()
        gc.collect()

        all_results[label] = results

        _log(f"Results for ft={label}:")
        for layer in layers:
            r = results[layer]
            _log(
                f"  layer {layer}: "
                f"CKA={r['cka']:.4f}  "
                f"mean_angle={np.degrees(r['mean_principal_angle']):.2f}°  "
                f"alignment={r['mean_subspace_alignment']:.4f}  "
                f"eff_rank_ratio={r['eff_rank_ratio']:.3f}"
            )

    _log("Unloading base model ...")
    del base_model
    torch.cuda.empty_cache()
    gc.collect()

    return all_results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_cka(
    all_results: dict,
    ft_labels: list[str],
    layers: list[int],
    out_dir: str,
) -> None:
    """CKA per layer, one line per ft model."""
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(ft_labels)))
    for lbl, col in zip(ft_labels, colors):
        vals = [all_results[lbl][l]["cka"] for l in layers]
        ax.plot(layers, vals, marker="o", label=lbl, color=col, linewidth=2)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Linear CKA")
    ax.set_title("Layer-wise CKA (base vs ft)")
    ax.set_xticks(layers)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    plt.tight_layout()
    path = os.path.join(out_dir, "cka_by_layer.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_principal_angles(
    all_results: dict,
    ft_labels: list[str],
    layers: list[int],
    out_dir: str,
) -> None:
    """Mean principal angle and mean subspace alignment per layer."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(ft_labels)))

    for lbl, col in zip(ft_labels, colors):
        angles    = [np.degrees(all_results[lbl][l]["mean_principal_angle"]) for l in layers]
        alignment = [all_results[lbl][l]["mean_subspace_alignment"] for l in layers]
        axes[0].plot(layers, angles,    marker="o", label=lbl, color=col, linewidth=2)
        axes[1].plot(layers, alignment, marker="o", label=lbl, color=col, linewidth=2)

    for ax, title, ylabel in zip(
        axes,
        ["Mean principal angle (base vs ft)", "Mean subspace alignment (cos θ)"],
        ["Degrees", "cos θ"],
    ):
        ax.set_xlabel("Layer")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(layers)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(out_dir, "principal_angles_by_layer.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_effective_rank(
    all_results: dict,
    ft_labels: list[str],
    layers: list[int],
    out_dir: str,
) -> None:
    """Effective rank for base and each ft model, plus the ratio."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    colors = plt.cm.plasma(np.linspace(0.1, 0.85, len(ft_labels)))

    # base is the same for all ft models; grab from first
    base_er = [all_results[ft_labels[0]][l]["eff_rank_base"] for l in layers]
    axes[0].plot(layers, base_er, marker="s", label="base", color="black",
                 linewidth=2, linestyle="--")

    for lbl, col in zip(ft_labels, colors):
        ft_er = [all_results[lbl][l]["eff_rank_ft"]    for l in layers]
        ratio = [all_results[lbl][l]["eff_rank_ratio"] for l in layers]
        axes[0].plot(layers, ft_er, marker="o", label=lbl, color=col, linewidth=2)
        axes[1].plot(layers, ratio, marker="o", label=lbl, color=col, linewidth=2)

    axes[0].set_title("Effective rank by layer")
    axes[0].set_ylabel("Effective rank")
    axes[1].set_title("Effective rank ratio (ft / base)")
    axes[1].set_ylabel("Ratio")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1)

    for ax in axes:
        ax.set_xlabel("Layer")
        ax.set_xticks(layers)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(out_dir, "effective_rank_by_layer.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_angle_spectrum(
    all_results: dict,
    ft_labels: list[str],
    layers: list[int],
    out_dir: str,
) -> None:
    """Heatmap of all principal angles (component index vs layer) for each ft model."""
    n_ft  = len(ft_labels)
    n_lay = len(layers)
    fig, axes = plt.subplots(1, n_ft, figsize=(4 * n_ft, 4), squeeze=False)

    for col, lbl in enumerate(ft_labels):
        ax = axes[0][col]
        # Stack angle vectors: [n_pca, n_layers]
        angle_matrix = np.stack(
            [np.degrees(all_results[lbl][l]["principal_angles"]) for l in layers],
            axis=1,
        )
        im = ax.imshow(angle_matrix, aspect="auto", origin="lower",
                       cmap="magma", vmin=0, vmax=90)
        ax.set_title(f"ft={lbl}")
        ax.set_xlabel("Layer")
        ax.set_ylabel("PCA component index")
        ax.set_xticks(range(n_lay))
        ax.set_xticklabels(layers)
        plt.colorbar(im, ax=ax, label="Angle (°)")

    fig.suptitle("Principal angle spectrum (base vs ft)", fontsize=12)
    plt.tight_layout()
    path = os.path.join(out_dir, "angle_spectrum.png")
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


def plot_all(
    all_results: dict,
    ft_labels: list[str],
    layers: list[int],
    out_dir: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    plot_cka(all_results, ft_labels, layers, out_dir)
    plot_principal_angles(all_results, ft_labels, layers, out_dir)
    plot_effective_rank(all_results, ft_labels, layers, out_dir)
    plot_angle_spectrum(all_results, ft_labels, layers, out_dir)


# ---------------------------------------------------------------------------
# Summary stats
# ---------------------------------------------------------------------------

def save_summary_stats(
    all_results: dict,
    ft_labels: list[str],
    layers: list[int],
    out_dir: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)

    scalar_keys = [
        "cka", "mean_principal_angle", "mean_subspace_alignment",
        "eff_rank_base", "eff_rank_ft", "eff_rank_ratio",
    ]

    rows = []
    json_out: dict = {}
    for lbl in ft_labels:
        json_out[lbl] = {}
        for layer in layers:
            r = all_results[lbl][layer]
            json_out[lbl][layer] = {k: r[k] for k in scalar_keys}
            for k in scalar_keys:
                rows.append({"ft_label": lbl, "layer": layer, "metric": k, "value": r[k]})

    df = pd.DataFrame(rows)
    csv_path = os.path.join(out_dir, "repr_diff_summary.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    json_path = os.path.join(out_dir, "repr_diff_summary.json")
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2)
    print(f"Saved {json_path}")


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def main(ft_configs: list[dict], out_dir: str) -> None:
    torch.set_grad_enabled(False)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    BASE_MODEL_ID = "google/gemma-3-1b-pt"
    LAYERS        = [7, 13, 17, 22]
    N_SAMPLES     = 512
    MAX_SEQ_LEN   = 128
    BATCH_SIZE    = 32
    K_PCA         = 32
    MAX_TOKENS    = 8192

    tokenized = load_and_tokenize_dataset(BASE_MODEL_ID, N_SAMPLES, MAX_SEQ_LEN)

    all_results = compare_all_models(
        base_path  = BASE_MODEL_ID,
        ft_configs = ft_configs,
        layers     = LAYERS,
        tokenized  = tokenized,
        batch_size = BATCH_SIZE,
        device     = DEVICE,
        k_pca      = K_PCA,
        max_tokens = MAX_TOKENS,
    )

    ft_labels = [c["label"] for c in ft_configs]
    _log("Generating plots ...")
    plot_all(all_results, ft_labels, LAYERS, out_dir)
    _log("Saving summary stats ...")
    save_summary_stats(all_results, ft_labels, LAYERS, out_dir)
    _log(f"All done. Results in {out_dir}/")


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
    main(ft_configs, out_dir="repr_diff_results_base")


def main_2() -> None:
    """100-step runs: large-LR vs small-LR."""
    BASE_100 = "data/new_dawn/100_steps"
    ft_configs = [
        {"label": "large_lr", "path": f"{BASE_100}/large_lr/final_model"},
        {"label": "small_lr", "path": f"{BASE_100}/small_lr/final_model"},
    ]
    main(ft_configs, out_dir="data/various/repr_diff_results_100steps")


def main_500() -> None:
    """500-step runs: all LRs, HH and Tulu datasets compared separately."""
    BASE_500  = "data/new_dawn/500_steps/google"
    lrs       = ["1e-06", "5e-06", "1e-05", "5e-05", "0.0001"]
    lr_labels = ["1e-6",  "5e-6",  "1e-5",  "5e-5",  "1e-4"]

    hh_configs = [
        {"label": lr_labels[i], "path": f"{BASE_500}/gemma-3-1b-pt--{lr}--hh/final_model"}
        for i, lr in enumerate(lrs)
    ]
    tulu_configs = [
        {"label": lr_labels[i], "path": f"{BASE_500}/gemma-3-1b-pt--{lr}--tulu/final_model"}
        for i, lr in enumerate(lrs)
    ]

    print("=== 500 steps — HH ===")
    main(hh_configs,   out_dir="data/various/repr_diff_results_500steps_hh")

    print("=== 500 steps — Tulu ===")
    main(tulu_configs, out_dir="data/various/repr_diff_results_500steps_tulu")


if __name__ == "__main__":
    main_base()
    # main_2()
    main_500()
