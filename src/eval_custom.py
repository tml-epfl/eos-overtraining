import pandas as pd
import torch
import os
import random
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
from tqdm import trange
from collections import Counter
from pprint import pprint
import numpy as np
from tqdm import tqdm
from copy import deepcopy
import ast
from scipy.special import softmax

def slice_kv_cache(past_key_values, indices):
    if past_key_values is None:
        return None
    # kv_sliced = deepcopy(past_key_values)
    
    kv_sliced = DynamicCache.from_legacy_cache(
        tuple([tuple([el.clone() for el in elb]) 
        for elb in past_key_values.to_legacy_cache()])
    )
    
    kv_sliced.batch_select_indices(indices)
    return kv_sliced


@torch.no_grad()
def process_batch_ll(ll_dataset, batch_size, model, tokenizer, idx):
    subdf = ll_dataset.iloc[idx:idx+batch_size].copy()
    batch = tokenizer(subdf["prompt"].tolist(), return_tensors="pt", padding=True, padding_side="left").to("cuda")
    original_output = model(**batch, use_cache=True)
    kv = original_output.past_key_values
    original_logits = original_output.logits
    current_option_idx = 0
    idxs_to_eval = range(len(subdf))
    logits = [[] for _ in range(len(subdf))]
    while len(idxs_to_eval) > 0:
        current_options = subdf.iloc[idxs_to_eval]["choices"].apply(lambda x: x[current_option_idx]).tolist()
        current_options_tokens = tokenizer(current_options, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False).to("cuda")
        kv_sliced = slice_kv_cache(kv, list(idxs_to_eval))
        current_attention_mask = current_options_tokens["attention_mask"]
        current_options_tokens["attention_mask"] = torch.cat([batch["attention_mask"][list(idxs_to_eval)], current_attention_mask], dim=1)
        ll = model(**current_options_tokens, past_key_values=kv_sliced)
        for j, idx in enumerate(idxs_to_eval):
            current_original_logits = original_logits[idx]
            current_choice_logits = ll.logits[j]
            n_choice_tokens = current_attention_mask[j].sum()
            concat_logits = torch.cat([current_original_logits[-1].unsqueeze(0), current_choice_logits[:n_choice_tokens - 1]], dim=0)
            label = current_options_tokens.input_ids[j][:n_choice_tokens]
            logits[idx].append(-torch.nn.functional.cross_entropy(concat_logits, label).item())
        current_option_idx += 1
        idxs_to_eval = [i for i in range(len(subdf)) if len(subdf.iloc[i]["choices"]) > current_option_idx]
    predicted_idxs = [np.argmax(logs) for logs in logits]
    acc = (np.array(predicted_idxs) == subdf["answer_key"]).mean()
    probs = [softmax(log) for log in logits]
    correct_probs = [p[answer_key] for p, answer_key in zip(probs, subdf["answer_key"])]
    ranks = [np.argsort(-p, axis=-1) for p in probs]
    correct_ranks = [r[answer_key] for r, answer_key in zip(ranks, subdf["answer_key"])]
    return {
        "is_correct": acc,
        "correct_probs": np.array(correct_probs).mean().item(),
        "ranks": np.array(correct_ranks).mean().item() + 1,
    }, len(subdf)

def maybe_eval(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def process_dataset_ll(final_dataset, batch_size, model, tokenizer):
    final_dataset["choices"] = final_dataset["choices"].apply(maybe_eval)
    metrics = {
        "is_correct": 0,
        "correct_probs": 0,
        "ranks": 0,
    }
    for i in trange(0, len(final_dataset), batch_size):
        metrics_current, n_samples = process_batch_ll(final_dataset, batch_size, model, tokenizer, i)
        for key in metrics:
            metrics[key] += metrics_current[key] * n_samples
    for key in metrics:
        metrics[key] /= len(final_dataset)
    return {
        **metrics,
        "tokens_count": [("Nevermind", 0)]
    }


def eval_dataset(model, tokenizer, dataframe, q_column, batch_size=16):
    final_dataset = dataframe.copy()
    final_dataset["prompt"] = final_dataset[q_column]
    
    model.eval()
    
    final_metrics = process_dataset_ll(final_dataset, batch_size, model, tokenizer)

    return final_metrics


def process_batch_ll_with_grads(ll_dataset, batch_size, model, tokenizer, idx):
    subdf = ll_dataset.iloc[idx:idx+batch_size].copy()
    batch = tokenizer(subdf["prompt"].tolist(), return_tensors="pt", padding=True, padding_side="left").to("cuda")
    original_output = model(**batch, use_cache=True)
    kv = original_output.past_key_values
    original_logits = original_output.logits
    current_option_idx = 0
    idxs_to_eval = range(len(subdf))
    logits = [[] for _ in range(len(subdf))]
    while len(idxs_to_eval) > 0:
        current_options = subdf.iloc[idxs_to_eval]["choices"].apply(lambda x: x[current_option_idx]).tolist()
        current_options_tokens = tokenizer(current_options, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False).to("cuda")
        kv_sliced = slice_kv_cache(kv, list(idxs_to_eval))
        current_attention_mask = current_options_tokens["attention_mask"]
        current_options_tokens["attention_mask"] = torch.cat([batch["attention_mask"][list(idxs_to_eval)], current_attention_mask], dim=1)
        ll = model(**current_options_tokens, past_key_values=kv_sliced)
        for j, idx in enumerate(idxs_to_eval):
            current_original_logits = original_logits[idx]
            current_choice_logits = ll.logits[j]
            n_choice_tokens = current_attention_mask[j].sum()
            concat_logits = torch.cat([current_original_logits[-1].unsqueeze(0), current_choice_logits[:n_choice_tokens - 1]], dim=0)
            label = current_options_tokens.input_ids[j][:n_choice_tokens]
            logits[idx].append(-torch.nn.functional.cross_entropy(concat_logits, label))
        current_option_idx += 1
        idxs_to_eval = [i for i in range(len(subdf)) if len(subdf.iloc[i]["choices"]) > current_option_idx]

    total_loss = 0
    for i in range(len(logits)):
        correct_idx = subdf.iloc[i]["answer_key"]
        correct_prob = torch.nn.functional.softmax(torch.stack(logits[i]), dim=-1)[correct_idx]
        total_loss += -correct_prob

    total_loss /= len(logits)
    return total_loss, len(subdf)


def get_grads_ll(model, tokenizer, dataframe, q_column, batch_size=16, n_batches=4):
    final_dataset = dataframe.copy()
    final_dataset["prompt"] = final_dataset[q_column]
    final_dataset["choices"] = final_dataset["choices"].apply(maybe_eval)

    overall_loss = 0

    for i in range(0, batch_size * n_batches, batch_size):
        loss_current, n_samples = process_batch_ll_with_grads(final_dataset, batch_size, model, tokenizer, i)
        loss_current = loss_current / n_batches
        overall_loss += loss_current.item()

        try:
            loss_current.backward()
        except:
            pass

    return overall_loss