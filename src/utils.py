import torch
import numpy as np
import random
import os
import logging

from datasets import Dataset, load_from_disk, load_dataset


def set_random_seed(seed, verbose=False, cudnn_deterministic=False):
    if verbose:
        logging.info(f"Setting random seed to {seed}")

    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cudnn.benchmark = not cudnn_deterministic
    torch.use_deterministic_algorithms(cudnn_deterministic)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


class DataCollatorForCausalLM:
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, examples):
        messages = [example["messages"] for example in examples]
        tokenized = self.tokenizer.apply_chat_template(
            messages,
            truncation=True,
            return_dict=True,
            return_assistant_tokens_mask=True,
            padding="longest",
            max_length=self.max_length,
            return_tensors="pt",
        )
        tokenized["labels"] = tokenized["input_ids"].clone()
        tokenized["labels"][~tokenized["assistant_masks"].bool()] = -100
        del tokenized["assistant_masks"]
        return tokenized


def load_custom_dataset(name: str, split: str) -> Dataset:
    if name == "hh":
        hh_path = os.environ.get("HH_DATASET_PATH", "data/sft/hh_messages")
        return load_from_disk(hh_path)[split]
    elif name == "tulu":
        return load_dataset("allenai/tulu-3-sft-mixture")["train"].train_test_split(test_size=10_000, seed=0)[split]
    else:
        raise ValueError(f"Dataset {name} not found")


def turn_tokenizer_to_instruct(tokenizer):
    assert tokenizer.chat_template is None
    tokenizer.chat_template = """{% for message in messages %}{% if message['role'] == 'user' %}{{ '<|user|>\n' + message['content'] + '\n' }}{% elif message['role'] == 'assistant' %}{{ '<|assistant|>\n' }}{% generation %}{{ message['content'] + eos_token }}{% endgeneration %}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|assistant|>\n' }}{% endif %}"""
    if getattr(tokenizer, "add_bos_token", False):
        tokenizer.chat_template = "{{ bos_token }}" + tokenizer.chat_template

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer
