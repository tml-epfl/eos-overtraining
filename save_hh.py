from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer
import argparse
import re

parser = argparse.ArgumentParser()
parser.add_argument("--output_path", type=str, required=True, help="Path to save the processed HH dataset")
args = parser.parse_args()

hh_dataset = load_dataset("Anthropic/hh-rlhf")

def parse_hh(example):
    text = example["chosen"]
    messages = []
    
    # Find all Human: and Assistant: markers and their positions
    pattern = r'\n\n(Human|Assistant): '
    
    # Split while keeping the delimiter info
    parts = re.split(pattern, text)
    
    # First part might be empty or start with a role
    i = 0
    if parts[0] == '':
        i = 1

    while i < len(parts) - 1:
        role = parts[i]
        content = parts[i + 1]
        if role == "Human":
            messages.append({"role": "user", "content": content.strip()})
        elif role == "Assistant":
            messages.append({"role": "assistant", "content": content.strip()})
        i += 2
    
    return {"messages": messages}

hh_train_messages = [parse_hh(example) for example in hh_dataset["train"]]
hh_test_messages = [parse_hh(example) for example in hh_dataset["test"]]


hh_dataset_dict = DatasetDict({
    "train": Dataset.from_list(hh_train_messages),
    "test": Dataset.from_list(hh_test_messages)
})

hh_dataset_dict.save_to_disk(args.output_path)

print(f"Saved Anthropic HH to {args.output_path}: {len(hh_train_messages)} train, {len(hh_test_messages)} test examples")
