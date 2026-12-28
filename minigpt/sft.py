"""Part 3 Phase 1-2: SFT dataset with assistant-only labels (the lesson's implementation).

conversations -> chat template -> input_ids -> labels (-100 outside assistant replies) -> padded tensors.
Labels are ALIGNED with input_ids; the shift happens in the loss (minigpt.train_utils.compute_loss).
"""

import json

import torch
from torch.utils.data import Dataset


def find_subsequence(sequence, pattern, start=0):
    """Find the first occurrence of pattern in sequence."""
    n = len(pattern)
    for i in range(start, len(sequence) - n + 1):
        if sequence[i:i + n] == pattern:
            return i
    return -1


def generate_labels(input_ids, assistant_header_ids, eos_ids):
    labels = [-100] * len(input_ids)
    search_pos = 0
    while True:
        # Find assistant header
        header_pos = find_subsequence(input_ids, assistant_header_ids, search_pos)
        if header_pos == -1:
            break
        # First token after the assistant header
        response_start = header_pos + len(assistant_header_ids)
        # Find the end of the assistant message
        end_pos = find_subsequence(input_ids, eos_ids, response_start)
        if end_pos == -1:
            break
        # Include the response and EOS in the labels
        response_end = end_pos + len(eos_ids)
        labels[response_start:response_end] = input_ids[response_start:response_end]
        search_pos = response_end
    return labels


class SFTDataset(Dataset):

    def __init__(self, jsonl_path, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = []
        # Special token sequences
        self.assistant_header_ids = tokenizer(tokenizer.bos_token + "assistant\n", add_special_tokens=False).input_ids
        self.eos_ids = tokenizer(tokenizer.eos_token, add_special_tokens=False).input_ids
        self.pad_token_id = tokenizer.pad_token_id
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        # 1. Conversations -> chat template
        prompt = self.tokenizer.apply_chat_template(sample["conversations"], tokenize=False, add_generation_prompt=False)
        # 2. Chat template -> token IDs
        input_ids = self.tokenizer(prompt).input_ids
        # 3. Truncation
        input_ids = input_ids[:self.max_length]
        # 4. Assistant-only labels
        labels = generate_labels(input_ids, self.assistant_header_ids, self.eos_ids)
        # 5. Padding
        padding_length = self.max_length - len(input_ids)
        input_ids += [self.pad_token_id] * padding_length
        labels += [-100] * padding_length
        return {"input_ids": torch.tensor(input_ids, dtype=torch.long), "labels": torch.tensor(labels, dtype=torch.long)}
