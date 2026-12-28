"""PretrainDataset from Part 2 Phase 1: MiniMind-style JSONL -> (input_ids, labels), already shifted."""

import json

import torch
from torch.utils.data import Dataset


class PretrainDataset(Dataset):

    def __init__(self, data_path, tokenizer, max_length):
        self.samples = []
        self.tokenizer = tokenizer
        self.max_length = max_length
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                self.samples.append(json.loads(line))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        text = self.samples[index]["text"]
        # 1. Tokenization
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        # 2. Truncate
        tokens = tokens[:self.max_length - 2]
        # 3. Add BOS / EOS
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        # 4. Padding
        pad_id = self.tokenizer.pad_token_id
        tokens += [pad_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(tokens[:-1], dtype=torch.long)
        labels = torch.tensor(tokens[1:], dtype=torch.long)
        # 5. Ignore PAD labels
        labels[labels == pad_id] = -100
        return input_ids, labels
