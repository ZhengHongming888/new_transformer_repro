#!/usr/bin/env bash
# Fetch what Part 2 needs into data/minimind/ (git-ignored):
#   - the MiniMind tokenizer (vocab 6400) from github.com/jingyaogong/minimind
#   - the first 31,000 lines of MiniMind's pretrain_t2t_mini.jsonl (about 24 MB of the 1.2 GB file),
#     streamed from Hugging Face jingyaogong/minimind_dataset so the full file is never downloaded
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/minimind
mkdir -p "$D"
RAW=https://raw.githubusercontent.com/jingyaogong/minimind/master/model
for f in tokenizer.json tokenizer_config.json; do
  [ -s "$D/$f" ] || curl -fsSL "$RAW/$f" -o "$D/$f"
done
OUT="$D/pretrain_t2t_mini_head31k.jsonl"
if [ ! -s "$OUT" ]; then
  curl -fsSL "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/pretrain_t2t_mini.jsonl" \
    | head -n 31000 > "$OUT" || true            # head closes the pipe early on purpose
fi
wc -l "$OUT"
ls -la "$D"
