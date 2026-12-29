#!/usr/bin/env bash
# Fetch what Parts 2, 3 and 6 need into data/minimind/ (git-ignored):
#   - the MiniMind tokenizer (vocab 6400) from github.com/jingyaogong/minimind
#   - the first 31,000 lines of MiniMind's pretrain_t2t_mini.jsonl (about 24 MB of the 1.2 GB file),
#     streamed from Hugging Face jingyaogong/minimind_dataset so the full file is never downloaded
#   - the first 20,000 lines of MiniMind's sft_t2t_mini.jsonl (Part 3 SFT), streamed the same way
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
# Part 3 (SFT): first 20,000 lines of MiniMind's sft_t2t_mini.jsonl (about 58 MB of the 1.7 GB file)
SFT="$D/sft_t2t_mini_head20k.jsonl"
if [ ! -s "$SFT" ]; then
  curl -fsSL "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/sft_t2t_mini.jsonl" \
    | head -n 20000 > "$SFT" || true
fi
wc -l "$SFT"
# Part 6 (DPO): MiniMind's whole dpo.jsonl (17,166 chosen / rejected pairs, 54 MB)
DPOF="$D/dpo.jsonl"
[ -s "$DPOF" ] || curl -fsSL "https://huggingface.co/datasets/jingyaogong/minimind_dataset/resolve/main/dpo.jsonl" -o "$DPOF"
wc -l "$DPOF"
ls -la "$D"
