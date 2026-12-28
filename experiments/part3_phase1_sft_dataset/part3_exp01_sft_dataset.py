"""Part 3 Phase 1+2 / Experiment 01: SFT dataset, chat template and assistant-only label masking.

Source: docs/english/part3_phase01_sft_dataset.md (Chinese: docs/chinese/part3_phase01_sft_dataset.md).
Data: scripts/prepare_part2_data.sh (MiniMind tokenizer + first 20,000 lines of sft_t2t_mini.jsonl).
Base model (optional, for sec P2-8): outputs/minigpt_pretrained.pth from Part 2 Phase 3 (part2_exp03).

Lesson Phase 1 (understand SFT data)
    sec 1   same next-token objective, different samples and loss mask
    sec 3   MiniMind's conversations JSONL: roles, multi-turn, reasoning, tools
    sec 4   apply_chat_template: the real rendered string, generation prompt, no double BOS
    sec 5-7 user tokens feed attention but not the loss; -100; shift; masked CE formula; gradients
    sec 8-9 MiniMind's generate_labels vs the lesson's; truncation and padding
Lesson Phase 2 (implement SFTDataset)
    sec 3-6 the lesson's SFTDataset (minigpt/sft.py): shapes, token-by-token debug table, valid-label check
    sec 7   masking does not reduce compute; dynamic padding
    sec 8   the pretrained base model on SFT data before any fine-tuning
    exercises (5 + 5)
"""

import collections
import json
import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from minigpt import ModernGPT, SFTDataset  # noqa: E402
from minigpt.sft import find_subsequence, generate_labels  # noqa: E402
from minigpt.train_utils import compute_loss, init_weights  # noqa: E402

torch.set_num_threads(16)
torch.set_printoptions(precision=4, sci_mode=False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
SFT = os.path.join(TOK_DIR, "sft_t2t_mini_head20k.jsonl")
BASE = os.path.join(ROOT, "outputs", "minigpt_pretrained.pth")
assert os.path.exists(SFT), "run scripts/prepare_part2_data.sh first"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained(TOK_DIR)
V = len(tok)
rows = [json.loads(l) for l in open(SFT, encoding="utf-8")]

# ============================================================
header("P1 sec 3: MiniMind's SFT data")
roles = collections.Counter(m["role"] for r in rows for m in r["conversations"])
turns = collections.Counter(sum(m["role"] == "assistant" for m in r["conversations"]) for r in rows)
reasoning = sum(any(m.get("reasoning_content") for m in r["conversations"]) for r in rows)
tools = sum(any(m.get("tools") or m.get("tool_calls") for m in r["conversations"]) for r in rows)
print(f"{len(rows):,} samples, keys {sorted(set(k for r in rows for k in r))}; roles {dict(roles)}")
print(f"assistant replies per sample: { {k: turns[k] for k in sorted(turns)} }")
print(f"samples with reasoning_content: {reasoning / len(rows) * 100:.1f}%;  with tools / tool_calls: {tools / len(rows) * 100:.1f}%")
assert all(list(r) == ["conversations"] for r in rows)
print("first sample (first 2 messages):", json.dumps(rows[0]["conversations"][:2], ensure_ascii=False)[:200])

# ============================================================
header("P1 sec 4: chat template")
sample = {"conversations": [{"role": "user", "content": "What is a GPU?"},
                            {"role": "assistant", "content": "A GPU is a processor for parallel computation."}]}
prompt = tok.apply_chat_template(sample["conversations"], tokenize=False, add_generation_prompt=False)
print("apply_chat_template ->", repr(prompt))
gen = tok.apply_chat_template(sample["conversations"][:1], tokenize=False, add_generation_prompt=True)
print("generation prompt   ->", repr(gen))
assert "<think>\n\n</think>\n\n" in prompt and gen.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
print("note: MiniMind's template ALWAYS inserts an empty '<think>\\n\\n</think>\\n\\n' before every assistant reply,"
      " and its generation prompt pre-fills the same block")
ids = tok(prompt).input_ids
print(f"tokenizer(prompt).input_ids: {len(ids)} ids, first {ids[:6]}; '<|im_start|>' occurs {ids.count(tok.bos_token_id)}x"
      " (once per message, no extra BOS: the tokenizer has no post-processor)")
assert ids.count(tok.bos_token_id) == 2 and ids[0] == tok.bos_token_id
sysd = tok.apply_chat_template([{"role": "system", "content": "You are helpful."}] + sample["conversations"], tokenize=False)
print("with a system message ->", repr(sysd[:60]), "...")

# ============================================================
header("P1 sec 5-7: label masking on the lesson's 2 + 2 example")
hdr = tok(tok.bos_token + "assistant\n", add_special_tokens=False).input_ids
eos = tok(tok.eos_token, add_special_tokens=False).input_ids
print("assistant header ids", hdr, [tok.decode([i]) for i in hdr], "| eos ids", eos)
assert len(hdr) > 1
conv = [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "2 + 2 = 4."}]
x = tok(tok.apply_chat_template(conv, tokenize=False)).input_ids
y = generate_labels(x, hdr, eos)
print(f"{'i':>3s} | {'token':<16s} | {'label':>6s} | status")
for i, (a, b) in enumerate(zip(x, y)):
    print(f"{i:3d} | {tok.decode([a])!r:<16s} | {b:6d} | {'TRAIN' if b != -100 else 'IGNORE'}")
start = find_subsequence(x, hdr) + len(hdr)
assert all(v == -100 for v in y[:start]) and y[start:start + 3] == x[start:start + 3]
assert y[-2] == tok.eos_token_id and y[-1] == -100
print("user turn and assistant header: IGNORE; the reply (incl. the empty think block) and <|im_end|>: TRAIN;"
      " the trailing '\\n' after <|im_end|>: IGNORE")

X = torch.tensor([x]); Y = torch.tensor([y])
torch.manual_seed(0)
m = init_weights(ModernGPT(vocab_size=V, d_model=64, d_ff=128, n_heads=4, n_kv_heads=2, n_layers=2, max_seq_len=128))
logits = m(X)
print("input_ids", list(X.shape), "labels", list(Y.shape), "-> logits", list(logits.shape),
      "-> shift_logits", list(logits[:, :-1].shape), "shift_labels", list(Y[:, 1:].shape))
sl = Y[0, 1:]
first = (sl != -100).nonzero()[0].item()
print(f"first trained target {tok.decode([sl[first].item()])!r} is predicted from position {first} = {tok.decode([x[first]])!r},"
      " the last token of the assistant header")
assert first == start - 1
loss = compute_loss(logits, Y)
logp = torch.log_softmax(logits[0, :-1], -1)
mask = (sl != -100).float()
manual = -(mask * logp.gather(-1, sl.clamp(min=0)[:, None])[:, 0]).sum() / mask.sum()
print(f"masked CE {loss:.6f} == -(1/N) sum m_(t+1) log p(x_(t+1)) {manual:.6f}, N = {int(mask.sum())} of {len(sl)} targets")
assert torch.allclose(loss, manual, atol=1e-5)
emb = m.token_embedding(X).detach().requires_grad_()


def fwd_from_emb(e):
    pos = torch.arange(e.shape[1])
    z = e
    for blk in m.blocks:
        z = blk(z, pos)
    return m.lm_head(m.final_norm(z))


lg = fwd_from_emb(emb)
lg.retain_grad()
compute_loss(lg, Y).backward()
gl = lg.grad[0].abs().sum(-1)
ge = emb.grad[0].abs().sum(-1)
print(f"d loss / d logits at positions whose target is ignored: {gl[:first].sum():.1e} (zero);"
      f" at trained positions: {gl[first:len(sl)][mask[first:] > 0].sum():.2e}")
assert gl[:first].sum() == 0
print(f"d loss / d input embedding of the user tokens (positions 1..{start - 1}): {ge[1:start].sum():.2e} (non-zero)")
assert ge[1:start].sum() > 0
print("user tokens are not targets, but the reply attends to them, so they still receive gradient")

# ============================================================
header("P1 sec 8-9: MiniMind's generate_labels vs the lesson's, truncation, padding")
mm_eos = tok(f"{tok.eos_token}\n", add_special_tokens=False).input_ids


def minimind_generate_labels(input_ids, max_length):
    """MiniMind dataset/lm_dataset.py SFTDataset.generate_labels, verbatim (bos_id = header, eos_id = '<|im_end|>\\n')."""
    labels = [-100] * len(input_ids)
    i = 0
    while i < len(input_ids):
        if input_ids[i:i + len(hdr)] == hdr:
            start_ = i + len(hdr)
            end = start_
            while end < len(input_ids):
                if input_ids[end:end + len(mm_eos)] == mm_eos:
                    break
                end += 1
            for j in range(start_, min(end + len(mm_eos), max_length)):
                labels[j] = input_ids[j]
            i = end + len(mm_eos) if end < len(input_ids) else len(input_ids)
        else:
            i += 1
    return labels


print("MiniMind matches '<|im_end|>\\n' =", mm_eos, " the lesson matches '<|im_end|>' =", eos)
for L in (512, 768):
    stats = collections.Counter()
    for r in rows[:5000]:
        full = tok(tok.apply_chat_template(r["conversations"], tokenize=False)).input_ids
        xs = full[:L]
        a = generate_labels(xs, hdr, eos)
        a += [-100] * (L - len(xs))
        b = minimind_generate_labels(xs + [tok.pad_token_id] * (L - len(xs)), L)
        stats["truncated"] += len(full) > L
        stats["lesson_zero"] += all(v == -100 for v in a)
        stats["mm_zero"] += all(v == -100 for v in b)
        diff = [j for j in range(L) if a[j] != b[j]]
        stats["identical"] += not diff
        if diff:
            only_nl = all(b[j] == 234 and a[j] == -100 for j in diff)
            stats["diff_newline_only"] += only_nl
            stats["diff_truncated_reply"] += (not only_nl) and len(full) > L
        stats["lesson_tok"] += sum(v != -100 for v in a); stats["mm_tok"] += sum(v != -100 for v in b)
    n = 5000
    print(f"  max_length {L} (MiniMind SFT default 768), 5,000 samples: truncated {stats['truncated'] / n * 100:.1f}%;"
          f" labels identical {stats['identical'] / n * 100:.1f}%;")
    print(f"     differences only in the '\\n' after <|im_end|> (MiniMind trains it) {stats['diff_newline_only'] / n * 100:.1f}%;"
          f" truncated last reply (MiniMind trains the partial reply, the lesson drops it) {stats['diff_truncated_reply'] / n * 100:.1f}%")
    print(f"     samples with NO trainable label: lesson {stats['lesson_zero']}, MiniMind {stats['mm_zero']};"
          f" trainable tokens lesson {stats['lesson_tok']:,} vs MiniMind {stats['mm_tok']:,}")
    assert stats["identical"] + stats["diff_newline_only"] + stats["diff_truncated_reply"] == n
think = tok("<think>\n\n</think>\n\n", add_special_tokens=False).input_ids
lab_tot = think_tot = 0
for r in rows[:2000]:
    xs = tok(tok.apply_chat_template(r["conversations"], tokenize=False)).input_ids[:768]
    lb = generate_labels(xs, hdr, eos)
    lab_tot += sum(v != -100 for v in lb)
    p = 0
    while True:
        k = find_subsequence(xs, think, p)
        if k == -1:
            break
        if lb[k] != -100:
            think_tot += len(think)
        p = k + 1
print(f"empty think scaffolding is {think_tot / lab_tot * 100:.1f}% of the trained tokens"
      " (MiniMind's post_processing_chat drops the empty block in 80% of samples; the lesson's dataset keeps it)")

# ============================================================
header("P2 sec 3-6: the lesson's SFTDataset (minigpt/sft.py) and DataLoader")
dataset = SFTDataset(jsonl_path=SFT, tokenizer=tok, max_length=512)
train_loader = DataLoader(dataset, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(0))
batch = next(iter(train_loader))
input_ids, labels = batch["input_ids"], batch["labels"]
print(input_ids.shape)
print(labels.shape)
assert list(input_ids.shape) == [4, 512] and list(labels.shape) == [4, 512]
model = init_weights(ModernGPT(vocab_size=V, d_model=256, d_ff=1024, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=512))
shapes = {}
a0 = model.blocks[0].attention
hooks = [a0.q_proj.register_forward_hook(lambda mod, i, o: shapes.setdefault("q", o.shape) and None),
         a0.k_proj.register_forward_hook(lambda mod, i, o: shapes.setdefault("k", o.shape) and None),
         model.token_embedding.register_forward_hook(lambda mod, i, o: shapes.setdefault("emb", o.shape) and None)]
with torch.no_grad():
    logits = model(input_ids)
for hk in hooks:
    hk.remove()
print(f"embedding {list(shapes['emb'])}, Q [4, 8, 512, 32] (q_proj {list(shapes['q'])}), K [4, 2, 512, 32] with GQA"
      f" (k_proj {list(shapes['k'])}), scores [4, 8, 512, 512], logits {list(logits.shape)}")
assert list(logits.shape) == [4, 512, 6400]
loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=-100)
print(f"SFT loss on the batch (random init): {loss:.3f} (~ln 6400 = 8.76); same loss code as pretraining")

s0 = dataset[0]
xi, li = s0["input_ids"].tolist(), s0["labels"].tolist()
print("\ndebug table for dataset[0] (first 34 positions):")
print(f"{'i':>3s} | {'id':>6s} | {'token':<18s} | {'label':>6s} | status")
for i in range(34):
    print(f"{i:3d} | {xi[i]:6d} | {tok.decode([xi[i]])!r:<18s} | {li[i]:6d} | {'TRAIN' if li[i] != -100 else 'IGNORE'}")
user_train = sum(1 for i in range(len(xi)) if li[i] != -100 and i < find_subsequence(xi, hdr))
assert user_train == 0
valid = [(dataset[i]["labels"] != -100).sum().item() for i in range(len(dataset))]
zero = sum(v == 0 for v in valid)
print(f"\nvalid labels per sample over all {len(dataset):,} samples: min {min(valid)}, median {sorted(valid)[len(valid) // 2]},"
      f" max {max(valid)}; samples failing `assert valid_tokens > 0`: {zero}")

# ============================================================
header("P2 sec 7: masking does not reduce compute; dynamic padding")
lens = [min(len(tok(tok.apply_chat_template(r["conversations"], tokenize=False)).input_ids), 512) for r in rows[:4000]]
lab = [sum(1 for v in generate_labels(tok(tok.apply_chat_template(r["conversations"], tokenize=False)).input_ids[:512], hdr, eos)
           if v != -100) for r in rows[:4000]]
print(f"4,000 samples at max_length 512: real tokens {sum(lens) / (512 * 4000) * 100:.1f}% of positions,"
      f" trained (assistant) tokens {sum(lab) / (512 * 4000) * 100:.1f}% of positions, {sum(lab) / sum(lens) * 100:.1f}% of real tokens")
g = torch.Generator().manual_seed(0)
perm = torch.randperm(4000, generator=g).tolist()
dyn = sum(max(lens[i] for i in perm[k:k + 4]) * 4 for k in range(0, 4000, 4))
srt = sorted(lens)
buck = sum(max(srt[k:k + 4]) * 4 for k in range(0, 4000, 4))
print(f"positions per epoch with batch 4: pad to 512 {512 * 4000:,}; dynamic padding (pad to batch max) {dyn:,}"
      f" ({dyn / (512 * 4000) * 100:.0f}%); length bucketing {buck:,} ({buck / (512 * 4000) * 100:.0f}%)")
assert buck <= dyn <= 512 * 4000
full_lens = [len(tok(tok.apply_chat_template(r["conversations"], tokenize=False)).input_ids) for r in rows[:4000]]
print(f"why so little: these samples are long (rendered length median {sorted(full_lens)[2000]}, 84% exceed 512),"
      " so almost every batch already reaches 512; dynamic padding pays off with short samples")
from torch.utils.flop_counter import FlopCounterMode
fl = []
for lb in (labels, torch.full_like(labels, -100).masked_fill(torch.arange(512) > 500, 5)):
    with FlopCounterMode(display=False) as fc:
        compute_loss(model(input_ids), lb).backward()
    fl.append(fc.get_total_flops())
    model.zero_grad()
print(f"forward + backward FLOPs with the real labels {fl[0] / 1e9:.1f} G vs with only 11 trained positions {fl[1] / 1e9:.1f} G (same)")
assert fl[0] == fl[1]

# ============================================================
header("P2 sec 8: the pretrained base model on SFT data (before any SFT)")
if os.path.exists(BASE):
    base = ModernGPT(vocab_size=V, d_model=256, d_ff=1024, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=512)
    base.load_state_dict(torch.load(BASE, map_location="cpu", weights_only=True))
    base.eval()
    tot = {"assistant": [0.0, 0], "other": [0.0, 0]}
    with torch.no_grad():
        for i in range(0, 400, 8):
            b = [dataset[j] for j in range(i, i + 8)]
            xb = torch.stack([t["input_ids"] for t in b]); yb = torch.stack([t["labels"] for t in b])
            lg = base(xb)[:, :-1]
            nll = F.cross_entropy(lg.reshape(-1, V), xb[:, 1:].reshape(-1), reduction="none").view(8, -1)
            real = xb[:, 1:] != tok.pad_token_id
            asst = yb[:, 1:] != -100
            tot["assistant"][0] += nll[asst].sum().item(); tot["assistant"][1] += asst.sum().item()
            oth = real & ~asst
            tot["other"][0] += nll[oth].sum().item(); tot["other"][1] += oth.sum().item()
    for k, (s_, n_) in tot.items():
        print(f"  base model loss on {k:<9s} tokens of 400 SFT samples: {s_ / n_:.3f} ({n_:,} tokens)")
    ans = tok.apply_chat_template([{"role": "user", "content": "中国的首都是哪里？"}], tokenize=False, add_generation_prompt=True)
    ids_ = torch.tensor([tok(ans).input_ids])
    with torch.no_grad():
        out = []
        logits_, past = base(ids_, use_cache=True)
        for _ in range(30):
            nt = logits_[:, -1].argmax(-1, keepdim=True)
            if nt.item() == tok.eos_token_id:
                break
            out.append(nt.item()); logits_, past = base(nt, past_key_values=past, use_cache=True)
    print(f"  base model, chat prompt '中国的首都是哪里？' -> {tok.decode(out)!r}")
    print("  the base model never saw the chat format; teaching it is the job of the SFT training loop (next phase)")
else:
    print(f"  {BASE} not found: run experiments/part2_phase3_packing_pretraining/part2_exp03_packing_pretrain.py first (skipped)")

# ============================================================
header("exercises")
print("Phase 1: Q1 B same Transformer, new dataset + loss mask | Q2 A user prompt goes through forward and attention (sec 5-7 gradients)")
print("         Q3 C -100 is ignored by CrossEntropyLoss | Q4 A the end token teaches when to stop | Q5 B the template serialises roles and boundaries")
print("Phase 2: Q1 B input_ids = full context, labels = supervision | Q2 A padding must not become a target")
print("         Q3 B masking does not skip forward compute (same FLOPs) | Q4 C [4, 512, 6400] | Q5 A every sample needs a target")

print("\nPART3 EXP01 PASS: SFT data, chat template, assistant-only labels, MiniMind comparison and SFTDataset verified")
