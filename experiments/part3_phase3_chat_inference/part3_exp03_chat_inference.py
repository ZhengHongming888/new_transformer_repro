"""Part 3 Phase 3 (lesson "SFT Phase 4") / Experiment 03: evaluation and chat inference.

Source: docs/english/part3_phase03_chat_inference.md (Chinese: docs/chinese/part3_phase03_chat_inference.md).
Needs: data from scripts/prepare_part2_data.sh, outputs/minigpt_pretrained.pth (part2_exp03),
       outputs/minigpt_sft.pth and outputs/sft_{train19k,val1k}.jsonl (part3_exp02).

    sec 1   random init vs base model vs SFT model: SFT val loss and greedy answers to the same prompts
    sec 2   chat template at inference: add_generation_prompt True / False, and what the model does with each
    sec 3   autoregressive generation shapes; full forward == KV-cache decode
    sec 4   greedy decoding: deterministic, and how repetitive
    sec 5   temperature: the lesson's softmax example, entropy and diversity vs T
    sec 6   top-k vs top-p: fixed vs dynamic candidate count
    sec 7   the lesson's generate() as written, and a fixed version
    sec 8   speed: full forward vs KV cache
    sec 9   instruction following vs memorisation on held-out prompts
    sec 10  the four exercises
"""

import collections
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from minigpt import ModernGPT, SFTDataset  # noqa: E402
from minigpt.train_utils import init_weights  # noqa: E402

torch.set_num_threads(16)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
OUT = os.path.join(ROOT, "outputs")
BASE, SFTW = os.path.join(OUT, "minigpt_pretrained.pth"), os.path.join(OUT, "minigpt_sft.pth")
TR, VA = os.path.join(OUT, "sft_train19k.jsonl"), os.path.join(OUT, "sft_val1k.jsonl")
for p in (BASE, SFTW, TR, VA):
    assert os.path.exists(p), f"missing {p}: run part2_exp03 and part3_exp02 first"
CFG = dict(vocab_size=6400, d_model=256, d_ff=1024, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=512)
N_EVAL = int(os.environ.get("N_EVAL", 100))


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained(TOK_DIR)
EOS = tok.eos_token_id


def load(path):
    m = ModernGPT(**CFG)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


torch.manual_seed(0)
models = {"random init": init_weights(ModernGPT(**CFG)).eval(), "base": load(BASE), "SFT": load(SFTW)}
val = [json.loads(l)["conversations"] for l in open(VA, encoding="utf-8")]
train = [json.loads(l)["conversations"] for l in open(TR, encoding="utf-8")]


def prompt_ids(msgs, gen=True):
    return tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)).input_ids


@torch.no_grad()
def generate_ids(model, ids, n=128, temperature=0.0, top_k=None, top_p=None, g=None, log_cands=None):
    """KV-cache decode; temperature 0 = greedy. Returns (new token ids, stopped at EOS)."""
    ids = torch.tensor([ids])
    logits, past = model(ids, use_cache=True)
    out = []
    for _ in range(n):
        lg = logits[:, -1].float()
        if temperature == 0:
            nt = lg.argmax(-1, keepdim=True)
        else:
            lg = lg / temperature
            if top_k is not None:
                lg = lg.masked_fill(lg < torch.topk(lg, top_k).values[:, -1, None], float("-inf"))
            if top_p is not None:
                sp, si = torch.sort(torch.softmax(lg, -1), descending=True)
                keep = sp.cumsum(-1) - sp < top_p                       # smallest set reaching top_p
                if log_cands is not None:
                    log_cands.append(int(keep.sum()))
                mask = torch.zeros_like(lg, dtype=torch.bool).scatter(-1, si, keep)
                lg = lg.masked_fill(~mask, float("-inf"))
            nt = torch.multinomial(torch.softmax(lg, -1), 1, generator=g)
        if nt.item() == EOS:
            return out, True
        out.append(nt.item())
        if ids.size(1) + len(out) >= CFG["max_seq_len"]:
            break
        logits, past = model(nt, past_key_values=past, use_cache=True)
    return out, False


def distinct(seqs, n=2):
    grams = [tuple(s[i:i + n]) for s in seqs for i in range(len(s) - n + 1)]
    return len(set(grams)) / max(len(grams), 1)


def loops(s, n=8):
    g = [tuple(s[i:i + n]) for i in range(len(s) - n + 1)]
    return len(g) != len(set(g))


CHAT = ["你好，请介绍一下你自己。", "中国的首都是哪里？", "请写一句关于春天的诗。", "什么是Transformer？", "如何保持健康的生活习惯？"]
held = [c for c in val if c[0]["role"] == "user"][:N_EVAL]

# ============================================================
header("sec 1: three models on the same prompts")
ds = SFTDataset(VA, tok, max_length=512)
keep = [i for i in range(len(ds)) if (ds[i]["labels"] != -100).any()][:200]
loader = DataLoader(torch.utils.data.Subset(ds, keep), batch_size=8)


@torch.no_grad()
def sft_loss(m):
    s = n = 0.0
    for b in loader:
        lg = m(b["input_ids"])[:, :-1].float()
        lab = b["labels"][:, 1:]
        s += F.cross_entropy(lg.reshape(-1, lg.size(-1)), lab.reshape(-1), ignore_index=-100, reduction="sum").item()
        n += (lab != -100).sum().item()
    return s / n


losses = {k: sft_loss(m) for k, m in models.items()}
print(f"SFT val loss on 200 held-out conversations (assistant tokens; ln V = {math.log(len(tok)):.3f}):")
for k, v in losses.items():
    print(f"  {k:12s} {v:.3f}")
assert losses["random init"] > losses["base"] > losses["SFT"]
for q in CHAT[:3]:
    print(f"  Q: {q}")
    for k, m in models.items():
        o, st = generate_ids(m, prompt_ids([{"role": "user", "content": q}]), n=40)
        print(f"     {k:12s} -> {tok.decode(o)[:60]!r}{'  [EOS]' if st else ''}")

# ============================================================
header("sec 2: the chat template at inference")
msg = [{"role": "user", "content": "什么是Transformer？"}]
p_train = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
p_gen = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
print(f"add_generation_prompt=False: {p_train!r}  ({len(tok(p_train).input_ids)} tokens)")
print(f"add_generation_prompt=True : {p_gen!r}  ({len(tok(p_gen).input_ids)} tokens)")
assert p_gen.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
sft = models["SFT"]
lesson_hdr = lambda q: tok("<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n").input_ids
variants = {"add_generation_prompt=True (real template)": lambda q: prompt_ids([{"role": "user", "content": q}]),
            "header without the think block": lesson_hdr,
            "add_generation_prompt=False": lambda q: prompt_ids([{"role": "user", "content": q}], gen=False)}
tpl = {}
for name, f in variants.items():
    first = collections.Counter()
    stops = 0
    for c in held[:50]:
        o, st = generate_ids(sft, f(c[0]["content"]), n=200)
        stops += st
        first[tok.decode(o[:3]) if o else "<EOS>"] += 1
    tpl[name] = stops
    print(f"  {name:44s}: {stops}/50 end with <|im_end|>; most common first 3 tokens {first.most_common(2)}")
o, _ = generate_ids(sft, variants["add_generation_prompt=False"](CHAT[3]), n=30)
print(f"  without the generation prompt the first token is {o[0]} ({tok.decode(o[:1])!r}, not <|im_start|>): "
      f"the model skips the assistant header and answers anyway: {tok.decode(o)[:50]!r}")
nohdr = sum(generate_ids(sft, variants["add_generation_prompt=False"](c[0]["content"]), n=1)[0][:1] == [tok.bos_token_id] for c in held[:50])
print(f"  outputs that start with <|im_start|> (a new header) without the generation prompt: {nohdr}/50")

# ============================================================
header("sec 3: autoregressive generation, shapes")
ids = torch.tensor([prompt_ids(msg)])
with torch.no_grad():
    lg = sft(ids)
print(f"input_ids {list(ids.shape)} -> logits {list(lg.shape)} -> logits[:, -1, :] {list(lg[:, -1, :].shape)}")
full = ids.clone()
with torch.no_grad():
    for _ in range(64):                                   # full forward, no cache (the lesson's loop)
        nt = sft(full)[:, -1].argmax(-1, keepdim=True)
        if nt.item() == EOS:
            break
        full = torch.cat([full, nt], 1)
cached, _ = generate_ids(sft, prompt_ids(msg), n=64)
print(f"after the loop: {list(full.shape)}; greedy tokens full forward == KV cache: {full[0, ids.size(1):].tolist() == cached[:full.size(1) - ids.size(1)]}")
assert full[0, ids.size(1):].tolist() == cached[:full.size(1) - ids.size(1)]

# ============================================================
header("sec 4: greedy decoding")
x = torch.tensor([0.1, 0.8, 2.5, 0.3])
print(f"argmax{x.tolist()} = {x.argmax().item()}")
g1 = [generate_ids(sft, prompt_ids([c[0]]), n=128)[0] for c in held[:N_EVAL]]
g2 = [generate_ids(sft, prompt_ids([c[0]]), n=128)[0] for c in held[:10]]
print(f"greedy is deterministic (10 prompts twice): {g1[:10] == g2}")
greedy_loop = sum(loops(s) for s in g1)
print(f"greedy on {N_EVAL} held-out prompts: distinct-2 {distinct(g1):.3f}, outputs with a repeated 8-gram {greedy_loop}/{N_EVAL}, mean length {sum(map(len, g1)) / len(g1):.0f} tokens")
refs = [tok(c[1]["content"]).input_ids[:128] for c in held[:N_EVAL]]
print(f"reference answers (same prompts, first 128 tokens): distinct-2 {distinct(refs):.3f}, with a repeated 8-gram {sum(loops(s) for s in refs)}/{N_EVAL}")

# ============================================================
header("sec 5: temperature")
lg = torch.tensor([[1.0, 2.0, 3.0]])
for T in (1.0, 0.5):
    print(f"  softmax([1,2,3] / {T}) = {[round(v, 3) for v in torch.softmax(lg / T, -1)[0].tolist()]}")
first_lg = []
with torch.no_grad():
    for c in held[:50]:
        first_lg.append(sft(torch.tensor([prompt_ids([c[0]])]))[0, -1].float())
first_lg = torch.stack(first_lg)
print(f"{'T':>5s} {'entropy@1st':>11s} {'top-1 prob':>10s} {'distinct-2':>10s} {'8-gram loop':>11s} {'EOS':>5s}")
temp_rows = {}
for T in (0.1, 0.7, 1.0, 1.5):
    p = torch.softmax(first_lg / T, -1)
    ent = -(p * p.clamp_min(1e-12).log()).sum(-1).mean().item()
    g = torch.Generator().manual_seed(0)
    outs = [generate_ids(sft, prompt_ids([c[0]]), n=128, temperature=T, g=g) for c in held[:50]]
    seqs = [o for o, _ in outs]
    temp_rows[T] = (ent, distinct(seqs), sum(loops(s) for s in seqs), sum(st for _, st in outs))
    print(f"{T:5.1f} {ent:11.2f} {p.max(-1).values.mean().item():10.3f} {temp_rows[T][1]:10.3f} {temp_rows[T][2]:8d}/50 {temp_rows[T][3]:3d}/50")
assert temp_rows[0.1][0] < temp_rows[1.0][0] < temp_rows[1.5][0]
g = torch.Generator().manual_seed(1)
for T in (0.7, 1.5):
    o, _ = generate_ids(sft, prompt_ids([{"role": "user", "content": CHAT[4]}]), n=60, temperature=T, g=g)
    print(f"  T={T}: {tok.decode(o)[:60]!r}")

# ============================================================
header("sec 6: top-k vs top-p")
cands = []
g = torch.Generator().manual_seed(0)
for c in held[:20]:
    generate_ids(sft, prompt_ids([c[0]]), n=64, temperature=0.7, top_p=0.9, g=g, log_cands=cands)
cs = sorted(cands)
print(f"top-k 50: always 50 candidates; top-p 0.9 at T=0.7 over {len(cs)} steps: min {cs[0]}, median {cs[len(cs) // 2]}, "
      f"p90 {cs[int(len(cs) * 0.9)]}, max {cs[-1]}; steps with a single candidate {sum(c == 1 for c in cs) / len(cs):.0%}")
assert cs[0] == 1 and cs[-1] > 50
row = first_lg[:1] / 0.7
print("temperature never changes the top-k set (monotone):",
      torch.equal(torch.topk(first_lg[:1], 50).indices, torch.topk(row, 50).indices))

# ============================================================
header("sec 7: the lesson's generate() as written")


@torch.no_grad()
def lesson_generate(model, tokenizer, messages, max_new_tokens=128, temperature=0.7, top_k=50):
    model.eval()
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(next(model.parameters()).device)
    for _ in range(max_new_tokens):
        logits = model(input_ids)
        logits = logits[:, -1, :]
        logits = logits / max(temperature, 1e-5)
        if top_k is not None:
            values, _ = torch.topk(logits, top_k)
            threshold = values[:, -1, None]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        if next_token.item() == tokenizer.eos_token_id:
            break
        input_ids = torch.cat([input_ids, next_token], dim=1)
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


torch.manual_seed(0)
r = lesson_generate(sft, tok, [{"role": "user", "content": CHAT[3]}])
print(f"tokenizer.eos_token_id = {EOS} ({tok.eos_token}): the end-of-turn token, correct for this template")
print(f"returned string starts with the prompt: {r[:60]!r}")
assert r.startswith("user\n")
r0 = lesson_generate(sft, tok, [{"role": "user", "content": CHAT[3]}], temperature=0)
gr, _ = generate_ids(sft, prompt_ids([{"role": "user", "content": CHAT[3]}]), n=128)
print(f"temperature=0 -> max(T, 1e-5): same as greedy: {r0.endswith(tok.decode(gr, skip_special_tokens=True))}")
n0 = len(prompt_ids([{"role": "user", "content": CHAT[3]}]))
print(f"no max_seq_len guard: prompt {n0} + max_new_tokens 600 would run positions up to {n0 + 600} > max_seq_len 512 (RoPE "
      f"computes them, nothing fails, but the model never trained there)")

# ============================================================
header("sec 8: speed, full forward vs KV cache")
long_q = val[0][0]["content"] * 3
pid = prompt_ids([{"role": "user", "content": long_q}])[:300]
for name, use_cache in (("full forward", False), ("KV cache", True)):
    t = time.perf_counter()
    with torch.no_grad():
        if use_cache:
            lg, past = sft(torch.tensor([pid]), use_cache=True)
            for _ in range(200):
                lg, past = sft(lg[:, -1:].argmax(-1), past_key_values=past, use_cache=True)
        else:
            x = torch.tensor([pid])
            for _ in range(200):
                x = torch.cat([x, sft(x)[:, -1:].argmax(-1)], 1)
    dt = time.perf_counter() - t
    print(f"  {name:12s}: prompt 300 + 200 new tokens in {dt:5.2f} s ({200 / dt:6.1f} tok/s)")

# ============================================================
header("sec 9: instruction following vs memorisation (held-out prompts, greedy)")
ident = [i for i, c in enumerate(held) if not any(w in c[0]["content"] for w in ("你是", "介绍", "名字", "你叫", "who are you"))]
idr = sum("jingyaogong" in tok.decode(g1[i]) or tok.decode(g1[i]).startswith("我是") for i in ident)
tr_id = sum("jingyaogong" in " ".join(t["content"] for t in c if t["role"] == "assistant") for c in train)
print(f"identity reply ('我是…' / jingyaogong) to a non-identity question: {idr}/{len(ident)} "
      f"(training answers mentioning jingyaogong: {tr_id}/{len(train)} = {tr_id / len(train):.1%})")
N = 8
gram = set()
for c in train:
    for t in c:
        if t["role"] == "assistant":
            a = tok(t["content"]).input_ids
            gram.update(hash(tuple(a[i:i + N])) for i in range(len(a) - N + 1))


def copy_rate(seqs):
    gs = [hash(tuple(s[i:i + N])) for s in seqs for i in range(len(s) - N + 1)]
    return sum(x in gram for x in gs) / max(len(gs), 1)


cr_model, cr_ref = copy_rate(g1), copy_rate(refs)
print(f"{len(gram):,} distinct 8-grams in the training answers")
print(f"share of 8-grams found verbatim in the training answers: SFT greedy {cr_model:.1%}, held-out reference answers {cr_ref:.1%}")
for c, o in list(zip(held, g1))[:4]:
    print(f"  Q: {c[0]['content'][:40]!r}\n     -> {tok.decode(o)[:70]!r}")

# ============================================================
header("sec 10: exercises")
print("Q1 B: add_generation_prompt=True appends the assistant header (sec 2: without it the reply has no assistant turn in front of it)")
print("Q2 A: only the last position's distribution predicts the next token (sec 3)")
print("Q3 A: top-k keeps a fixed K, top-p a dynamic set (sec 6: 1 to >50 candidates at p=0.9)")
print("Q4 B: with a KV cache each step computes only the new token's Q/K/V (sec 8)")
print("\nPART3 EXP03 PASS: three models, chat template, shapes, greedy, temperature, top-k/top-p, lesson generate(), KV cache, memorisation")
