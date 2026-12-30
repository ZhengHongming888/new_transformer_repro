"""Part 2 Phase 1 / Experiment 01: pretrain our ModernGPT on MiniMind data and predict the next token.

Source: docs/english/part2_phase01_pretraining_data.md (Chinese: docs/chinese/part2_phase01_pretraining_data.md).
Data: run scripts/prepare_part2_data.sh first (MiniMind tokenizer + first 31k lines of pretrain_t2t_mini.jsonl).

    sec 1  MiniMind JSONL format; the lesson's dataset/pretrain_tiny.jsonl
    sec 2  MiniMind tokenizer: vocab 6400 must equal the model's vocab_size; tokens are not words
    sec 3  the lesson's PretrainDataset: BOS / EOS / PAD, truncation, shift, -100 labels;
           equivalent to MiniMind's own PretrainDataset (labels = input_ids, shift in the loss)
    sec 4  DataLoader shapes [2,7] and logits [2,7,6400]
    sec 5  cross entropy with ignore_index; the double-shift bug
    sec 6  training: the lesson's 5-line run, then 30k MiniMind samples; held-out loss; init note
    sec 7  next-token prediction with logits[:, -1, :], top-5, greedy continuation, BOS at inference
"""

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
from minigpt import ModernGPT, PretrainDataset  # noqa: E402

torch.set_num_threads(16)
torch.set_printoptions(precision=4, sci_mode=False)
ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
MINIMIND = os.path.join(TOK_DIR, "pretrain_t2t_mini_head31k.jsonl")
TINY = os.path.join(ROOT, "dataset", "pretrain_tiny.jsonl")
OUT_DIR = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "docs", "figures", "part2_exp01_pretrain_loss.png")
device = "cpu"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


assert os.path.exists(MINIMIND), "run scripts/prepare_part2_data.sh first"

# ============================================================
header("sec 1: MiniMind pretraining data (JSONL, one {'text': ...} per line)")
with open(MINIMIND, encoding="utf-8") as f:
    lines = f.readlines()
rows = [json.loads(l) for l in lines]
assert all(list(r.keys()) == ["text"] for r in rows)
n_chars = [len(r["text"]) for r in rows]
print(f"subset: {len(rows):,} lines, {sum(map(len, lines)) / 1e6:.1f} MB, chars per text median {sorted(n_chars)[len(n_chars) // 2]},"
      f" max {max(n_chars)}")
print("first text:", rows[0]["text"][:80].replace("\n", " "), "...")
tiny = [json.loads(l) for l in open(TINY, encoding="utf-8")]
print(f"lesson's tiny dataset: {len(tiny)} lines, e.g. {tiny[0]}")
assert len(tiny) == 5

# ============================================================
header("sec 2: tokenizer")
tokenizer = AutoTokenizer.from_pretrained(TOK_DIR)
vocab_size = len(tokenizer)
print("vocab_size:", vocab_size, " BOS/EOS/PAD:", tokenizer.bos_token, tokenizer.bos_token_id, "/",
      tokenizer.eos_token, tokenizer.eos_token_id, "/", tokenizer.pad_token, tokenizer.pad_token_id)
assert vocab_size == 6400 and (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) == (1, 2, 0)
for s in ("The Transformer is powerful.", "中国的首都是北京。"):
    ids = tokenizer.encode(s, add_special_tokens=False)
    print(f"  {s!r} -> {len(ids)} tokens {[tokenizer.decode([i]) for i in ids]}")
assert len(tokenizer.encode("Transformer", add_special_tokens=False)) > 1
print("'Transformer' is several tokens: the model predicts the next TOKEN, not always a whole word")
small = ModernGPT(vocab_size=100, d_model=8, d_ff=32, n_heads=2, n_kv_heads=1, n_layers=1, max_seq_len=16)
try:
    small(torch.tensor([tokenizer.encode("中国的首都是北京。", add_special_tokens=False)]))
    raise SystemExit("expected an index error")
except IndexError as e:
    print("vocab_size=100 with this tokenizer fails:", str(e)[:50])

# ============================================================
header("sec 3: the lesson's PretrainDataset")


class ToyTok:
    bos_token_id, eos_token_id, pad_token_id = 1, 2, 0

    def encode(self, text, add_special_tokens=False):
        return [10, 20, 30, 40]


toy = PretrainDataset(TINY, ToyTok(), max_length=8)
x, y = toy[0]
print("tokens [10,20,30,40] -> + BOS/EOS -> pad to 8 = [1,10,20,30,40,2,0,0]")
print("  input_ids:", x.tolist())
print("  labels:   ", y.tolist())
assert x.tolist() == [1, 10, 20, 30, 40, 2, 0] and y.tolist() == [10, 20, 30, 40, 2, -100, -100]
print("note: the lesson's illustration shows target [10,20,30,40,2,0,-100]; its own code masks every PAD,"
      " giving [...,2,-100,-100]")
long_ds = PretrainDataset(MINIMIND, tokenizer, max_length=16)
xl, yl = long_ds[0]
print(f"a long text with max_length 16: input {list(xl.shape)}, last label {yl[-1].item()} (= EOS after truncation)")
assert xl.shape == (15,) and yl[-1].item() == tokenizer.eos_token_id and xl[0].item() == tokenizer.bos_token_id
print("truncated texts still end with EOS, so the model also learns to stop mid-sentence (MiniMind does the same)")

ds = PretrainDataset(MINIMIND, tokenizer, max_length=128)
mm_tokens = None
torch.manual_seed(0)
m_eq = ModernGPT(vocab_size, 64, 128, 4, 2, 1, 128).eval()
xa, ya = ds[3]
sample = ds.samples[3]["text"]
t_mm = tokenizer(sample, add_special_tokens=False, max_length=126, truncation=True).input_ids
t_mm = [1] + t_mm + [2]
t_mm = torch.tensor(t_mm + [0] * (128 - len(t_mm)))
lab_mm = t_mm.clone(); lab_mm[t_mm == 0] = -100
with torch.no_grad():
    ours = F.cross_entropy(m_eq(xa[None]).reshape(-1, vocab_size), ya, ignore_index=-100)
    lg = m_eq(t_mm[None])
    theirs = F.cross_entropy(lg[0, :-1], lab_mm[1:], ignore_index=-100)   # MiniMind shifts inside the loss
print(f"same sample, our shifted dataset vs MiniMind's (labels = input_ids, shift in the loss): loss {ours:.6f} vs {theirs:.6f}")
assert torch.allclose(ours, theirs, atol=1e-5)

# ============================================================
header("sec 4: DataLoader shapes")
torch.manual_seed(0)
dataset = PretrainDataset(TINY, tokenizer, max_length=8)
loader = DataLoader(dataset, batch_size=2, shuffle=True)
input_ids, labels = next(iter(loader))
print("input_ids:", list(input_ids.shape), " labels:", list(labels.shape))
assert list(input_ids.shape) == [2, 7] and list(labels.shape) == [2, 7]
model = ModernGPT(vocab_size=vocab_size, d_model=256, d_ff=768, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=128)
logits = model(input_ids)
print("logits:", list(logits.shape))
assert list(logits.shape) == [2, 7, 6400]

# ============================================================
header("sec 5: cross entropy with ignore_index = -100")
ds8 = PretrainDataset(MINIMIND, tokenizer, max_length=128)
xb = torch.stack([ds8[i][0] for i in range(2)]); yb = torch.stack([ds8[i][1] for i in range(2)])
with torch.no_grad():
    lg = model(xb)
loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100)
valid = yb != -100
manual = -torch.log_softmax(lg, -1)[valid].gather(-1, yb[valid][:, None]).mean()
print(f"flattened logits {list(lg.reshape(-1, lg.size(-1)).shape)}, labels {list(yb.reshape(-1).shape)};"
      f" valid targets {valid.sum().item()} of {valid.numel()}")
print(f"loss {loss:.4f} == mean over valid targets only {manual:.4f}")
assert torch.allclose(loss, manual, atol=1e-4)
double = F.cross_entropy(lg[:, :-1].reshape(-1, lg.size(-1)), yb[:, 1:].reshape(-1), ignore_index=-100)
print(f"shifting a second time trains position t to predict token t+2: different target set, loss {double:.4f}")
assert not torch.allclose(double, loss)

# ============================================================
header("sec 6a: the lesson's training loop on the 5-line tiny dataset (10 epochs)")
torch.manual_seed(0)
model = ModernGPT(vocab_size=vocab_size, d_model=256, d_ff=768, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=128)
dataset = PretrainDataset(TINY, tokenizer, max_length=128)
loader = DataLoader(dataset, batch_size=2, shuffle=True)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
model.train()
tiny_hist = []
for epoch in range(10):
    total_loss = 0
    for input_ids, labels in loader:
        logits = model(input_ids.to(device))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.to(device).reshape(-1), ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    tiny_hist.append(total_loss / len(loader))
    print(f"Epoch {epoch + 1}, Loss: {total_loss / len(loader):.4f}")
assert tiny_hist[-1] < tiny_hist[0] / 3
print("5 sentences are memorised quickly: this checks the pipeline, it does not teach language")

# ============================================================
header("sec 6b: pretraining on 30k MiniMind samples")
os.makedirs(OUT_DIR, exist_ok=True)
train_path, val_path = os.path.join(OUT_DIR, "pretrain_train30k.jsonl"), os.path.join(OUT_DIR, "pretrain_val1k.jsonl")
with open(train_path, "w", encoding="utf-8") as f:
    f.writelines(lines[:30000])
with open(val_path, "w", encoding="utf-8") as f:
    f.writelines(lines[30000:31000])
MAXLEN, BS, STEPS, LR = 128, 32, 3000, 3e-4
train_ds = PretrainDataset(train_path, tokenizer, max_length=MAXLEN)
val_ds = PretrainDataset(val_path, tokenizer, max_length=MAXLEN)
val_x = torch.stack([val_ds[i][0] for i in range(len(val_ds))])
val_y = torch.stack([val_ds[i][1] for i in range(len(val_ds))])
print(f"train {len(train_ds):,} samples, held-out {len(val_ds):,}; max_length {MAXLEN}, batch {BS}, {STEPS} steps, AdamW lr {LR}")
print(f"valid target tokens: {(val_y != -100).float().mean() * 100:.1f}% of positions (the rest are PAD)")


@torch.no_grad()
def val_loss(m):
    m.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val_x), 100):
        lg = m(val_x[i:i + 100])
        tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)), val_y[i:i + 100].reshape(-1), ignore_index=-100,
                               reduction="sum").item()
        n += (val_y[i:i + 100] != -100).sum().item()
    m.train()
    return tot / n


def pretrain(init_std=None, steps=STEPS, log_every=250, seed=0):
    torch.manual_seed(seed)
    m = ModernGPT(vocab_size=vocab_size, d_model=256, d_ff=768, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=MAXLEN)
    if init_std is not None:                                  # MiniMind / GPT-2 style init
        for mod in m.modules():
            if isinstance(mod, (torch.nn.Linear, torch.nn.Embedding)):
                torch.nn.init.normal_(mod.weight, std=init_std)
    opt = torch.optim.AdamW(m.parameters(), lr=LR)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_ds, batch_size=BS, shuffle=True, generator=g, drop_last=True)
    it, hist, vals = iter(loader), [], [(0, val_loss(m))]
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader); xb, yb = next(it)
        lg = m(xb)
        loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), yb.reshape(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward(); opt.step()
        hist.append(loss.item())
        if step % log_every == 0 or step == steps:
            vals.append((step, val_loss(m)))
            print(f"  step {step:5d}  train loss {sum(hist[-50:]) / len(hist[-50:]):.3f}  held-out loss {vals[-1][1]:.3f}"
                  f"  ({time.perf_counter() - t0:.0f} s)", flush=True)
    return m, hist, vals


n_params = sum(p.numel() for p in model.parameters())
print(f"model: d_model 256, d_ff 768, Hq 8, Hkv 2, 4 layers, tied embedding -> {n_params / 1e6:.2f} M parameters")
print("run A: the lesson's model as written (nn.Embedding default init N(0,1), tied to the LM head)")
model_a, hist_a, vals_a = pretrain(None)
print("run B: same, but weights initialised N(0, 0.02) as in MiniMind / GPT-2")
model_b, hist_b, vals_b = pretrain(0.02)
print(f"initial held-out loss: A {vals_a[0][1]:.2f}, B {vals_b[0][1]:.2f}  (uniform guess ln 6400 = {math.log(6400):.2f})")
print(f"final held-out loss:   A {vals_a[-1][1]:.3f} (ppl {math.exp(vals_a[-1][1]):.1f}),"
      f" B {vals_b[-1][1]:.3f} (ppl {math.exp(vals_b[-1][1]):.1f})")
assert vals_a[0][1] > math.log(6400) + 5 and abs(vals_b[0][1] - math.log(6400)) < 0.5
assert vals_a[-1][1] < vals_a[0][1] / 4 and vals_b[-1][1] < 5.0 and vals_b[-1][1] < vals_a[-1][1]
model = model_b
torch.save({"model": model.state_dict(), "config": dict(vocab_size=vocab_size, d_model=256, d_ff=768, n_heads=8,
            n_kv_heads=2, n_layers=4, max_seq_len=MAXLEN), "val_loss": vals_b[-1][1]},
           os.path.join(OUT_DIR, "part2_exp01_modern_gpt.pt"))
print("saved outputs/part2_exp01_modern_gpt.pt (git-ignored) for the next phases")

import json
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs/figures/part2_exp01_pretrain_hist.json"), "w") as f_:
    json.dump({"a": [hist_a, vals_a], "b": [hist_b, vals_b], "steps": STEPS}, f_)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def smooth(v, k=50):
    out, acc = [], 0.0
    for i, a in enumerate(v):
        acc += a
        if i >= k:
            acc -= v[i - k]
        out.append(acc / min(i + 1, k))
    return out


fig, ax = plt.subplots(figsize=(9, 4.5))
for hist, vals, c, name in ((hist_a, vals_a, "C3", "A: embedding init N(0,1), tied"),
                            (hist_b, vals_b, "C0", "B: init N(0, 0.02)")):
    ax.plot(range(1, len(hist) + 1), smooth(hist), color=c, lw=1.4, label=f"{name}, train (50-step mean)")
    ax.plot([s for s, _ in vals], [v for _, v in vals], "o--", color=c, ms=3, lw=1, label=f"{name}, held-out")
ax.axhline(math.log(6400), color="grey", ls=":", lw=1)
ax.text(STEPS, math.log(6400) + 0.3, "ln 6400 = 8.76 (uniform guess)", ha="right", color="grey", fontsize=8)
ax.set_yscale("log"); ax.set_xlabel("step (batch 32 x 127 tokens)"); ax.set_ylabel("cross-entropy loss (log)")
ax.set_title("ModernGPT 4.7M params, pretraining on 30k MiniMind samples (CPU)")
ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
fig.tight_layout(); os.makedirs(os.path.dirname(FIG), exist_ok=True); fig.savefig(FIG, dpi=130)
print("saved docs/figures/part2_exp01_pretrain_loss.png")

# ============================================================
header("sec 7: predict the next token")
model.eval()


@torch.no_grad()
def next_token_topk(prompt, k=5, bos=True):
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if bos:
        tokens = [tokenizer.bos_token_id] + tokens
    input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
    logits = model(input_ids)
    next_token_logits = logits[:, -1, :]
    p = torch.softmax(next_token_logits, -1)[0]
    top = torch.topk(p, k)
    return [(tokenizer.decode([i]), round(v, 3)) for v, i in zip(top.values.tolist(), top.indices.tolist())]


@torch.no_grad()
def greedy(prompt, n=24):
    ids = torch.tensor([[tokenizer.bos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)])
    logits, past = model(ids, use_cache=True)
    out = []
    for _ in range(n):
        nt = logits[:, -1].argmax(-1, keepdim=True)
        if nt.item() == tokenizer.eos_token_id:
            break
        out.append(nt.item())
        logits, past = model(nt, past_key_values=past, use_cache=True)
    return tokenizer.decode(out)


prompts = ["中国的首都是", "人工智能是", "今天天气很好，我们一起去", "床前明月光，", "The Transformer"]
for pr in prompts:
    print(f"  {pr!r}")
    print(f"     next-token top-5: {next_token_topk(pr)}")
    print(f"     greedy 24 tokens: {greedy(pr)!r}")
nt = next_token_topk("中国的首都是", k=1)[0][0]
next_id = tokenizer.encode("中国的首都是", add_special_tokens=False)
with torch.no_grad():
    pa = torch.softmax(model(torch.tensor([[1] + next_id]))[0, -1], -1)
    pb = torch.softmax(model(torch.tensor([next_id]))[0, -1], -1)
tv = 0.5 * (pa - pb).abs().sum().item()
print(f"\nwith vs without a leading BOS, next-token distribution for '中国的首都是' differs by total variation {tv:.2f}:")
print("every training sample starts with BOS, so prepend BOS at inference too (the lesson's snippet omits it)")
assert tv > 0.01
held_tok = val_ds[0][0]
with torch.no_grad():
    lg = model(held_tok[None])
acc = (lg[0].argmax(-1) == val_ds[0][1]).float()[val_ds[0][1] != -100].mean()
print(f"held-out sample 0: next-token accuracy {acc * 100:.1f}% over its positions")

# ============================================================
header("checklist")
print("1 tiny JSONL created (dataset/pretrain_tiny.jsonl)      2 PretrainDataset with BOS/EOS/PAD/shift/-100")
print("3 shapes [2,7] -> [2,7,6400]                            4 10-epoch tiny run + 3000-step MiniMind run")
print("5 next-token prediction with logits[:, -1, :]")

print("\nPART2 EXP01 PASS: MiniMind data -> PretrainDataset -> ModernGPT pretraining -> next-token prediction verified")
