"""Phase 5 (Training) / Experiment 05: next-token prediction training as in the Phase 5 lesson.

Source: docs/english/phase05_minigpt_training.md (Chinese: docs/chinese/phase05_minigpt_training.md). Every section is checked:

    sec 1/2  P(x_1..x_T) = prod P(x_t | x_<t); input / target shift; get_batch shapes
    sec 3    logits [B,T,V] vs targets [B,T]
    sec 4    cross entropy by hand: softmax([2,1,0.1]) ~ [0.659,0.242,0.099], -log(0.659) ~ 0.417;
             nn.CrossEntropyLoss == LogSoftmax + NLL; reshape to [B*T, V]; do not softmax first
    sec 5    loss.backward reaches every parameter; SGD rule; AdamW one step; why zero_grad
    sec 6    embedding backward accumulates gradients of repeated tokens
    sec 7    the lesson's toy dataset and 300-step training loop: loss goes down
    sec 8    after training, [10,20,30,40] -> 50 (argmax of the last position)
    sec 9    XPU-safe get_batch (data stays on CPU, batch moved to device)
    sec 10   the three exercises
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=4, sci_mode=False)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)


# ============================================================
# Phase 2-4 modules (identical to exp04)
# ============================================================
class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        attn = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        return self.out_proj((attn @ v).transpose(1, 2).contiguous().view(B, T, C))


class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.fc2(self.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class MiniGPT(nn.Module):

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids):
        B, T = input_ids.shape
        assert T <= self.max_seq_len
        x = self.token_embedding(input_ids) + self.position_embedding(torch.arange(T, device=input_ids.device))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_ln(x))


cfg = dict(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16)


# ============================================================
# sec 2 / 7  lesson code: get_batch
# ============================================================
def get_batch(data, batch_size, block_size):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y


# sec 9  XPU-safe variant: data stays on CPU, only the batch is moved
def get_batch_device(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ============================================================
header("sec 1: chain rule of probability")
# a tiny "language" over 3 tokens: P(x1) * P(x2|x1) * P(x3|x1,x2) == P(x1,x2,x3)
torch.manual_seed(0)
joint = torch.rand(3, 3, 3); joint /= joint.sum()
seq = (2, 0, 1)
p1 = joint.sum((1, 2))[seq[0]]
p2 = joint[seq[0]].sum(1)[seq[1]] / joint[seq[0]].sum()
p3 = joint[seq[0], seq[1]][seq[2]] / joint[seq[0], seq[1]].sum()
print(f"P(x1)P(x2|x1)P(x3|x1,x2) = {(p1 * p2 * p3).item():.6f}   P(x1,x2,x3) = {joint[seq].item():.6f}")
assert torch.isclose(p1 * p2 * p3, joint[seq])
print("so maximising the joint = maximising every next-token conditional")

# ============================================================
header("sec 2: input / target shift")
tokens = torch.tensor([10, 20, 30, 40, 50])
input_ids, targets = tokens[:-1], tokens[1:]
print("input_ids:", input_ids.tolist(), "  targets:", targets.tolist())
assert input_ids.tolist() == [10, 20, 30, 40] and targets.tolist() == [20, 30, 40, 50]
for a, b in zip(input_ids.tolist(), targets.tolist()):
    print(f"  {a} -> {b}")
assert len(input_ids) == len(targets)

pattern = [10, 20, 30, 40, 50]
data = torch.tensor(pattern * 200, dtype=torch.long)
print("data:", data[:12].tolist(), "...  len", len(data))
torch.manual_seed(0)
x, y = get_batch(data, 2, 4)
print("x =", x.tolist(), "\ny =", y.tolist())
print("x.shape =", list(x.shape), "  y.shape =", list(y.shape))
assert list(x.shape) == [2, 4] and list(y.shape) == [2, 4]
assert torch.equal(x[:, 1:], y[:, :-1])
nxt = {10: 20, 20: 30, 30: 40, 40: 50, 50: 10}
assert all(nxt[a] == b for a, b in zip(x.flatten().tolist(), y.flatten().tolist()))
print("y is x shifted left by one, and every (x, y) pair follows 10->20->30->40->50->10")

# the start index range of the lesson's get_batch
starts = set()
for _ in range(2000):
    starts.update(torch.randint(len(data) - 4 - 1, (64,)).tolist())
print(f"start indices sampled: {min(starts)} .. {max(starts)}   (largest valid start = {len(data) - 4 - 1})")
assert max(starts) == len(data) - 4 - 2
print("note: randint's upper bound is exclusive, so the very last valid window is never used (harmless)")

# ============================================================
header("sec 3: logits vs targets")
torch.manual_seed(0)
model = MiniGPT(**cfg)
x, y = get_batch(data, 2, 4)
logits = model(x)
print("input_ids:", list(x.shape), "-> logits:", list(logits.shape), "   targets:", list(y.shape))
assert list(logits.shape) == [2, 4, 100]
print(f"logits[0,0,:] has 100 scores; targets[0,0] = {y[0, 0].item()} is the class that should score highest")

# ============================================================
header("sec 4: cross entropy")
z = torch.tensor([2.0, 1.0, 0.1])
p = torch.softmax(z, -1)
L = -torch.log(p[0])
print("softmax([2,1,0.1]) =", p, "  -log(p[0]) =", round(L.item(), 4))
assert torch.allclose(p, torch.tensor([0.659, 0.242, 0.099]), atol=1e-3) and abs(L.item() - 0.417) < 1e-3
assert torch.isclose(F.cross_entropy(z[None], torch.tensor([0])), L)
for pc in (0.99, 0.659, 0.1, 0.01):
    print(f"  p_correct = {pc:<5}  loss = {-math.log(pc):.3f}")
print("higher probability on the right token -> smaller loss")

loss_fn = nn.CrossEntropyLoss()
B, T, V = logits.shape
flat = loss_fn(logits.view(B * T, V), y.view(B * T))
manual = -(torch.log_softmax(logits, -1).gather(-1, y.unsqueeze(-1))).mean()
nll = F.nll_loss(torch.log_softmax(logits.view(B * T, V), -1), y.view(B * T))
print(f"CrossEntropyLoss on [B*T,V]={list(logits.view(B * T, V).shape)}: {flat.item():.4f}")
print(f"manual -mean(log softmax[target]):          {manual.item():.4f}")
print(f"LogSoftmax + NLLLoss:                       {nll.item():.4f}")
assert torch.allclose(flat, manual) and torch.allclose(flat, nll)
alt = loss_fn(logits.transpose(1, 2), y)                     # class dim second: [B, V, T]
print(f"alternative without flattening, logits as [B,V,T]: {alt.item():.4f}  (same)")
assert torch.allclose(flat, alt)
try:
    loss_fn(logits, y)
    raise SystemExit("expected a shape error for [B,T,V] logits")
except (RuntimeError, ValueError) as e:
    print("passing [B,T,V] directly fails:", str(e).split("\n")[0][:70])
print(f"untrained loss {flat.item():.3f} ~ ln(V) = ln(100) = {math.log(100):.3f} (uniform guess)")
assert abs(flat.item() - math.log(100)) < 0.5

double = loss_fn(torch.softmax(z, -1)[None], torch.tensor([0]))
print(f"pitfall: softmax before CrossEntropyLoss gives {double.item():.3f} instead of {L.item():.3f}"
      " (softmax applied twice)")
assert double > L

# ============================================================
header("sec 5: backward, SGD rule, AdamW, zero_grad")
model.zero_grad()
flat = loss_fn(model(x).view(B * T, V), y.view(B * T))
flat.backward()
no_grad = [n for n, prm in model.named_parameters() if prm.grad is None or prm.grad.abs().sum() == 0]
n_params = sum(1 for _ in model.parameters())
print(f"parameters with a non-zero gradient: {n_params - len(no_grad)} / {n_params}")
print("  zero-gradient tensors:", no_grad if no_grad else "none")
# position rows 4..15 are unused at T=4 and vocab rows not in the batch get no grad, but each tensor has some
assert not no_grad
print("gradient flows Loss -> LM head -> final LN -> block 2 -> block 1 -> embeddings")
pos_g = model.position_embedding.weight.grad
assert pos_g[:4].abs().sum() > 0 and pos_g[4:].abs().sum() == 0
print("position rows 0..3 get gradient, rows 4..15 (unused at T=4) get none")

eta = 0.1
w = model.lm_head.weight
w_before, g = w.detach().clone(), w.grad.clone()
torch.optim.SGD([w], lr=eta).step()
assert torch.allclose(w.detach(), w_before - eta * g)
print("SGD: theta_new == theta_old - eta * dL/dtheta                         OK")

# AdamW first step by hand: m = (1-b1) g, v = (1-b2) g^2, bias-corrected -> step = lr * g/|g|
torch.manual_seed(0)
pw = nn.Parameter(torch.randn(5))
pw.grad = torch.randn(5)
w0, g0 = pw.detach().clone(), pw.grad.clone()
lr, wd, b1, b2, eps = 1e-3, 0.01, 0.9, 0.999, 1e-8
torch.optim.AdamW([pw], lr=lr, weight_decay=wd, betas=(b1, b2), eps=eps).step()
m_hat = (1 - b1) * g0 / (1 - b1)
v_hat = (1 - b2) * g0 ** 2 / (1 - b2)
w_manual = w0 * (1 - lr * wd) - lr * m_hat / (v_hat.sqrt() + eps)
print("AdamW step 1 by hand vs torch:", torch.allclose(pw.detach(), w_manual, atol=1e-7))
assert torch.allclose(pw.detach(), w_manual, atol=1e-7)
print("  decoupled weight decay: w <- w (1 - lr*wd), applied separately from the Adam step")

lin = nn.Linear(4, 1)
xi = torch.randn(3, 4)
lin(xi).sum().backward(); g1 = lin.weight.grad.clone()
lin(xi).sum().backward(); g2 = lin.weight.grad.clone()
print(f"same backward twice without zero_grad: |grad| {g1.norm():.3f} -> {g2.norm():.3f} (doubled)")
assert torch.allclose(g2, 2 * g1)
lin.zero_grad()
print("after zero_grad:", lin.weight.grad if lin.weight.grad is None else lin.weight.grad.abs().sum().item())
assert lin.weight.grad is None or lin.weight.grad.abs().sum() == 0
print("PyTorch accumulates .grad, so it must be cleared every step")

# ============================================================
header("sec 6: embedding backward accumulates repeated tokens")
emb = nn.Embedding(10, 3)
ids = torch.tensor([[1, 2, 1, 1]])
emb(ids).sum().backward()
print("ids", ids.tolist(), "-> grad rows 1, 2, 3:", emb.weight.grad[1].tolist(), emb.weight.grad[2].tolist(),
      emb.weight.grad[3].tolist())
assert torch.equal(emb.weight.grad[1], torch.full((3,), 3.)) and torch.equal(emb.weight.grad[2], torch.ones(3))
assert emb.weight.grad[3].abs().sum() == 0
print("token 1 appears 3 times -> its row receives the sum of 3 gradients; unused rows get 0")

# ============================================================
header("sec 7: the lesson's training loop (300 steps, AdamW lr 1e-3)")
device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
print("device:", device)


def train(seed, num_steps=300, log=True):
    torch.manual_seed(seed)
    model = MiniGPT(**cfg).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch_size, block_size = 8, 4
    history = []
    model.train()
    for step in range(num_steps):
        input_ids, targets = get_batch_device(data, batch_size, block_size, device)
        optimizer.zero_grad()
        logits = model(input_ids)
        B, T, V = logits.shape
        loss = loss_fn(logits.reshape(B * T, V), targets.reshape(B * T))
        loss.backward()
        optimizer.step()
        history.append(loss.item())
        if log and step % 50 == 0:
            print(f"Step {step}: Loss = {loss.item():.4f}")
    if log:
        print(f"Step {num_steps - 1}: Loss = {history[-1]:.4f}")
    return model, history


model, hist = train(0)
first, last = sum(hist[:10]) / 10, sum(hist[-10:]) / 10
print(f"mean loss first 10 steps {first:.3f} -> last 10 steps {last:.3f}")
assert last < first - 1.0

# ============================================================
header("sec 8: after training, predict the next token")
model.eval()
with torch.no_grad():
    logits = model(torch.tensor([[10, 20, 30, 40]], device=device))
    next_token_logits = logits[:, -1, :]
    predicted_token = torch.argmax(next_token_logits, dim=-1)
    probs = torch.softmax(next_token_logits, -1)[0]
print("input [10,20,30,40] -> predicted", predicted_token.tolist(), f"  P(50) = {probs[50]:.3f}")
assert predicted_token.item() == 50
print("argmax per position for the whole input:", logits[0].argmax(-1).tolist(), "(expected [20,30,40,50])")
assert logits[0].argmax(-1).tolist() == [20, 30, 40, 50]
with torch.no_grad():
    rot = [model(torch.tensor([pattern[i:] + pattern[:i]][:1], device=device)[:, :4])[0, -1].argmax().item()
           for i in range(5)]
want = [pattern[(i + 4) % 5] for i in range(5)]
print("all 5 rotations of the cycle, predicted next token:", rot, " expected", want)
assert rot == want

ok, finals, seed_hists = 0, [], []
for s in range(5):
    m, h = train(s, log=False)
    m.eval()
    with torch.no_grad():
        ok += m(torch.tensor([[10, 20, 30, 40]], device=device))[0, -1].argmax().item() == 50
    finals.append(sum(h[-10:]) / 10)
    seed_hists.append(h)
print(f"5 training seeds: final loss {', '.join(f'{f:.2f}' for f in finals)};  [10,20,30,40] -> 50 in {ok}/5")
assert ok == 5 and max(finals) < 2.0

# longer training drives the loss toward 0 (the toy data is fully deterministic)
m, h = train(0, num_steps=2000, log=False)
long_hist = h
print(f"2000 steps: mean loss of the last 10 steps = {sum(h[-10:]) / 10:.4f}")
assert sum(h[-10:]) / 10 < 0.1
print("the toy cycle is learnable to ~0 loss; this is a periodic pattern, not natural language")

# ============================================================
header("sec 9: XPU-safe get_batch")
xb, yb = get_batch_device(data, 2, 4, device)
print("data stays on", data.device, "; batch moved to", xb.device, yb.device)
assert data.device.type == "cpu" and xb.device.type == device and torch.equal(xb[:, 1:], yb[:, :-1])

# ============================================================
header("sec 10: exercises")
print("Q1 B: the model uses the current and earlier tokens to predict the next one (sec 2 shift)")
print("Q2 A: CrossEntropyLoss treats each row as one sample and expects classes in dim 1;")
print("      [B*T, V] (or [B, V, T]) both work, [B, T, V] does not (sec 4)")
print("Q3 B: clear the gradients accumulated by the previous backward (sec 5: doubled without it)")

# ============================================================
header("figure: training loss curves -> docs/figures/exp05_training_loss.png")
import os

import json
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs/figures/exp05_training_hist.json"), "w") as f_:
    json.dump({"seeds": seed_hists, "long": long_hist}, f_)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def smooth(v, k=10):
    out, acc = [], 0.0
    for i, a in enumerate(v):
        acc += a
        if i >= k:
            acc -= v[i - k]
        out.append(acc / min(i + 1, k))
    return out


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
for i, hs in enumerate(seed_hists):
    ax1.plot(hs, color=f"C{i}", alpha=0.25, lw=0.8)
    ax1.plot(smooth(hs), color=f"C{i}", lw=1.6, label=f"seed {i}")
ax1.axhline(math.log(100), color="grey", ls="--", lw=1)
ax1.text(300, math.log(100) + 0.08, "ln(100) = 4.61 (uniform guess)", ha="right", color="grey", fontsize=9)
ax1.set_title("Baseline setting: 300 steps, AdamW lr 1e-3, batch 8, block 4")
ax1.set_xlabel("step"); ax1.set_ylabel("cross-entropy loss"); ax1.set_ylim(0, 5); ax1.grid(alpha=0.3)
ax1.legend(title="thin: per step, bold: 10-step mean", fontsize=8, title_fontsize=8)

ax2.plot(long_hist, color="C0", alpha=0.25, lw=0.8)
ax2.plot(smooth(long_hist, 20), color="C0", lw=1.6, label="seed 0, 20-step mean")
ax2.axvline(300, color="grey", ls=":", lw=1)
ax2.text(320, 2.0, "step 300\n(end of baseline run)", color="grey", fontsize=9)
ax2.set_yscale("log")
ax2.set_title("Longer run: 2000 steps (log scale)")
ax2.set_xlabel("step"); ax2.set_ylabel("cross-entropy loss (log)"); ax2.grid(alpha=0.3, which="both")
ax2.legend(fontsize=8)
fig.suptitle("MiniGPT next-token training on the toy cycle 10->20->30->40->50", fontsize=11)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "..", "docs", "figures", "exp05_training_loss.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=130)
print("saved", os.path.normpath(os.path.relpath(out, os.path.join(os.path.dirname(__file__), "..", ".."))))
assert os.path.getsize(out) > 10000

print("\nEXP05 PASS: shift, cross entropy, backward, AdamW, zero_grad, training loop and [10,20,30,40] -> 50 verified")
