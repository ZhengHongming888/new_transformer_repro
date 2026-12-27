"""Phase 2 / Experiment 02: Multi-Head Causal Self-Attention.

Part A  the CausalSelfAttention from the plan (uses F.scaled_dot_product_attention),
        checked against the plan's shape table:
            X [2,128,256] -> Q/K/V [2,8,128,32] -> attn out [2,8,128,32] -> merged [2,128,256]
Part B  the same module written from scratch (no SDPA), sharing weights with Part A:
            S = Q K^T / sqrt(d_k) + M,  P = softmax(S),  O = P V
        must match Part A numerically.
Part C  the six Phase-2 questions, each turned into an executable check:
            1 Q/K/V are three linear projections of the same X
            2 Q K^T is a matrix of dot products (token-to-token similarity)
            3 dividing by sqrt(d_k) keeps score variance ~1 (softmax not saturated)
            4 softmax turns each row of scores into probabilities
            5 the causal mask is lower-triangular: future tokens never leak
            6 multi-head = independent single heads on column slices, concatenated
Part D  a 4-token, single-head example small enough to compute by hand.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)


# ============================================================
# Part A: CausalSelfAttention exactly as in the plan (SDPA)
# ============================================================
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, trace=None):
        B, T, C = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if trace is not None:
            trace.update(Q=q.shape, K=k.shape, V=v.shape, attn=out.shape)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        if trace is not None:
            trace["merged"] = out.shape
        return self.out_proj(out)


# ============================================================
# Part B: the same attention from scratch (no SDPA)
# ============================================================
class ManualCausalSelfAttention(CausalSelfAttention):
    def forward(self, x, return_probs=False):
        B, T, C = x.shape
        H, D = self.n_heads, self.head_dim
        q = self.q_proj(x).view(B, T, H, D).transpose(1, 2)
        k = self.k_proj(x).view(B, T, H, D).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, D).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(D)                 # [B, H, T, T]
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~mask, float("-inf"))               # M: 0 or -inf
        probs = torch.softmax(scores, dim=-1)                           # [B, H, T, T]
        out = probs @ v                                                 # [B, H, T, D]

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.out_proj(out)
        return (out, probs) if return_probs else out


def header(s):
    print("\n" + "=" * 60 + f"\n{s}\n" + "=" * 60)


# ---------------- Part A ----------------
header("Part A: plan's CausalSelfAttention (SDPA) - shape table")
B, T, d_model, n_heads = 2, 128, 256, 8
x = torch.randn(B, T, d_model)
attn = CausalSelfAttention(d_model, n_heads)
trace = {}
y_sdpa = attn(x, trace)
rows = [("Input X", x.shape, (2, 128, 256)),
        ("Q", trace["Q"], (2, 8, 128, 32)),
        ("K", trace["K"], (2, 8, 128, 32)),
        ("V", trace["V"], (2, 8, 128, 32)),
        ("Attention Output", trace["attn"], (2, 8, 128, 32)),
        ("Merged Output", trace["merged"], (2, 128, 256)),
        ("After out_proj", y_sdpa.shape, (2, 128, 256))]
for name, got, want in rows:
    print(f"{name:<18s} {str(list(got)):<18s} expected {list(want)}")
    assert tuple(got) == want, name
n_params = sum(p.numel() for p in attn.parameters())
print(f"params: {n_params} = 4 x (256*256 + 256)")
assert n_params == 4 * (256 * 256 + 256)

# ---------------- Part B ----------------
header("Part B: from-scratch attention vs SDPA (shared weights)")
manual = ManualCausalSelfAttention(d_model, n_heads)
manual.load_state_dict(attn.state_dict())
y_manual, probs = manual(x, return_probs=True)
max_diff = (y_manual - y_sdpa).abs().max().item()
print(f"probs shape {list(probs.shape)}   max |manual - SDPA| = {max_diff:.2e}")
assert probs.shape == (B, n_heads, T, T)
assert torch.allclose(y_manual, y_sdpa, atol=1e-5), max_diff

# float64 for a tighter equality check
attn64, manual64 = attn.double(), manual.double()
d64 = (manual64(x.double()) - attn64(x.double())).abs().max().item()
print(f"float64 max diff = {d64:.2e}")
assert d64 < 1e-12
attn.float(); manual.float()

# ---------------- Part C ----------------
header("Part C: the six Phase-2 questions as checks")

# 1. Q, K, V are three different linear views of the same X
q_full = manual.q_proj(x); k_full = manual.k_proj(x); v_full = manual.v_proj(x)
assert torch.allclose(q_full, x @ manual.q_proj.weight.T + manual.q_proj.bias, atol=1e-5)
assert not torch.allclose(q_full, k_full)
print("1 Q/K/V: three nn.Linear(256,256) on the same X, different weights          OK")

# 2. QK^T entry (i, j) is the dot product of query i with key j
q = q_full.view(B, T, n_heads, 32).transpose(1, 2)
k = k_full.view(B, T, n_heads, 32).transpose(1, 2)
S = q @ k.transpose(-2, -1)
i, j = 5, 3
assert torch.allclose(S[0, 0, i, j], torch.dot(q[0, 0, i], k[0, 0, j]), atol=1e-5)
print(f"2 QK^T: S[i={i}, j={j}] == dot(q_{i}, k_{j}); S shape {list(S.shape)}               OK")

# 3. sqrt(d_k) scaling: dot of two unit-variance d-dim vectors has variance d
d_k = 32
a, b = torch.randn(100000, d_k), torch.randn(100000, d_k)
raw = (a * b).sum(-1)
scaled = raw / math.sqrt(d_k)
p_raw = torch.softmax(torch.randn(1000, 16) * raw.std(), -1).max(-1).values.mean()
p_scaled = torch.softmax(torch.randn(1000, 16) * scaled.std(), -1).max(-1).values.mean()
print(f"3 scale: var(q.k)={raw.var():.1f} (~d_k={d_k}), var(q.k/sqrt(d_k))={scaled.var():.2f} (~1)")
print(f"         mean max-prob over 16 keys: unscaled {p_raw:.3f} vs scaled {p_scaled:.3f}")
assert abs(raw.var() - d_k) < 1.0 and abs(scaled.var() - 1) < 0.05 and p_raw > p_scaled
print("         without scaling softmax is close to one-hot (saturated)             OK")

# 4. softmax rows are probability distributions
row_sums = probs.sum(-1)
assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5) and (probs >= 0).all()
print("4 softmax: every row of P is >= 0 and sums to 1                             OK")

# 5. causal mask: P is lower-triangular, and future tokens cannot affect the past
upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
assert (probs[..., upper] == 0).all()
x2 = x.clone()
x2[:, 64:] = torch.randn_like(x2[:, 64:])           # change tokens 64..127 only
y2 = manual(x2)
past_diff = (y2[:, :64] - y_manual[:, :64]).abs().max().item()
future_diff = (y2[:, 64:] - y_manual[:, 64:]).abs().max().item()
print(f"5 mask: P upper triangle all 0; change tokens 64..127 ->"
      f" out[:64] diff {past_diff:.1e}, out[64:] diff {future_diff:.2f}")
assert past_diff < 1e-6 and future_diff > 1e-2
print("         row 0 attends only to itself: P[0,0,0,0] =", probs[0, 0, 0, 0].item())
assert torch.allclose(probs[..., 0, 0], torch.ones(1))

# 6. multi-head == independent single heads on column slices, then concat
outs = []
for h in range(n_heads):
    sl = slice(h * 32, (h + 1) * 32)
    qh, kh, vh = q_full[..., sl], k_full[..., sl], v_full[..., sl]
    sh = qh @ kh.transpose(-2, -1) / math.sqrt(32)
    sh = sh.masked_fill(upper, float("-inf"))
    outs.append(torch.softmax(sh, -1) @ vh)          # [B, T, 32]
y_heads = manual.out_proj(torch.cat(outs, dim=-1))
assert torch.allclose(y_heads, y_manual, atol=1e-5)
print("6 multi-head: 8 single heads on 32-col slices + concat + out_proj == MHA     OK")

# ---------------- Part D ----------------
header("Part D: 4 tokens, 1 head, d_k = 2 - small enough to do by hand")
Q = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
K = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.]])
V = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [2., 2.]])
S4 = Q @ K.T / math.sqrt(2)
M4 = torch.triu(torch.full((4, 4), float("-inf")), diagonal=1)
P4 = torch.softmax(S4 + M4, -1)
O4 = P4 @ V
print("S = QK^T / sqrt(2):\n", S4)
print("M (causal mask):\n", M4)
print("P = softmax(S + M):\n", P4)
print("O = P V:\n", O4)

# hand derivation of row 1 (token 2 sees tokens 1 and 2):
#   s = [q1.k0, q1.k1] / sqrt(2) = [0, 1] / sqrt(2)
#   p = [1, e^{1/sqrt2}] / (1 + e^{1/sqrt2})
#   o = p0 * v0 + p1 * v1 = [p0, p1]
e = math.exp(1 / math.sqrt(2))
p_hand = torch.tensor([1 / (1 + e), e / (1 + e)])
print(f"hand row 1: p = [{p_hand[0]:.4f}, {p_hand[1]:.4f}], o = [{p_hand[0]:.4f}, {p_hand[1]:.4f}]")
assert torch.allclose(P4[1, :2], p_hand, atol=1e-6) and torch.allclose(O4[1], p_hand, atol=1e-6)
assert torch.allclose(P4[0], torch.tensor([1., 0, 0, 0])) and torch.allclose(O4[0], V[0])

ref = F.scaled_dot_product_attention(Q[None, None], K[None, None], V[None, None], is_causal=True)[0, 0]
assert torch.allclose(ref, O4, atol=1e-6)
print("hand-computed rows match, and SDPA on the same Q/K/V gives the same O")

print("\nEXP02 PASS: MHA shapes, from-scratch == SDPA, six Phase-2 checks, 4-token hand example")
