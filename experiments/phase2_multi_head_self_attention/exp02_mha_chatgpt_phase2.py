"""Phase 2 (Multi-Head Self-Attention, MHA) / Experiment 02: MHA exactly as in the ChatGPT Phase 2 lesson.

Source: docs/english/phase02_multi_head_self_attention.md (Chinese: docs/chinese/phase02_multi_head_self_attention.md) (sections 4-11). Every worked number and every
experiment in the lesson is reproduced and asserted here:

    sec 4    S = Q K^T for the 4-token, 2-dim example
    sec 6    softmax([2, 1, 0]) ~ [0.665, 0.245, 0.090]
    sec 7    P V = 0.7[10,0] + 0.2[0,10] + 0.1[10,10] = [8, 3]
    sec 8    softmax([2, -inf, -inf]) = [1, 0, 0]; triu(diagonal=1) mask printout
    sec 9.2  shape table for B=2, T=4, d_model=8, n_heads=2
    sec 9.3  MultiHeadAttention class (QK^T, scale, mask, softmax, PV; no SDPA)
    sec 9.4  run test with seed 42
    sec 11   experiment A (n_heads 1/2/4/8), B (attention weights), C (row sums)

Extra check: the hand-written MHA must equal F.scaled_dot_product_attention.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_printoptions(precision=4, sci_mode=False)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)


# ============================================================
# sec 9.3  MultiHeadAttention (lesson code; the only change is the optional
#          return_weights flag that the lesson asks for in experiment B)
# ============================================================
class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        # Q, K, V projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, return_weights=False, trace=None):
        B, T, C = x.shape
        # 1. Q, K, V Projection
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        if trace is not None:
            trace += [("Q Projection", q.shape), ("K Projection", k.shape), ("V Projection", v.shape)]
        # 2. Split Heads  [B, T, C] -> [B, H, T, D]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        if trace is not None:
            trace.append(("Split Heads", q.shape))
        # 3. QK^T
        scores = q @ k.transpose(-2, -1)
        if trace is not None:
            trace.append(("QK^T", scores.shape))
        # 4. Scaling
        scores = scores / math.sqrt(self.head_dim)
        # 5. Causal Mask
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))
        # 6. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        if trace is not None:
            trace.append(("Softmax", attn_weights.shape))
        # 7. Attention @ V
        out = attn_weights @ v
        if trace is not None:
            trace.append(("Attention x V", out.shape))
        # 8. Merge Heads
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, C)
        if trace is not None:
            trace.append(("Merge Heads", out.shape))
        # 9. Output Projection
        out = self.out_proj(out)
        if trace is not None:
            trace.append(("Output Projection", out.shape))
        return (out, attn_weights) if return_weights else out


# ============================================================
header("sec 4: Attention score S = Q K^T (4 tokens, 2-dim)")
Q = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., 0.]])
K = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 1.]])
S = Q @ K.T
S_lesson = torch.tensor([[1., 0., 1., 0.],
                         [0., 1., 1., 1.],
                         [1., 1., 2., 1.],
                         [1., 0., 1., 0.]])
print("S =\n", S)
assert torch.equal(S, S_lesson)
assert S[0, 2] == 1 and S[2, 2] == 2          # S_{1,3} = 1, S_{3,3} = 2 (1-based in the lesson)
print("matches the lesson; S_{1,3} = [1,0].[1,1] = 1, S_{3,3} = [1,1].[1,1] = 2")

# ============================================================
header("sec 5: why divide by sqrt(d_k)")
torch.manual_seed(0)
for d_k in (4, 16, 64, 256):
    a, b = torch.randn(200000, d_k), torch.randn(200000, d_k)
    dots = (a * b).sum(-1)
    print(f"d_k={d_k:<4d} Var(q.k)={dots.var():7.2f}   Var(q.k/sqrt(d_k))={(dots / math.sqrt(d_k)).var():.3f}")
    assert abs(dots.var() / d_k - 1) < 0.03 and abs((dots / math.sqrt(d_k)).var() - 1) < 0.03
p_big = torch.softmax(torch.tensor([10., 20., 30., 40.]), -1)
print("softmax([10,20,30,40]) =", p_big, " <- nearly one-hot, tiny gradients")
assert p_big[-1] > 0.9999
print("d_k = 64 -> sqrt(d_k) =", math.sqrt(64))
assert math.sqrt(64) == 8

# ============================================================
header("sec 6: softmax turns a score row into weights")
p = torch.softmax(torch.tensor([2., 1., 0.]), -1)
print("softmax([2,1,0]) =", p)
assert torch.allclose(p, torch.tensor([0.665, 0.245, 0.090]), atol=5e-4)
S3 = torch.tensor([[2., 1., 0.], [1., 3., 2.], [0., 1., 2.]])
P3 = torch.softmax(S3, -1)
print("row sums of softmax(S) =", P3.sum(-1))
assert torch.allclose(P3.sum(-1), torch.ones(3))

# ============================================================
header("sec 7: output = P V")
P7 = torch.tensor([0.7, 0.2, 0.1])
V7 = torch.tensor([[10., 0.], [0., 10.], [10., 10.]])
O7 = P7 @ V7
print("0.7[10,0] + 0.2[0,10] + 0.1[10,10] =", O7)
assert torch.allclose(O7, torch.tensor([8., 3.]))

# ============================================================
header("sec 8: causal mask")
ninf = float("-inf")
p8 = torch.softmax(torch.tensor([2., ninf, ninf]), -1)
print("softmax([2,-inf,-inf]) =", p8, "   exp(-inf) =", math.exp(ninf))
assert torch.equal(p8, torch.tensor([1., 0., 0.]))
T = 4
mask = torch.triu(torch.ones(T, T), diagonal=1).bool()
print(mask)
assert torch.equal(mask, torch.tensor([[False, True, True, True],
                                       [False, False, True, True],
                                       [False, False, False, True],
                                       [False, False, False, False]]))
print("True = blocked, False = allowed")

# ============================================================
header("sec 9.2 + 9.4: run test (seed 42) and shape table")
torch.manual_seed(42)
B, T, d_model, n_heads = 2, 4, 8, 2
x = torch.randn(B, T, d_model)
attention = MultiHeadAttention(d_model, n_heads)
trace = [("Input X", x.shape)]
output = attention(x, trace=trace)
print("Input:", x.shape)
print("Output:", output.shape)
lesson_table = {"Input X": [2, 4, 8], "Q Projection": [2, 4, 8], "K Projection": [2, 4, 8],
                "V Projection": [2, 4, 8], "Split Heads": [2, 2, 4, 4], "QK^T": [2, 2, 4, 4],
                "Softmax": [2, 2, 4, 4], "Attention x V": [2, 2, 4, 4], "Merge Heads": [2, 4, 8],
                "Output Projection": [2, 4, 8]}
print()
for name, shape in trace:
    print(f"{name:<18s} {str(list(shape)):<14s} lesson {lesson_table[name]}")
    assert list(shape) == lesson_table[name], name
assert len(trace) == len(lesson_table)
assert output.shape == x.shape and not torch.allclose(output, x)
print("input and output shapes are equal, values differ (tokens mixed)")

# ============================================================
header("sec 11 experiment A: change n_heads, d_model = 8")
for h in (1, 2, 4, 8):
    m = MultiHeadAttention(8, h)
    o, w = m(x, return_weights=True)
    print(f"n_heads={h}  d_k={m.head_dim}  weights {list(w.shape)}  output {list(o.shape)}")
    assert m.head_dim == 8 // h and list(o.shape) == [2, 4, 8] and list(w.shape) == [2, h, 4, 4]
print("d_k = d_model / n_heads; output is always [2, 4, 8]")

# ============================================================
header("sec 11 experiment B: attention weights")
out, weights = attention(x, return_weights=True)
print(weights.shape)
print(weights[0, 0])
assert list(weights.shape) == [2, 2, 4, 4]
assert torch.equal(weights[0, 0, 0], torch.tensor([1., 0., 0., 0.]))        # token 1 sees itself
assert (weights[0, 0, 1, :2] > 0).all() and (weights[0, 0, 1, 2:] == 0).all()  # token 2 sees 2
upper = torch.triu(torch.ones(4, 4, dtype=torch.bool), diagonal=1)
assert (weights[..., upper] == 0).all()
print("lower-triangular: row 1 = [1,0,0,0], row 2 = [p,p,0,0], upper triangle all 0")

# ============================================================
header("sec 11 experiment C: each row sums to 1")
print(weights.sum(dim=-1))
assert torch.allclose(weights.sum(-1), torch.ones(2, 2, 4), atol=1e-6)

# ============================================================
header("extra: hand-written MHA == F.scaled_dot_product_attention")
B2, T2, H2 = 2, 4, 2
qkv = [p.view(B2, T2, H2, 4).transpose(1, 2)
       for p in (attention.q_proj(x), attention.k_proj(x), attention.v_proj(x))]
ref = F.scaled_dot_product_attention(*qkv, is_causal=True)
ref = attention.out_proj(ref.transpose(1, 2).contiguous().view(B2, T2, 8))
diff = (ref - output).abs().max().item()
print(f"max |hand-written - SDPA| = {diff:.2e}")
assert diff < 1e-6

print("\nEXP02 PASS: every worked example, the 9.4 test and experiments A/B/C of ChatGPT Phase 2 verified")
