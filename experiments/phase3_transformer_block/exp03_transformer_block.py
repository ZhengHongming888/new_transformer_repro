"""Phase 3 (Transformer Block) / Experiment 03: Pre-LN Transformer Block as in the ChatGPT Phase 3 lesson.

Source: docs/english/phase03_transformer_block.md (Chinese: docs/chinese/phase03_transformer_block.md). Every worked number and claim is checked:

    sec 1    y = x + Attn(LN(x)) + FFN(LN(x + Attn(LN(x))))   (the boxed one-line form)
    sec 2.1  [1,2,3,4] + [0.1,0.2,-0.1,0.3] = [1.1,2.2,2.9,4.3]
    sec 2.2  dy/dx = I + dF/dx (autograd); deep stacks with / without residual
    sec 3    LayerNorm formula, hand example [1,2,3,4] -> [-1.342,-0.447,0.447,1.342],
             per-token normalisation, shape unchanged
    sec 4    Pre-LN vs Post-LN: identity path, gradient across depth
    sec 5    FFN 8 -> 32 -> 8 shapes, token independence, ReLU and GELU = x*Phi(x)
    sec 6    TransformerBlock (reusing the Phase 2 MultiHeadAttention), run test
    sec 7    execution order of one block
    sec 8    FLOPs: attention ~ 4TC^2 + 2T^2C, FFN ~ 8TC^2, measured with FlopCounterMode
    sec 9    the three knowledge-check questions
"""

import math

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

torch.set_printoptions(precision=4, sci_mode=False)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)


# ============================================================
# Phase 2 MultiHeadAttention (identical to exp02, reused as the lesson says)
# ============================================================
class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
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
        scores = scores.masked_fill(mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        out = (attn_weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)


# ============================================================
# sec 6.1  lesson code: FeedForward + TransformerBlock (Pre-LN)
# ============================================================
class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.fc1(x)
        x = self.gelu(x)
        x = self.fc2(x)
        return x


class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        # Attention
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
        # Feed Forward
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x):
        # 1. Pre-LN Attention + Residual
        x = x + self.attention(self.ln1(x))
        # 2. Pre-LN FFN + Residual
        x = x + self.ffn(self.ln2(x))
        return x


# sec 4.1  Post-LN variant, for comparison only (same sublayers)
class PostLNBlock(TransformerBlock):
    def forward(self, x):
        x = self.ln1(x + self.attention(x))
        x = self.ln2(x + self.ffn(x))
        return x


B, T, d_model, n_heads, d_ff = 2, 4, 8, 2, 32

# ============================================================
header("sec 1: the two Pre-LN equations and the one-line form")
torch.manual_seed(0)
block = TransformerBlock(d_model, n_heads, d_ff)
x = torch.randn(B, T, d_model)
y = block(x)
x1 = x + block.attention(block.ln1(x))
y_two_step = x1 + block.ffn(block.ln2(x1))
a = block.attention(block.ln1(x))
y_one_line = x + a + block.ffn(block.ln2(x + a))
print(f"max |block(x) - two-step| = {(y - y_two_step).abs().max():.1e}")
print(f"max |block(x) - one-line| = {(y - y_one_line).abs().max():.1e}")
assert torch.allclose(y, y_two_step, atol=1e-6) and torch.allclose(y, y_one_line, atol=1e-6)

# ============================================================
header("sec 2.1: residual example")
xr = torch.tensor([1., 2., 3., 4.])
Fx = torch.tensor([0.1, 0.2, -0.1, 0.3])
print("x + F(x) =", xr + Fx)
assert torch.allclose(xr + Fx, torch.tensor([1.1, 2.2, 2.9, 4.3]))

# ============================================================
header("sec 2.2: dy/dx = I + dF/dx")
torch.manual_seed(0)
f = nn.Sequential(nn.Linear(4, 4), nn.Tanh())
xv = torch.randn(4)
J_res = torch.autograd.functional.jacobian(lambda v: v + f(v), xv)
J_F = torch.autograd.functional.jacobian(f, xv)
print("dy/dx - dF/dx =\n", J_res - J_F)
assert torch.allclose(J_res - J_F, torch.eye(4), atol=1e-6)
print("with y = x + F(x) the Jacobian is exactly I + dF/dx")

# deep stack: 50 layers of Linear+Tanh, gradient of the output w.r.t. the input
torch.manual_seed(0)
depth = 50
layers = [nn.Sequential(nn.Linear(64, 64), nn.Tanh()) for _ in range(depth)]
for L in layers:
    nn.init.normal_(L[0].weight, std=0.5 / math.sqrt(64))       # a typical "small" init
    nn.init.zeros_(L[0].bias)


def input_grad(residual):
    v = torch.randn(16, 64, generator=torch.Generator().manual_seed(1)).requires_grad_()
    h = v
    for L in layers:
        h = h + L(h) if residual else L(h)
    h.sum().backward()
    return v.grad.norm().item()


g_plain, g_res = input_grad(False), input_grad(True)
print(f"{depth}-layer stack, |d out / d input|: plain y=F(x) {g_plain:.2e}   residual y=x+F(x) {g_res:.2e}")
assert g_plain < 1e-6 < 1 < g_res
print("without residual the gradient vanishes; with residual it survives")

# ============================================================
header("sec 3: LayerNorm")
x4 = torch.tensor([[1., 2., 3., 4.]])
mu = x4.mean(-1, keepdim=True)
var = ((x4 - mu) ** 2).mean(-1, keepdim=True)                    # biased variance, 1/C
x_hat = (x4 - mu) / torch.sqrt(var + 1e-5)
print(f"mu = {mu.item()}, sigma^2 = {var.item()}")
print("x_hat =", x_hat)
assert mu.item() == 2.5 and var.item() == 1.25
assert torch.allclose(x_hat, torch.tensor([[-1.342, -0.447, 0.447, 1.342]]), atol=1e-3)
ln = nn.LayerNorm(4)
print("nn.LayerNorm(4)(x) =", ln(x4).detach())
assert torch.allclose(ln(x4), x_hat, atol=1e-6)
assert torch.equal(ln.weight, torch.ones(4)) and torch.equal(ln.bias, torch.zeros(4))
print("gamma = 1, beta = 0 at init, so the output equals the normalised vector")

with torch.no_grad():
    ln.weight.copy_(torch.tensor([2., 2., 2., 2.])); ln.bias.copy_(torch.tensor([1., 0., 0., -1.]))
assert torch.allclose(ln(x4), 2 * x_hat + torch.tensor([1., 0., 0., -1.]), atol=1e-6)
print("learnable affine: y = gamma * x_hat + beta verified with gamma=2, beta=[1,0,0,-1]")

x10 = torch.tensor([[10., 20., 30., 40.]])
print("LN([10,20,30,40]) =", nn.LayerNorm(4)(x10).detach(), " <- same as LN([1,2,3,4]): scale removed")
assert torch.allclose(nn.LayerNorm(4)(x10), x_hat, atol=1e-4)

h = torch.randn(B, T, d_model) * 5 + 3
lnh = nn.LayerNorm(d_model)(h)
print("shape:", list(h.shape), "->", list(lnh.shape))
print("per-token mean (should be 0):", lnh.mean(-1).abs().max().item())
print("per-token var  (should be 1):", lnh.var(-1, unbiased=False).mean().item())
assert lnh.shape == h.shape
assert torch.allclose(lnh.mean(-1), torch.zeros(B, T), atol=1e-5)
assert torch.allclose(lnh.var(-1, unbiased=False), torch.ones(B, T), atol=1e-3)
assert not torch.allclose(lnh.mean(1), torch.zeros(B, d_model), atol=1e-2)
print("normalised over each token's 8 features, NOT across tokens")

# ============================================================
header("sec 4: Pre-LN vs Post-LN")
torch.manual_seed(0)
pre, post = TransformerBlock(d_model, n_heads, d_ff), PostLNBlock(d_model, n_heads, d_ff)
post.load_state_dict(pre.state_dict())
for m in (pre, post):                       # zero both sublayers: F(x) = 0
    for p in (m.attention.out_proj.weight, m.attention.out_proj.bias, m.ffn.fc2.weight, m.ffn.fc2.bias):
        nn.init.zeros_(p)
xz = torch.randn(B, T, d_model)
print("with both sublayers outputting 0:")
print(f"  Pre-LN  block(x) == x  ? {torch.allclose(pre(xz), xz)}   (residual stream untouched)")
print(f"  Post-LN block(x) == x  ? {torch.allclose(post(xz), xz)}  (output is LN(LN(x)))")
assert torch.allclose(pre(xz), xz) and not torch.allclose(post(xz), xz)

# gradient path: Jacobian of one block w.r.t. its input, for a single token (T = 1)
xt = torch.randn(1, 1, d_model)
J_pre = torch.autograd.functional.jacobian(lambda v: pre(v.view(1, 1, -1)).view(-1), xt.view(-1))
J_post = torch.autograd.functional.jacobian(lambda v: post(v.view(1, 1, -1)).view(-1), xt.view(-1))
print(f"  Pre-LN  Jacobian == I ? {torch.allclose(J_pre, torch.eye(d_model))}")
print(f"  Post-LN Jacobian rank = {torch.linalg.matrix_rank(J_post).item()} of {d_model}  (LayerNorm Jacobian, not I)")
assert torch.allclose(J_pre, torch.eye(d_model))
assert torch.linalg.matrix_rank(J_post).item() < d_model
print("Pre-LN keeps an identity term in dy/dx; in Post-LN every gradient must pass through LayerNorm")

# with trained-looking (non-zero) sublayers, Pre-LN still equals I + (sublayer Jacobian)
torch.manual_seed(1)
pre_r = TransformerBlock(d_model, n_heads, d_ff)
J = torch.autograd.functional.jacobian(lambda v: pre_r(v.view(1, 1, -1)).view(-1), xt.view(-1))
J_sub = torch.autograd.functional.jacobian(lambda v: (pre_r(v.view(1, 1, -1)) - v.view(1, 1, -1)).view(-1), xt.view(-1))
assert torch.allclose(J - J_sub, torch.eye(d_model), atol=1e-6)
print("random Pre-LN block: dy/dx - d(sublayers)/dx == I                     OK")
print("note: at initialisation, per-layer gradient norms in a 24-48 block stack differ only")
print("      modestly between Pre-LN and Post-LN; the training-stability gap the lesson")
print("      mentions shows up during training (learning rate / warm-up), not at init")

# ============================================================
header("sec 5: FFN")
torch.manual_seed(0)
ffn = FeedForward(d_model, d_ff)
xf = torch.randn(B, T, d_model)
s1 = ffn.fc1(xf); s2 = ffn.gelu(s1); s3 = ffn.fc2(s2)
for name, t, want in (("input", xf, [2, 4, 8]), ("fc1 Linear(8,32)", s1, [2, 4, 32]),
                      ("GELU", s2, [2, 4, 32]), ("fc2 Linear(32,8)", s3, [2, 4, 8])):
    print(f"{name:<18s} {list(t.shape)}")
    assert list(t.shape) == want
assert torch.equal(ffn(xf), s3)
print("d_ff = 4 x d_model = 32; FFN keeps the shape:", list(ffn(xf).shape))
n_ffn = sum(p.numel() for p in ffn.parameters())
print(f"FFN params {n_ffn} = 8*32+32 + 32*8+8")
assert n_ffn == 8 * 32 + 32 + 32 * 8 + 8

xf2 = xf.clone(); xf2[:, 2] += 10.0                   # change token 2 only
changed = (ffn(xf2) - ffn(xf)).abs().amax(-1)[0]
print("FFN output change per token after editing token 2:", changed.detach())
assert changed[2] > 0 and torch.all(changed[[0, 1, 3]] == 0)
print("FFN works on every token independently (no token mixing)")

z = torch.linspace(-3, 3, 7)
gelu_formula = z * 0.5 * (1 + torch.erf(z / math.sqrt(2)))     # x * Phi(x)
print("z        ", z)
print("ReLU     ", torch.relu(z))
print("GELU     ", nn.GELU()(z))
assert torch.equal(torch.relu(z), torch.clamp(z, min=0))
assert torch.allclose(nn.GELU()(z), gelu_formula, atol=1e-6)
print("GELU(x) = x * Phi(x) verified; smooth and slightly negative for x < 0, unlike ReLU")

# ============================================================
header("sec 6.2: run test")
torch.manual_seed(0)
x = torch.randn(B, T, d_model)
block = TransformerBlock(d_model, n_heads, d_ff)
y = block(x)
print("Input:", x.shape)
print("Output:", y.shape)
assert y.shape == x.shape
n_attn = sum(p.numel() for p in block.attention.parameters())
n_ln = sum(p.numel() for p in block.ln1.parameters()) + sum(p.numel() for p in block.ln2.parameters())
n_all = sum(p.numel() for p in block.parameters())
print(f"params: attention {n_attn} + FFN {n_ffn} + 2 LayerNorm {n_ln} = {n_all}")
assert n_all == n_attn + n_ffn + n_ln == 4 * (8 * 8 + 8) + n_ffn + 2 * 16

x2 = x.clone(); x2[:, 3] = torch.randn(B, d_model)            # change the last token only
d = (block(x2) - y).abs().amax(-1)
print("per-token output change after editing token 3:", d[0].detach())
assert torch.all(d[:, :3] == 0) and torch.all(d[:, 3] > 0)
print("still causal: LayerNorm and FFN are per-token, so the block never looks ahead")

# ============================================================
header("sec 7: execution order inside one block")
order = []
for name in ("ln1", "attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.out_proj",
             "ln2", "ffn.fc1", "ffn.gelu", "ffn.fc2"):
    block.get_submodule(name).register_forward_hook(lambda m, i, o, n=name: order.append(n))
block(x)
print(" -> ".join(order))
assert order == ["ln1", "attention.q_proj", "attention.k_proj", "attention.v_proj", "attention.out_proj",
                 "ln2", "ffn.fc1", "ffn.gelu", "ffn.fc2"]

# ============================================================
header("sec 8: who costs more, attention or FFN?  (C = 256, matmul FLOPs)")
C = 256
torch.manual_seed(0)
big = TransformerBlock(C, 8, 4 * C)
print(f"{'T':>5s} {'attn measured':>14s} {'2(4TC^2+2T^2C)':>15s} {'FFN measured':>13s} {'2(8TC^2)':>10s}  bigger")
for t in (64, 256, 512, 1024, 2048):
    xx = torch.randn(1, t, C)
    with FlopCounterMode(display=False) as fa:
        big.attention(xx)
    with FlopCounterMode(display=False) as ff:
        big.ffn(xx)
    fa_, ff_ = fa.get_total_flops(), ff.get_total_flops()
    pa, pf = 2 * (4 * t * C * C + 2 * t * t * C), 2 * 8 * t * C * C       # 2 FLOPs per multiply-add
    print(f"{t:>5d} {fa_:>14,d} {pa:>15,d} {ff_:>13,d} {pf:>10,d}  {'FFN' if ff_ > fa_ else 'attention' if fa_ > ff_ else 'equal'}")
    assert fa_ == pa and ff_ == pf
print(f"crossover where 4TC^2 + 2T^2C = 8TC^2  ->  T = 2C = {2 * C}")
print("short sequences: FFN dominates; long sequences: the T^2 attention terms take over")

# ============================================================
header("sec 9: knowledge check")
print("Q1 Pre-LN attention order: LayerNorm -> Attention -> Residual   (hook order above: ln1 before q/k/v)")
assert order.index("ln1") < order.index("attention.q_proj")
print("Q2 FFN on [2,4,8] with Linear(8,32)->GELU->Linear(32,8):", list(ffn(xf).shape))
assert list(ffn(xf).shape) == [2, 4, 8]
print("Q3 residual advantage: a more direct gradient path (the identity term in dy/dx, sec 2.2)")

print("\nEXP03 PASS: Pre-LN Transformer Block, residual, LayerNorm, FFN, Pre/Post-LN and FLOPs verified")
