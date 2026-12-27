"""Phase 4 (Complete GPT) / Experiment 04: MiniGPT as in the Phase 4 lesson.

Source: docs/english/phase04_complete_minigpt.md (Chinese: docs/chinese/phase04_complete_minigpt.md). Every section is checked:

    sec 2   token embedding is a learnable lookup table, [2,4] -> [2,4,8]
    sec 3   learned positional embedding, broadcasting [2,4,8] + [4,8], why order needs it
    sec 4   nn.ModuleList registers the blocks (a plain Python list does not)
    sec 5   final LayerNorm + LM Head: logits = x W^T, [2,4,8] -> [2,4,100], logits[:, -1]
    sec 6/7 the lesson's MiniGPT class and run test, parameter count, causality, T <= max_seq_len
    sec 8   per-component shape table (forward hooks)
    sec 9   weight tying: shared tensor, -800 parameters, logits = x E^T, gradients from both uses
    sec 10  the three exercises
"""

import math

import torch
import torch.nn as nn

torch.set_printoptions(precision=4, sci_mode=False)


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64)


# ============================================================
# Phase 2 / Phase 3 modules (identical to exp02 / exp03), kept in the same file as the lesson asks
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
        x = x + self.ffn(self.ln2(x))
        return x


# ============================================================
# sec 6  lesson code: MiniGPT
# ============================================================
class MiniGPT(nn.Module):

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        # 1. Token Embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # 2. Positional Embedding
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        # 3. Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        # 4. Final LayerNorm
        self.final_ln = nn.LayerNorm(d_model)
        # 5. Language Model Head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids):
        B, T = input_ids.shape
        assert T <= self.max_seq_len
        # Token Embedding
        token_emb = self.token_embedding(input_ids)
        # Position Embedding
        position_ids = torch.arange(T, device=input_ids.device)
        position_emb = self.position_embedding(position_ids)
        # Combine Token + Position
        x = token_emb + position_emb
        # Transformer Blocks
        for block in self.blocks:
            x = block(x)
        # Final LayerNorm
        x = self.final_ln(x)
        # LM Head
        logits = self.lm_head(x)
        return logits


cfg = dict(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16)
V, C, L, P = cfg["vocab_size"], cfg["d_model"], cfg["n_layers"], cfg["max_seq_len"]
input_ids = torch.tensor([[10, 20, 30, 40],
                          [15, 25, 35, 45]])
B, T = input_ids.shape

# ============================================================
header("sec 6 + 7: build MiniGPT and run the lesson's test")
torch.manual_seed(0)
model = MiniGPT(**cfg)
logits = model(input_ids)
print("Input:", input_ids.shape)
print("Output:", logits.shape)
next_token_logits = logits[:, -1, :]
print("Next token logits:", next_token_logits.shape)
assert list(input_ids.shape) == [2, 4] and list(logits.shape) == [2, 4, 100]
assert list(next_token_logits.shape) == [2, 100]
print("greedy next token per sequence (untrained, so arbitrary):", next_token_logits.argmax(-1).tolist())

# ============================================================
header("sec 2: token embedding = learnable lookup table")
E = model.token_embedding.weight
tok = model.token_embedding(input_ids)
print("E shape:", list(E.shape), "   token_emb shape:", list(tok.shape))
assert list(E.shape) == [100, 8] and list(tok.shape) == [2, 4, 8]
assert torch.equal(tok, E[input_ids]) and torch.equal(tok[0, 0], E[10])
assert E.requires_grad
print("token_emb == E[input_ids]; id 10 -> row E[10]; E is trainable")

# ============================================================
header("sec 3: learned positional embedding")
Pm = model.position_embedding.weight
pos = model.position_embedding(torch.arange(T))
print("P shape:", list(Pm.shape), "   position_ids:", torch.arange(T).tolist(), "   P_pos shape:", list(pos.shape))
assert list(Pm.shape) == [16, 8] and list(pos.shape) == [4, 8]
x_broadcast = tok + pos
x_explicit = tok + pos.unsqueeze(0).expand(B, T, C)
print("[2,4,8] + [4,8] ->", list(x_broadcast.shape))
assert torch.equal(x_broadcast, x_explicit)
assert torch.allclose(x_broadcast[0] - tok[0], pos, atol=1e-6) and torch.allclose(x_broadcast[1] - tok[1], pos, atol=1e-6)
print("broadcast == explicitly expanding to [1,4,8]: both sequences get the same position vectors")

# why position matters: "I love AI" vs "AI love I" style reordering of the prefix
a = torch.tensor([[10, 20, 30, 40]])
b = torch.tensor([[20, 10, 30, 40]])          # same tokens, first two swapped, same last token


def last_logits(m, ids):
    return m(ids)[0, -1]


def no_pos(m):
    m2 = MiniGPT(**{**cfg, "n_layers": len(m.blocks)})
    m2.load_state_dict(m.state_dict())
    with torch.no_grad():
        m2.position_embedding.weight.zero_()
    return m2


torch.manual_seed(0)
m1 = MiniGPT(**{**cfg, "n_layers": 1})
d_nopos_1 = (last_logits(no_pos(m1), a) - last_logits(no_pos(m1), b)).abs().max().item()
d_pos_1 = (last_logits(m1, a) - last_logits(m1, b)).abs().max().item()
d_nopos_2 = (last_logits(no_pos(model), a) - last_logits(no_pos(model), b)).abs().max().item()
print("last-position logits, [10,20,30,40] vs [20,10,30,40]:")
print(f"  1 block, no position embedding : max diff {d_nopos_1:.1e}  <- the model cannot tell the order")
print(f"  1 block, with position embedding: max diff {d_pos_1:.2f}")
print(f"  2 blocks, no position embedding : max diff {d_nopos_2:.2f}  <- causal mask leaks some order info")
assert d_nopos_1 < 1e-5 and d_pos_1 > 1e-3 and d_nopos_2 > 1e-3
print("so position embedding is needed to give order explicitly; with deeper causal stacks")
print("order can partly be inferred from the mask, but not reliably and not in one layer")

# ============================================================
header("sec 4: nn.ModuleList vs a plain Python list")


class PlainListGPT(MiniGPT):
    def __init__(self, **kw):
        super().__init__(**kw)
        blocks = list(self.blocks)
        del self.blocks
        self.blocks = blocks                  # plain list: not registered as submodules


n_ml = sum(p.numel() for p in model.parameters())
plain = PlainListGPT(**cfg)
n_pl = sum(p.numel() for p in plain.parameters())
n_block = sum(p.numel() for p in model.blocks[0].parameters())
print(f"parameters seen by model.parameters(): ModuleList {n_ml}   plain list {n_pl}   (missing {n_ml - n_pl} = {L} x {n_block})")
assert n_ml - n_pl == L * n_block
keys_ml = [k for k in model.state_dict() if k.startswith("blocks.")]
keys_pl = [k for k in plain.state_dict() if k.startswith("blocks.")]
print(f"state_dict 'blocks.*' keys: ModuleList {len(keys_ml)}   plain list {len(keys_pl)}")
assert len(keys_ml) > 0 and len(keys_pl) == 0
plain.to(torch.float64)
print(f".to(float64): plain-list block weight dtype stays {plain.blocks[0].ln1.weight.dtype}"
      f" while the embedding becomes {plain.token_embedding.weight.dtype}")
assert plain.blocks[0].ln1.weight.dtype == torch.float32
print("ModuleList is needed for parameters(), state_dict save/load and .to(device / dtype)")

shapes = []
h = tok + pos
for i, blk in enumerate(model.blocks):
    h = blk(h)
    shapes.append(list(h.shape))
print("shape after each block:", shapes)
assert shapes == [[2, 4, 8]] * L

# ============================================================
header("sec 5: final LayerNorm + LM Head")
W = model.lm_head.weight
hn = model.final_ln(h)
print("final_ln:", list(h.shape), "->", list(hn.shape), "   W_LM shape:", list(W.shape), "   bias:", model.lm_head.bias)
assert list(hn.shape) == [2, 4, 8] and list(W.shape) == [100, 8] and model.lm_head.bias is None
assert torch.allclose(hn @ W.T, logits, atol=1e-6)
print("logits == x W_LM^T, [2,4,8] x [8,100] = [2,4,100]")
print("logits[0, 0, :5] (batch 0, position 0, first 5 vocab scores):", logits[0, 0, :5].detach())

# ============================================================
header("sec 6: parameter count and other properties")
counts = {
    "token_embedding V*C": V * C,
    "position_embedding P*C": P * C,
    f"{L} blocks x {n_block}": L * n_block,
    "final_ln 2C": 2 * C,
    "lm_head V*C": V * C,
}
for k, v in counts.items():
    print(f"  {k:<26s} {v}")
print(f"  {'total':<26s} {sum(counts.values())}   model reports {n_ml}")
assert sum(counts.values()) == n_ml

changed = model(torch.tensor([[10, 20, 30, 99], [15, 25, 35, 99]])) - logits
per_pos = changed.abs().amax(-1)
print("logit change per position after replacing the last token:", per_pos[0].detach())
assert torch.all(per_pos[:, :3] == 0) and torch.all(per_pos[:, 3] > 0)
print("causal end to end: earlier positions never see later tokens")

try:
    model(torch.zeros(1, 17, dtype=torch.long))
    raise SystemExit("expected an AssertionError for T > max_seq_len")
except AssertionError:
    print("T = 17 > max_seq_len = 16 is rejected by the assert (no position vector for it)")

# ============================================================
header("sec 8: shapes of every component (forward hooks)")
seen = {}
hooks = []
for name in ("token_embedding", "position_embedding", "blocks.0.attention.q_proj", "blocks.0.ffn.fc1",
             "blocks.0.ffn.fc2", "blocks.0.ln1", "final_ln", "lm_head"):
    mod = model.get_submodule(name)
    hooks.append(mod.register_forward_hook(
        lambda m, i, o, n=name: seen.setdefault(n, (list(i[0].shape), list(o.shape))) and None))
model(input_ids)
for hk in hooks:
    hk.remove()
expected = {"token_embedding": ([2, 4], [2, 4, 8]), "position_embedding": ([4], [4, 8]),
            "blocks.0.attention.q_proj": ([2, 4, 8], [2, 4, 8]), "blocks.0.ffn.fc1": ([2, 4, 8], [2, 4, 32]),
            "blocks.0.ffn.fc2": ([2, 4, 32], [2, 4, 8]), "blocks.0.ln1": ([2, 4, 8], [2, 4, 8]),
            "final_ln": ([2, 4, 8], [2, 4, 8]), "lm_head": ([2, 4, 8], [2, 4, 100])}
for n, (i_s, o_s) in seen.items():
    print(f"  {n:<28s} {str(i_s):<11s} -> {o_s}")
    assert (i_s, o_s) == expected[n], n
print("matches the lesson's table (QK^T / softmax / PV are [2,2,4,4], checked in exp02)")

# ============================================================
header("sec 9: weight tying")
torch.manual_seed(0)
tied = MiniGPT(**cfg)
tied.lm_head.weight = tied.token_embedding.weight
print("token_embedding.weight shape:", list(tied.token_embedding.weight.shape),
      "  lm_head.weight shape:", list(tied.lm_head.weight.shape))
assert tied.lm_head.weight is tied.token_embedding.weight
assert tied.lm_head.weight.data_ptr() == tied.token_embedding.weight.data_ptr()
n_tied = sum(p.numel() for p in tied.parameters())
print(f"parameters: untied {n_ml}   tied {n_tied}   saved {n_ml - n_tied} = V*C = {V * C}")
assert n_ml - n_tied == V * C

hidden = {}
tied.final_ln.register_forward_hook(lambda m, i, o: hidden.update(x=o))      # returns None: output unchanged
lt = tied(input_ids)
assert torch.allclose(lt, hidden["x"] @ tied.token_embedding.weight.T, atol=1e-6)
print("tied logits == x E^T: input lookup and output projection use the same matrix")

lt.sum().backward()
g_total = tied.token_embedding.weight.grad.clone()
unused = sorted(set(range(V)) - set(input_ids.flatten().tolist()))
print(f"rows of E that are not input tokens still get gradient (from the LM head):"
      f" |grad E[{unused[0]}]| = {g_total[unused[0]].norm():.3f}")
assert g_total[unused[0]].norm() > 0
print("in an untied model those rows would get zero gradient from the embedding side")

# ============================================================
header("sec 10: exercises")
print("Q1 [2,4] -> [2,4,100] because the LM Head is Linear(8, 100): hidden 8 -> vocab 100;"
      " T stays 4, there are 2 heads, not 100")
assert model.lm_head.in_features == 8 and model.lm_head.out_features == 100 and logits.shape[1] == T
print("Q2 [4,8] + [2,4,8] works by broadcasting over the batch dimension (same as [1,4,8])")
print("Q3 logits[:, -1, :] is the only position that has seen the whole prompt (causal attention);")
print("   earlier positions are not zero, they just predict the token after an earlier prefix")
assert logits[:, :-1].abs().sum() > 0
assert torch.all(per_pos[:, :3] == 0)

print("\nEXP04 PASS: MiniGPT built and verified (embeddings, blocks, LM head, ModuleList, weight tying)")
