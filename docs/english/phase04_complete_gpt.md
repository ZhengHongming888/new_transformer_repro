**English** | [中文](../chinese/phase04_complete_gpt.md)

# Phase 04 — Build a Complete GPT Model

> Adapted from Phase 4 of the ChatGPT conversation "How to write a Transformer". Experiment: [`exp04_minigpt.py`](../../experiments/phase4_complete_gpt/exp04_minigpt.py), output: [`exp04_minigpt.log`](../../result_logs/exp04_minigpt.log).

A milestone: instead of single attention layers or blocks, we assemble a complete **GPT-style decoder-only Transformer**.

## 1. Architecture of the full GPT

```text
Input Token IDs                       [B, T]
        │
Token Embedding + Position Embedding  [B, T, C]
        │
┌─ Transformer Block 1 ─────────────────────────┐
│  LayerNorm → Multi-Head Self-Attention → Residual │   [B, T, C] → [B, T, C]
│  LayerNorm → FFN → Residual                    │
└───────────────────────────────────────────────┘
        │
┌─ Transformer Block 2 (same) ───────────────────┐
        │
Final LayerNorm                       [B, T, C]
        │
LM Head                               [B, T, V]
        │
Logits — next-token prediction
```

| Parameter | Meaning | Value here |
|---|---|---:|
| `B` | batch size | 2 |
| `T` | sequence length | 4 |
| `C` / `d_model` | hidden dimension | 8 |
| `V` | vocabulary size | 100 |
| `n_heads` | attention heads | 2 |
| `d_ff` | FFN hidden dimension | 32 |
| `n_layers` | number of Transformer blocks | 2 |
| `max_seq_len` | maximum sequence length | 16 |

`V = 100` is only for learning; it is not a real GPT vocabulary size.

## 2. Token embedding: how a token ID becomes a vector

```python
input_ids = torch.tensor([
    [10, 20, 30, 40],
    [15, 25, 35, 45],
])                                   # [2, 4]
self.token_embedding = nn.Embedding(vocab_size, d_model)
```

The embedding holds a trainable matrix $E \in \mathbb{R}^{V \times C} = \mathbb{R}^{100 \times 8}$ and every token ID picks one row: $10 \rightarrow E_{10}$, so $[2, 4] \rightarrow [2, 4, 8]$.

**An embedding is a learnable lookup table**: it does not turn the integer 10 into a vector by formula, it simply takes row 10 of the matrix.

## 3. Positional embedding: how the model knows positions

```text
I love AI
AI love I
```

With token embeddings alone the model has no order information, so every token also gets a position embedding. This phase uses the simplest **learned positional embedding**; RoPE comes later.

```python
self.position_embedding = nn.Embedding(max_seq_len, d_model)   # P ∈ R^{16×8}
position_ids = torch.arange(4)                                  # [0, 1, 2, 3]
```

The lookup gives $P_{pos} \in \mathbb{R}^{4 \times 8}$, which is added to the token embedding:

$$X = E_{token} + P_{position},\qquad [2, 4, 8] + [4, 8] \rightarrow [2, 4, 8]$$

The addition works because PyTorch **broadcasting** expands `[4, 8]` along the batch dimension (equivalent to `[1, 4, 8]`): both sequences get the same position vectors.

- token embedding: tells the model *which* token this is
- position embedding: tells the model *where* the token is

## 4. Transformer blocks: repeat N times

```python
self.blocks = nn.ModuleList([
    TransformerBlock(d_model, n_heads, d_ff)
    for _ in range(n_layers)
])
```

Why `nn.ModuleList`? PyTorch must know the blocks are submodules so that it can:

- register their parameters and find them in `model.parameters()` (so the optimizer updates them);
- move them to GPU/XPU;
- save and load their weights.

With $n_{layers} = 2$: $X_0 \rightarrow \mathrm{Block}_1 \rightarrow \mathrm{Block}_2$. Each block keeps $[B, T, C]$, so the result is still $[2, 4, 8]$.

## 5. Final LayerNorm + LM head

```python
self.final_ln = nn.LayerNorm(d_model)                        # [2,4,8] -> [2,4,8]
self.lm_head = nn.Linear(d_model, vocab_size, bias=False)    # hidden -> vocabulary
```

$$\mathrm{Logits} = XW_{LM}^T,\qquad X \in \mathbb{R}^{B \times T \times C},\quad W_{LM} \in \mathbb{R}^{V \times C}$$

$$[2, 4, 8] \times [8, 100] = [2, 4, 100],\qquad \boxed{\mathrm{Logits} \in \mathbb{R}^{B \times T \times V}}$$

- `logits[0, 0, :]`: the 100 vocabulary scores for sequence 1, position 1;
- `logits[:, -1, :]`: the scores at the last position of each sequence, shape `[2, 100]`, used to generate the next token in autoregressive inference.

## 6. The complete MiniGPT

Keep Phase 2/3's `MultiHeadAttention`, `FeedForward` and `TransformerBlock` in the same file:

```python
class MiniGPT(nn.Module):

    def __init__(self, vocab_size, d_model, n_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        # 1. Token embedding
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # 2. Positional embedding
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        # 3. Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_ff)
            for _ in range(n_layers)
        ])
        # 4. Final LayerNorm
        self.final_ln = nn.LayerNorm(d_model)
        # 5. Language model head
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids):
        B, T = input_ids.shape
        assert T <= self.max_seq_len
        token_emb = self.token_embedding(input_ids)
        position_ids = torch.arange(T, device=input_ids.device)
        position_emb = self.position_embedding(position_ids)
        x = token_emb + position_emb
        for block in self.blocks:
            x = block(x)
        x = self.final_ln(x)
        logits = self.lm_head(x)
        return logits
```

## 7. Run test

```python
model = MiniGPT(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16)
input_ids = torch.tensor([[10, 20, 30, 40], [15, 25, 35, 45]])
logits = model(input_ids)
print("Input:", input_ids.shape)                      # torch.Size([2, 4])
print("Output:", logits.shape)                        # torch.Size([2, 4, 100])
print("Next token logits:", logits[:, -1, :].shape)   # torch.Size([2, 100])
```

Embeddings, position embeddings, attention, FFN, residuals, LayerNorm and the LM head are now one complete GPT model.

## 8. GPU/XPU execution view

| Model component | Main compute | Tensor shape |
|---|---|---|
| Token embedding | embedding lookup | `[2,4] → [2,4,8]` |
| Position embedding | embedding lookup | `[4] → [4,8]` |
| Q/K/V projection | GEMM | `[2,4,8] → [2,4,8]` |
| QKᵀ | batched matmul | `[2,2,4,4]` |
| Softmax | reduction + elementwise | `[2,2,4,4]` |
| Attention × V | batched matmul | `[2,2,4,4] × [2,2,4,4]` |
| FFN | GEMM + GELU | `[2,4,8] → [2,4,32] → [2,4,8]` |
| LayerNorm | reduction | `[2,4,8]` |
| LM head | GEMM | `[2,4,8] → [2,4,100]` |

On Intel XPU, larger GEMMs can use the Xe architecture's matrix engines (such as DPAS); LayerNorm and softmax contain reductions and usually need different kernel strategies. The model here is so small that kernel-launch overhead may dominate; the goal for now is to understand the compute structure, not to optimise kernels.

## 9. Weight tying

Common in real GPT models:

```python
self.lm_head.weight = self.token_embedding.weight
```

The token embedding and the LM head weights are both `[V, C]`, so they can share one tensor. Benefits: fewer parameters, and the input token representation and the output vocabulary projection use the same weights. Not enabled in this phase; understand the full structure first.

## 10. Exercises (with answers)

| # | Question | Answer | Why |
|---|---|---|---|
| 1 | Input `[2,4]`: why are the logits `[2,4,100]`? | the LM head maps hidden size 8 to vocabulary size 100 | the LM head is `Linear(8, 100)`, turning each token's 8-dim hidden state into 100 vocabulary scores |
| 2 | Why can the position embedding `[4,8]` be added to the token embedding `[2,4,8]`? | PyTorch broadcasting expands the batch dimension | equivalent to `[1,4,8] + [2,4,8]` |
| 3 | Why does autoregressive inference usually use `logits[:, -1, :]`? | only the last position is needed to predict the next token | with causal attention each position only sees itself and earlier tokens; only the last one has seen the whole input |

Completion: run `MiniGPT` and get `[2,4,100]`; understand the token embedding, position embedding and LM head; answer the three questions.

## 11. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

exp04 turns every section into an `assert`; all pass:

| Section | Measured |
|---|---|
| §6/7 run test | `[2,4] → [2,4,100]`, `logits[:, -1, :]` is `[2,100]` |
| §2 token embedding | E is `[100,8]`, `token_emb == E[input_ids]`, ID 10 picks `E[10]`, E is trainable |
| §3 position embedding | P is `[16,8]`, `position_ids = [0,1,2,3]`; broadcasting equals explicitly expanding to `[1,4,8]`; both sequences get the same position vectors |
| §3 why positions matter | last-position logits of `[10,20,30,40]` vs `[20,10,30,40]`: with 1 block and no position embedding they are **identical** (difference 0, order is invisible); with position embedding they differ by 0.05; with 2 blocks and no position embedding they differ by 0.02 |
| §4 ModuleList | with a plain Python list, `parameters()` is missing 1744 parameters (2 × 872), `state_dict` has no `blocks.*`, and `.to(float64)` does not convert those blocks |
| §5 LM head | `W_LM` is `[100,8]` with no bias, `logits == final_ln(x) @ W_LMᵀ` |
| §6 parameter count | 800 + 128 + 2 × 872 + 16 + 800 = 3488, same as the model reports |
| causality | replacing only the last token leaves the logits of the first three positions unchanged |
| length limit | T = 17 > max_seq_len = 16 is rejected by the `assert` |
| §8 shape table | component input/output shapes recorded by forward hooks match the lesson's table |
| §9 weight tying | both names point to the same tensor; parameters drop from 3488 to 2688 (V × C = 800 fewer); tied logits == x Eᵀ; vocabulary rows that never appear in the input still get gradient through the LM head |
| §10 exercises | all three verified in code |

Note on §3: the lesson says that without positional embeddings the model "lacks order information". This holds exactly with one block; with two blocks the causal mask itself leaks some order (earlier positions see different prefixes), so the outputs are no longer identical. That signal is implicit and unreliable, so positional embeddings are still needed.

## Next: [Phase 05 — Training](phase05_training.md)

Real next-token training: introduce `targets`, `CrossEntropyLoss`, `backward()` and `optimizer.step()`, and let this GPT learn to predict the next token from random initialisation.
