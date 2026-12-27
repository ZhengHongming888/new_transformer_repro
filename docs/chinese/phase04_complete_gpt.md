[English](../english/phase04_complete_gpt.md) | **中文**

# Phase 04 — Build a Complete GPT Model

> 整理自 ChatGPT 对话「如何编写 Transformer」Phase 4。对应实验：[`exp04_minigpt.py`](../../experiments/phase4_complete_gpt/exp04_minigpt.py)，运行结果：[`exp04_minigpt.log`](../../result_logs/exp04_minigpt.log)。

这是一个里程碑：不再只实现单独的 Attention 或 Transformer Block，而是把它们组合成完整的 **GPT-style Decoder-only Transformer**。

## 1. 完整 GPT 的结构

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
┌─ Transformer Block 2（同上）───────────────────┐
        │
Final LayerNorm                       [B, T, C]
        │
LM Head                               [B, T, V]
        │
Logits — Next Token Prediction
```

| 参数 | 含义 | 本阶段取值 |
|---|---|---:|
| `B` | Batch size | 2 |
| `T` | Sequence length | 4 |
| `C` / `d_model` | Hidden dimension | 8 |
| `V` | Vocabulary size | 100 |
| `n_heads` | Attention heads | 2 |
| `d_ff` | FFN hidden dimension | 32 |
| `n_layers` | Transformer Block 数量 | 2 |
| `max_seq_len` | 最大序列长度 | 16 |

`V = 100` 只是为了方便学习，不是真实 GPT 的词表大小。

## 2. Token Embedding：Token ID 如何变成向量

```python
input_ids = torch.tensor([
    [10, 20, 30, 40],
    [15, 25, 35, 45],
])                                   # [2, 4]
self.token_embedding = nn.Embedding(vocab_size, d_model)
```

Embedding 内部是一个可训练矩阵 $E \in \mathbb{R}^{V \times C} = \mathbb{R}^{100 \times 8}$，每个 Token ID 取出其中一行：$10 \rightarrow E_{10}$，所以 $[2, 4] \rightarrow [2, 4, 8]$。

**Embedding 本质是一个可学习的 Lookup Table**：不是用公式把整数 10 变成向量，而是直接取矩阵的第 10 行。

## 3. Positional Embedding：模型如何知道位置

```text
I love AI
AI love I
```

只有 Token Embedding 时，模型缺少顺序信息，所以要给每个 Token 加上 Position Embedding。本阶段用最简单的 **Learned Positional Embedding**，暂不引入 RoPE。

```python
self.position_embedding = nn.Embedding(max_seq_len, d_model)   # P ∈ R^{16×8}
position_ids = torch.arange(4)                                  # [0, 1, 2, 3]
```

查表得到 $P_{pos} \in \mathbb{R}^{4 \times 8}$，再与 Token Embedding 相加：

$$X = E_{token} + P_{position},\qquad [2, 4, 8] + [4, 8] \rightarrow [2, 4, 8]$$

能相加是因为 PyTorch **Broadcasting** 会把 `[4, 8]` 沿 Batch 维扩展（等价于 `[1, 4, 8]`），两个序列加上同一组位置向量。

- Token Embedding：告诉模型「这是什么 Token」
- Position Embedding：告诉模型「这个 Token 在第几个位置」

## 4. Transformer Blocks：重复 N 次

```python
self.blocks = nn.ModuleList([
    TransformerBlock(d_model, n_heads, d_ff)
    for _ in range(n_layers)
])
```

为什么用 `nn.ModuleList`？PyTorch 需要知道这些 Block 是子模块，才能：

- 注册它们的 Parameters，在 `model.parameters()` 中找到它们（优化器才能更新）；
- 把它们移到 GPU/XPU；
- 保存和加载它们的权重。

$n_{layers} = 2$ 时 $X_0 \rightarrow \mathrm{Block}_1 \rightarrow \mathrm{Block}_2$，每个 Block 都保持 $[B, T, C]$ 不变，结束后仍是 $[2, 4, 8]$。

## 5. Final LayerNorm + LM Head

```python
self.final_ln = nn.LayerNorm(d_model)                        # [2,4,8] -> [2,4,8]
self.lm_head = nn.Linear(d_model, vocab_size, bias=False)    # hidden -> vocabulary
```

$$\mathrm{Logits} = XW_{LM}^T,\qquad X \in \mathbb{R}^{B \times T \times C},\quad W_{LM} \in \mathbb{R}^{V \times C}$$

$$[2, 4, 8] \times [8, 100] = [2, 4, 100],\qquad \boxed{\mathrm{Logits} \in \mathbb{R}^{B \times T \times V}}$$

- `logits[0, 0, :]`：第 1 个序列、第 1 个位置，对 100 个 Token 的预测分数；
- `logits[:, -1, :]`：每个序列最后一个位置的预测分数，形状 `[2, 100]`，这就是自回归推理生成下一个 Token 时用的 logits。

## 6. 完整 MiniGPT 代码

把 Phase 2/3 的 `MultiHeadAttention`、`FeedForward`、`TransformerBlock` 放在同一个文件里：

```python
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

## 7. 运行测试

```python
model = MiniGPT(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16)
input_ids = torch.tensor([[10, 20, 30, 40], [15, 25, 35, 45]])
logits = model(input_ids)
print("Input:", input_ids.shape)                  # torch.Size([2, 4])
print("Output:", logits.shape)                    # torch.Size([2, 4, 100])
print("Next token logits:", logits[:, -1, :].shape)   # torch.Size([2, 100])
```

Embedding、Position Embedding、Attention、FFN、Residual、LayerNorm 和 LM Head 已经组合成一个完整的 GPT Model。

## 8. GPU/XPU 执行视角

| Model Component | 主要计算类型 | Tensor Shape |
|---|---|---|
| Token Embedding | Embedding Lookup | `[2,4] → [2,4,8]` |
| Position Embedding | Embedding Lookup | `[4] → [4,8]` |
| Q/K/V Projection | GEMM | `[2,4,8] → [2,4,8]` |
| QKᵀ | Batched MatMul | `[2,2,4,4]` |
| Softmax | Reduction + Elementwise | `[2,2,4,4]` |
| Attention × V | Batched MatMul | `[2,2,4,4] × [2,2,4,4]` |
| FFN | GEMM + GELU | `[2,4,8] → [2,4,32] → [2,4,8]` |
| LayerNorm | Reduction | `[2,4,8]` |
| LM Head | GEMM | `[2,4,8] → [2,4,100]` |

在 Intel XPU 上，较大的 GEMM 可以用 Xe 架构的矩阵计算能力（如 DPAS）；LayerNorm 和 Softmax 含 Reduction，通常需要不同的 Kernel 策略。这里模型太小，Kernel Launch Overhead 可能比计算本身更明显，现阶段目标是理解计算结构，不是优化 Kernel。

## 9. Weight Tying

真实 GPT 里常见：

```python
self.lm_head.weight = self.token_embedding.weight
```

Token Embedding 和 LM Head 的 Weight 都是 `[V, C]`，形状相同，可以共享同一份参数。好处：减少参数量，并让输入 Token 表示和输出词表投影用同一组权重。本阶段先不启用，先把完整结构理解清楚。

## 10. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | 输入 `[2,4]`，为什么 logits 是 `[2,4,100]`？ | LM Head 把 Hidden Dimension 8 映射到 Vocabulary Size 100 | LM Head 是 `Linear(8, 100)`，每个 Token 的 8 维 Hidden State 变成 100 个词表分数 |
| 2 | Position Embedding `[4,8]` 为什么能和 Token Embedding `[2,4,8]` 相加？ | PyTorch Broadcasting 自动扩展 Batch 维 | 等价于 `[1,4,8] + [2,4,8]` |
| 3 | 自回归推理为什么通常用 `logits[:, -1, :]`？ | 只需要最后一个位置来预测下一个 Token | Causal Attention 下每个位置只能读取自己和之前的信息，最后一个位置才看过整个输入 |

完成标准：能运行 `MiniGPT` 并输出 `[2,4,100]`；理解 Token Embedding、Position Embedding 和 LM Head 的作用；完成三道题。

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp04 把课程每一节写成 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §6/7 运行测试 | `[2,4] → [2,4,100]`，`logits[:, -1, :]` 为 `[2,100]` |
| §2 Token Embedding | E 为 `[100,8]`，`token_emb == E[input_ids]`，ID 10 取到 `E[10]`，E 可训练 |
| §3 Position Embedding | P 为 `[16,8]`，`position_ids = [0,1,2,3]`；Broadcasting 结果与显式扩展到 `[1,4,8]` 相同，两个序列加的是同一组位置向量 |
| §3 位置的作用 | 对比 `[10,20,30,40]` 与 `[20,10,30,40]` 最后位置的 logits：1 个 Block、去掉位置编码时**完全相同**（差 0，模型分不出顺序）；加上位置编码差 0.05；2 个 Block、去掉位置编码差 0.02 |
| §4 ModuleList | 换成普通 Python list：`parameters()` 少了 1744 个参数（2 × 872），`state_dict` 里没有 `blocks.*`，`.to(float64)` 也不会转换这些 Block |
| §5 LM Head | `W_LM` 为 `[100,8]`、无 bias，`logits == final_ln(x) @ W_LMᵀ` |
| §6 参数量 | 800 + 128 + 2 × 872 + 16 + 800 = 3488，与模型统计一致 |
| 因果性 | 只换最后一个 Token，前 3 个位置的 logits 完全不变 |
| 长度限制 | T = 17 > max_seq_len = 16 时被 `assert` 拒绝 |
| §8 Shape 表 | forward hook 记录的各组件输入输出 Shape 与课程表一致 |
| §9 Weight Tying | 两者是同一个 Tensor，参数从 3488 降到 2688（少 V × C = 800）；tied logits == x Eᵀ；没出现在输入里的词表行也能从 LM Head 得到梯度 |
| §10 练习 | 三道题都用代码验证 |

补充说明（§3）：课程说没有位置编码就「缺少顺序信息」。实测在 1 个 Block 时完全成立；但叠到 2 个 Block 时，Causal Mask 本身会泄露一部分顺序信息（前面的位置看到的前缀不同），所以输出不再完全相同。这部分信息不可靠也不显式，因此仍然需要位置编码。

## 下一步：[Phase 05 — Training](phase05_training.md)

进入真正的 Next Token Prediction 训练：引入 `targets`、`CrossEntropyLoss`、`backward()`、`optimizer.step()`，让这个 GPT 从随机初始化开始学会预测下一个 Token。
