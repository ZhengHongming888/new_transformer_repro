[English](../english/phase10_modern_gpt.md) | **中文**

# Phase 10 — Modern GPT Architecture Integration

> 对应实验：[`exp10_modern_gpt.py`](../../experiments/phase10_modern_gpt/exp10_modern_gpt.py)，运行结果：[`exp10_modern_gpt.log`](../../result_logs/exp10_modern_gpt.log)。

这是 MiniGPT From Scratch 的一个重要里程碑：把前面分别学过的 **Transformer、GQA、RoPE、KV Cache、Autoregressive Decoding** 整合成一个完整模型，理解它们在真实 LLM 中如何协同工作。

## 1. 完整模型长什么样

```text
Input Token IDs
      |
Token Embedding
      |
Transformer Block × N
      +-- RMSNorm
      +-- GQA
      |     +-- Q / K / V Projection
      |     +-- RoPE(Q, K)
      |     +-- Attention(Q, K, V)
      |     +-- Output Projection
      +-- Residual Connection
      +-- RMSNorm
      +-- SwiGLU FFN
      +-- Residual Connection
      |
Final RMSNorm
      |
LM Head
      |
Logits
```

和最早的 MiniGPT 相比，主要有四个变化：

| 组件 | 之前的教学版本 | 现代 GPT 常见设计 |
|---|---|---|
| Normalization | LayerNorm | RMSNorm |
| Attention | MHA | GQA |
| Position | Learned Position Embedding | RoPE |
| FFN | GELU FFN | SwiGLU FFN |

这是一种常见的现代组合，并不代表所有 GPT 模型都用完全相同的结构。

## 2. RMSNorm

LayerNorm：

$$\mathrm{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}\gamma + \beta$$

RMSNorm 不减去均值，只按 Root Mean Square 缩放：

$$\mathrm{RMS}(x) = \sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \epsilon},\qquad \boxed{\mathrm{RMSNorm}(x) = \frac{x}{\mathrm{RMS}(x)} \odot \gamma}$$

区别：LayerNorm 要算均值和方差，RMSNorm 只算均方；RMSNorm 通常没有 Bias；Reduction 更简单。

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        input_dtype = x.dtype
        x = x.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(input_dtype)
```

`x.shape = [2, 4, 8]` 时，RMSNorm 只在最后一维计算：$[2,4,8] \rightarrow [2,4,1] \rightarrow [2,4,8]$，输出 Shape 不变。

## 3. SwiGLU FFN

之前的 FFN $\mathrm{FFN}(x) = W_2 \cdot \mathrm{GELU}(W_1 x)$ 只有一条特征变换路径。SwiGLU（Swish-Gated Linear Unit）用两条并行路径：

$$\boxed{\mathrm{SwiGLU}(x) = \left(\mathrm{SiLU}(xW_g) \odot (xW_u)\right) W_d},\qquad \mathrm{SiLU}(x) = x \cdot \mathrm{sigmoid}(x)$$

- $W_g$：Gate Projection，产生 Gate；
- $W_u$：Up Projection，产生待调制的特征；
- $W_d$：Down Projection，把扩展后的维度投影回 `d_model`。

```text
Input x [B,T,C] ──┬── Gate 路径：Linear(C → F) → SiLU ──┐
                  └── Up 路径：  Linear(C → F) ─────────┴─ 逐元素相乘 [B,T,F] → Down：Linear(F → C) → [B,T,C]
```

为什么需要 Gate？可以理解为动态的特征选择：Gate 路径根据当前 Token 的输入，决定 Up 路径里哪些特征该增强、哪些该抑制。

```python
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        gate = torch.nn.functional.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)
```

B = 2、T = 4、d_model = 8、d_ff = 32 时：

| Operation | Shape |
|---|---|
| Input | `[2,4,8]` |
| Gate Projection | `[2,4,32]` |
| Up Projection | `[2,4,32]` |
| Elementwise Multiply | `[2,4,32]` |
| Down Projection | `[2,4,8]` |

一个值得注意的性能问题：传统 FFN 有两个 Linear Projection，SwiGLU 有三个。SwiGLU 表达能力更强，但计算量也受 `d_ff` 影响，所以实际模型通常会调整 `d_ff`，而不是把 GELU FFN 的宽度原样搬过来。

## 4. 现代 Transformer Block：组合 GQA、RoPE、RMSNorm、SwiGLU

采用 Pre-Norm 结构：

$$x_1 = x + \mathrm{Attention}(\mathrm{RMSNorm}(x)),\qquad \boxed{y = x_1 + \mathrm{SwiGLU}(\mathrm{RMSNorm}(x_1))}$$

```python
class ModernTransformerBlock(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, n_kv_heads):
        super().__init__()
        self.input_norm = RMSNorm(d_model)
        self.attention = GroupedQueryAttention(d_model=d_model, num_heads=n_heads, num_kv_heads=n_kv_heads)
        self.post_attention_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x, position_ids, past_key_value=None, use_cache=False):
        attn_out, present = self.attention(
            self.input_norm(x), position_ids=position_ids,
            past_key_value=past_key_value, use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.post_attention_norm(x))
        if use_cache:
            return x, present
        return x
```

这里的 `GroupedQueryAttention` 要在 Phase 8 的基础上加入 RoPE：

1. 分别计算 Q、K、V；
2. 对 Q 和 K 做 RoPE；
3. 把旋转过的 K 和 V 写入 Cache；
4. 执行 GQA Attention；
5. Merge Heads 并做 Output Projection；
6. 返回 Attention Output，以及可选的 `present = (K_cache, V_cache)`。

**注意：** 这段组合代码要求 GQA 实现支持 `position_ids`、`past_key_value` 和 `use_cache`，并且**返回 `(attn_out, present)`**；接口要和 Phase 7、8 的代码保持一致。

## 5. 完整的 ModernGPT

```text
input_ids → Token Embedding → Modern Block 0 → Modern Block 1 → … → Modern Block N-1 → Final RMSNorm → LM Head → Logits
```

```python
class ModernGPT(nn.Module):
    def __init__(self, vocab_size, d_model, d_ff, n_heads, n_kv_heads, n_layers, max_seq_len):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            ModernTransformerBlock(d_model, d_ff, n_heads, n_kv_heads)
            for _ in range(n_layers)
        ])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # 可选：Embedding 与 LM Head 共享权重
        self.lm_head.weight = self.token_embedding.weight

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        B, T = input_ids.shape
        past_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
        position_ids = torch.arange(past_len, past_len + T, device=input_ids.device)
        x = self.token_embedding(input_ids)
        presents = []
        for i, block in enumerate(self.blocks):
            past = None if past_key_values is None else past_key_values[i]
            if use_cache:
                x, present = block(x, position_ids, past_key_value=past, use_cache=True)
                presents.append(present)
            else:
                x = block(x, position_ids, past_key_value=past, use_cache=False)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        if use_cache:
            return logits, presents
        return logits
```

这里展示的是模型的整体接口。真正运行前，要确保 GQA Attention 正确实现了 Causal Mask、RoPE、Cache Append，以及 Prefill / Decode 两种输入模式。

## 6. 用一个小模型完整走一遍

```python
model = ModernGPT(vocab_size=100, d_model=8, d_ff=32, n_heads=2, n_kv_heads=1, n_layers=2, max_seq_len=16)
input_ids = torch.randint(0, 100, (2, 4))
logits = model(input_ids)
print(logits.shape)    # torch.Size([2, 4, 100])
```

| Operation | Tensor Shape |
|---|---|
| Input IDs | `[2,4]` |
| Token Embedding | `[2,4,8]` |
| RMSNorm | `[2,4,8]` |
| Q Projection | `[2,4,8]` |
| K Projection | `[2,4,4]` |
| V Projection | `[2,4,4]` |
| RoPE(Q) | `[2,2,4,4]` |
| RoPE(K) | `[2,1,4,4]` |
| Attention Output | `[2,4,8]` |
| SwiGLU Gate / Up | `[2,4,32]` |
| SwiGLU Down | `[2,4,8]` |
| Final RMSNorm | `[2,4,8]` |
| LM Head | `[2,4,100]` |

**GQA 减少了 K/V Head 数量，但不会减少模型的 Hidden Dimension，也不会改变最终 Logits 的 Shape。**

## 7. GPU/XPU 执行：这些操作如何映射到硬件

| Operation | 主要计算类型 | 硬件关注点 |
|---|---|---|
| Embedding | Gather | Memory Access |
| RMSNorm | Reduction + Elementwise | Memory Bandwidth |
| Q/K/V Projection | GEMM | DPAS、GRF、Tiling |
| RoPE | Elementwise | Memory Coalescing |
| QKᵀ | Matrix Multiply | DPAS、GRF |
| Softmax | Reduction | Subgroup、SLM |
| PV | Matrix Multiply | DPAS、Memory Reuse |
| SwiGLU | GEMM + Elementwise | DPAS、Fusion |
| Residual | Elementwise | Memory Bandwidth |
| LM Head | GEMM | Compute Throughput |

几个重要认识：

- **Prefill**：输入 Token 多，QKV Projection、Attention、FFN 都是较大的矩阵计算，GEMM 利用率通常较好。
- **Decode**：每步往往只有一个新 Token，矩阵变得很窄，读取历史 KV Cache 变得重要，容易受内存带宽限制。
- **GQA**：减少 KV Cache 的容量和读取量，但 Kernel 必须真正复用 KV Tile，才能把优势变成性能。
- **RoPE**：主要是 Elementwise 运算，适合和 Projection 或 Attention 融合，减少额外的 Kernel Launch 和中间 Tensor 的内存访问。

Intel Xe 架构上尤其要注意：

1. **DPAS** 主要服务于矩阵乘法，不是 RoPE 或 RMSNorm 的核心计算路径；
2. **GRF** 会被 Q、K Tile、Attention 累加器和 FFN 中间数据占用；
3. **SLM** 可以在 Workgroup 内缓存和共享数据，例如某些 Attention Kernel 的 KV Tile；
4. **Subgroup** 负责并行执行和 Reduction，Softmax 的跨 Subgroup Reduction 可能需要额外协作。

这些是分析 Kernel 的基本方向，实际映射要结合具体的 Xe GPU 和 Kernel 实现确认。

## 8. 集成测试

**Test 1：检查 Tensor Shape**

```python
input_ids = torch.randint(0, 100, (2, 4))
logits = model(input_ids)
assert logits.shape == (2, 4, 100)
```

**Test 2：检查 KV Cache Shape**

```python
prefill_ids = torch.randint(0, 100, (1, 4))
logits, cache = model(prefill_ids, use_cache=True)
for k, v in cache:
    print(k.shape, v.shape)          # 每层：K [1, 1, 4, 4]，V [1, 1, 4, 4]

next_token = torch.randint(0, 100, (1, 1))
logits, new_cache = model(next_token, past_key_values=cache, use_cache=True)
for k, v in new_cache:
    print(k.shape, v.shape)          # K [1, 1, 5, 4]，V [1, 1, 5, 4]
```

**Test 3：Full Forward vs Cached Decode**（最重要的正确性测试）。路径 A 一次性完整 Forward；路径 B 先 Prefill 前 3 个 Token，再 Decode 最后一个；比较最后一个 Token 的 logits：

```python
model.eval()
ids = torch.randint(0, 100, (1, 4))
with torch.no_grad():
    full_logits = model(ids)
    _, cache = model(ids[:, :3], use_cache=True)
    decode_logits, _ = model(ids[:, 3:], past_key_values=cache, use_cache=True)
diff = (full_logits[:, -1, :] - decode_logits[:, -1, :]).abs().max()
print("Max difference:", diff.item())    # 应该非常小
```

如果差异很大，优先检查：Decode 的 Position ID 是否从 3 开始；K 是否被重复执行 RoPE；Causal Mask 是否正确；Cache 是否正确 Append；GQA 的 Query Head 与 KV Head 映射是否正确。

## 9. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | GQA + RoPE 模型中，RoPE 作用于哪些 Tensor？ | 只有 Q 和 K | Q 和 K 需要位置旋转，V 不旋转 |
| 2 | Hq = 8、Hkv = 2、D = 128 时，K Cache 的 Shape？ | `[B, 2, T, 128]` | Cache 保存实际的 KV Head，Hkv = 2 |
| 3 | SwiGLU 中 Gate 和 Up 两条路径如何组合？ | 逐元素相乘 | SiLU(Gate) × Up，再经过 Down Projection |
| 4 | Decode 时为什么 KV Cache 能减少重复计算？ | 不用重新计算历史 Token 的 K/V | 历史 Token 的 Projection 被保留下来；Attention 仍要读取历史 K/V |

完成标准：
- [x] 实现 RMSNorm
- [x] 实现 SwiGLU
- [x] 把 GQA + RoPE 集成进 Transformer Block
- [x] 构建 ModernGPT
- [x] 验证 Prefill / Decode 的 KV Cache
- [x] Full Forward 与 Cached Decode 的 logits 一致

## 10. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp10 把每一节写成 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §2 RMSNorm | `[2,4,8] → [2,4,1] → [2,4,8]`；与 `torch.nn.RMSNorm` 完全一致（差 0）；输出每个 Token 的 RMS 为 1，但均值不会被强制为 0；输入均值为 0 时与不带 Bias 的 LayerNorm 相同；RMSNorm(5x) = RMSNorm(x)；参数 8 个，LayerNorm 16 个；bf16 输入在 fp32 下归一化后再转回 bf16 |
| §3 SwiGLU | 五个 Shape 全部一致；SiLU = x·sigmoid(x)；把一行 Gate 权重置 0，对应的特征就被关掉；d_ff = 32 时 SwiGLU 768 个参数、GELU FFN 512 个（1.5 倍），d_ff ≈ 2/3 × 32 时为 504 个 |
| §4 接口 | 见下面的发现 |
| §5/6 Shape | Shape 表 13 行全部一致；LM Head 与 Embedding 共享同一个 Tensor；参数 2760 = 800（共享）+ 2 × 976 + 8；没有位置编码表，也没有 Bias |
| §7 FLOPs | d_model 512、d_ff 1376、Hq 8、Hkv 2、4 层：Prefill 512 个 Token 共 14.01 GFLOPs，SwiGLU 61.8%、Q/K/V/O Projection 19.2%、QKᵀ/PV 15.3%、LM Head 3.7%；在 1024 个 Token 的 Cache 上 Decode 一步：53.6% / 16.6% / 26.6% / 3.2%；Elementwise 运算可以忽略 |
| §8 测试 | Test 1 得到 `[2,4,100]`；Test 2 每层 K/V 从 `[1,1,4,4]` 变为 `[1,1,5,4]`；Test 3 最大差 1.4e-06；把 12 个 Token 的序列在 1–11 每个位置切开，剩下的逐个 Decode：最大差 1.9e-06 |
| §8 训练 | 用 4 个 Token 的窗口训练，缓存生成 23 个 Token：300 步时 4/5 个种子正确（种子 2 在第 15 个位置偏离），600 步时 5/5 |
| §9 | 四道题都用代码验证 |

**发现：Attention 的返回接口。** `ModernTransformerBlock` 总是写 `attn_out, present = self.attention(...)`。如果 Attention 沿用 Phase 7/8 的约定（`use_cache=False` 时只返回 `out`），这一行不一定会报错：Batch 为 2 时，Python 会把 `out [2,4,8]` 沿 Batch 维拆开，`attn_out` 悄悄变成第 0 个序列的结果，再广播加到两个序列上（输出差 0.74，却没有任何报错）；只有 Batch 不等于 2 时才会抛 `ValueError`。所以 exp10 的 Attention 按课程要求始终返回 `(out, present)`，不开 Cache 时 `present = None`。

补充说明：
- 共享权重后 LM Head 沿用了 `nn.Embedding` 的初始化（N(0, 1)），所以训练第一步的 Loss 是 7–9，而不是 ln 100 ≈ 4.6。训练仍然能收敛；真实模型会用更小的 Embedding 初始化。
- 位置信息只来自 RoPE，所以用长度 4 训练的模型同样能生成远超长度 4 的序列，与 Phase 9 一致。

## 下一步：Phase 11 — Modern LLM Inference & Performance

从这个完整模型出发，深入理解 Prefill vs Decode、KV Cache 显存、GQA 的真实性能收益、内存带宽、FLOPs 与 Arithmetic Intensity，以及为什么 Flash Attention 和 Flash Decoding 对现代 LLM 推理如此重要。
