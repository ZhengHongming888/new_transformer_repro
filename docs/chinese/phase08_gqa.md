[English](../english/phase08_gqa.md) | **中文**

# Phase 08 — Grouped Query Attention (GQA) From Scratch

> 对应实验：[`exp08_gqa.py`](../../experiments/phase8_gqa/exp08_gqa.py)，运行结果：[`exp08_gqa.log`](../../result_logs/exp08_gqa.log)。

这是从 Basic Transformer 走向现代 LLM 架构的重要转折点。我们已经有了 MHA 和 KV Cache，现在要回答：

**为什么现代 LLM 不再让每个 Query Head 都有独立的 Key Head 和 Value Head，而是让多个 Query Head 共享一组 KV Head？**

这个设计就是 GQA。它直接影响 KV Cache 的显存、Decode 阶段的内存带宽、Attention Kernel 的数据布局，以及 GPU/XPU 上的 Head 映射和并行方式。

## 1. MHA、MQA、GQA 的区别

**MHA**：`num_attention_heads = 8`，`num_key_value_heads = 8`。每个 Query Head 都有独立的 Key Head 和 Value Head：

$$\mathrm{Attention}_i = \mathrm{Softmax}(Q_i K_i^T / \sqrt{D})\,V_i,\qquad H_q = H_k = H_v = 8$$

$H_q$ 是 Query Head 数量，$H_k$ / $H_v$ 是 Key / Value Head 数量，通常 $H_k = H_v = H_{kv}$。

### 1.1 MQA：Multi-Query Attention

`num_key_value_heads = 1`：8 个 Query Head 共享同一个 Key Head 和 Value Head，$H_q = 8, H_{kv} = 1$。优点是 KV Cache 非常小，缺点是所有 Query Head 共用一组 K/V，可能限制模型的表达能力。

### 1.2 GQA：Grouped Query Attention

两者之间的折中：`num_attention_heads = 8`，`num_key_value_heads = 2`，即 $H_q = 8, H_{kv} = 2$，每 4 个 Query Head 共享一个 KV Head。

| Query Head | KV Head |
|---|---|
| Q0、Q1、Q2、Q3 | KV0 |
| Q4、Q5、Q6、Q7 | KV1 |

$$\boxed{G = \frac{H_q}{H_{kv}}}$$

G 是每组 Query Head 的数量。本阶段用 $H_q = 8, H_{kv} = 2, G = 4$。

## 2. GQA 的数学原理

MHA：每个 Query Head 用自己的 K/V，$\mathrm{Attention}_i = \mathrm{Softmax}\left(\frac{Q_i K_i^T}{\sqrt D}\right) V_i$。

GQA：

$$\mathrm{Attention}_i = \mathrm{Softmax}\left(\frac{Q_i K_{g(i)}^T}{\sqrt D}\right) V_{g(i)},\qquad g(i) = \left\lfloor \frac{i}{G} \right\rfloor$$

例如 $g(0) = g(3) = 0$，$g(4) = g(7) = 1$：Q0–Q3 都用 KV0，Q4–Q7 都用 KV1。

**共享的是 K/V，不是 Q。** 每个 Query Head 仍然有自己独立的 Query Projection 和 Query 表示，这也是 GQA 和 MQA 的核心区别。

## 3. Tensor Shape：从 MHA 变成 GQA

```python
B = 1
T = 4
d_model = 8
num_heads = 2
num_kv_heads = 1
head_dim = 4
```

$d_{model} = H_q \times D = 2 \times 4 = 8$。

| | MHA | GQA |
|---|---|---|
| Q | `[1, 2, 4, 4]` | `[1, 2, 4, 4]` |
| K | `[1, 2, 4, 4]` | `[1, 1, 4, 4]` |
| V | `[1, 2, 4, 4]` | `[1, 1, 4, 4]` |

Q 的 Head 数没变，K/V 的 Head 数从 2 变成 1，每个 KV Head 服务两个 Query Head。按 Head Group 匹配后得到 Scores `[1, 2, 4, 4]`、Output `[1, 2, 4, 4]`，Merge Heads 后是 `[1, 4, 8]`。GQA 不改变 Transformer 最终的 Hidden Dimension。

## 4. 为什么 GQA 能显著降低 KV Cache 显存

$$M_{KV} = 2\,L\,B\,T\,H_{kv}\,D\,S$$

L 为层数，B 为 Batch，T 为序列长度，$H_{kv}$ 为 KV Head 数，D 为 Head Dimension，S 为每个元素的字节数。KV Cache 显存与 $H_{kv}$ 成正比。

取 32 层、Batch 1、8 个 Query Head、Head Dimension 128、序列长度 8192、BF16（2 字节）：

| 架构 | KV Heads | KV Cache |
|---|---:|---:|
| MHA | 8 | 1024 MiB |
| GQA | 2 | 256 MiB |
| MQA | 1 | 128 MiB |

$$\frac{M_{GQA}}{M_{MHA}} = \frac{H_{kv}}{H_q} = \frac{2}{8} = \frac{1}{4}$$

也就是 KV Cache 减少 75%。前提是 Batch、序列长度、Head Dimension、层数和数据类型都相同，不包括额外的 Cache Metadata。（课程表格写的是 512 / 128 / 64 MiB，少乘了 K 和 V 的系数 2，见第 11 节的说明；比例不受影响。）

**为什么这对 Decode 特别重要？** Decode 的 Query 长度通常为 1，但每一步都要读取全部历史 K/V。KV Cache 越小：要读的历史数据越少、内存带宽压力越小、相同显存能容纳更多并发序列，也更有利于长上下文和 Continuous Batching。
不过 GQA 并不意味着 Decode 每一步都快 4 倍，实际速度还受 Attention Kernel、Cache 布局、Batch Size、内存带宽和计算利用率影响。

## 5. 从 MHA 代码改成 GQA

只需要修改 `MultiHeadAttention`，增加一个参数 `num_kv_heads`。`d_model = 8`、`num_heads = 2`、`num_kv_heads = 1` 时 $D = d_{model} / H_q = 4$，K/V Projection 的输出维度不再是 8，而是 $H_{kv} \times D = 4$：

```python
q_proj = nn.Linear(8, 8)
k_proj = nn.Linear(8, 4)
v_proj = nn.Linear(8, 4)
```

这是 GQA 与 MHA 在模型结构和参数 Shape 上最直接的区别。

### 5.1 实现 repeat_kv()

最简单的做法是把每个 KV Head 复制 G 次：

```python
def repeat_kv(x, n_rep):
    # x: [B, Hkv, T, D]
    B, Hkv, T, D = x.shape
    if n_rep == 1:
        return x
    x = x.unsqueeze(2)
    # [B, Hkv, 1, T, D]
    x = x.expand(B, Hkv, n_rep, T, D)
    # [B, Hq, T, D]
    return x.reshape(B, Hkv * n_rep, T, D)
```

输入 K `[1, 2, 4, 4]`、`n_rep = 4`，输出 `[1, 8, 4, 4]`：`KV0 → KV0, KV0, KV0, KV0`，`KV1 → KV1, KV1, KV1, KV1`。

为什么这样做？普通 Batched MatMul 要求 Q 和 K 的 Head 数一致，先把 KV Head 扩展到 Query Head 的数量，就能复用之前的 Attention 代码。

**这是教学实现，不是最优的 Kernel。** `expand()` 本身是 stride 为 0 的 View，但后面的 `reshape()` 在某些布局下需要真正复制数据。高性能 GQA Kernel 通常不会把 K/V 复制 4 份，而是让多个 Query Head 直接读同一个 KV Head。

### 5.2 完整的 GQA Attention

支持 MHA（`num_kv_heads == num_heads`）、GQA（`1 < num_kv_heads < num_heads`）、MQA（`num_kv_heads == 1`）、KV Cache、Prefill 和 Incremental Decode：

```python
class GroupedQueryAttention(nn.Module):

    def __init__(self, d_model, num_heads, num_kv_heads):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_kv_groups = num_heads // num_kv_heads
        # Q 有 Hq 个 Head
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim)
        # K/V 有 Hkv 个 Head
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, past_key_value=None, use_cache=False):
        B, T, C = x.shape
        # 1. Q/K/V Projection
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # 2. Split Query Heads
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        # 3. Split KV Heads
        k = k.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        # 4. Append Past KV Cache
        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.size(-2)
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        # 保存压缩后的 KV Cache
        present = (k, v) if use_cache else None
        # 5. 教学实现：扩展 KV Heads
        k_attn = repeat_kv(k, self.num_kv_groups)
        v_attn = repeat_kv(v, self.num_kv_groups)
        # 6. Attention Scores
        scores = q @ k_attn.transpose(-2, -1) / math.sqrt(self.head_dim)
        # 7. Causal Mask
        key_len = k.size(-2)
        mask = torch.triu(torch.ones(T, key_len, device=x.device, dtype=torch.bool), diagonal=past_len + 1)
        scores = scores.masked_fill(mask, float("-inf"))
        # 8. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # 9. Attention × V
        out = attn_weights @ v_attn
        # 10. Merge Heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # 11. Output Projection
        out = self.out_proj(out)
        if use_cache:
            return out, present
        return out
```

最值得关注的两行：`k_attn = repeat_kv(k, self.num_kv_groups)`（V 同理）只是为了让普通 Attention 容易理解；`present = (k, v)` 保存的仍然是压缩后的 KV Head。$H_q = 8, H_{kv} = 2$ 时，K Cache 是 `[1, 2, 5, 4]`，参与 Attention 的 K 是 `[1, 8, 5, 4]`：Cache 里只有 2 个 KV Head，而不是 8 个。

## 6. 将 GQA 集成到 MiniGPT

`TransformerBlock` 只需要换掉 Attention 类：

```python
class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, num_kv_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = GroupedQueryAttention(d_model, n_heads, num_kv_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x, past_key_value=None, use_cache=False):
        if use_cache:
            attn_out, present = self.attention(self.ln1(x), past_key_value=past_key_value, use_cache=True)
        else:
            attn_out = self.attention(self.ln1(x))
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        if use_cache:
            return x, present
        return x
```

`MiniGPT` 的构造函数增加 `num_kv_heads` 并传给每个 Block；`forward()` 与 Phase 7 相同（位置从 `past_len` 开始，每层一份 Cache）：

```python
class MiniGPT(nn.Module):

    def __init__(self, vocab_size, d_model, n_heads, num_kv_heads, d_ff, n_layers, max_seq_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, num_kv_heads, d_ff)
            for _ in range(n_layers)
        ])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, input_ids, past_key_values=None, use_cache=False):
        ...   # 与 Phase 7 的 MiniGPT.forward() 完全相同
```

创建一个很小的 GQA 模型，$H_q = 2, H_{kv} = 1, G = 2$：

```python
model = MiniGPT(vocab_size=100, d_model=8, n_heads=2, num_kv_heads=1, d_ff=32, n_layers=2, max_seq_len=16)
```

注意这是新的架构，K/V Projection 的权重 Shape 已经变了，不能直接加载之前 MHA 模型的完整 `state_dict`。需要重新训练，或者做专门的 MHA → GQA 权重转换。

## 7. 验证 GQA 的 Tensor Shape

```python
x = torch.randn(1, 4, 8)
attn = GroupedQueryAttention(d_model=8, num_heads=2, num_kv_heads=1)
print("Q projection:", attn.q_proj(x).shape)   # [1, 4, 8]
print("K projection:", attn.k_proj(x).shape)   # [1, 4, 4]
print("V projection:", attn.v_proj(x).shape)   # [1, 4, 4]
print(attn(x).shape)                           # [1, 4, 8]
```

输出仍是 `[1, 4, 8]`，因为 Query Head 仍有 2 个、每个 4 维，$H_q \times D = 8$。

### 7.1 验证 KV Cache Shape

```python
out, cache = attn(x, use_cache=True)                                     # Prefill
print(cache[0].shape, cache[1].shape)                                    # [1, 1, 4, 4] [1, 1, 4, 4]
out, cache = attn(torch.randn(1, 1, 8), past_key_value=cache, use_cache=True)   # Decode 一个 Token
print(cache[0].shape, cache[1].shape)                                    # [1, 1, 5, 4] [1, 1, 5, 4]
```

**Attention 计算用 2 个 Query Head，但 KV Cache 只保存 1 个 KV Head。**

## 8. GPU/XPU 执行：GQA 在 Kernel 里意味着什么

`repeat_kv()` 把 KV Head 扩展成 Query Head 的数量，但真实的 GPU/XPU Kernel 不一定这么做。$H_q = 8, H_{kv} = 2, G = 4$ 时，Q0–Q3 共享 KV0，Q4–Q7 共享 KV1。

**方案 A：显式复制 KV（Materialize KV Replication）**。先把 K/V 扩展成 8 个 Head（`[B, 8, T, D]`）。
优点：可以复用普通 MHA Kernel，实现简单，适合学习和功能验证。
缺点：可能增加内存访问和临时显存，失去 GQA 的部分数据复用优势。

**方案 B：Direct GQA Kernel**。保持 `Q: [B, 8, 1, D]`、`K, V: [B, 2, T, D]`，通过 Head 映射找到对应的 KV Head：

```cpp
int kv_head = q_head / 4;
```

这样同一组 KV 数据可以被多个 Query Head 复用。

### 8.1 Intel Xe 架构：如何映射到 Workgroup / Subgroup

一个 GQA Decode Kernel，$H_q = 8$、$H_{kv} = 2$、$G = 4$、$D = 128$、Q_len = 1、KV_len = 8192，可能的执行设计是：

- 一个 Workgroup 负责一个 KV Head 及其对应的一组 Query Head；
- Workgroup 内的多个 Subgroup 分担 Query Head 或 KV Tile；
- 读入一个 KV Tile 后，让同组的 Query Head 都复用它；
- 用 GRF 保存局部的 Q、Score 和累加器；
- 必要时通过 SLM 在 Subgroup 之间交换数据；
- 适合的矩阵计算部分使用 DPAS。

这只是一种可能的映射，并不是所有 Xe GPU 或现有 vLLM XPU Kernel 都这样分配。真正的设计取决于 Query Head 数、KV Head 数、Head Dimension、KV Tile 大小、Subgroup 数量、GRF 和 SLM 用量，以及 Workgroup 数量。

**GQA 减小了 KV Cache，但不保证 Kernel 自动获得同比例的加速。** 如果 Kernel 先把 K/V 展开再计算，仍可能消耗大量带宽；真正的优化目标是让同一个 KV Tile 尽可能被多个 Query Head 复用，减少重复加载。这正是研究 XeFMHA、GQA Decode Policy、Subgroup 映射和 KV Tile 时的核心。

## 9. 正确性测试：Full Forward vs Cached Decode

和 Phase 7 一样，不能只看 Shape，还要验证数值：

```python
model.eval()
input_ids = torch.tensor([[10, 20, 30, 40]], device=device)
with torch.no_grad():
    full_logits = model(input_ids)
    prefill_logits, cache = model(input_ids[:, :3], use_cache=True)
    decode_logits, cache = model(input_ids[:, 3:4], past_key_values=cache, use_cache=True)
    diff = (full_logits[:, 3, :] - decode_logits[:, -1, :]).abs().max()
    print("Max difference:", diff.item())    # 接近 0
```

如果差异明显，重点检查：

1. `position_ids` 是否从 `past_len` 开始；
2. KV Cache 是否保存压缩后的 $H_{kv}$；
3. Query Head 到 KV Head 的映射是否正确；
4. Causal Mask 是否屏蔽了正确的位置。

## 10. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | Hq = 8、Hkv = 2 时，每个 KV Head 对应多少个 Query Head？ | 4 | G = Hq / Hkv = 8 / 2 = 4 |
| 2 | GQA 中 K Cache 有多少个 Head？ | Hkv | Cache 只保存 Hkv 个 KV Head，不需要保存扩展后的 Query Head 数量 |
| 3 | 为什么 Direct GQA Kernel 通常比显式 repeat_kv 更有优化空间？ | 多个 Query Head 复用同一份 K/V 数据，减少重复搬运 | 不物理复制 K/V、复用 KV 数据，是 GQA 的核心收益之一 |

完成标准：
- [x] 理解 MHA、MQA、GQA 的区别
- [x] 实现 `repeat_kv()`
- [x] 实现支持 KV Cache 的 `GroupedQueryAttention`
- [x] 验证 K/V Projection 和 Cache Shape
- [x] 验证 Full Forward 与 Cached Decode 数值一致
- [x] 理解 GQA 对内存带宽和 XPU Kernel 的影响

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp08 把每一节写成 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §1/2 映射 | Hq = 8：MHA `[0..7]`，GQA `[0,0,0,0,1,1,1,1]`，MQA 全为 0；$g(i) = \lfloor i/G \rfloor$ |
| §5.1 repeat_kv | `[1,2,4,4] → [1,8,4,4]`，输出的 8 个 Head 依次对应 KV Head `[0,0,0,0,1,1,1,1]`，与 `repeat_interleave` 相同；`expand()` 是共享存储、stride 为 0 的 View，之后的 `reshape()` 会复制（128 个元素 vs 压缩时 32 个） |
| §3/7 Shape | Projection：Q `[1,4,8]`，K/V `[1,4,4]`；权重 `k_proj [4,8]`；Q `[1,2,4,4]`，K/V `[1,1,4,4]`，Scores `[1,2,4,4]`，输出 `[1,4,8]`；Decode 一步后 Cache 从 `[1,1,4,4]` 变为 `[1,1,5,4]`；Hq 8、Hkv 2 时 Cache 是 `[1,2,5,8]`，参与 Attention 的是 `[1,8,5,8]` |
| §5.2 正确性 | 输出与 `scaled_dot_product_attention(..., enable_gqa=True)` 一致（1.2e-07），与按 $g(i)$ 逐个 Head 计算的循环一致（0）；Hkv = Hq = 8 并加载 Phase 7 MHA 权重时输出完全相同；MQA 的 Cache 只有 1 个 Head；Attention 参数量（d_model 64、Hq 8）：Hkv 8 / 2 / 1 分别为 16640 / 10400 / 9360 |
| §4 显存 | 公式得出 MHA / GQA / MQA 为 1024 / 256 / 128 MiB；实测一层 10 个 Token 的 fp32 Cache 为 5120 / 1280 / 640 字节，严格与 Hkv 成正比 |
| §6 | 把 MHA 的 `state_dict` 加载到 GQA 模型会报 `k_proj.weight` 的 size mismatch；把两个 KV Head 取平均合成一个，可以得到能加载的权重 |
| §9 | GQA MiniGPT：完整 Forward 与 Prefill 3 + Decode 1 最大差 7.2e-07；Prefill 2 后逐个 Decode 10 个 Token，最大差 9.5e-07；每层 Cache 为 `[1,1,4,4]`；在 Toy 循环数据上训练后，Hkv = 2（MHA）和 Hkv = 1 时缓存生成在 3/3 个种子上都正确 |
| §8 Kernel | Decode，Hq 32、Hkv 8、D 128、缓存 8192 个 Token：把每组 G 个 Query Head 折叠成同一个 GEMM 的行的 Direct 写法与 `repeat_kv` 结果一致；`repeat_kv` 每层要在 64 MiB 的压缩 Cache 之外再生成 256 MiB 的 K/V 副本；CPU 8 线程：Direct 1.44 ms，`repeat_kv` 47.85 ms，用 Group 维度做 broadcast 的 batched matmul 74.21 ms |
| §10 | 三道题都用代码验证 |

补充说明：
- **显存表格**：课程写的是 512 / 128 / 64 MiB；把课程自己的配置代入 $2LBTH_{kv}DS$，得到的是 1024 / 256 / 128 MiB（Phase 7 对同一 MHA 配置算出的就是 1 GiB）。表格漏了 K 和 V 的系数 2；1/4 的比例是对的。
- **Direct Kernel**：仅仅「不复制」还不够。broadcast matmul 的写法看起来没有复制，但在 PyTorch 里比 `repeat_kv` 还慢。Direct 写法快的原因，是把每组的 Query Head 排成同一个 GEMM 的行，和对应的 KV Head 一起计算，使每个 KV Head 每组只读一次。这和「一个 Workgroup 服务一个 KV Head 及其 Query Head」是同一个思路。

## 下一步：[Phase 09 — RoPE（Rotary Position Embedding）](phase09_rope.md)

目前 GPT 用可学习的位置编码理解 Token 位置。接下来学习现代 LLM 更常用的 RoPE：

$$Q' = R_m Q,\qquad K' = R_n K$$

我们会从二维旋转矩阵开始推导 RoPE 的数学原理，再用 PyTorch 实现，并把它集成进 GQA + KV Cache，让 MiniGPT 更接近 Qwen、Llama 等现代 Decoder-only Transformer 的 Attention 架构。
