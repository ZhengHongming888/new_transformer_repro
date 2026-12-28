[English](../english/phase07_kv_cache.md) | **中文**

# Phase 07 — KV Cache From Scratch

> 对应实验：[`exp07_kv_cache.py`](../../experiments/phase7_kv_cache/exp07_kv_cache.py)，运行结果：[`exp07_kv_cache.log`](../../result_logs/exp07_kv_cache.log)。

这一阶段把 Basic Transformer 和真实的 LLM 推理连接起来。我们已经理解了：

- Prefill：处理整个 Prompt；
- Decode：每次生成一个新 Token；
- KV Cache：保存历史 Token 的 Key 和 Value，避免重复计算。

现在亲自修改 PyTorch Attention，**让同一个 Transformer 同时支持普通 Forward 和增量 Decode（Incremental Decode）**。

## 1. 为什么需要 KV Cache

Prompt 是 `[10, 20, 30]`，要生成 `40 → 50 → 60`。没有 KV Cache 时，每一步都重新处理整个序列：

| 步骤 | 输入 | 重新计算 |
|---|---|---|
| 1 | `[10, 20, 30]` | 3 个 Token |
| 2 | `[10, 20, 30, 40]` | 4 个 Token |
| 3 | `[10, 20, 30, 40, 50]` | 5 个 Token |

假设有 32 层，每层都要算 K 和 V。生成第 3 个 Token 时，前面 Token 的 K/V 早就算过了，普通 Forward 却还要再算一遍，这是重复工作。

有 KV Cache 时：

- **Prefill**：一次处理 `[10, 20, 30]`，计算并缓存 $K_1, K_2, K_3$ 和 $V_1, V_2, V_3$。
- **Decode 1**：只为新 Token 40 计算 $Q_4, K_4, V_4$，并追加到 Cache：$K = [K_1, K_2, K_3, K_4]$，$V = [V_1, V_2, V_3, V_4]$。

所以历史 K/V 不用重复 Projection，新 Token 只计算自己的 Q/K/V，而新的 Query 仍然要对全部历史 Key 和 Value 做 Attention。**KV Cache 没有消除 Attention 本身，只是消除了历史 K/V 的重复计算。**

## 2. 从 Self-Attention 推导 KV Cache

$$\mathrm{Attention}(Q,K,V) = \mathrm{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

Prefill：$Q, K, V \in \mathbb{R}^{B \times H \times T \times D}$（B 为 Batch，H 为 Head 数，T 为序列长度，D 为 Head Dimension）。
Decode 只处理一个新 Token：$Q_{new}, K_{new}, V_{new} \in \mathbb{R}^{B \times H \times 1 \times D}$。

之前有 3 个 Token 时，$K_{cache}, V_{cache} \in \mathbb{R}^{B \times H \times 3 \times D}$，把新的 K/V 追加进去：

$$K_{updated} = \mathrm{Concat}(K_{cache}, K_{new}),\qquad V_{updated} = \mathrm{Concat}(V_{cache}, V_{new}) \in \mathbb{R}^{B \times H \times 4 \times D}$$

$$\mathrm{Attention}_{new} = \mathrm{Softmax}\left(\frac{Q_{new} K_{updated}^T}{\sqrt{D}}\right) V_{updated}$$

Shape：$[B,H,1,D] \times [B,H,D,T+1] = [B,H,1,T+1]$，再乘 $[B,H,T+1,D]$，最终输出 $\boxed{[B,H,1,D]}$。

## 3. 用具体数字理解

B = 1、H = 2、T = 4、D = 4，所以 $d_{model} = 8$，$X: [1, 4, 8]$。Prefill 后 Cache 保存 K `[1,2,4,4]` 和 V `[1,2,4,4]`。第 5 个 Token 输入为 $X_{new}: [1, 1, 8]$：

| Tensor | Prefill | Decode |
|---|---|---|
| Q | `[1,2,4,4]` | `[1,2,1,4]` |
| K Cache | `[1,2,4,4]` | `[1,2,5,4]` |
| V Cache | `[1,2,4,4]` | `[1,2,5,4]` |
| Scores | `[1,2,4,4]` | `[1,2,1,5]` |
| Output | `[1,2,4,4]` | `[1,2,1,4]` |

最后 Merge Heads 得到 `[1, 1, 8]`。Decode 时 Query 长度是 1，Key/Value 长度随生成过程增长。

**Decode 时通常不需要再对整个 Cache 做 Causal Mask**：Cache 里只有当前和过去的 Token，没有未来 Token。Prefill 一次处理多个 Token，所以需要 Causal Mask 防止读取未来信息。

## 4. 修改 MultiHeadAttention

```python
# 普通 Forward / Prefill
out = attention(x)
# Incremental Decode
out, present_kv = attention(x, past_key_value=past_kv, use_cache=True)
```

`past_key_value` 是上一轮保存的 K/V，`present_kv` 是本轮更新后的 K/V，`use_cache=True` 要求 Attention 返回更新后的 Cache。

```python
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

    def forward(self, x, past_key_value=None, use_cache=False):
        B, T, C = x.shape
        # 1. Q/K/V Projection
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        # 2. Split Heads
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        # 3. Read Past KV Cache
        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            past_len = past_k.size(-2)
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)
        # 4. Save Updated KV Cache
        present = (k, v) if use_cache else None
        # 5. Attention Scores
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        # 6. Causal Mask（Query 位置从 past_len 开始）
        key_len = k.size(-2)
        mask = torch.triu(torch.ones(T, key_len, device=x.device, dtype=torch.bool), diagonal=past_len + 1)
        scores = scores.masked_fill(mask, float("-inf"))
        # 7. Softmax
        attn_weights = torch.softmax(scores, dim=-1)
        # 8. Attention × V
        out = attn_weights @ v
        # 9. Merge Heads
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        # 10. Output Projection
        out = self.out_proj(out)
        if use_cache:
            return out, present
        return out
```

为什么是 `diagonal = past_len + 1`？

- Decode：`past_len = 4`、`T = 1`、`key_len = 5`，Mask 为 `[1, 5]`，`diagonal = 5`，不屏蔽任何位置；新 Token 可以读取过去 4 个 Token 和自己。
- Prefill：`past_len = 0`、`T = 4`、`key_len = 4`，`diagonal = 1` 屏蔽上三角，就是普通的 Causal Mask。

## 5. 修改 TransformerBlock：让 Cache 穿过每一层

**每个 Transformer Layer 都有自己独立的 K/V**：Block 1 对应 KV Cache Layer 1，Block 2 对应 KV Cache Layer 2。

```python
class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = MultiHeadAttention(d_model, n_heads)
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

FFN 不需要 KV Cache，KV Cache 只保存 Attention 的 Key 和 Value。

## 6. 修改 MiniGPT：管理所有 Layer 的 Cache

```python
past_key_values = [(layer_0_k, layer_0_v), (layer_1_k, layer_1_v), ...]   # 每个 Block 一项
```

```python
def forward(self, input_ids, past_key_values=None, use_cache=False):
    B, T = input_ids.shape
    past_len = 0 if past_key_values is None else past_key_values[0][0].size(-2)
    assert past_len + T <= self.max_seq_len
    token_emb = self.token_embedding(input_ids)
    position_ids = torch.arange(past_len, past_len + T, device=input_ids.device)
    position_emb = self.position_embedding(position_ids)
    x = token_emb + position_emb
    presents = []
    for i, block in enumerate(self.blocks):
        layer_past = None if past_key_values is None else past_key_values[i]
        if use_cache:
            x, present = block(x, past_key_value=layer_past, use_cache=True)
            presents.append(present)
        else:
            x = block(x)
    x = self.final_ln(x)
    logits = self.lm_head(x)
    if use_cache:
        return logits, presents
    return logits
```

为什么 Position ID 从 `past_len` 开始而不是 0？Decode 时可能只输入一个新 Token，但它在原序列中的位置是 4、5、6：

```text
Prefill:  Token IDs [10, 20, 30, 40]   Position IDs [0, 1, 2, 3]
Decode:   Token ID  [50]               Position ID  [4]
```

对于可学习的位置编码，Position ID 必须正确，否则新 Token 会错用位置 0 的编码。真实模型里的 RoPE 也有同样的位置偏移问题，只不过它是对 Q/K 做与位置相关的旋转。

## 7. 实现 Cached Generation

```python
@torch.no_grad()
def generate_with_cache(model, input_ids, max_new_tokens, temperature=1.0, do_sample=False):
    assert temperature > 0
    model.eval()
    assert input_ids.size(1) + max_new_tokens <= model.max_seq_len
    # 1. Prefill: 一次处理整个 Prompt
    logits, past_key_values = model(input_ids, use_cache=True)
    generated = input_ids
    for step in range(max_new_tokens):
        next_token_logits = logits[:, -1, :] / temperature
        if do_sample:
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=1)
        # 6. Decode: 只处理新 Token
        if step < max_new_tokens - 1:
            logits, past_key_values = model(next_token, past_key_values=past_key_values, use_cache=True)
    return generated
```

和以前的 `generate()` 最大的区别：以前 `logits = model(input_ids)` 每次都把完整序列送进模型；现在 `model(next_token, past_key_values=..., use_cache=True)` 每次只送入一个新 Token。这就是 Incremental Decode。

这里的 Cache 用 `torch.cat()` 实现，适合学习原理，但每次追加都会分配新 Tensor 并复制历史内容。真实 vLLM 通常预分配 KV Cache Block，用 Block Table 避免反复复制。

## 8. 验证 KV Cache 是否正确

不要只看生成结果，还要验证**用和不用 KV Cache，模型输出是否相同**：

```python
input_ids = torch.tensor([[10, 20, 30, 40]], device=device)
model.eval()
with torch.no_grad():
    full_logits = model(input_ids)                                         # A. Full Forward
    prefill_logits, cache = model(input_ids[:, :3], use_cache=True)        # B. Prefill 前 3 个 Token
    decode_logits, cache = model(input_ids[:, 3:4], past_key_values=cache, use_cache=True)   # C. Decode 第 4 个
    diff = (full_logits[:, 3, :] - decode_logits[:, -1, :]).abs().max()
    print("Max difference:", diff.item())    # 接近 0
```

浮点计算顺序可能带来微小误差，不一定严格为 0。两者应该一致，因为：Full Forward 在第 4 个位置可以读取前 3 个 Token；Cached Decode 读取前 3 个 Token 保存好的 K/V，再加上第 4 个 Token 的 K/V；两条路径的参数、位置编码和因果规则都相同。

然后测试生成：

```python
generated = generate_with_cache(model, torch.tensor([[10, 20, 30]], device=device), max_new_tokens=5)
print(generated)    # 类似 [10, 20, 30, 40, 50, 10, 20, 30]
```

换成新的类定义后，要用新版 `MiniGPT` 创建 `model` 并加载之前训练好的权重；参数名和 Shape 没变，可以直接 `load_state_dict()` 复用。

## 9. GPU/XPU 视角：KV Cache 到底省了什么

Prompt 长度 T，生成 N 个 Token。

**没有 KV Cache**：每次都重算完整序列，处理的序列长度之和为

$$T + (T+1) + \cdots + (T+N-1) = NT + \frac{N(N-1)}{2}$$

只看 Q/K/V Projection 的重复计算，工作量大致按 $O(NT + N^2)$ 增长。

**有 KV Cache**：Prompt 只做一次 Prefill，之后每步只算一个新 Token 的 Q/K/V，大约 $T + N$，即 $O(T + N)$。

但要注意：**KV Cache 并没有让 Decode 的 Attention 变成常数复杂度**。每个新 Query 仍然要读取所有历史 K/V，总 Attention 工作量仍是 $O(NT + N^2)$ 量级。KV Cache 省掉的是历史 Token 的重复 Projection 和前向计算，而不是读取历史 KV 的成本。

### KV Cache 显存

$$\mathrm{Memory} = 2 \times L \times B \times H_{kv} \times T \times D \times S$$

2 表示 K 和 V，L 为层数，B 为 Batch，$H_{kv}$ 为 KV Head 数，T 为缓存长度，D 为 Head Dimension，S 为每个元素的字节数。取 L = 32、B = 1、$H_{kv}$ = 8、T = 8192、D = 128、BF16（2 字节）：

$$2 \times 32 \times 1 \times 8 \times 8192 \times 128 \times 2 = 1{,}073{,}741{,}824\ \text{bytes} = 1\ \text{GiB}$$

仅一个序列的 KV Cache 就要约 1 GiB。这就是 GQA、MQA 对真实 LLM 推理很重要的原因：它们减少了 $H_{kv}$，从而减少 KV Cache 大小。

### Intel XPU：为什么 Decode 特别关注内存带宽

Decode 时 $Q: [B, H, 1, D]$，却要读取 $K, V: [B, H, T, D]$，上下文越长读取量越大，所以 Decode 经常受内存带宽限制，而不一定受算力限制。在 Intel Xe 架构上，Decode Kernel 需要考虑：

- **GRF**：保存当前计算用到的 Q、K、V、Score 和累加器；
- **SLM**：在 Workgroup 内共享数据，适合跨 Subgroup 协作；
- **Subgroup**：按 Head、Query 或 KV Tile 分配计算；
- **DPAS**：执行适合矩阵计算的块乘加；
- **Memory Coalescing**：让 KV Cache 的读取尽量连续、高效。

真实 vLLM 不会对 KV Cache 不断 `torch.cat()`，而是使用 **Paged KV Cache**：

```text
逻辑序列：     Token 0 1 2 3 4 5 6 7 ...
物理 KV Block：Block 5 → Block 2 → Block 9 → ...
```

通过 Block Table 把逻辑 Token 位置映射到物理 KV Block，可以减少内存碎片，并让不同长度的序列动态共享 GPU/XPU 内存池。这是之后研究 vLLM PagedAttention、KV Cache Offloading 和 XPU Decode Kernel 的基础。

## 10. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | Prefill 4 个 Token 后（B=1、H=2、D=4），Decode 新 Token 时 Q 和 K Cache 的 Shape？ | Q = `[1,2,1,4]`，K Cache = `[1,2,5,4]` | 新 Query 只有一个 Token；K Cache 包含之前 4 个 Token 和新 Token |
| 2 | 为什么每个 Transformer Layer 都需要独立的 KV Cache？ | 每层的 K/V Projection 权重不同，算出的 K/V 也不同 | 不同 Layer 的参数和 Hidden States 都不同，K/V 不能跨层共享 |
| 3 | 用了 KV Cache 后，Decode 还需要读取历史 K/V 吗？ | 需要，新 Query 仍然要对历史 Key 和 Value 做 Attention | KV Cache 消除的是重复计算，不是对上下文的需要 |

完成标准：
- [x] 实现支持 Cache 的 MultiHeadAttention
- [x] 修改 TransformerBlock 和 MiniGPT
- [x] 实现 `generate_with_cache()`
- [x] 验证 Full Forward 与 Cached Decode 输出一致
- [x] 理解 KV Cache 显存和 Decode 的计算特点

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp07 把每一节写成 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §6 权重复用 | 用 Phase 4–6 旧类训练的模型，`load_state_dict(strict=True)` 直接加载进新 `MiniGPT`；`use_cache=False` 时输出完全相同（差 0） |
| §3 Shape | Prefill/Decode 对比表 6 行全部一致，如 Decode Q `[1,2,1,4]`、K Cache `[1,2,5,4]`、Scores `[1,2,1,5]`、Merged `[1,1,8]` |
| §4 Mask | Prefill 得到普通上三角 Mask，Decode 不屏蔽任何位置；2 个 Token 的 Cache 上再处理 3 个 Token 时得到正确的阶梯 Mask，Prefill 2 + 3 + 3 分块的结果与一次完整 Forward 一致（9.5e-07） |
| §5/6 | 2 层对应 2 份 Cache，内容不同；Prefill 的 Position ID 为 `[0,1,2,3]`，Decode 为 `[4]`；如果 Decode 仍从位置 0 开始，logits 差 0.35，贪心生成会出错（变成 `[…,40,40,40,50,…]`） |
| §8 | Full Forward 与 Prefill 3 + Decode 1 最大差 7.2e-07；Prefill 3 后逐个 Decode 5 个 Token，最大差 1.4e-06 |
| §7 | `generate_with_cache` 得到 `[10,20,30,40,50,10,20,30]`；生成 1、5、13 个 Token 时与 Phase 6 的 `generate()` 完全相同；相同随机种子下采样（τ = 2.0）20/20 次一致；Prompt 3 + 14 > 16 时被拒绝（没有滑动窗口） |
| §9 Projection | T = 3、N = 10：每层 `k_proj` 处理的 Token 数，无缓存 75（= NT + N(N−1)/2），有缓存 12 |
| §9 Attention | 每个 Decode 步的 Query × Key 对数为 4, 5, …, 12：每一步仍要读取所有缓存的 Key |
| §9 显存 | 公式算出示例为 1,073,741,824 字节 = 1 GiB，$H_{kv}$ = 2 时为 0.25 GiB；我们模型 8 个 Token 的 fp32 Cache 实测 1024 字节，与公式一致 |
| §9 torch.cat | 5 个 Decode 步里 K Cache 的存储每步都重新分配，每次都复制历史 |
| §9 Paged Cache | 通过 Block Table `[5, 2, 3]` 把 10 个 Token 写进 Block 池再读回，与连续存储的 K 完全一致 |
| §9 计时 | CPU 8 线程、d_model 256、4 层、Prompt 512、生成 64 个 Token：无缓存 1.44 s，有缓存 0.11 s（快 12.8 倍），生成的 Token 完全相同 |
| §10 | 三道题都用代码验证 |

补充说明：
- 课程把有缓存时的 Projection 工作量记为 $T + N$；`generate_with_cache` 实际是 $T + N - 1$，因为最后生成的那个 Token 不会再送回模型（循环跳过了最后一次 Decode）。
- 这个 Cache 不能超过 `max_seq_len`（不像 Phase 6 的 `generate()` 有滑动窗口），Prompt 加新 Token 必须放得进 16 个位置。

## 下一步：[Phase 08 — GQA（Grouped Query Attention）](phase08_gqa.md)

有了 Basic MHA + KV Cache，就可以从 $H_q = 8, H_{kv} = 8$ 改成 $H_q = 8, H_{kv} = 2$：

1. 为什么多个 Query Head 可以共享同一组 KV Head？
2. GQA 如何降低 KV Cache 显存？
3. Tensor Shape 如何从 `[B,8,T,D]` 变成 `[B,2,T,D]`？
4. Attention Kernel 如何处理 Query Head 到 KV Head 的映射？
5. 为什么 GQA 对 Qwen、Llama 和现代 LLM Decode 特别重要？
