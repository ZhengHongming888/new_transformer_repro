[English](../english/part7_phase04_qwen_hybrid_attention.md) | **中文**

# Part 7 / Phase 04 — Qwen Hybrid Attention：Gated DeltaNet + Gated Attention

> 对应实验：[`part7_exp04_qwen_hybrid.py`](../../experiments/part7_phase4_qwen_hybrid/part7_exp04_qwen_hybrid.py)，运行结果：[`part7_exp04_qwen_hybrid.log`](../../result_logs/part7_exp04_qwen_hybrid.log)。
> Track B（MiniQwen）的第一个阶段，对应课程的"Part 7 Phase 5：Qwen Hybrid Attention Architecture"：课程从 Phase 3 直接进入了 Phase 5，原本预告为 Phase 4 的 Gated DeltaNet 深入讲解没有给出；因此本仓库的这一阶段同时实现并验证了 Hybrid 架构所需要的 Gated DeltaNet。新增共享代码：[`minigpt/qwen.py`](../../minigpt/qwen.py)：`GatedDeltaNet`（Short Convolution、递归形式和 Chunkwise 形式的 Gated Delta Rule、带 Gate 的输出 Norm）、`GatedAttention`（GQA + q / k Norm + 部分 RoPE + Output Gate）和 `MiniQwen`（任意 `G` / `A` 布局，一个 Cache 同时管理 KV 和递归 State）。两个模块按 Qwen3.6 的尺寸构建时，Tensor Shape 与 Qwen3.6-35B-A3B 的 Checkpoint 完全一致（[Phase 01](part7_phase01_architecture_evolution.md)）。

课程上一阶段介绍了 **Gated DeltaNet（GDN）**：它用一个固定大小的矩阵 State 压缩历史信息，而不是像标准 Attention 那样保存每个 Token 的完整 K / V。这一阶段要回答一个更关键的问题：**既然 GDN 可以用固定大小的 State 处理历史信息，为什么 Qwen 还需要 Full Attention？为什么不把所有 Attention Block 都换成 GDN？** 核心答案是：两者的信息处理能力不同。GDN 擅长高效地积累和更新历史信息；Full Attention 能直接访问历史 Token 的具体表示。Hybrid 架构在计算效率和长距离信息检索能力之间取得平衡。

## 1. 为什么要 Hybrid，而不是全 GDN？

**Full Attention：保留历史 Token，按需检索**：每个历史 Token 都有自己的 K / V；当前 Query 可以和所有历史 Key 计算相似度；能精确访问很久以前的某个 Token；Decode 时随上下文增长，要读取的 KV Cache 越来越多。**Gated DeltaNet：把历史压缩进递归 State**：不保存每个 Token 的完整 K / V；通过 Delta Rule 不断更新矩阵 State；Decode 时只读取并更新固定大小的 State；但历史被压缩了，不能像 Full Attention 那样任意访问每个历史 Token 的独立表示。

可以把它们理解为两种记忆：Full Attention 像一本保留全部原始记录的数据库，可以查找任意一条；GDN 像一个持续更新的压缩记忆矩阵，存储从历史中学到的信息，但不保证能完整还原每一条记录。所以 Hybrid 有意义：**GDN 负责高效处理大量历史，Full Attention 定期提供直接的全局 Token 到 Token 的检索。**

## 2. Qwen3.6-35B-A3B 的真实 Block Layout

总参数 35 B，激活参数 3 B，40 个 Decoder Layer，Hidden Size 2048；每 4 层组成一组，重复 10 次：GDN、GDN、GDN、Full Attention，每个 Block 后面都有自己的 MoE FFN：

```python
for group in range(10):
    for _ in range(3):
        h = gated_delta_net(h)
        h = moe(h)
    h = gated_attention(h)
    h = moe(h)
```

$40 = 30\ \text{GDN} + 10\ \text{Full Attention}$。注意这里的 Gated Attention 是带 Output Gate 的 Full Softmax Attention，不是 GDN，名字相似但计算方式不同。

## 3. Full Attention Block：GQA + Output Gate

| 参数 | 数值 |
|---|---:|
| Query Heads | 16 |
| KV Heads | 2 |
| Head Dimension | 256 |
| RoPE Dimension | 64 |
| GQA 比例 | 8 : 1 |

**GQA。** $X \in \mathbb{R}^{B \times T \times 2048}$，$B = 2, T = 128$：$Q$ `[2, 128, 16, 256]`，$K, V$ `[2, 128, 2, 256]`；16 / 2 = 8 个 Query Head 共享一个 KV Head（Q0–Q7 用 KV0，Q8–Q15 用 KV1）：减少了 KV Cache，同时保留 16 个 Query Head 的表达能力。

**Attention 计算。** $\text{Attention}(Q, K, V) = \text{softmax}(QK^\top/\sqrt{d_h})V$，$d_h = 256$；每个 Query Head 有自己的 Score，逻辑 Shape `[B, H_q, T, T]` = `[2, 16, 128, 128]`；输出 $O$ `[2, 128, 16, 256]`。

**额外的 Output Gate。** Qwen 还会生成一个 Gate：$Z = W_z X$，$O_\text{gated} = O \odot \sigma(Z)$，再做 $Y = W_o O_\text{gated}$。Attention 决定从历史中读什么，Gate 根据当前 Token 自适应地决定读到的结果有多少传递给后面的网络。GDN 的 Gate 参与 State 的遗忘和更新；Gated Attention 的 Output Gate 调节 Attention 的结果：两者不是同一个概念。

## 4. GDN Block 与 Full Attention Block 的 State / Cache

**Full Attention：KV Cache。** 每个 Token、每层的 KV 元素数 $M_{KV/\text{token}} = 2 H_{kv} D_h = 2 \times 2 \times 256 = 1024$；10 层 10,240 个；BF16 下 20,480 字节，即每条序列每个历史 Token 约 20 KB（不含元数据和对齐）；上下文 262,144 时 $20\,\text{KB} \times 262144 \approx 5$ GB（单条序列、全部按 BF16 保存的量级估算）。

**GDN：递归 State。** Head 配置：16 个 Q / K Head、32 个 V Head，Q / K Head 维度 128，V Head 维度 128。每个 V Head 一个 State $S_h \in \mathbb{R}^{128 \times 128}$；32 个 Head 为 $S \in \mathbb{R}^{32 \times 128 \times 128}$，共 $524{,}288$ 个元素，FP32 下每层每条序列 2 MB；30 层 60 MB，还不包括 Short Convolution State 和运行时开销。

| 对比 | Full Attention | GDN |
|---|---|---|
| 历史存储 | 每个 Token 的 K / V | 固定大小的矩阵 State |
| 随上下文增长 | 线性增长 | 递归 State 不随 T 增长 |
| 历史检索 | 直接访问历史 K / V | 从压缩 State 中读取 |
| Decode | 读取历史 KV | 读取并更新 State |
| Cache 类型 | KV Cache | Recurrent State + Conv State |

State 不随上下文增长，不等于不需要内存，也不代表完整保留了所有历史信息。

## 5. Prefill vs Decode

**Prefill**，例如 $X$ `[2, 4096, 2048]`：GDN 层依次是 Q / K / V Projection → Short Conv → Chunkwise Delta Rule → 更新递归 State；Gated Attention 层是 Q / K / V Projection → $QK^\top$ → Causal Softmax → 更新 KV Cache；然后 MoE → 下一个 Block。Full Attention 可以用 FlashAttention 式的 Tiling，避免显式构造 $T \times T$ 矩阵。GDN 不能简单地把所有 Token 当成互相独立的矩阵乘法，因为 State Update 有时间依赖 $S_t = f(S_{t-1}, q_t, k_t, v_t)$；逐 Token 执行会形成串行瓶颈。所以 GDN 的 Prefill 采用 **Chunkwise 并行算法**：把长序列切成 Chunk，在 Chunk 内计算局部 Token 交互，计算 Chunk 对输入 State 的变换，把 State 传给后面的 Chunk，用块内矩阵运算提高并行度。GDN 不是一个简单的 PyTorch for 循环，高性能实现需要专门的 Chunkwise Kernel。

**Decode**：处理完 4,096 个 Prompt Token 后只生成一个新 Token（$q_\text{len} = 1$）：Full Attention 的 $Q$ `[B, 1, 16, 256]` 要读取 $K, V$ `[B, 4096, 2, 256]` 并追加 Cache；GDN 取 $S_{t-1}$ `[B, 32, 128, 128]` 和当前 Token 的 Q / K / V，执行一次 Delta Update $S_t = f(S_{t-1}, q_t, k_t, v_t)$，State 不会因为 4,096 变成 4,097 而变大。Full Attention 每生成一个 Token 都要访问越来越长的 KV Cache；GDN 只更新固定大小的 State；Hybrid 两种操作都要做，分别维护两种 Cache。

## 6. GPU / XPU 执行

| Kernel | 主要计算 | 可能的硬件映射 |
|---|---|---|
| QKV Projection | GEMM | DPAS / Matrix Engine |
| Short Conv | Depthwise Conv | SIMD / Vector |
| Q / K Normalization | Reduction | Subgroup |
| Delta State Update | Matrix-vector + Rank-1 Update | 视 Tile 而定：SIMD / DPAS |
| Gated Attention | $QK^\top$ + Softmax + $PV$ | DPAS + Online Softmax |
| Output Gate | Elementwise | SIMD |
| MoE Routing | Top-k | Reduction / Sort / Selection |
| Expert GEMM | Grouped GEMM | DPAS |

（这是按运算类型做的映射分析，不代表 Qwen 官方实现一定使用这些硬件指令。）

**GDN Decode Kernel**，一个 Head，$S$ `[128, 128]`，$k, v, q$ `[128]`：读取旧 State，$\hat v = S^\top k$（`[128, 128]ᵀ [128] → [128]`）；误差 $e = v - \hat v$；Rank-1 Update $S' = \alpha S + \beta k e^\top$（$ke^\top$：`[128, 1] × [1, 128]`）；输出 $o = S'^\top q$ `[128]`。矩阵-向量乘、Rank-1 更新、矩阵-向量乘，没有对整个历史做 Softmax。

**GRF、SLM、Subgroup、DPAS。** 把完整的 `[128, 128]` State 放进寄存器可能造成很高的 Register Pressure：要考虑 State 如何分块、每个 Subgroup 负责多少行或列、State Tile 能否留在寄存器、会不会 Spill。SLM 可以在 Workgroup 内的 Subgroup 之间共享 State Tile，但数据复制、Barrier 和占用都有成本。Subgroup 可以协作计算 $S^\top k$，不同 Lane 负责不同矩阵元素，再做 Reduction。DPAS 适合足够大的矩阵乘；Decode 的更新主要是矩阵-向量和 Rank-1 运算，不能都映射到 DPAS：Projection 和大 Tile → DPAS；小向量运算 → SIMD；State Tile → 优化 GRF、复用和访存；Prefill → 用 Chunkwise 矩阵运算增大并行粒度。这是 GDN Kernel 与 FlashAttention Kernel 的重要区别。

## 7. MiniGPT 如何演进成 MiniQwen

先做 Dense MiniQwen 验证 GDN 和 Full Attention 的正确性，再引入 MoE。

**Stage 1：Hybrid Block。** 两个 Attention 模块：`MiniGDN.forward(x, state) -> (output, new_state)`（Q / K / V Projection、Short Convolution、Gated Delta Rule）和 `MiniGatedAttention.forward(x, kv_cache) -> (output, new_kv_cache)`（Q / K / V、GQA、Causal Softmax、Output Gate）；`MiniQwenBlock` 在 `(layer_idx + 1) % 4 == 0` 时用 `MiniGatedAttention`，否则用 `MiniGDN`，后面接 FFN / MoE。

**Stage 2：教学实验配置**（不是 Qwen 的真实配置）：`vocab_size 6400, max_seq_len 1024, d_model 256, n_layers 8`，Hybrid 3 : 1，GDN `4 个 Q/K Head、4 个 V Head、head_dim 32`，Full Attention `8 个 Q Head、2 个 KV Head、head_dim 32`，Dense FFN `d_ff 1024`：第 0–2 层 GDN，第 3 层 Full Attention，第 4–6 层 GDN，第 7 层 Full Attention。

**Stage 3：把 Dense FFN 换成 MoE**，在 Hybrid Attention 验证通过之后：GDN 层 `attn_out, state = self.attention(x, state)`，Attention 层 `attn_out, kv_cache = self.attention(x, kv_cache)`；`x = x + attn_out`；`x = x + self.moe(self.ffn_norm(x))`。真正的工程实现还要处理 Attention Norm、残差、Batch / Sequence 维度、Cache Slot、Padding 和 Continuous Batching。

## 8. 本阶段的验证

| 测试 | 验证目标 |
|---|---|
| GDN Reference | 顺序递归与 PyTorch 参考实现一致 |
| GDN Prefill | Chunkwise 与逐 Token 输出一致 |
| Attention | GQA 与普通 Attention 参考实现一致 |
| Hybrid | 3 GDN + 1 Attention 的 State / Cache 更新正确 |

两个推理场景：**Prefill** 1,024 个 Token 的 Prompt，跑完 8 层，检查 GDN 递归 State、GDN 卷积 State 和 Full Attention 的 KV Cache；**Decode** 一个 Token，检查 GDN State 被原地更新、KV 长度 +1、Logits 为 `[B, 1, vocab_size]`。尤其要验证 Prefill 最后一个 Token 的 State 能否正确接到 Decode 的第一个 Token，这是 Hybrid 模型最容易出错的地方之一。

## 9. 本阶段总结

| 维度 | MiniDeepSeek | MiniQwen |
|---|---|---|
| Attention | MLA | GDN + Gated Attention |
| 记忆 | 压缩的 KV Latent | 递归 State + KV Cache |
| FFN | DeepSeekMoE | MoE |
| Attention 计算 | 压缩的 Full Attention | Linear + Full Attention |
| Decode | 读取压缩 KV | State Update + KV 读取 |
| 核心优化方向 | KV Cache 压缩 | Hybrid Attention 效率 |

## 10. `minigpt/qwen.py` 的实现

按 Qwen 的层结构实现（Tensor 名称与其 Checkpoint 相同）：

- **Gated DeltaNet**：`q, k, v = SiLU(因果 depthwise conv1d(x W_qkv))`（卷积核 4，Decode 时保留 Conv State）；q、k 按 Head 做 L2 归一化，q 乘 $1/\sqrt{d_k}$；$\beta_t = \sigma(x W_b)$；衰减 $\alpha_t = e^{g_t}$，$g_t = -e^{A_\text{log}}\,\text{softplus}(x W_a + b_{dt})$；$S_t = \alpha_t S_{t-1} + \beta_t k_t (v_t - \alpha_t S_{t-1}^\top k_t)^\top$，$o_t = S_t^\top q_t$；$y = W_o(\text{RMSNorm}(o) \odot \text{SiLU}(x W_z))$。State 用 fp32 计算。
- **Chunkwise 形式**（Prefill）：记 $\gamma_t$ 为从 Chunk 起点开始的衰减乘积，$u_t$ 为真正写入的值，则 $S_t = \gamma_t S_0 + \sum_{s \le t} (\gamma_t/\gamma_s) k_s u_s^\top$；一个 Chunk 的写入值满足单位下三角方程 $(I + A)U = \beta V - (\beta\gamma) K S_0$，其中 $s < t$ 时 $A_{ts} = \beta_t (\gamma_t/\gamma_s)\, k_t \cdot k_s$；输出 $o_t = \gamma_t S_0^\top q_t + \sum_{s \le t} (\gamma_t/\gamma_s)(q_t \cdot k_s) u_s$；State 传给下一个 Chunk。
- **Gated Attention**：`q_proj` 对每个 Head 同时输出 Query 和 Gate，q 和 k 按 Head 做 RMSNorm，RoPE 只作用于 256 维中的前 64 维，GQA，$y = W_o(\text{attention} \odot \sigma(\text{gate}))$。

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

预训练沿用 [Phase 02](part7_phase02_deepseek_architecture.md) 的设置（MiniMind 文本，打包成 512 Token，1,500 步 × Batch 8，AdamW 3e-4，在 300 篇文档上算 Held-out Loss）。三个模型都是教学配置（8 层，d 256，Dense SwiGLU 1024，共享 Embedding），只有布局不同。Decode：Batch 1，fp32，20 次的中位数；Cache 按每元素 2 字节计。

| 模型 | 参数 | Held-out Loss | 训练时间 | TPOT，512 / 4,096 | Cache，512 / 4,096 Token |
|---|---:|---:|---:|---:|---:|
| 全部 Gated Attention `AAAAAAAA` | 9.77 M | **4.311** | 11.7 分钟 | 4.55 / 7.88 ms | 1,024 / 8,192 KiB |
| **MiniQwen Hybrid `GGGAGGGA`** | 9.40 M | 4.397 | 16.0 分钟 | 4.85 / **5.29 ms** | 318 / **2,110 KiB**（KV 2,048 + State 62） |
| 全部 GDN `GGGGGGGG` | 9.27 M | 4.520 | 16.4 分钟 | 4.11 / 4.10 ms | 82 / 82 KiB |

Qwen3.6-35B-A3B，来自其配置和 Checkpoint：

| | 数值 |
|---|---|
| 布局 | `GGGA` × 10：30 层 GDN + 10 层 Gated Attention，40 层都有 MoE |
| 我们的 `GatedAttention(2048, 16, 2, 256, rotary 64)` | `q_proj [8192, 2048]`、`k_proj` / `v_proj [512, 2048]`、`o_proj [2048, 4096]`、`q_norm` / `k_norm [256]` = Checkpoint；27,263,488 个参数 |
| 我们的 `GatedDeltaNet(2048, 16, 32, 128, 128)` | `in_proj_qkv [8192, 2048]`、`in_proj_z [4096, 2048]`、`in_proj_b` / `in_proj_a [32, 2048]`、`conv1d [8192, 1, 4]`、`A_log` / `dt_bias [32]`、`norm [128]`、`out_proj [2048, 4096]` = Checkpoint；33,718,464 个参数 |
| KV Cache | 每 Token 每层 1,024 个元素；每 Token 20,480 字节；262,144 Token 时 5.00 GiB（如果 40 层都是 Full Attention 则为 20 GiB） |
| GDN State | S `[32, 128, 128]`，fp32 每层 2.0 MiB，30 层 60 MiB，另加 Conv State `[8192, 3]` 每层 48 KiB（共 1.41 MiB） |
| 每生成一个 Token | 30 层 GDN 读写 120 MiB 的 State；10 层 Attention 读取的 KV 只有在缓存超过 **6,144** 个 Token 后才更大 |

![part7 exp04 Qwen hybrid](../figures/part7_exp04_qwen_hybrid.png)

| 小节 | 实测 |
|---|---|
| §1 | 把 N 个 Key / Value 写进一个 32 × 32 的 Delta-rule State 再读回：随机单位 Key 下 N = 8 / 16 / 32 / 64 / 128 的相对误差为 0.267 / 0.484 / 0.718 / 0.954 / 1.189；Key 正交（N ≤ 32）时精确（4e-16）；State 的秩为 min(N, 32)。对缓存的 Key / Value 做 Softmax Attention：所有 N 的误差都 ≤ 0.001 |
| §3 | X `[2, 128, 2048]` → q_proj `[2, 128, 16, 512]` = Query + Gate `[2, 128, 16, 256]`；K、V `[2, 128, 2, 256]`；Scores `[2, 16, 128, 128]`；O `[2, 128, 16, 256]`；Query Head → KV Head `[0]*8 + [1]*8`；RoPE 作用于 256 维中的 64 维 |
| §5 | Chunkwise（Chunk 16 / 64 / 128）与逐 Token 对比，float64，T 512：输出 ≤ 3.9e-16，最终 State ≤ 2.0e-15；Chunkwise Prefill 快 12–15 倍（T 4,096：289.5 → 24.0 ms）；MiniQwen：64 Token 的 Chunkwise Prefill + 16 步递归 Decode 与一次 80 Token 的前向相差 1.7e-13 |
| §6 | 我们的递归 Kernel 与 Qwen 的顺序（$e = v - \alpha S^\top k$）完全一致；课程的顺序（$e = v - S^\top k$，再 $\alpha S + \beta k e^\top$）只有在 $\alpha = 1$ 时才相同。每个 Head 每个 Token 131,072 FLOPs，对应 128 KiB 的 State 读写：1.0 FLOP / 字节，受带宽限制 |
| §7 | 把 MoE FFN（1 共享 + 15 路由 × 256，top-3）换进 MiniQwen：28.3 M 参数，前向 `[2, 32, 6400]`，Attention 不变 |
| §8 | 四个测试：GDN 递归与显式单 Head Kernel 相差 0.0；Chunkwise 与逐 Token 2.2e-16；Gated GQA 与 `scaled_dot_product_attention` 1.9e-16；训练好的 Hybrid，Prefill 1,024 个 Token：6 个 State `[1, 4, 32, 32]` + Conv State `[1, 384, 3]`，KV Cache 长度 1,024；Decode 1 个：所有 State 都被更新、Shape 不变，KV 长度 1,025，Logits `[1, 1, 6400]`；交接结果与一次 1,025 Token 的前向相差 4.8e-6（fp32） |

结论：
- **State 有硬性容量，Cache 没有。** 一个 32 × 32 的 Delta-rule State 最多保存 32 个独立的关联（它的秩），Key 正交时精确，否则干扰越来越大（8 个随机 Key 时相对误差已有 0.27）；对缓存的 Key / Value 做 Softmax Attention，128 个都能几乎精确地取回。这就是课程说的"数据库 vs 压缩记忆"。
- **质量随 Full Attention 的比例变化。** 在相同数据上，全 Attention 达到 4.311，3 : 1 Hybrid 4.397，全 GDN 4.520：8 层中放 2 层 Attention，就追回了 GDN 与 Full Attention 之间 59% 的差距。
- **Cache 的变化方向正好相反。** 4,096 Token 时 Hybrid 需要 2,110 KiB（比全 Attention 的 8,192 KiB 少 3.9 倍），全 GDN 恒为 82 KiB；Decode TPOT 为 5.29 ms，全 Attention 7.88 ms，全 GDN 4.10 ms，且 GDN 的 TPOT 不随上下文增长。对 Qwen3.6 来说，Hybrid 布局意味着 262 K Token 时 KV 只要 5 GiB 而不是 20 GiB。
- **我们的模块就是 Qwen 的层。** 按 Qwen3.6 的尺寸构建时，两个模块的每个 Tensor Shape 都与 Checkpoint 相同，参数量与 Phase 01 的公式一致（27.26 M 和 33.72 M）。
- **Chunkwise Prefill 精确且快得多。** 基于三角方程的 Chunk 形式与逐 Token 递归一致到 1e-15，在 CPU 上快 12–15 倍；Prefill → Decode 的 State 和 KV Cache 交接完全正确。
- **GDN Decode 是受内存限制的 Kernel。** 每字节 State 只有 1 FLOP：需要的是分块和寄存器 / SLM 管理，而不是 DPAS。对 Qwen3.6，每个 Token 120 MiB 的 State 读写，在约 6 K Token 以内比读 KV Cache 还贵；Hybrid 的收益在长上下文。
- **课程的 Decode 公式把衰减放错了位置**：它用未衰减的 State 计算误差；Qwen / Gated DeltaNet 论文是先衰减。两者只有在不遗忘（$\alpha = 1$）时一致。
- **在这台 CPU 上训练更慢**：T = 512 时 GDN 模型要 16 分钟，全 Attention 11.7 分钟，因为 Chunk 循环和三角求解是 Python 层面的；在 GPU / XPU 上，这正是专门的 Chunkwise Kernel 要解决的问题。

## 下一步：[Part 7 / Phase 05 — Advanced MoE](part7_phase05_advanced_moe.md)

Phase 05 和 06：先是 Advanced MoE，然后是 MTP：Router（Top-k、Expert 选择、路由权重）、共享 Expert 与路由 Expert、细粒度 Expert 与 Grouped GEMM、Expert Parallelism 与 Token Dispatch / Combine、Multi-Token Prediction、利用 MTP 做 Speculative Decoding，以及 Intel XPU 上的 MoE Dispatch、Grouped GEMM 和通信优化。
