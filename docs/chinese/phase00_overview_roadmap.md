[English](../english/phase00_overview_roadmap.md) | **中文**

# Phase 00 — 总览与学习路线

> 选择：版本 = basic，技术栈 = PyTorch，目标 = understand。
> 原则：**先理解数学 → 手推 Tensor Shape → 自己写代码 → 验证结果 → 分析 GPU/XPU 执行**。每个阶段都要能独立运行和验证。

## 1. 我们要写什么

不一开始就复现 Qwen3.6、DeepSeek 或 GPT-4，而是先用 PyTorch 从零实现一个 **GPT-style Decoder-only Transformer（MiniGPT）**。
这样能真正看清每个 Tensor 怎么变化、Attention 怎么计算、GPU 怎么执行，以及模型如何生成下一个 Token。

```
Input Tokens            [I, love, AI]
      │
Token Embedding + Position Embedding      [B, T, d_model]
      │
┌──────────── Transformer Block × N ─────────────┐
│  Masked Multi-Head Self-Attention              │
│  Feed Forward Network (MLP)                    │
│  Residual Connection + LayerNorm               │
└────────────────────────────────────────────────┘
      │
Final LayerNorm + LM Head                  [B, T, vocab_size]
      │
Logits → Softmax → Sampling                预测下一个 Token
```

Stage 1 实现：Decoder-only、Causal Self-Attention、Multi-Head Attention、FFN、Residual、LayerNorm、Next Token Prediction。
暂不实现：GQA、MoE、RoPE、KV Cache（留到 Stage 2）。

## 2. 模型配置

| Parameter | Value | 含义 |
|---|---:|---|
| vocab_size | 10000 | 词表大小 |
| d_model | 256 | Hidden Dimension |
| n_heads | 8 | Attention Heads |
| head_dim | 32 | 每个 Head 的维度 |
| n_layers | 4 | Transformer Blocks |
| max_seq_len | 512 | 最大序列长度 |
| batch_size | 2 | Batch Size |

$$d_{model} = n_{heads} \times head_{dim} = 8 \times 32 = 256$$

输入 `input_ids.shape = [2, 128]`（Batch = 2，Sequence Length = 128），经过 Embedding 后 `x.shape = [2, 128, 256]`。
**`[B, T, C]` 是理解 Transformer 的关键。**

## 3. 完整模型预览（后续 Phase 逐步实现并验证）

### 3.1 Causal Self-Attention

$$Q = XW_Q,\quad K = XW_K,\quad V = XW_V$$

$$\mathrm{Attention}(Q,K,V) = \mathrm{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V$$

M 是 Causal Mask：GPT 是自回归模型，预测 `love` 时只能看到 `I`，不能提前看到后面的词。

```python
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

    def forward(self, x):
        B, T, C = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)
```

| Tensor | Shape |
|---|---|
| Input X | [2, 128, 256] |
| Q / K / V | [2, 8, 128, 32] |
| Attention Output | [2, 8, 128, 32] |
| Merged Output | [2, 128, 256] |

每个 Token 的 256 个 Feature 拆成 8 个 Head、每个 32 维，算完再合并回来。

### 3.2 Feed Forward Network

Attention 负责 Token 之间的信息交互；FFN 对**每个 Token 独立**做非线性变换（不跨 Token 交换信息）。

$$\mathrm{FFN}(x) = W_2 \cdot \mathrm{GELU}(W_1 x + b_1) + b_2,\qquad 256 \rightarrow 1024 \rightarrow 256$$

```python
class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        return self.net(x)
```

### 3.3 Transformer Block（Pre-LN）

$$x' = x + \mathrm{Attention}(\mathrm{LN}(x)),\qquad y = x' + \mathrm{FFN}(\mathrm{LN}(x'))$$

Residual Connection 提供一条 Identity Path，层数很深时梯度也能顺利回传。

```python
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
```

### 3.4 MiniGPT

```python
class MiniGPT(nn.Module):
    def __init__(self, vocab_size=10000, d_model=256, n_heads=8, n_layers=4, max_seq_len=512):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids, targets=None):
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
```

`MiniGPT()(torch.randint(0, 10000, (2, 128)))` 输出 logits `[2, 128, 10000]`：每个位置都给出整张词表的预测分数。

## 4. 训练：Next Token Prediction

| Input | Target |
|---|---|
| I | love |
| I love | machine |
| I love machine | learning |

```python
input_ids = tokens[:, :-1]
targets   = tokens[:, 1:]
logits, loss = model(input_ids, targets)
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

流程：Forward → Cross Entropy → Backward → AdamW Step → Repeat。
注意：**写出 Transformer 结构 ≠ 训练出 LLM**，后者还需要 Tokenizer、数据集、学习率调度和大量算力。

## 5. GPU/XPU 执行视角

| Operation | GPU 主要执行内容 |
|---|---|
| Q/K/V Projection | GEMM |
| QKᵀ | GEMM，`[B,H,T,D] × [B,H,D,T] → [B,H,T,T]` |
| Scale + Mask | Elementwise |
| Softmax | Reduction |
| PV | GEMM |
| Output Projection | GEMM |

Intel XPU 相关概念：DPAS（矩阵乘指令）、GRF（寄存器文件）、SLM（Workgroup 共享内存）、Subgroup、Workgroup。
高性能 Flash Attention 不会把完整的 `[B,H,T,T]` 写回 Global Memory，而是用 Tiling：`QKᵀ → Online Softmax → PV` 分块计算，减少显存流量。

## 6. 学习路线

### Stage 1 — Basic Transformer（当前）

| Phase | 内容 | 文档 | 实验 |
|---|---|---|---|
| 1 | PyTorch & Tensor 基础：Tensor、`nn.Linear`、`nn.Embedding`、矩阵乘、transpose / reshape | [phase01](phase01_tensor_fundamentals.md) | exp01 ✅ |
| 2 | Multi-Head Self-Attention (MHA)：Q/K/V、QKᵀ、Scaling、Softmax、Mask、多头拆分与合并 | [phase02](phase02_multi_head_self_attention.md) | exp02 ✅ |
| 3 | Transformer Block：FFN、Residual、LayerNorm、Pre-LN | [phase03](phase03_transformer_block.md) | exp03 ✅ |
| 4 | Complete GPT：Embedding + Blocks + LM Head → Logits | [phase04](phase04_complete_minigpt.md) | exp04 ✅ |
| 5 | Training：Next Token、Cross Entropy、Backprop、AdamW、训练循环 | [phase05](phase05_minigpt_training.md) | exp05 ✅ |
| 6 | Inference：自回归生成、Argmax / Sampling / Temperature、Prefill / Decode、KV Cache | [phase06](phase06_inference_generate.md) | exp06 ✅ |
| 7 | KV Cache From Scratch：Cache 版 MHA、每层独立 Cache、增量 Decode、Cache 显存 | [phase07](phase07_kv_cache.md) | exp07 ✅ |
| 8 | GQA From Scratch：MHA / GQA / MQA、repeat_kv、压缩 KV Cache、Direct GQA Kernel | [phase08](phase08_gqa.md) | exp08 ✅ |
| 9 | RoPE：旋转数学、相对位置、apply_rope、RoPE 与 GQA + KV Cache | [phase09](phase09_rope.md) | exp09 ✅ |
| 10 | Modern GPT：RMSNorm、SwiGLU、GQA + RoPE + KV Cache 整合 | [phase10](phase10_modern_gpt.md) | exp10 ✅ |

### Part 2 — 从零预训练一个 GPT（Pretraining a GPT from Scratch）

| Phase | 内容 | 文档 | 实验 |
|---|---|---|---|
| 1 | 用 MiniMind 数据预训练：Tokenizer、PretrainDataset、带 ignore_index 的 Cross Entropy、训练循环、Next Token 预测 | [part2_phase01](part2_phase01_pretraining_data.md) | part2_exp01 ✅ |
| 2 | Training Loop：Loss 中错位、Gradient Accumulation、AdamW、Warmup + Cosine、裁剪、bf16、Checkpoint | [part2_phase02](part2_phase02_training_loop.md) | part2_exp02 ✅ |
| 3+4 | 数据管线与 Token Packing，然后完整预训练，评估 Validation Loss / Perplexity、Checkpoint 与生成 | [part2_phase03](part2_phase03_packing_and_pretraining.md) | part2_exp03 ✅ |

### Part 3 — 监督微调（SFT）

| Phase | 内容 | 文档 | 实验 |
|---|---|---|---|
| 1+2 | SFT Dataset：Chat Template、Assistant-only Label Masking、SFTDataset | [part3_phase01](part3_phase01_sft_dataset.md) | part3_exp01 ✅ |
| 3 | SFT 训练循环：从预训练初始化、更小的 lr、AdamW、梯度累积、BF16、Warmup + Cosine、Checkpoint / 续训 | [part3_phase02](part3_phase02_sft_training_loop.md) | part3_exp02 ✅ |
| 4 | 评估与对话推理：Generation Prompt、Greedy / Temperature / Top-k / Top-p、KV Cache、记忆检查 | [part3_phase03](part3_phase03_chat_inference.md) | part3_exp03 ✅ |

### Part 4 — 高级 LLM 训练：LoRA、MoE 与知识蒸馏

| Phase | 内容 | 文档 | 实验 |
|---|---|---|---|
| 1 | LoRA：ΔW = BA、α/r 缩放、B = 0 初始化、MiniGPT 中的 LoRALinear、Merge 与 Adapter、LoRA vs Full Fine-Tuning | [part4_phase01](part4_phase01_lora.md) | part4_exp01 ✅ |
| 2 | MoE：Router、Top-k、负载均衡 Loss、Capacity、Token Dispatch、Grouped GEMM、Expert Parallelism | [part4_phase02](part4_phase02_moe.md) | part4_exp02 ✅ |
| 3 | 知识蒸馏：Soft Label、Temperature、KL、τ²、Label Mask、Teacher → Student、Hidden-State KD、Logits 缓存 | [part4_phase03](part4_phase03_distillation.md) | part4_exp03 ✅ |

### Part 5 — 构建高级 MiniGPT：整合 LoRA、MoE 与知识蒸馏

| Phase | 内容 | 文档 | 实验 |
|---|---|---|---|
| 1 | 项目设置：统一配置与模型工厂、Tensor Shape、Checkpoint 兼容性、Dense → MoE Upcycling、组件开销 | [part5_phase01](part5_phase01_project_setup.md) | part5_exp01 ✅ |
| 2 | MiniGPT + LoRA：在 Attention 中使用课程的 LoRALinear、冻结、Optimizer State、LoRA SFT、Merge、多 Adapter | [part5_phase02](part5_phase02_lora.md) | part5_exp02 ✅ |
| 3 | MiniGPT + MoE：在 Block 中使用课程的 MoEFeedForward、aux Loss、Dense → MoE Upcycling、MoE SFT vs Dense、执行耗时拆分 | [part5_phase03](part5_phase03_moe.md) | part5_exp03 ✅ |
| 4 | Teacher-Student 蒸馏：带 Shift 的 Loss、eval 与 no_grad、显存、Hidden-State KD、五组 Student | [part5_phase04](part5_phase04_distillation.md) | part5_exp04 ✅ |
| 5 | 评估与对比：Dense、LoRA、MoE 和 Student 的参数量、显存、Perplexity、FLOPs、Prefill / Decode 延迟、算子数 | [part5_phase05](part5_phase05_evaluation.md) | part5_exp05 ✅ |

### Part 6 — 偏好对齐与强化学习

| Phase | 内容 | 文档 | 实验 |
|---|---|---|---|
| 1+2 | 偏好对齐基础与 DPO：Reward Model、Reference 与 KL、DPO 推导、get_batch_log_probs、DPO 训练 vs 只对 Chosen 做 SFT | [part6_phase01](part6_phase01_preference_dpo.md) | part6_exp01 ✅ |
| 3 | PPO：Reward Model、KL Shaping、GAE、Clipped Surrogate、Critic、用可验证 Reward 与学习到的 Reward 做 PPO、Reward Hacking | [part6_phase02](part6_phase02_ppo.md) | part6_exp02 ✅ |
| 4 | GRPO：组内相对 Advantage、k3 KL、Group Sampling、Verifier vs Reward Model、Group 大小与无信号 Group | [part6_phase03](part6_phase03_grpo.md) | part6_exp03 ✅ |
| 5 | CISPO：Stop-Gradient 下的 Clipped Importance Weight、GRPO 与 CISPO 的梯度、GRPO 静音哪些 Token、GRPO vs CISPO 训练对比 | [part6_phase04](part6_phase04_cispo.md) | part6_exp04 ✅ |
| 6 | Reasoning / Thinking 训练：CoT Cold-start SFT、Outcome 与 Process Reward、学习的 PRM、Step 级 Advantage 的 RL、四个挑战 | [part6_phase05](part6_phase05_reasoning.md) | part6_exp05 ✅ |
| 7 | 整合与 Benchmark：PPO、GRPO、CISPO 共用一条 Rollout / Update Pipeline，用 Rollout 构造 DPO 数据，Training Loop 的五个陷阱，Pass@k，Rollout 与训练的时间占比，TTFT / TPOT，每个正确答案的 Token 数 | [part6_phase06](part6_phase06_integrate_benchmark.md) | part6_exp06 ✅ |

### Part 7 — 高级 Reasoning Model 架构与训练

| Phase | 内容 | 文档 | 实验 |
|---|---|---|---|
| 1 | 架构演进：依据真实配置和 Checkpoint Shape 对比 MiniGPT、DeepSeek-V3 / R1 与 Qwen3.6，参数量、KV Cache 与递归 State、两条演进路线 | [part7_phase01](part7_phase01_architecture_evolution.md) | part7_exp01 ✅ |
| 2 | DeepSeek 架构：DeepSeekMoE（细粒度、共享 Expert、V3 的 Sigmoid + Bias 路由）与 MLA（Latent Cache、Decoupled RoPE、Absorption），MiniDeepSeek v0 / v1 / v2 的预训练与消融 | [part7_phase02](part7_phase02_deepseek_architecture.md) | part7_exp02 ✅ |
| 3 | DeepSeek 推理训练：Verifier、R1-Zero 直接 RL 与 Reward Hacking、Cold Start → GRPO → Rejection Sampling → SFT v2 → Final RL（MiniDeepSeek-R1）、监控指标、Rollout 成本 | [part7_phase03](part7_phase03_deepseek_reasoning.md) | part7_exp03 ✅ |
| 4 | Qwen Hybrid Attention：按 Qwen3.6 Tensor Shape 实现的 Gated DeltaNet（递归与 Chunkwise）+ Gated Attention，State 容量与 KV Cache，Prefill / Decode 交接，MiniQwen GGGAGGGA vs 全 Attention vs 全 GDN | [part7_phase04](part7_phase04_qwen_hybrid_attention.md) | part7_exp04 ✅ |
| 5 | Advanced MoE：Router 与 Dispatch / Compute / Combine、Grouped GEMM、从 Decode 到 Prefill 的 MoE 分阶段耗时、基于真实路由的 Expert Parallelism、Capacity、无辅助 Loss 的负载均衡 | [part7_phase05](part7_phase05_advanced_moe.md) | part7_exp05 ✅ |
| 6 | MTP 与 Speculative Decoding：DeepSeek / Qwen 尺寸下的顺序与并行 MTP、错位、MTP 联合预训练、精确的 Greedy Speculative Decoding 与 Speculative Sampling、MTP + MoE 的验证成本 | [part7_phase06](part7_phase06_mtp_speculative.md) | part7_exp06 ✅ |
| 7 | Reasoning Post-training：MiniGPT / MiniDeepSeek / MiniQwen 用相同方式预训练，Reasoning SFT，再分别做 DPO、PPO、GRPO、CISPO；准确率、Pass@k、混合 Group、Clip、各 Backbone 的成本 | [part7_phase07](part7_phase07_reasoning_posttraining.md) | part7_exp07 ✅ |

### 后续阶段

- **Stage 2 Modern Transformer**：RMSNorm、RoPE、SwiGLU、GQA / MQA、KV Cache
- **Stage 3 Advanced LLM**：MoE Router、Expert Parallelism、Prefill / Decode、Continuous Batching、Speculative Decoding
- **Stage 4 GPU/XPU Kernel**：Flash Attention、Flash Decoding、KV Tile / Split-KV、DPAS / GRF / SLM、Workgroup / Subgroup 优化

建议顺序：先写完整的 Basic GPT，再把 MHA 换成 GQA、Position Embedding 换成 RoPE、FFN 换成 SwiGLU，最后研究 Flash Attention 和 XPU Kernel。
