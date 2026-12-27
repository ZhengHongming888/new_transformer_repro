# 学习路线 Roadmap

来源：ChatGPT 对话「如何编写 Transformer」（选择：版本 = basic，技术栈 = PyTorch，目标 = understand）。
原则：先理解数学 → 手推 Tensor Shape → 自己写代码 → 验证结果 → 分析 GPU/XPU 执行。

## 目标模型 MiniGPT

| 参数 | 值 |
|---|---:|
| vocab_size | 10000 |
| d_model | 256 |
| n_heads / head_dim | 8 / 32 |
| n_layers | 4 |
| max_seq_len | 512 |

结构：Token + Position Embedding → N × [Pre-LN → Causal MHA → Residual → Pre-LN → FFN(4×, GELU) → Residual] → Final LN → LM Head → Logits。

## Stage 1 — Basic Transformer（当前）

| Phase | 内容 | 实验 |
|---|---|---|
| 1 Tensor 基础 | Tensor / nn.Embedding / nn.Linear / matmul / transpose / reshape | exp01 ✅ |
| 2 Self-Attention | Q/K/V、QKᵀ、除以 √d_k、Softmax、Causal Mask（下三角）、单头 → 多头；**不调用** `F.scaled_dot_product_attention`，用 4 个 token 手算 attention 矩阵 | exp02 ✅ exp03 ✅ |
| 3 Transformer Block | FFN、Residual、LayerNorm、Pre-LN | 待做 |
| 4 Complete GPT | Embedding + Blocks + LM Head，输出 `[B, T, vocab]` | 待做 |
| 5 Training | Next-token prediction、Cross Entropy、Backprop、AdamW、训练循环 | 待做 |
| 6 Inference | 自回归生成、Temperature、Top-K / Top-P、Prefill / Decode | 待做 |

## 后续阶段

- **Stage 2 Modern Transformer**：RMSNorm、RoPE、SwiGLU、GQA / MQA、KV Cache
- **Stage 3 Advanced LLM**：MoE Router、Expert Parallelism、Prefill / Decode、Continuous Batching、Speculative Decoding
- **Stage 4 GPU/XPU Kernel**：Flash Attention、Flash Decoding、Split-KV、DPAS / GRF / SLM、Workgroup / Subgroup 优化
