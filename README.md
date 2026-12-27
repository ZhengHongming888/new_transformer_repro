# new_transformer_repro

从零用 PyTorch 实现一个 Decoder-only Transformer（MiniGPT），目标是理解每一行代码背后的数学、Tensor Shape 与执行原理。
*Build a decoder-only Transformer (MiniGPT) from scratch in PyTorch, to understand the math, tensor shapes and execution behind every line.*

学习路线来自 ChatGPT 对话「如何编写 Transformer」，原文存档在 [`docs/chatgpt_plan_raw.md`](docs/chatgpt_plan_raw.md)（Phase 1）与 [`docs/chatgpt_phase2_raw.md`](docs/chatgpt_phase2_raw.md)（含 Phase 2），整理后的路线见 [`docs/ROADMAP.md`](docs/ROADMAP.md)。

## 环境 Environment

所有实验都在一个长期运行的 Docker 容器 `new_transformer` 里做（CPU，PyTorch 2.5.1），仓库目录挂载到容器的 `/work`。
*All experiments run inside one long-lived container; the repo is mounted at /work.*

```bash
./container.sh build      # 构建镜像 new-transformer:cpu
./container.sh start      # 启动容器（已存在则复用，--restart unless-stopped）
./container.sh exec python experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py
./container.sh shell      # 进入交互 shell
./container.sh status
```

## 实验记录 Experiments

| # | Phase | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| 01 | 1 Tensor 基础 | [`exp01_embedding_linear.py`](experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py) | Embedding 是查表 `x[b,t]=E[id]`；Linear 是 `y = xWᵀ + b`，W 形状 `[out, in]`；3 道 shape 练习 | ✅ [log](logs/exp01_embedding_linear.log) |
| 02 | 2 Self-Attention | [`exp02_multi_head_attention.py`](experiments/phase2_self_attention/exp02_multi_head_attention.py) | 计划中的 SDPA 版 MHA shape 表；不用 SDPA 手写 `softmax(QKᵀ/√d_k + M)V` 与 SDPA 一致（fp32 2.4e-7，fp64 2.8e-16）；Phase 2 六个问题逐条验证；4 token 手算 attention | ✅ [log](logs/exp02_multi_head_attention.log) |
| 03 | 2 Self-Attention | [`exp03_mha_chatgpt_phase2.py`](experiments/phase2_self_attention/exp03_mha_chatgpt_phase2.py) | 按 ChatGPT Phase 2 课程原样复现：第 4–8 节全部算例、9.3 手写 `MultiHeadAttention`、9.2 shape 表、9.4 测试、第 11 节实验 A/B/C；与 SDPA 误差 1.2e-7 | ✅ [log](logs/exp03_mha_chatgpt_phase2.log) |

每个实验都带 `assert` 自检，末行打印 `EXPnn PASS` 才算成功，成功后再提交。
*Each experiment self-checks with asserts and must print `EXPnn PASS` before it is committed.*

## 目录 Layout

```
Dockerfile          python:3.12-slim + torch 2.5.1 (CPU) + numpy + pytest
container.sh        build / start / exec / shell / status
experiments/        按 phase 分目录的实验脚本
logs/               每个实验的运行输出
docs/               学习路线与原始对话
```
