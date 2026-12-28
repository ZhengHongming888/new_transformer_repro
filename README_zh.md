# new_transformer_repro

[English](README.md) | **中文**

从零用 PyTorch 实现一个 Decoder-only Transformer（MiniGPT），目标是理解每一行代码背后的数学、Tensor Shape 与执行原理。

每个 Phase 一份文档：

| 文档 | 内容 |
|---|---|
| [`phase00_overview_roadmap.md`](docs/chinese/phase00_overview_roadmap.md) | 总览：MiniGPT 结构、模型配置、完整代码预览、训练、GPU 视角、学习路线 |
| [`phase01_tensor_fundamentals.md`](docs/chinese/phase01_tensor_fundamentals.md) | Phase 1：Embedding、nn.Linear、第一个实验与练习 |
| [`phase02_multi_head_self_attention.md`](docs/chinese/phase02_multi_head_self_attention.md) | Phase 2 Multi-Head Self-Attention (MHA)：Q/K/V、QKᵀ、√d_k、Softmax、Causal Mask、手写 MHA、实验 A/B/C |
| [`phase03_transformer_block.md`](docs/chinese/phase03_transformer_block.md) | Phase 3 Transformer Block：Residual、LayerNorm、Pre-LN vs Post-LN、FFN / GELU、完整 Block、FLOPs 对比 |
| [`phase04_complete_minigpt.md`](docs/chinese/phase04_complete_minigpt.md) | Phase 4 Complete GPT：Token / Position Embedding、ModuleList、Final LN、LM Head、完整 MiniGPT、Weight Tying |
| [`phase05_minigpt_training.md`](docs/chinese/phase05_minigpt_training.md) | Phase 5 Training：Input/Target Shift、CrossEntropyLoss、Backprop、AdamW、zero_grad、训练循环 |
| [`phase06_inference_generate.md`](docs/chinese/phase06_inference_generate.md) | Phase 6 Autoregressive Inference：generate()、Argmax / Sampling / Temperature、Context Window、Prefill vs Decode、KV Cache、GQA Shape |
| [`phase07_kv_cache.md`](docs/chinese/phase07_kv_cache.md) | Phase 7 KV Cache From Scratch：支持 Cache 的 MHA / Block / MiniGPT、past_len 的 Mask 与位置、generate_with_cache()、计算量与显存模型、Paged KV |
| [`phase08_gqa.md`](docs/chinese/phase08_gqa.md) | Phase 8 GQA From Scratch：MHA / GQA / MQA、Head 映射、repeat_kv()、支持 KV Cache 的 GroupedQueryAttention、KV Cache 显存、Direct GQA Kernel |
| [`phase09_rope.md`](docs/chinese/phase09_rope.md) | Phase 9 RoPE：二维旋转、相对位置推导、D/2 组频率、apply_rope()、RoPE 与 GQA + KV Cache、Kernel 视角 |
| [`phase10_modern_gpt.md`](docs/chinese/phase10_modern_gpt.md) | Phase 10 Modern GPT：RMSNorm、SwiGLU、GQA + RoPE Block、带权重共享的 ModernGPT、Shape 全流程、硬件映射、集成测试 |

## 环境

所有实验都在一个长期运行的 Docker 容器 `new_transformer` 里做（CPU，PyTorch 2.5.1），仓库目录挂载到容器的 `/work`。

```bash
./container.sh build      # 构建镜像 new-transformer:cpu
./container.sh start      # 启动容器（已存在则复用，--restart unless-stopped）
./container.sh exec python experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py
./container.sh shell      # 进入交互 shell
./container.sh status
```

## 实验记录

| # | Phase | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| 01 | 1 Tensor 基础 | [`exp01_embedding_linear.py`](experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py) | Embedding 是查表 `x[b,t]=E[id]`；Linear 是 `y = xWᵀ + b`，W 形状 `[out, in]`；3 道 shape 练习 | ✅ [log](result_logs/exp01_embedding_linear.log) |
| 02 | 2 Multi-Head Self-Attention (MHA) | [`exp02_multi_head_attention.py`](experiments/phase2_multi_head_self_attention/exp02_multi_head_attention.py) | 按 Phase 2 课程原样复现：第 4–8 节全部算例、9.3 手写 `MultiHeadAttention`、9.2 shape 表、9.4 测试、第 11 节实验 A/B/C；与 SDPA 误差 1.2e-7 | ✅ [log](result_logs/exp02_multi_head_attention.log) |
| 03 | 3 Transformer Block | [`exp03_transformer_block.py`](experiments/phase3_transformer_block/exp03_transformer_block.py) | Pre-LN Block 三种公式一致；残差 Jacobian = I + ∂F/∂x，50 层无残差梯度消失；LayerNorm 手算；Pre/Post-LN 对比；FFN 逐 Token 独立、GELU = xΦ(x)；FlopCounter 实测 Attention 与 FFN 交叉点 T = 2C | ✅ [log](result_logs/exp03_transformer_block.log) |
| 04 | 4 Complete GPT | [`exp04_minigpt.py`](experiments/phase4_complete_gpt/exp04_minigpt.py) | 课程 MiniGPT `[2,4]→[2,4,100]`；Embedding 查表与 Broadcasting；无位置编码时 1 层分不出顺序；ModuleList vs list；参数量 3488；端到端因果；Weight Tying 省 800 参数 | ✅ [log](result_logs/exp04_minigpt.log) |
| 05 | 5 Training | [`exp05_training.py`](experiments/phase5_training/exp05_training.py) | CE 手算 0.417 与三种实现一致；AdamW 首步手算一致；不清零梯度翻倍；课程训练循环 Loss 4.70→0.51，`[10,20,30,40]→50`（5 个种子 5/5）；2000 步 Loss 0.005 | ✅ [log](result_logs/exp05_training.log) · [loss 图](docs/figures/exp05_training_loss.png) |
| 06 | 6 Autoregressive Inference | [`exp06_generate.py`](experiments/phase6_autoregressive_inference/exp06_generate.py) | 课程 `generate()`；采样频率与 Temperature 熵；Context Window 滑动；KV Cache Decode 与完整重算一致（7.2e-7），K/V Projection 25→7；GQA Shape；发现 Phase 5 的 block_size 4 使位置编码 ≥4 行未训练，两种解法均验证 | ✅ [log](result_logs/exp06_generate.log) |
| 07 | 7 KV Cache | [`exp07_kv_cache.py`](experiments/phase7_kv_cache/exp07_kv_cache.py) | 课程的 Cache 版 MHA/Block/MiniGPT 可直接加载 Phase 4–6 权重；Decode Shape；`diagonal=past_len+1` Mask（含分块 Prefill）；完整与缓存最大差 1.4e-6；`generate_with_cache` 与 `generate()` 一致；k_proj Token 数 75→12；1 GiB 显存公式；CPU 快 12.8 倍 | ✅ [log](result_logs/exp07_kv_cache.log) |
| 08 | 8 GQA | [`exp08_gqa.py`](experiments/phase8_gqa/exp08_gqa.py) | `repeat_kv` 映射与复制；课程 `GroupedQueryAttention` 与 SDPA `enable_gqa` 一致，Hkv = Hq 时与 Phase 7 MHA 完全相同；压缩 Cache `[1,1,5,4]`；缓存 Decode 差 9.5e-7；KV 显存 ∝ Hkv（课程表格差 2 倍）；Direct GQA 1.44 ms vs `repeat_kv` 47.85 ms | ✅ [log](result_logs/exp08_gqa.log) |
| 09 | 9 RoPE | [`exp09_rope.py`](experiments/phase9_rope/exp09_rope.py) | $R_m^TR_n = R_{n-m}$，(5,8)/(10,13)/(100,103) Score 相同；`apply_rope` 等价于分块对角旋转与复数乘法；交错式与 rotate_half 两种布局；RoPE + GQA + KV Cache 差 2.4e-7，两个经典 Bug 都能测出；平移不变；用长度 4 训练可生成 23 个 Token（5/5 种子） | ✅ [log](result_logs/exp09_rope.log) |
| 10 | 10 Modern GPT | [`exp10_modern_gpt.py`](experiments/phase10_modern_gpt/exp10_modern_gpt.py) | RMSNorm 与 `torch.nn.RMSNorm` 一致；SwiGLU Shape 与 1.5 倍参数；13 行 Shape 表；FLOPs 分布（Prefill 中 SwiGLU 占 62%）；任意切分点完整与缓存 Decode 差 ≤ 1.9e-6；发现 Phase 7/8 的返回约定会在 Batch 为 2 时悄悄算错 | ✅ [log](result_logs/exp10_modern_gpt.log) |

每个实验都带 `assert` 自检，末行打印 `EXPnn PASS` 才算成功，成功后再提交。

## 目录

```
Dockerfile          python:3.12-slim + torch 2.5.1 (CPU) + numpy + pytest + matplotlib
container.sh        build / start / exec / shell / status
experiments/        按 phase 分目录的实验脚本
result_logs/        每个实验的运行输出
docs/english/       每个 Phase 的英文文档（phaseNN_*.md）
docs/chinese/       每个 Phase 的中文文档
docs/figures/       实验生成的图（中英文共用）
```
