# new_transformer_repro

[English](README.md) | **中文**

通过动手实践学习现代 LLM，分为七部分：

1. **[Part 1 — 从零构建一个新的 Transformer](#part-1--从零构建一个新的-transformer)**：用 PyTorch 一步步写出 Decoder-only Transformer（Tensor → Attention → Block → GPT → 训练 → 推理 → KV Cache → GQA → RoPE → 类似 Qwen/Llama 的现代 GPT），理解每一行代码背后的数学、Tensor Shape 与执行原理。
2. **[Part 2 — 从零预训练一个 GPT（Pretraining a GPT from Scratch）](#part-2--从零预训练一个-gptpretraining-a-gpt-from-scratch)**：原样使用 Part 1 的模型，在真实数据（MiniMind）上做预训练，直到它能根据 Prompt 预测下一个 Token。
3. **[Part 3 — 监督微调（SFT）](#part-3--监督微调sft)**：用 MiniMind 的对话数据、Chat Template 和只计算 Assistant 回答的 Loss，把预训练的 Base Model 变成 Assistant。
4. **[Part 4 — 高级 LLM 训练：LoRA、MoE 与知识蒸馏](#part-4--高级-llm-训练loramoe-与知识蒸馏)**：在同一个 MiniGPT 上做 LoRA 参数高效微调、稀疏 Expert 和知识蒸馏。
5. **[Part 5 — 构建高级 MiniGPT：整合 LoRA、MoE 与知识蒸馏](#part-5--构建高级-minigpt整合-loramoe-与知识蒸馏)**：在一个项目里构建、微调并对比 Dense、LoRA、MoE 和蒸馏后的 MiniGPT。
6. **[Part 6 — 偏好对齐与强化学习](#part-6--偏好对齐与强化学习)**：在 SFT 模型上做 DPO、PPO、GRPO 和 CISPO，走向 Reasoning / Thinking 模型。
7. **[Part 7 — 高级 Reasoning Model 架构与训练](#part-7--高级-reasoning-model-架构与训练)**：沿两条路线演进 MiniGPT：DeepSeek 风格（MLA、DeepSeekMoE、Reasoning RL）和 Qwen 风格（Gated DeltaNet、Hybrid Attention、MoE、MTP）的推理模型。



## Part 1 — 从零构建一个新的 Transformer

| 文档 | 内容 |
|---|---|
| [`phase00_overview_roadmap.md`](docs/chinese/phase00_overview_roadmap.md) | <sub>总览：MiniGPT 结构、模型配置、完整代码预览、训练、GPU 视角、学习路线</sub> |
| [`phase01_tensor_fundamentals.md`](docs/chinese/phase01_tensor_fundamentals.md) | <sub>Phase 1：Embedding、nn.Linear、第一个实验与练习</sub> |
| [`phase02_multi_head_self_attention.md`](docs/chinese/phase02_multi_head_self_attention.md) | <sub>Phase 2 Multi-Head Self-Attention (MHA)：Q/K/V、QKᵀ、√d_k、Softmax、Causal Mask、手写 MHA、实验 A/B/C</sub> |
| [`phase03_transformer_block.md`](docs/chinese/phase03_transformer_block.md) | <sub>Phase 3 Transformer Block：Residual、LayerNorm、Pre-LN vs Post-LN、FFN / GELU、完整 Block、FLOPs 对比</sub> |
| [`phase04_complete_minigpt.md`](docs/chinese/phase04_complete_minigpt.md) | <sub>Phase 4 Complete GPT：Token / Position Embedding、ModuleList、Final LN、LM Head、完整 MiniGPT、Weight Tying</sub> |
| [`phase05_minigpt_training.md`](docs/chinese/phase05_minigpt_training.md) | <sub>Phase 5 Training：Input/Target Shift、CrossEntropyLoss、Backprop、AdamW、zero_grad、训练循环</sub> |
| [`phase06_inference_generate.md`](docs/chinese/phase06_inference_generate.md) | <sub>Phase 6 Autoregressive Inference：generate()、Argmax / Sampling / Temperature、Context Window、Prefill vs Decode、KV Cache、GQA Shape</sub> |
| [`phase07_kv_cache.md`](docs/chinese/phase07_kv_cache.md) | <sub>Phase 7 KV Cache From Scratch：支持 Cache 的 MHA / Block / MiniGPT、past_len 的 Mask 与位置、generate_with_cache()、计算量与显存模型、Paged KV</sub> |
| [`phase08_gqa.md`](docs/chinese/phase08_gqa.md) | <sub>Phase 8 GQA From Scratch：MHA / GQA / MQA、Head 映射、repeat_kv()、支持 KV Cache 的 GroupedQueryAttention、KV Cache 显存、Direct GQA Kernel</sub> |
| [`phase09_rope.md`](docs/chinese/phase09_rope.md) | <sub>Phase 9 RoPE：二维旋转、相对位置推导、D/2 组频率、apply_rope()、RoPE 与 GQA + KV Cache、Kernel 视角</sub> |
| [`phase10_modern_gpt.md`](docs/chinese/phase10_modern_gpt.md) | <sub>Phase 10 Modern GPT：RMSNorm、SwiGLU、GQA + RoPE Block、带权重共享的 ModernGPT、Shape 全流程、硬件映射、集成测试</sub> |

| # | Phase | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| 01 | 1 Tensor 基础 | [`exp01_embedding_linear.py`](experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py) | <sub>Embedding 是查表 `x[b,t]=E[id]`；Linear 是 `y = xWᵀ + b`，W 形状 `[out, in]`；3 道 shape 练习</sub> | ✅ [log](result_logs/exp01_embedding_linear.log) |
| 02 | 2 Multi-Head Self-Attention (MHA) | [`exp02_multi_head_attention.py`](experiments/phase2_multi_head_self_attention/exp02_multi_head_attention.py) | <sub>按 Phase 2 课程原样复现：第 4–8 节全部算例、9.3 手写 `MultiHeadAttention`、9.2 shape 表、9.4 测试、第 11 节实验 A/B/C；与 SDPA 误差 1.2e-7</sub> | ✅ [log](result_logs/exp02_multi_head_attention.log) |
| 03 | 3 Transformer Block | [`exp03_transformer_block.py`](experiments/phase3_transformer_block/exp03_transformer_block.py) | <sub>Pre-LN Block 三种公式一致；残差 Jacobian = I + ∂F/∂x，50 层无残差梯度消失；LayerNorm 手算；Pre/Post-LN 对比；FFN 逐 Token 独立、GELU = xΦ(x)；FlopCounter 实测 Attention 与 FFN 交叉点 T = 2C</sub> | ✅ [log](result_logs/exp03_transformer_block.log) |
| 04 | 4 Complete GPT | [`exp04_minigpt.py`](experiments/phase4_complete_gpt/exp04_minigpt.py) | <sub>课程 MiniGPT `[2,4]→[2,4,100]`；Embedding 查表与 Broadcasting；无位置编码时 1 层分不出顺序；ModuleList vs list；参数量 3488；端到端因果；Weight Tying 省 800 参数</sub> | ✅ [log](result_logs/exp04_minigpt.log) |
| 05 | 5 Training | [`exp05_training.py`](experiments/phase5_training/exp05_training.py) | <sub>CE 手算 0.417 与三种实现一致；AdamW 首步手算一致；不清零梯度翻倍；课程训练循环 Loss 4.70→0.51，`[10,20,30,40]→50`（5 个种子 5/5）；2000 步 Loss 0.005</sub> | ✅ [log](result_logs/exp05_training.log) · [loss 图](docs/figures/exp05_training_loss.png) |
| 06 | 6 Autoregressive Inference | [`exp06_generate.py`](experiments/phase6_autoregressive_inference/exp06_generate.py) | <sub>课程 `generate()`；采样频率与 Temperature 熵；Context Window 滑动；KV Cache Decode 与完整重算一致（7.2e-7），K/V Projection 25→7；GQA Shape；发现 Phase 5 的 block_size 4 使位置编码 ≥4 行未训练，两种解法均验证</sub> | ✅ [log](result_logs/exp06_generate.log) |
| 07 | 7 KV Cache | [`exp07_kv_cache.py`](experiments/phase7_kv_cache/exp07_kv_cache.py) | <sub>课程的 Cache 版 MHA/Block/MiniGPT 可直接加载 Phase 4–6 权重；Decode Shape；`diagonal=past_len+1` Mask（含分块 Prefill）；完整与缓存最大差 1.4e-6；`generate_with_cache` 与 `generate()` 一致；k_proj Token 数 75→12；1 GiB 显存公式；CPU 快 12.8 倍</sub> | ✅ [log](result_logs/exp07_kv_cache.log) |
| 08 | 8 GQA | [`exp08_gqa.py`](experiments/phase8_gqa/exp08_gqa.py) | <sub>`repeat_kv` 映射与复制；课程 `GroupedQueryAttention` 与 SDPA `enable_gqa` 一致，Hkv = Hq 时与 Phase 7 MHA 完全相同；压缩 Cache `[1,1,5,4]`；缓存 Decode 差 9.5e-7；KV 显存 ∝ Hkv（课程表格差 2 倍）；Direct GQA 1.44 ms vs `repeat_kv` 47.85 ms</sub> | ✅ [log](result_logs/exp08_gqa.log) |
| 09 | 9 RoPE | [`exp09_rope.py`](experiments/phase9_rope/exp09_rope.py) | <sub>$R_m^TR_n = R_{n-m}$，(5,8)/(10,13)/(100,103) Score 相同；`apply_rope` 等价于分块对角旋转与复数乘法；交错式与 rotate_half 两种布局；RoPE + GQA + KV Cache 差 2.4e-7，两个经典 Bug 都能测出；平移不变；用长度 4 训练可生成 23 个 Token（5/5 种子）</sub> | ✅ [log](result_logs/exp09_rope.log) |
| 10 | 10 Modern GPT | [`exp10_modern_gpt.py`](experiments/phase10_modern_gpt/exp10_modern_gpt.py) | <sub>RMSNorm 与 `torch.nn.RMSNorm` 一致；SwiGLU Shape 与 1.5 倍参数；13 行 Shape 表；FLOPs 分布（Prefill 中 SwiGLU 占 62%）；任意切分点完整与缓存 Decode 差 ≤ 1.9e-6；发现 Phase 7/8 的返回约定会在 Batch 为 2 时悄悄算错</sub> | ✅ [log](result_logs/exp10_modern_gpt.log) |

## Part 2 — 从零预训练一个 GPT（Pretraining a GPT from Scratch）

模型就是 Part 1 的 `ModernGPT`，放在 [`minigpt/`](minigpt/) 中，供 Part 2 各阶段复用。数据：先运行一次 [`scripts/prepare_part2_data.sh`](scripts/prepare_part2_data.sh)（MiniMind Tokenizer + `pretrain_t2t_mini.jsonl` 前 3.1 万行，放进被 git 忽略的 `data/`）。

| 文档 | 内容 |
|---|---|
| [`part2_phase01_pretraining_data.md`](docs/chinese/part2_phase01_pretraining_data.md) | <sub>Part 2 Phase 1 Pretraining：MiniMind JSONL 数据、MiniMind Tokenizer（词表 6400）、带 BOS / EOS / PAD 与错位的 PretrainDataset、带 ignore_index 的 Cross Entropy、训练循环、Next Token 预测</sub> |
| [`part2_phase02_training_loop.md`](docs/chinese/part2_phase02_training_loop.md) | <sub>Part 2 Phase 2 Training Loop：MiniMind 的 Label Shift、Gradient Accumulation、AdamW、Warmup + Cosine 学习率、配合 GradScaler 的 Gradient Clipping、bf16、Checkpoint 与续训、训练显存</sub> |
| [`part2_phase03_packing_and_pretraining.md`](docs/chinese/part2_phase03_packing_and_pretraining.md) | <sub>Part 2 Phase 3+4 数据管线与 Packing，然后运行 Pretraining 并评估：BOS / EOS / PAD、Padding 浪费、Token Packing、跨文档 Attention 与文档 Mask、max_seq_len 的代价、Validation Loss 与 Perplexity、Checkpoint、生成</sub> |

| # | Phase | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| P2-01 | 1 Pretraining | [`part2_exp01_pretrain.py`](experiments/part2_phase1_pretraining/part2_exp01_pretrain.py) | <sub>课程 `PretrainDataset` 与 MiniMind 的写法 Loss 相同；Shape `[2,7]→[2,7,6400]`；466 万参数的 ModernGPT 在 3 万条 MiniMind 样本上训练 3000 步：N(0, 0.02) 初始化留出集 Loss 3.49（ppl 32.9），课程原样的 N(0,1) 共享 Embedding 为 5.45（首步 Loss 248）；`今天天气很好，我们一起去 → 公园`（p 0.84）；推理时需要加 BOS</sub> | ✅ [log](result_logs/part2_exp01_pretrain.log) · [loss 图](docs/figures/part2_exp01_pretrain_loss.png) |
| P2-02 | 2 Training Loop | [`part2_exp02_training_loop.py`](experiments/part2_phase2_training_loop/part2_exp02_training_loop.py) | <sub>对齐 Label + Loss 中错位 与 Phase 1 等价（能测出错位两次）；梯度累积与大 batch 一致（7.8e-9），但有 Padding 时不按 Token 加权会差 10%；手算 AdamW 和 MiniMind `get_lr`；用 GradScaler 演示先 unscale 再裁剪；bf16 快 1.48 倍；升级后留出集 3.464 vs 3.493，batch 256 需要更多数据；续训逐位一致</sub> | ✅ [log](result_logs/part2_exp02_training_loop.log) · [图](docs/figures/part2_exp02_training_loop.png) |
| P2-03 | 3+4 Packing 与预训练 | [`part2_exp03_packing_pretrain.py`](experiments/part2_phase3_packing_pretraining/part2_exp03_packing_pretrain.py) | <sub>512 长度 Padding 只有 40% 是真实 Token（max_len 128 截断了 73% 的文本）；课程的 `pack_documents`；EOS 不阻断 Attention，文档 Mask 与单独运行一致（2.1e-7）；T 翻倍 Attention ×4；相同计算量：Packed 1230 万 vs Padded 490 万个真实 Token，留出集 3.835 vs 4.231；`add_special_tokens=True` 不加 BOS/EOS；Checkpoint 重新加载完全一致；7/7 检查通过</sub> | ✅ [log](result_logs/part2_exp03_packing_pretrain.log) · [图](docs/figures/part2_exp03_packing_pretrain.png) |

## Part 3 — 监督微调（SFT）

从 Part 2 的 Base Model（`outputs/minigpt_pretrained.pth`，由 `part2_exp03` 生成）开始。共享代码：[`minigpt/sft.py`](minigpt/sft.py)。数据：同一个 [`scripts/prepare_part2_data.sh`](scripts/prepare_part2_data.sh) 也会下载 MiniMind `sft_t2t_mini.jsonl` 的前 2 万行。

| 文档 | 内容 |
|---|---|
| [`part3_phase01_sft_dataset.md`](docs/chinese/part3_phase01_sft_dataset.md) | <sub>Part 3 Phase 1+2 SFT Dataset：Pretraining vs SFT、MiniMind 对话数据、Chat Template、Attention Mask 与 Loss Mask、用 -100 实现 Assistant-only Labels、MiniMind 的 SFTDataset、实现 SFTDataset、Debug 表、计算视角</sub> |
| [`part3_phase02_sft_training_loop.md`](docs/chinese/part3_phase02_sft_training_loop.md) | <sub>Part 3 Phase 3 SFT 训练循环：从预训练模型初始化、为什么 lr 更小、重新初始化 AdamW、一次 SFT Step、完整脚本、按 Token 加权的 Loss、梯度累积、BF16、Warmup + Cosine LambdaLR、Checkpoint / 续训、Pretraining vs SFT、Full Fine-Tuning</sub> |
| [`part3_phase03_chat_inference.md`](docs/chinese/part3_phase03_chat_inference.md) | <sub>Part 3 Phase 4 评估与对话推理：随机 / Base / SFT 模型对比、带 Generation Prompt 的 Chat Template、自回归生成、Greedy、Temperature、Top-k / Top-p、课程的 generate()、GPU / XPU 上的 KV Cache</sub> |

| # | Phase | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| P3-01 | 1+2 SFT Dataset | [`part3_exp01_sft_dataset.py`](experiments/part3_phase1_sft_dataset/part3_exp01_sft_dataset.py) | <sub>真实 Chat Template（总会插入空 think 块）；逐 Token 的 Labels；Masked CE 公式，被忽略位置的 logits 梯度为 0 但 User Embedding 仍有梯度；5 千条样本上对比课程与 MiniMind 的 `generate_labels`（`<\|im_end\|>\n`、被截断的回答：512 长度下 6.2% 的样本没有任何 Label）；`[4,512]→[4,512,6400]`；Masking 不改变 FLOPs；SFT 之前的 Base Model</sub> | ✅ [log](result_logs/part3_exp01_sft_dataset.log) |
| P3-02 | 3 SFT 训练循环 | [`part3_exp02_sft_training.py`](experiments/part3_phase2_sft_training/part3_exp02_sft_training.py) | <sub>4 组 × 1500 步：Base lr 5e-5 / 3e-4 / 1e-5 与随机初始化 lr 3e-4，SFT val 与预训练 val（遗忘）：2.63 / 1.98 / 3.29 / 2.59，预训练 val 3.82 → 4.27 / 4.80 / 4.03；重新初始化 AdamW；38/38 个张量有梯度；按 Token 加权的梯度累积 1.55e-07 vs 1.95e-02；课程的 LambdaLR 第 1 步 lr 为 0、超过终点后回升；带 Scheduler 的续训逐位一致；SFT 前后对话，46/50 以 `<\|im_end\|>` 结束</sub> | ✅ [log](result_logs/part3_exp02_sft_training.log) |
| P3-03 | 4 评估与对话推理 | [`part3_exp03_chat_inference.py`](experiments/part3_phase3_chat_inference/part3_exp03_chat_inference.py) | <sub>SFT val Loss 随机 8.81 / Base 5.04 / SFT 1.98；真实模板 vs 简化 Header vs 不加 Generation Prompt（EOS 46 / 39 / 41，共 50）；完整 Forward == KV Cache；Greedy 有 50/100 循环；Temperature 表；top-p 0.9 保留 1–450 个候选；课程的 generate() 连 Prompt 一起返回；KV Cache 快 4.0 倍；记忆：共享 8-gram 39.5% vs 30.2%，身份回答 6/96</sub> | ✅ [log](result_logs/part3_exp03_chat_inference.log) |

## Part 4 — 高级 LLM 训练：LoRA、MoE 与知识蒸馏

从 Part 2 的 Base Model 和 Part 3 的 SFT 数据开始。共享代码：[`minigpt/lora.py`](minigpt/lora.py)、[`minigpt/moe.py`](minigpt/moe.py)。

| 文档 | 内容 |
|---|---|
| [`part4_phase01_lora.md`](docs/chinese/part4_phase01_lora.md) | <sub>Part 4 路线图；Phase 1 LoRA：为什么需要 LoRA、ΔW = BA 与 256 倍的参数缩减、带 α/r 的 Forward、rank(BA) ≤ r、B = 0 初始化、课程的 LoRALinear、MiniGPT 中的目标模块、训练流程、GPU / XPU 开销、Merge Adapter、练习</sub> |
| [`part4_phase02_moe.md`](docs/chinese/part4_phase02_moe.md) | <sub>Phase 2 MoE：为什么需要 MoE、Expert + Router、Softmax / Top-k / 重新归一化、总参数与激活参数、Tensor Shape、课程的 MoEFeedForward、Load Balancing 与辅助 Loss、Expert Capacity、用 Prefix Sum 做 Token Dispatch、Grouped GEMM、Intel Xe 映射、Expert Parallelism、MoE vs Dense、MiniMind 的 MOEFeedForward</sub> |
| [`part4_phase03_distillation.md`](docs/chinese/part4_phase03_distillation.md) | <sub>Phase 3 知识蒸馏：为什么蒸馏、Hard Label 与 Soft Label、共享词表、Temperature、KL Divergence = 对 Soft Target 的 CE、τ² 系数、F.kl_div 参数顺序与 batchmean、带 -100 Mask 的 Soft + Hard Loss、训练循环、Hidden-State Distillation、GPU / XPU 显存与离线 Logits 缓存</sub> |

| # | Phase | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| P4-01 | 1 LoRA | [`part4_exp01_lora.py`](experiments/part4_phase1_lora/part4_exp01_lora.py) | <sub>参数计算（256 倍 / 16 倍）；Shape、rank(ΔW) = 8；B = 0 时与 Base logits 相同，A 的梯度先为 0，A = B = 0 永远学不动；课程的 LoRALinear 若不冻结整个 Base 会留下 510 万可训练参数；Full FT 更新的 SVD：Rank 8 内 27% 能量；6 组 LoRA SFT 对比 Full FT（1.975）：q,v r8 4.16，全部 r8 3.31 / 3.14，全部 r32 2.80，+ Embedding 2.05；遗忘 4.12–4.64 vs 4.80；按 Label 类别拆分 Loss；显存 83 → 21–29 MiB，CPU 上没有提速；Merge 一致（1.6e-05），Adapter 704 KiB–2.7 MiB，Adapter 切换</sub> | ✅ [log](result_logs/part4_exp01_lora.log) · [图](docs/figures/part4_exp01_lora.png) |
| P4-02 | 2 MoE | [`part4_exp02_moe.py`](experiments/part4_phase2_moe/part4_exp02_moe.py) | <sub>Router 例子；课程的 Expert 有 525,568 个参数（含 Bias）；课程循环 == 全 Expert 参考实现，Dispatch 计数 / Prefix Sum，排序 Dispatch 完全一致；top-1 + 归一化让 Router 没有梯度（MiniMind 的 straight-through 可修复）；相同激活参数下 5 组预训练：Dense 4.481，8×top-2 + aux 4.305，无 aux 4.355、最大 Expert 占比 36%、CF 1.25 丢弃 30%（有 aux：15%、0.2%）；top-1 无收益；Grouped GEMM 的 Tile 补齐；2 卡 EP 53% 跨卡；MiniMind 的 aux = top_k × Switch</sub> | ✅ [log](result_logs/part4_exp02_moe.log) · [图](docs/figures/part4_exp02_moe.png) |
| P4-03 | 3 知识蒸馏 | [`part4_exp03_distillation.py`](experiments/part4_phase3_distillation/part4_exp03_distillation.py) | <sub>Teacher = 544 万参数的 SFT 模型，Student 129 万；课程的 Softmax / KL 0.0915 例子；梯度 = (1/τ)(p_S − p_T)，τ²·\|grad\| 只在 τ 远大于 Logit 跨度时为常数；kl_div 参数顺序，batchmean = 按 Token 的 512 倍；课程的 Loss 配未 Shift 的 Label：CE 8.5 vs 2.4；9 组 Student：CE 2.605，KD τ1 2.502（一致率 69%），τ2 2.552，τ4 2.614，纯 KD 2.698，top-32 缓存 3.076（τ2 时只保留 23% 概率），+ Hidden 2.575；1k 数据 CE 4.252 vs KD 3.406；显存与缓存大小</sub> | ✅ [log](result_logs/part4_exp03_distillation.log) · [图](docs/figures/part4_exp03_distillation.png) |

## Part 5 — 构建高级 MiniGPT：整合 LoRA、MoE 与知识蒸馏

把独立的概念变成一个项目：所有模型都由 [`minigpt/config.py`](minigpt/config.py) 构建，用 [`minigpt/sft_runner.py`](minigpt/sft_runner.py) 在与 Part 3 相同的 SFT 数据、样本顺序和学习率曲线上训练和评估。

| 文档 | 内容 |
|---|---|
| [`part5_phase01_project_setup.md`](docs/chinese/part5_phase01_project_setup.md) | <sub>Part 5 路线图；Phase 1 项目架构：整体 Pipeline、统一的 MiniGPTConfig 及 Tensor Shape、LoRA 与 MoE 的 Checkpoint 兼容性、项目目录、各组件的 GPU / XPU 视角</sub> |
| [`part5_phase02_lora.md`](docs/chinese/part5_phase02_lora.md) | <sub>Phase 2 MiniGPT + LoRA：LoRA 修改了什么、参数量、课程的 LoRALinear（自建 Base、0.01·N(0,1) 的 A、Dropout）、B = 0、插入 Attention、按名称冻结、Optimizer 过滤、XPU 开销、Merge 与多 Adapter、练习</sub> |
| [`part5_phase03_moe.md`](docs/chinese/part5_phase03_moe.md) | <sub>Phase 3 MiniGPT + MoE：Dense 与 MoE FFN、Router、从 Batch 到 Expert 的 Shape、课程用 torch.where + index_add_ 的 MoEFeedForward、在 Block 中集成、负载均衡 Loss、XPU 执行、练习</sub> |
| [`part5_phase04_distillation.md`](docs/chinese/part5_phase04_distillation.md) | <sub>Phase 4 Teacher-Student 蒸馏：Teacher / Student 配置与词表对齐、Soft Target vs CE、Temperature、KL 及 PyTorch 参数顺序、τ²、带 Shift 的 distillation_loss、训练循环、eval() 与 no_grad()、Shape 追踪、显存开销、Hidden-State Distillation、练习</sub> |
| [`part5_phase05_evaluation.md`](docs/chinese/part5_phase05_evaluation.md) | <sub>Phase 5 评估与对比：统一的 Benchmark 设置、参数量（总 / 可训练 / 激活）、显存（每参数 16 B、LoRA、MoE）、用 evaluate_perplexity 算 Perplexity、Prefill vs Decode、吞吐量与带 synchronize 的 benchmark_forward、Intel Xe 视角、对比框架、Benchmark 报告、练习</sub> |

| # | Phase | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| P5-01 | 1 项目设置 | [`part5_exp01_project_setup.py`](experiments/part5_phase1_project_setup/part5_exp01_project_setup.py) | <sub>Dense / LoRA / MoE / LoRA+MoE / Student 用同一个工厂函数；用 Hook 测 Shape（GQA 的 K/V 为 `[8,2,512,32]`）；先建 LoRA 再 strict=False 加载会让 Base 保持随机（Loss 7.83 vs 3.74），先加载再包装才正确；Dense Checkpoint 载入 MoE：strict 报错，strict=False 悄悄随机（8.51）；把 Dense FFN Upcycle 到 8 个 Expert 复现 Dense Logits（8e-6）；各组件 CPU 开销（Attention 核心 152 GFLOP/s，KD Softmax/KL 57 ms）</sub> | ✅ [log](result_logs/part5_exp01_project_setup.log) |
| P5-02 | 2 MiniGPT + LoRA | [`part5_exp02_lora.py`](experiments/part5_phase2_lora/part5_exp02_lora.py) | <sub>课程练习（4,096 / 69,632）；GQA 下 q,k,v,o 每层新增 13,312；课程的插入方式会新建随机 Base（Loss 7.92 vs 3.74），必须复制 W；AdamW 状态 = 2 × 53,248；未 Merge 多 0.82% FLOPs；4 组 LoRA SFT 对比 Full FT 1.975：课程 q,k,v,o r8 lr 5e-4 3.882，lr 2e-3 3.682，Kaiming A 3.688，全部 7 个 Linear r16 2.949；Merge 一致（1.5e-5）；两个 Adapter 换装各 3.67，Merge 叠加后 6.21</sub> | ✅ [log](result_logs/part5_exp02_lora.log) |
| P5-03 | 3 MiniGPT + MoE | [`part5_exp03_moe.py`](experiments/part5_phase3_moe/part5_exp03_moe.py) | <sub>只有 .mlp 下的 Key 不同；课程 Router 0.636/0.364；Shape [4096,8]→[4096,2]，8,192 个 Assignment；课程 MoE == 全 Expert 参考 == MoEFFN；不均衡时 aux 2.94 vs 1.00；按 Part 3 设置 SFT：Dense 1.975 vs Upcycling MoE 1.848（保持预训练 4.79），相同 Expert 1.850（会自己分化），随机 Expert 1.870 但预训练 5.47；每步 0.78 vs 0.28 秒；单层耗时 Router 0.4 / Experts 8.3 / Combine 0.3 ms</sub> | ✅ [log](result_logs/part5_exp03_moe.log) |
| P5-04 | 4 知识蒸馏 | [`part5_exp04_distillation.py`](experiments/part5_phase4_distillation/part5_exp04_distillation.py) | <sub>Teacher 544 万 → Student 177 万；cat/dog 的 KL 0.0787；课程 Temperature 示意图 vs 真实 Softmax；带 Shift 的课程 Loss == Mask 版，Teacher 对自己 CE 1.67；Dropout Teacher 在 train() 下目标有噪声，只 eval() 仍保存 279 MiB，no_grad 为 0；KD 一步保存 638 MiB（SFT 488）；5 组 Student（3000 步）：CE 2.074，KD τ2 2.162 / τ1 2.118 / α0.3 2.070 / + Hidden 2.113；KD 让与 Teacher 的 KL 减半（0.51 → 0.28），没有预训练数据也把预训练 Loss 从 6.42 降到 5.89</sub> | ✅ [log](result_logs/part5_exp04_distillation.log) |
| P5-05 | 5 评估与对比 | [`part5_exp05_evaluation.py`](experiments/part5_phase5_evaluation/part5_exp05_evaluation.py) | <sub>Dense / LoRA / MoE / Student 在相同数据上、单独运行：参数 5.44 / 5.44（训练 0.35）/ 27.47（激活 8.60）/ 1.77 M；训练状态 83 / 26 / 419 / 37 MiB；SFT PPL 7.21 / 19.08 / 6.35 / 7.93；100 条中 EOS 停止 83 / 85 / 88 / 80；batch 1 TPOT 1.49 / 1.53 / 2.60 / 1.08 ms，batch 8 tok/s 3402 / 3403 / 1281 / 4058；LoRA 未 Merge TPOT +29%，矩阵乘 93 vs 37；MoE 每个 Decode 步有 48 次主机 .item() 读取；课程的 evaluate_perplexity 与 benchmark_forward</sub> | ✅ [log](result_logs/part5_exp05_evaluation.log) · [图](docs/figures/part5_exp05_evaluation.png) |

## Part 6 — 偏好对齐与强化学习

从 SFT 进入偏好对齐与强化学习（DPO、PPO、GRPO、CISPO、推理），从 Part 3 的 SFT 模型开始。共享代码：[`minigpt/dpo.py`](minigpt/dpo.py)、[`minigpt/ppo.py`](minigpt/ppo.py)、[`minigpt/grpo.py`](minigpt/grpo.py)、[`minigpt/cispo.py`](minigpt/cispo.py)、[`minigpt/reasoning.py`](minigpt/reasoning.py)、[`minigpt/rl_pipeline.py`](minigpt/rl_pipeline.py)。数据：MiniMind 的 `dpo.jsonl`，由 [`scripts/prepare_part2_data.sh`](scripts/prepare_part2_data.sh) 下载。

| 文档 | 内容 |
|---|---|
| [`part6_phase01_preference_dpo.md`](docs/chinese/part6_phase01_preference_dpo.md) | <sub>Part 6 路线图；Phase 1+2 偏好对齐与 DPO：DPO / PPO / GRPO / CISPO 对比、Policy 的序列 Log Probability、Bradley-Terry Reward Model、Reference Model 与 KL 正则目标、DPO 与 GRPO 的 Shape、最优 Policy / Implicit Reward / DPO Loss 的推导、get_batch_log_probs、compute_dpo_loss、训练架构、GPU / XPU 开销</sub> |
| [`part6_phase02_ppo.md`](docs/chinese/part6_phase02_ppo.md) | <sub>Phase 3 PPO：Actor / Reference / Reward / Critic、把生成看作 RL Episode、Reward Model 与 Reward Hacking、KL Reward Shaping、Value Model 与 Advantage、GAE、Importance Sampling 与 Clipped Surrogate、Rollout 与更新的 Shape、Policy / Value / Entropy Loss、训练循环、GPU / XPU 开销、DPO vs PPO</sub> |
| [`part6_phase03_grpo.md`](docs/chinese/part6_phase03_grpo.md) | <sub>Phase 4 GRPO：为什么去掉 Critic、Group Sampling 架构、组内相对 Advantage、Sequence Reward 广播到 Token、Clipped GRPO 目标、r − log r − 1 KL、B × G Rollout 的 Shape、compute_group_advantages 与 compute_grpo_loss、训练流程、GPU / XPU 瓶颈、局限、DPO vs PPO vs GRPO</sub> |
| [`part6_phase04_cispo.md`](docs/chinese/part6_phase04_cispo.md) | <sub>Phase 5 CISPO：GRPO 中被 Clip 而梯度为 0 的 Token、在 Stop-Gradient 下 Clip Importance Weight、GRPO 与 CISPO 的梯度推导、具体例子、Shape、compute_cispo_loss 与为什么要 .detach()、GPU / XPU Kernel 视角、适用场景与局限</sub> |
| [`part6_phase05_reasoning.md`](docs/chinese/part6_phase05_reasoning.md) | <sub>Phase 6 Reasoning / Thinking 模型：P(z, a \| x)、架构不变、Cold-start SFT、Outcome-based RL 及其 Credit Assignment 局限、Process Reward Model 与步骤切分、Outcome 与 Process 的 Shape、PRM + GRPO / CISPO、流程代码、GPU / XPU 上的 Rollout 成本、四个挑战、Part 6 各算法如何组合</sub> |
| [`part6_phase06_integrate_benchmark.md`](docs/chinese/part6_phase06_integrate_benchmark.md) | <sub>Phase 7 整合与 Benchmark：系统与各角色（Policy、π_old、π_ref、Reward Model、Verifier、Critic）、统一的模型结构、统一的 Rollout Batch 与只取 Response 的 Log-prob、DPO / PPO / GRPO / CISPO 接入同一 Pipeline、Training Loop 及五个陷阱、质量 / 稳定性 / 推理指标、Pass@k、每个正确答案的 Token 与延迟、Intel XPU 上 Rollout / Reward / Training 的执行、Kernel Fusion、Benchmark 设计 A / B / C、同步计时、Capstone</sub> |

| # | Phase | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| P6-01 | 1+2 偏好与 DPO | [`part6_exp01_preference_dpo.py`](experiments/part6_phase1_preference_dpo/part6_exp01_preference_dpo.py) | <sub>逐 Token 的 Log Probability == 一次 Forward；Bradley-Terry 数值；闭式解 π* = π_ref e^{r/β}/Z 与梯度上升一致，β 扫描；推导数值验证（r 还原误差 1e-7，C(x) 抵消）；dpo.jsonl：512 下 82% 的回答被截断，必须找 EOS 的标注会丢掉 53% 的 Pair；初始 Loss = ln 2；BT Reward Model 63.0% vs DPO Implicit Reward 67.8%（β 0.1，lr 1e-5）；只对 Chosen 做 SFT 51.4%，KL 是 11 倍；MiniMind 的 lr 4e-8 几乎不动；Reference 0 MiB Activation，可缓存一次</sub> | ✅ [log](result_logs/part6_exp01_preference_dpo.log) · [图](docs/figures/part6_exp01_preference_dpo.png) |
| P6-02 | 3 PPO | [`part6_exp02_ppo.py`](experiments/part6_phase2_ppo/part6_exp02_ppo.py) | <sub>一次 Forward 的 Action Log Probability == 逐步 Decode；课程的 Shaping 与 GAE 例子完全复现，批量 GAE == 直接求和；Clipping 只在情况 A / D 让梯度为 0；在互不重叠的两半数据上训练两个 Reward Model（各 63.9%，相关 +0.87）；5 组 PPO × 300 轮：可验证的长度 Reward −0.15 → +0.77（40/40 EOS）；RM Reward β 0.1 +0.15 → +0.22，KL 0.9；β 0 出现 Reward Hacking（KL 89、文本退化、EOS 0/40），第二个 RM 也被骗；不做 Clipping 时 Ratio 7.05；不用 Critic +0.19；Rollout 占 71% 时间</sub> | ✅ [log](result_logs/part6_exp02_ppo.log) · [图](docs/figures/part6_exp02_ppo.png) |
| P6-03 | 4 GRPO | [`part6_exp03_grpo.py`](experiments/part6_phase3_grpo/part6_exp03_grpo.py) | <sub>课程的 Group Advantage 测试完全复现，全相同的 Group 为 0，dim=1 vs 全局；GRPO Loss == 广播 A 的 PPO Loss；k3 KL ≥ 0、无偏、接近 Reference 时噪声小 22 倍；真实的 B 8 × G 4 Shape；repeat 与 repeat_interleave 的顺序错误；按 Response 平均让短回答权重高 10 倍；Verifier 12.5% → 88%（G 4）/ 92.5%（G 8）/ 80%（G 2），全相同 Group 比例接近 p^G + (1−p)^G；用 RM-A 时 Std 归一化让 KL 到 21（PPO 为 0.9）；共享 Prefill 的 Group Sampling 快 4.1 倍</sub> | ✅ [log](result_logs/part6_exp03_grpo.log) · [图](docs/figures/part6_exp03_grpo.png) |
| P6-04 | 5 CISPO | [`part6_exp04_cispo.py`](experiments/part6_phase4_cispo/part6_exp04_cispo.py) | <sub>GRPO 在 r 1.5、A 1 时 J 1.2 且梯度为 0，CISPO 为 1.2；梯度网格：GRPO 只在 (A>0, r>1.2)、(A<0, r<0.8) 为 0，CISPO 总是 clip(r)·A，On-policy 时两者相同；不 .detach() 时正 Advantage 反而把 Token 往下推；GRPO 静音的是低概率 Token（p<0.01 中 17.5%，p>0.5 中 0%）；Verifier：2 Epoch GRPO 89% / CISPO 84%，8 Epoch GRPO 93% / CISPO 78% 且漂移更大（KL 13.3 vs 9.9）；不 detach 3%；RM-A 下两者相近</sub> | ✅ [log](result_logs/part6_exp04_cispo.log) · [图](docs/figures/part6_exp04_cispo.png) |
| P6-05 | 6 Reasoning | [`part6_exp05_reasoning.py`](experiments/part6_phase5_reasoning/part6_exp05_reasoning.py) | <sub>三位数加法 + 按位步骤的 CoT：log P(z,a\|x) = log P(z\|x) + log P(a\|x,z) 严格成立；同样 SFT 预算 CoT 100% vs 直接回答 80.3%（9 倍 Token），四位数都是 0%；步骤错误的回答 Outcome Reward 仍为 1，规则 PRM 与学习的 PRM（步骤准确率 84.3%）；从 41% 起点做 RL：Outcome GRPO 37.3%，Outcome + Step 级 Process Advantage 53.0%，CISPO 23.0%，T 1.0 采样 33.7%（正确样本仅 3%）；宽松 Verifier 与只看格式的 PRM 被骗；课程的 8 GiB KV Cache 例子</sub> | ✅ [log](result_logs/part6_exp05_reasoning.log) · [图](docs/figures/part6_exp05_reasoning.png) |
| P6-06 | 7 整合与 Benchmark | [`part6_exp06_integrate_benchmark.py`](experiments/part6_phase6_integrate_benchmark/part6_exp06_integrate_benchmark.py) | <sub>一条 Rollout / Update Pipeline（`rl_pipeline.py`）与 Phase 05 得到逐位相同的权重，并复现其结果（37.3 / 53.0 / 23.0%）；角色：PPO 的模型共 207.6 MiB，GRPO 103.8 MiB；真实 Batch 的 Shape，只取 Response 的 Log-prob 等于完整 Log-softmax 的切片、显存只占 1/10,382；实测五个陷阱：old_logps 不 Detach → GRPO 梯度范数 4.8e-9，每个 Epoch 重算 π_old → Clip 0%，KL 算到 π_old ≈ 没有 KL（1.66 vs 1.57），Mask，Staleness（k 32 时 4.1% 被 Clip）；Benchmark A：Process GRPO 53.0% / Pass@8 78%，DPO lr 1e-5 塌到 1.7%，lr 1e-6 为 44.7%，每个正确答案 CoT 43.6 个 Token、直接回答 5.8 个；B：Rollout Decode 占每轮 55%，PPO 的 Critic 多 19%；C：TTFT / TPOT 的 Median 与 P95 随 Context 变化，KV Cache 每 Token 2 KiB</sub> | ✅ [log](result_logs/part6_exp06_integrate_benchmark.log) · [图](docs/figures/part6_exp06_integrate_benchmark.png) |

## Part 7 — 高级 Reasoning Model 架构与训练

以 MiniGPT 为起点的两条演进路线：**MiniDeepSeek**（MLA + DeepSeekMoE + Reasoning RL）和 **MiniQwen**（Gated DeltaNet + Hybrid Attention + MoE + MTP）。真实模型的数据来自公开的 `config.json` 和 safetensors 文件头（不下载权重），由 [`scripts/fetch_part7_model_shapes.py`](scripts/fetch_part7_model_shapes.py) 获取。共享代码：[`minigpt/deepseek.py`](minigpt/deepseek.py)、[`minigpt/reasoning.py`](minigpt/reasoning.py) 中的 `R1AdditionTask`、[`minigpt/qwen.py`](minigpt/qwen.py)、[`minigpt/mtp.py`](minigpt/mtp.py)。

| 文档 | 内容 |
|---|---|
| [`part7_phase01_architecture_evolution.md`](docs/chinese/part7_phase01_architecture_evolution.md) | <sub>Part 7 路线图；Phase 1 架构演进：模型架构与推理能力两个维度、DeepSeek-R1 = DeepSeek-V3 Backbone + 多阶段训练（R1-Zero、Cold Start、GRPO、Rejection Sampling）、MLA 与 DeepSeekMoE 概览、Qwen3.6-35B-A3B 的 3 GDN : 1 Gated Attention 布局、为什么需要递归 State、Full Attention 与 GDN 在 GPU / XPU 上的执行、三个模型对比、Track A（MiniDeepSeek）与 Track B（MiniQwen）的阶段、项目结构、8 个阶段的计划</sub> |
| [`part7_phase02_deepseek_architecture.md`](docs/chinese/part7_phase02_deepseek_architecture.md) | <sub>Phase 2 DeepSeek 架构：Dense Transformer 的限制、DeepSeekMoE（激活计算相同下的细粒度切分、共享 Expert、DeepSeek-V3 的 256 选 1 + 8）、MLA（Latent KV Cache、Decoupled RoPE、每一步的 Tensor Shape、72 vs 512 个缓存元素、Absorption）、MLA + DeepSeekMoE 的 Block、MoE Dispatch 与 MLA Decode 在 GPU / XPU 上的执行、MiniDeepSeek v0 / v1 / v2</sub> |
| [`part7_phase03_deepseek_reasoning.md`](docs/chinese/part7_phase03_deepseek_reasoning.md) | <sub>Phase 3 DeepSeek 推理训练：V3-Base / R1-Zero / R1、为什么 Next-token Prediction 没有验证机制、Policy / Trajectory / Reward、数学和代码 Verifier、R1-Zero 的 Accuracy + Format Reward 以及为什么只看格式不够、MiniDeepSeek 的 GRPO Pipeline 与 Tensor Flow、没有信号的 Group、Rejection Sampling + SFT、MiniDeepSeek-R0 → R1、GPU / XPU 上 Rollout 与训练的成本、[64, 2048, 6400] 的 Logits、第一批实验及其指标</sub> |
| [`part7_phase04_qwen_hybrid_attention.md`](docs/chinese/part7_phase04_qwen_hybrid_attention.md) | <sub>Phase 4 Qwen Hybrid Attention（课程的"Phase 5"；课程跳过了 GDN 阶段，因此 GDN 在这里实现）：为什么要 Hybrid 而不是全 GDN、Qwen3.6 的 10 × (3 GDN + 1 Gated Attention) 布局、GQA 16 / 2 与 Output Gate、KV Cache 与递归 State 的大小、Chunkwise Prefill 与递归 Decode、GDN Decode Kernel 在 GPU / XPU 上的执行（GRF、SLM、Subgroup、DPAS）、MiniGPT → MiniQwen 的三个阶段、四个测试</sub> |
| [`part7_phase05_advanced_moe.md`](docs/chinese/part7_phase05_advanced_moe.md) | <sub>Phase 5 Advanced MoE（课程"Advanced MoE + MTP"的 MoE 部分）：为什么需要 MoE、Router（Softmax、Top-k、重新归一化）、从 [B, T, d] 到 Token-Expert 分配的 Shape、Dispatch / Compute / Combine、细粒度与共享 Expert、Qwen3.5 的 MoE 配置、Router → Top-k → Dispatch → Grouped GEMM → Combine、Expert Parallelism 与 All-to-All、Xe 上的映射、应关注的指标、无辅助 Loss 的负载均衡</sub> |
| [`part7_phase06_mtp_speculative.md`](docs/chinese/part7_phase06_mtp_speculative.md) | <sub>Phase 6 MTP（课程"Advanced MoE + MTP"的 MTP 部分）：并行 Head 与 DeepSeek 的顺序 MTP、数学形式与 Loss、Tensor Shape 与错位、以 MTP 作 Draft 的 Speculative Decoding 与并行验证、MTP + MoE 在 GPU / XPU 上的执行、MiniDeepSeek 与 MiniQwen 的最终设计、v0–v8 的开发顺序</sub> |
| [`part7_phase07_reasoning_posttraining.md`](docs/chinese/part7_phase07_reasoning_posttraining.md) | <sub>Phase 7 Reasoning Post-training：模型架构与训练架构、完整流程（SFT → 可选的 DPO → GRPO / PPO / CISPO → 评测）、Reasoning SFT 的目标与 Shape、DPO 以及错误的 Chosen 如何误导它、GRPO 的组内 Advantage、目标函数与 Shape 在 MiniDeepSeek 和 MiniQwen 上的异同、PPO 的 Critic、CISPO、数学 / 代码 / 格式 Reward 与 Reward Hacking、Rollout 的成本、MiniDeepSeek vs MiniQwen 的实验和指标</sub> |

| # | 阶段 | 实验 | 验证内容 | 状态 |
|---|---|---|---|---|
| P7-01 | 1 架构演进 | [`part7_exp01_architecture.py`](experiments/part7_phase1_architecture/part7_exp01_architecture.py) | <sub>DeepSeek-R1 的配置和全部 91,991 个 Tensor Shape 与 DeepSeek-V3 完全相同（R1 只在训练上不同）；按配置公式算出的参数量与 Checkpoint 文件头精确一致：V3 总参数 671.03 B / 激活 37.55 B（5.6%），Qwen3.6-35B-A3B 文本 34.66 B + MTP + 视觉 = 35.95 B / 激活 3.45 B，`GGGA` × 10；每 Token KV Cache：MiniGPT 1 KiB，V3 MLA 68.6 KiB（逐 Head K/V 的 1.41%：128K 时 8.6 vs 610 GiB），Qwen 20 KiB + 恒定 61.4 MiB GDN State；玩具 Gated Delta Rule：Linear Attention 递归 == 带 Mask 的 QKᵀV，Delta Rule 会覆盖旧值，Decode 恒为 66 µs，Attention 从 28 µs 涨到 765 µs（T 512 → 32K）；同一 RL Pipeline 不改动即可训练 MHA / GQA / MoE；课程表格的更正（Sigmoid 分组路由、YaRN 163,840、部分 RoPE、本仓库 MiniGPT 已是 GQA + RoPE）</sub> | ✅ [log](result_logs/part7_exp01_architecture.log) · [图](docs/figures/part7_exp01_architecture.png) |
| P7-02 | 2 DeepSeek 架构 | [`part7_exp02_deepseek.py`](experiments/part7_phase2_deepseek/part7_exp02_deepseek.py) | <sub>`minigpt/deepseek.py`（MLA、DeepSeekMoE）放进 ModernGPT 的 Block；课程中 MLA 的每个 Shape，每 Token 缓存 72 vs 512 个元素（14.06%，7.11 倍）；Absorbed 与增量 Decode 的 MLA 与展开参考实现相差 5.6e-16（float64）；Coupled RoPE 让 Absorption 失效（误差 89%）；Absorption 减少 97% 的 Decode FLOPs，但 CPU 上最多只快 1.32 倍；激活 FFN 相同的 1,500 步预训练：Dense 1024 4.455，Dense 2048 4.346，MoE 8 × 1024 4.229，细粒度 32 × 256 4.221，DeepSeekMoE 1 + 31 4.282，V3 的 Sigmoid + Bias 路由 4.298，负载最均衡（2.7–3.8%）且无辅助 Loss，MLA + Dense 4.544（每 Token Cache 576 vs 4,096 字节），v2 MLA + DeepSeekMoE 4.281；关掉最忙的 1/8 路由 Expert：8 个大 Expert +0.332，细粒度 +0.050–0.062；去掉共享 Expert +0.177</sub> | ✅ [log](result_logs/part7_exp02_deepseek.log) · [图](docs/figures/part7_exp02_deepseek.png) |
| P7-03 | 3 DeepSeek 推理训练 | [`part7_exp03_deepseek_reasoning.py`](experiments/part7_phase3_deepseek_reasoning/part7_exp03_deepseek_reasoning.py) | <sub>R1 格式（`<think>` … `<answer>`）的三位数加法，严格的规则 Reward；SFT 模型在 200 道乘法中只有 45.5% 偏好 17 × 23 = 391 而非相近的错误答案；沙箱 Code Verifier（通过率、异常、2 秒超时）；从 5 M Base 做 R1-Zero：三位数上 Reward 0、有信号的 Group 0%；一位数上宽松 Verifier 被钻空子（Reward 0.30 → 0.66，真实准确率 → 0%，100% 是数字列表），严格 Verifier 学得慢（3.7 → 8.6%）；R1 流程：Cold Start 41.0% → GRPO lr 1e-5 51.7%，但步骤正确率 81 → 65%（56% 的正确样本含错误步骤），课程配置（lr 1e-6，β 0.01，G 4）62.3% / 步骤 88%；基于 Rejection Sampling 的 SFT v2：课程过滤 8.7%，加步骤过滤 78.3%，再加 Final GRPO **Greedy 79.0%、Pass@1 65.6%**（MiniDeepSeek-R1）；无 RL 的 RFT 55.7%；四位数全部 0%；分块的 Response Log-prob == 完整计算；Rollout 占 58% 的时间</sub> | ✅ [log](result_logs/part7_exp03_deepseek_reasoning.log) · [图](docs/figures/part7_exp03_deepseek_reasoning.png) |
| P7-04 | 4 Qwen Hybrid Attention | [`part7_exp04_qwen_hybrid.py`](experiments/part7_phase4_qwen_hybrid/part7_exp04_qwen_hybrid.py) | <sub>`minigpt/qwen.py`：按 Qwen3.6 尺寸构建的 GatedDeltaNet 和 GatedAttention 与 Checkpoint 的每个 Tensor Shape 一致（每层 27.26 M / 33.72 M）；32 × 32 的 Delta-rule State 秩 ≤ 32（随机 Key 下 8 对的取回误差 0.27，128 对 1.19），而对 Cache 做 Attention 始终精确；KV 每 Token 20 KiB，262K 时 5 GiB（若全是 Attention 则 20 GiB），GDN State 60 MiB；Chunkwise（三角求解）与逐 Token 一致到 1e-15，快 12–15 倍；Prefill → Decode 交接精确；课程的 Decode 公式在读取后才衰减（α ≠ 1 时不同）；GDN Decode 1 FLOP / 字节，120 MiB 的 State 读写在 6,144 Token 以内超过 KV 读取；8 层预训练：全 Attention 4.311，Hybrid GGGAGGGA 4.397，全 GDN 4.520，4,096 Token 时 Cache 8,192 / 2,110 / 82 KiB，TPOT 7.88 / 5.29 / 4.10 ms</sub> | ✅ [log](result_logs/part7_exp04_qwen_hybrid.log) · [图](docs/figures/part7_exp04_qwen_hybrid.png) |
| P7-05 | 5 Advanced MoE | [`part7_exp05_advanced_moe.py`](experiments/part7_phase5_advanced_moe/part7_exp05_advanced_moe.py) | <sub>课程的 Router 例子（Expert 2、4，权重 0.6 / 0.4）与模块相差 1.5e-8；手写 Dispatch → Compute → Combine 与模块完全一致；Qwen3.5 与 Qwen3.6 的配置 15 个架构键全部相同；课程 Token 数下的 Grouped GEMM：Decode 规模时带 Padding 的 Batched GEMM 比 8 次调用快 6 倍，Prefill 规模时慢 2.9 倍（50% Padding）；单个 MoE 层：1–8 个 Token 时 Dispatch + Combine 占 44–50%，4,096 个 Token 时 Expert FFN 占 73%；Part 5 MoE 模型的真实路由：最热 Expert 为平均的 1.3–1.6 倍，EP 4 下 75% 远程分配，设备负载最高 34%，Capacity 1.0 丢弃 10–18%；无辅助 Loss 的 Bias 均衡：100 次更新内 20.3 / 4.7% → 12.6 / 12.4%，重新路由了 40% 的 Token</sub> | ✅ [log](result_logs/part7_exp05_advanced_moe.log) · [图](docs/figures/part7_exp05_advanced_moe.png) |
| P7-06 | 6 MTP + Speculative Decoding | [`part7_exp06_mtp.py`](experiments/part7_phase6_mtp/part7_exp06_mtp.py) | <sub>`minigpt/mtp.py`；DeepSeek-V3 / Qwen3.6 尺寸下的 M_k 与 Checkpoint 的 `eh_proj` [7168, 14336] / `mtp.fc` [2048, 4096] 一致；深度 k 只有 T − k 个位置；在冻结模型上检验错位：正确输入 CE 4.592，当前 Token 5.710，目标泄漏 0.155；联合预训练主 CE 4.455（无）/ 4.468（顺序深度 1）/ 4.473（顺序深度 2）/ 4.486（并行）；各深度 Top-1 顺序 24%，并行 12 / 8%；Greedy Speculative Decoding 在 40 / 40 个 Prompt 上与 Greedy 完全相同，主模型前向减少 1.71 倍（深度 1）/ 2.16 倍（深度 2）/ 1.47 倍（并行），接受率 73% / 50%；Speculative Sampling 保持目标分布（从 TV 0.64 的 Draft 得到 TV 0.002）；MoE 上验证 3 个 Token 的成本是 1 个的 2 倍；组装了带 MTP 的 MiniDeepSeek 和 MiniQwen</sub> | ✅ [log](result_logs/part7_exp06_mtp.log) · [图](docs/figures/part7_exp06_mtp.png) |
| P7-07 | 7 Reasoning Post-training | [`part7_exp07_reasoning_posttraining.py`](experiments/part7_phase7_reasoning_posttraining/part7_exp07_reasoning_posttraining.py) | <sub>MiniGPT / MiniDeepSeek（MLA + DeepSeekMoE）/ MiniQwen（GGGAGGGA + MoE）用相同方式预训练（4.481 / 4.281 / 4.310），Reasoning SFT 400 步（Greedy 91.0 / 82.7 / 95.7%，Pass@1 69.8 / 31.8 / 87.8%）；按课程设置（G 4，lr 1e-6，β 0.01）做实验 A–E：PPO / GRPO / CISPO 让 Greedy 提升 1–6 个点、Pass@1 提升 4–6 个点，Clip Fraction 为 0%，所以 GRPO ≈ CISPO；DPO 为 −4 到 +0.3，lr 1e-5 时即使偏好对正确也从 92% 崩到 20%，Label 反转 → 0%；混合 Group 比例 24 / 48 / 70%；Rollout 占 GRPO 时间的 76–78%；稀疏 Backbone 在 CPU 上训练和 Decode 慢 4–5 倍，每 Token Cache 576 / 512 vs 1,024 字节；Backbone（和层数）比 RL 算法更重要</sub> | ✅ [log](result_logs/part7_exp07_reasoning_posttraining.log) · [图](docs/figures/part7_exp07_reasoning_posttraining.png) |

## 环境

所有实验都在一个长期运行的 Docker 容器 `new_transformer` 里做（CPU，PyTorch 2.5.1），仓库目录挂载到容器的 `/work`。

```bash
./container.sh build      # 构建镜像 new-transformer:cpu
./container.sh start      # 启动容器（已存在则复用，--restart unless-stopped）
./container.sh exec python experiments/phase1_tensor_fundamentals/exp01_embedding_linear.py
./container.sh shell      # 进入交互 shell
./container.sh status
```

每个实验都带 `assert` 自检，末行打印 `EXPnn PASS`（Part 2–6 为 `PARTn EXPnn PASS`）才算成功，成功后再提交。

## 目录

```
Dockerfile          python:3.12-slim + torch 2.5.1 (CPU) + numpy + pytest + matplotlib + transformers
container.sh        build / start / exec / shell / status
minigpt/            Part 1 的 ModernGPT、Part 2 的 Dataset 与训练工具、Part 3 的 SFT Dataset、Part 4 的 LoRA 与 MoE、Part 5 的配置与 SFT Runner、Part 6 的 DPO、PPO、GRPO 与 CISPO（Part 2–6 共用）
experiments/        按 phase 分目录的实验脚本（Part 2 为 part2_phaseN_*）
result_logs/        每个实验的运行输出
dataset/            提交到仓库的小数据集（pretrain_tiny.jsonl）
scripts/            数据准备脚本（prepare_part2_data.sh）
docs/english/       每个 Phase 的英文文档（Part 1：phaseNN_*.md，Part 2：part2_phaseNN_*.md）
docs/chinese/       每个 Phase 的中文文档
docs/figures/       实验生成的图（中英文共用）
data/、outputs/     下载的数据与 Checkpoint（被 git 忽略）
```
