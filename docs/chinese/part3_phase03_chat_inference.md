[English](../english/part3_phase03_chat_inference.md) | **中文**

# Part 3 / Phase 03 — Evaluate & Chat Inference

> 对应实验：[`part3_exp03_chat_inference.py`](../../experiments/part3_phase3_chat_inference/part3_exp03_chat_inference.py)，运行结果：[`part3_exp03_chat_inference.log`](../../result_logs/part3_exp03_chat_inference.log)。
> 对应课程的 **SFT Phase 4 — Evaluate & Chat Inference**。使用 [Part 3 / Phase 02](part3_phase02_sft_training_loop.md) 得到的 SFT 模型 `outputs/minigpt_sft.pth`、Part 2 的 Base Model，以及 [Phase 07](phase07_kv_cache.md) 的 KV Cache。

SFT 完成以后，关键问题是：怎么让 MiniGPT 真正像聊天助手一样回答用户的问题？这一阶段的重点是 Model Inference，而不是继续训练。

## 1. 三种模型的行为

| Model | 训练状态 | 输入问题后的行为 |
|---|---|---|
| Random MiniGPT | 随机初始化 | 基本输出随机 Token |
| Pretrained Base Model | Pretraining | 更倾向于继续生成文本 |
| SFT Model | Pretraining + SFT | 更倾向于遵循用户指令 |

输入 `What is a Transformer?`，Base Model 可能续写 `What is a Transformer? A Transformer is a neural network... The Transformer architecture was introduced...`：它学会了语言建模，但未必知道如何以 Assistant 的身份回答。SFT Model 更可能回答 `A Transformer is a neural network architecture that uses self-attention...`。SFT 没有改变 GPT 的基本结构，改变的是参数，让模型学会识别 User / Assistant Message、按 Instruction 生成 Response，以及什么时候结束回答。

## 2. Inference 时如何构造 Chat Template

SFT Training 使用完整对话：

```text
<|im_start|>user
What is a Transformer?<|im_end|>
<|im_start|>assistant
A Transformer is a neural network architecture.<|im_end|>
```

Inference 时不能把答案放进去，因为答案正是我们希望模型生成的：

```text
<|im_start|>user
What is a Transformer?<|im_end|>
<|im_start|>assistant
```

最后的 `<|im_start|>assistant` 叫做 **Generation Prompt**：告诉模型「现在轮到 Assistant 说话了，请从这里继续生成」。

| | `add_generation_prompt` | 序列 |
|---|---|---|
| Training | `False` | User Message → Assistant Header → Assistant Response → EOS（Response 已存在，模型学习预测它） |
| Inference | `True` | User Message → Assistant Header → ?（Response 不存在，模型自己生成） |

## 3. Autoregressive Generation

Prompt `input_ids = [101, 205, 307, 450]`，Shape $[B, T] = [1, 4]$；$X = \mathrm{Embedding}(\text{input\_ids})$，$\text{logits} = \mathrm{GPT}(X)$，Shape $[1, 4, V]$，$V = 6400$。只需要最后一个 Position：

```python
next_token_logits = logits[:, -1, :]     # [1, 6400]
input_ids = torch.cat([input_ids, next_token], dim=1)   # [101, 205, 307, 450, 520] -> [1, 5]
```

再 Forward、再选 Token，直到 EOS 或达到最大长度：Prompt Tokens `[1, T]` → GPT Forward → Logits `[1, T, V]` → 取最后位置 `[1, V]` → Sampling → Append → Repeat。最简单的版本每一步都做完整 Forward；Phase 07 的 KV Cache 可以去掉这部分重复计算。

## 4. Greedy Decoding

$$\text{token}_{\text{next}} = \arg\max_i \text{logits}_i$$

```python
next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
```

`logits = [0.1, 0.8, 2.5, 0.3]` → `next_token = 2`。优点：简单、确定性强，每次选当前概率最大的 Token。缺点：容易重复、缺乏多样性，局部最优不一定是全局最好的文本。

## 5. Temperature Sampling

$$P_i = \mathrm{Softmax}\!\left(\frac{\text{logits}_i}{T}\right)$$

| Temperature | 效果 |
|---|---|
| 0.1 | 非常确定，接近 Greedy |
| 0.7 | 相对稳定，有一定多样性 |
| 1.0 | 原始 Softmax 分布 |
| 1.5 | 更随机，可能出现不合理内容 |

`logits = [[1.0, 2.0, 3.0]]`：$T = 1$ 是 $\mathrm{Softmax}([1, 2, 3])$，$T = 0.5$ 是 $\mathrm{Softmax}([2, 4, 6])$，后者更集中于最大的 Logit。

```python
probs = torch.softmax(logits / temperature, dim=-1)
next_token = torch.multinomial(probs, num_samples=1)
```

## 6. Top-k 和 Top-p

- **Top-k**：只保留概率最高的 K 个 Token（例如 6400 个中的 `top_k = 50`），其余设为 0 后重新归一化。
- **Top-p（Nucleus Sampling）**：选择累计概率达到 p 的最小 Token 集合（例如 `top_p = 0.9`），在这个集合里采样。

Top-k 候选数量固定，Top-p 候选数量动态变化，Temperature 调整分布的尖锐程度。实际系统常组合使用 Temperature + Top-k 或 Temperature + Top-p。

## 7. 实现 MiniGPT Generation

假设：`model` 已加载 SFT Checkpoint，`tokenizer` 支持 Chat Template，`model` 接受 `[B, T]` 的 `input_ids`，`tokenizer.eos_token_id` 是正确的结束 Token。

```python
@torch.no_grad()
def generate(model, tokenizer, messages, max_new_tokens=128, temperature=0.7, top_k=50):
    model.eval()
    # 1. 构造 Chat Prompt
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # 2. Tokenize
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(next(model.parameters()).device)
    # 3. Autoregressive Generation
    for _ in range(max_new_tokens):
        logits = model(input_ids)                       # 完整 Forward（还没有 KV Cache）
        logits = logits[:, -1, :]                       # 最后一个 Token 的预测
        logits = logits / max(temperature, 1e-5)        # Temperature
        if top_k is not None:                           # Top-k 过滤
            values, _ = torch.topk(logits, top_k)
            threshold = values[:, -1, None]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        probs = torch.softmax(logits, dim=-1)           # Sampling
        next_token = torch.multinomial(probs, num_samples=1)
        if next_token.item() == tokenizer.eos_token_id: # 遇到 EOS 停止
            break
        input_ids = torch.cat([input_ids, next_token], dim=1)
    # 4. Decode
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


messages = [{"role": "user", "content": "Explain what a Transformer is."}]
print(generate(model, tokenizer, messages))
```

这是教学版本。真实 Chat Template 可能使用不同的 EOS / end-of-turn Token；生产实现还要正确处理 `max_seq_len`、其他停止 Token、Padding 和 KV Cache。这里也暂时没有实现 Top-p。

## 8. 从 GPU / XPU 执行看 Inference

上面的代码每生成一个 Token 都重新计算完整序列：$B = 1$、$T = 1024$、$d_{\text{model}} = 256$ 时，每一步都要重新计算之前 1024 个 Token 的 Attention 和 FFN。使用 KV Cache 后：

| Operation | Full Forward | KV Cache Decode |
|---|---|---|
| Input | `[1, T]` | `[1, 1]` |
| Q | 整个 Sequence | 新 Token |
| K / V | 整个 Sequence | 只计算新 Token |
| Past K / V | 重新计算 | 直接读取 Cache |
| Attention | Full Sequence | Query 对 KV Cache |

在 Intel XPU 上：DPAS 用于 QKV Projection 和 FFN 等矩阵乘法，GRF 保存计算 Tile、Accumulator 和中间数据，SLM 帮助 Workgroup 内的数据共享，Subgroup 执行协作计算和 Reduction；Decode 阶段需要读取历史 KV Cache，Memory Bandwidth 可能成为瓶颈。Inference 不只是模型结构的问题，也与 Kernel 实现和 Memory Layout 密切相关。

## 9. 练习（附答案）

| # | 问题 | 答案 |
|---|---|---|
| 1 | Inference 时为什么要设置 `add_generation_prompt=True`？ | 在 User Message 后添加 Assistant Generation Header |
| 2 | logits 的 Shape 是 `[B, T, V]`，为什么通常用 `logits[:, -1, :]`？ | 只需要最后一个 Position 对应的 Next Token 分布 |
| 3 | Top-k 和 Top-p 的核心区别？ | Top-k 固定候选数量，Top-p 按累计概率动态决定候选数量 |
| 4 | 使用 KV Cache 后，Decode 每一步主要新增计算什么？ | 只计算新 Token 的 Q / K / V，并对历史 KV Cache 做 Attention |

完成这一阶段，Part 3 的核心流程就串起来了：Pretrained Model → SFT Dataset → Chat Template + Label Masking → SFT Training → SFT Checkpoint → Chat Template（Inference）→ Autoregressive Generation → Assistant Response。

## 10. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

模型：随机初始化（N(0, 0.02)，seed 0）、Part 2 的 Base Model、Part 3 Phase 02 的 SFT 模型（lr 3e-4）。留出 Prompt 是 1,000 条验证对话的第一轮 User 消息，SFT 从未见过。

| 章节 | 实测 |
|---|---|
| §1 | 200 条留出对话上的 SFT val Loss：随机 **8.809**（≈ ln 6400 = 8.764），Base **5.042**，SFT **1.978**。随机模型重复同一个 Token（`产产产…`），Base Model 输出编号列表空壳，SFT 模型以助手口吻回答并会停止 |
| §2 | 真实模板 `add_generation_prompt=True` 以 `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` 结尾（23 个 Token，不加为 12 个）；50 条中 46 条以 `<\|im_end\|>` 结束。用课程里的简化 Header `<\|im_start\|>assistant\n`，模型会先自己写 `<think>…`（35/50 如此开头），39/50 停止；完全不加 Generation Prompt 时，模型直接跳到 `<think>`（从不生成新的 `<\|im_start\|>`），41/50 停止 |
| §3 | `[1, 23] → [1, 23, 6400] → [1, 6400]`；完整 Forward 循环和 KV Cache Decode 的 Greedy Token 完全相同 |
| §4 | Greedy 是确定性的；100 条留出 Prompt 上 distinct-2 **0.250**，**50/100** 的输出含重复的 8-gram，参考答案为 0.628 和 8/100 |
| §5 | softmax([1,2,3]) = [0.090, 0.245, 0.665]；T = 0.5 时 [0.016, 0.117, 0.867]。各温度结果见下表 |
| §6 | T = 0.7、top-p 0.9，共 1,129 步：候选数最少 1、中位数 2、p90 37、最多 450；39% 的步骤只剩一个候选。Temperature 不会改变 Top-k 集合 |
| §7 | 课程的 `generate()` 可以运行；`eos_token_id = 2 = <\|im_end\|>`，对这个模板是正确的；但它**连 Prompt 一起返回**（`'user\n什么是Transformer？\nassistant\n<think>…'`），因为 decode 的是 `input_ids[0]` 而不是新生成的 Token；`temperature=0` 通过 `max(T, 1e-5)` 变成 Greedy；没有任何东西阻止它超过 `max_seq_len` 512 |
| §8 | Prompt 300 + 生成 200 个 Token：完整 Forward 172 tok/s，KV Cache 683 tok/s（4.0 倍） |
| §9 | 96 条与身份无关的留出问题中，有 6 条 Greedy 回答是 MiniMind 的身份介绍（`我是…` / jingyaogong）；训练答案中 4.6% 提到 jingyaogong。SFT 模型生成的 8-gram 有 39.5% 在训练答案中原样出现，留出参考答案为 30.2% |

| T | 第一个 Token 的熵 | Top-1 概率 | distinct-2 | 含重复 8-gram 的输出 | 以 EOS 结束 |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.02 | 0.992 | 0.377 | 23/50 | 38/50 |
| 0.7 | 0.47 | 0.894 | 0.614 | 3/50 | 40/50 |
| 1.0 | 1.27 | 0.788 | 0.761 | 0/50 | 41/50 |
| 1.5 | 4.15 | 0.471 | 0.973 | 0/50 | 14/50 |

发现：
- **500 万参数的 SFT 也有效**：留出对话上的 Loss 从 5.04 降到 1.98，留出问题的回答能保持在话题上（`人工智能对文化遗产保护的伦理挑战…` → `人工智能在文化遗产保护中面临伦理挑战，如数据隐私、算法偏见…`）。
- **推理模板必须与训练完全一致**：MiniMind 的模板总会插入空的 `<think>` 块；课程的简化 Header `<|im_start|>assistant\n` 偏离了训练分布，模型要先花几个 Token 自己补上这个块，停止的比例也更低。应该始终用 `apply_chat_template(..., add_generation_prompt=True)` 构造 Prompt。
- **小模型不适合默认用 Greedy**：一半的 Greedy 回答会循环；T = 0.7 把循环降到 3/50，EOS 比例相近。T = 1.5 太随机：distinct-2 接近 1，但只有 14/50 的回答会停止。
- **Top-p 会自适应**：大部分步骤几乎是确定的（中位数 2 个候选），但在开放的位置候选会增加到几百个；固定的 Top-k 50 不是太宽就是太窄。
- **有部分记忆，但不是全部记忆**：模型的文字比真实的留出答案更像训练数据（共享 8-gram 39.5% vs 30.2%），有时会退回身份介绍（6/96），但大部分回答针对问题本身；Phase 02 中也没有 Train / Val Loss 差距（1.963 / 1.975）。
- 修正课程的 `generate()`：只 decode `input_ids[0, prompt_len:]`，在 `max_seq_len` 处停止，并使用 KV Cache；实验中的 `generate_ids` 就是这样做的，并加上了 Top-p。

## 下一步：[Part 4 / Phase 01 — LoRA](part4_phase01_lora.md)

Part 3（SFT）到此完成。Part 4 进入更高级的训练技术：LoRA、MoE 和知识蒸馏，先从在 MiniGPT Base Model 上做 LoRA（低秩适配）开始。
