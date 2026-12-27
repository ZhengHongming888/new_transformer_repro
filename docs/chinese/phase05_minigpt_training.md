[English](../english/phase05_minigpt_training.md) | **中文**

# Phase 05 — Next Token Prediction Training

> 对应实验：[`exp05_training.py`](../../experiments/phase5_training/exp05_training.py)，运行结果：[`exp05_training.log`](../../result_logs/exp05_training.log)。

前面只是搭好了 GPT 模型，现在要让它真正学会预测。本阶段回答：**GPT 是如何通过输入一段文字，学习预测下一个 Token 的？**
路线：Training Data → Input/Target Shift → Logits → CrossEntropyLoss → Backpropagation → Optimizer Update。

## 1. 从 GPT Forward 到 Training

```text
Input IDs ────────> GPT Model ────────> Logits [B, T, V]
                                           │
Targets ───────────────────────────> CrossEntropyLoss
                                           │
                                         Loss
                                           │
                                       backward()
                                           │
                                       Optimizer
                                           │
                                   Update Parameters
```

GPT 的训练目标是 **Next Token Prediction**（Causal Language Modeling），即最大化：

$$P(x_1, x_2, \ldots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \ldots, x_{t-1})$$

每个位置都用之前的 Token 预测下一个 Token：

```text
Input:   I       love    AI
Target:  love    AI      !
```

Input 和 Target 错开一个 Token，这是构造训练数据的关键。

## 2. 为什么 Input 和 Target 要错开一个 Token

```python
tokens    = [10, 20, 30, 40, 50]
input_ids = [10, 20, 30, 40]
targets   = [20, 30, 40, 50]
```

| Input Token | 要预测的 Target |
|---:|---:|
| 10 | 20 |
| 20 | 30 |
| 30 | 40 |
| 40 | 50 |

GPT 在位置 $t$ 看到当前及之前的 Token 后，要预测位置 $t+1$ 的 Token：

$$\mathrm{Input} = [x_1, \ldots, x_T],\qquad \mathrm{Target} = [x_2, \ldots, x_{T+1}]$$

两者长度相同，Target 整体左移一位。真实训练中通常从很长的 Token 流里随机截取长度 `T+1` 的片段，再切成 Input 和 Target：

```python
def get_batch(data, batch_size, block_size):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x, y
```

`batch_size = 2`、`block_size = 4` 时 `x.shape = y.shape = [2, 4]`。`block_size` 就是训练样本的序列长度，也就是之前的 `T`。

## 3. Logits 如何与 Targets 对齐

B = 2、T = 4、C = 8、V = 100：

```text
input_ids [2, 4] ──MiniGPT──> logits [2, 4, 100]
targets   [2, 4]
```

每个 Batch、每个位置：logits 有 100 个分数，Target 是一个整数（正确 Token 的 ID）。例如 `logits[0, 0, :]` 是 100 个预测分数、`targets[0, 0] = 20`，目标是让 ID 20 对应的分数尽可能高。这就引出 Cross Entropy Loss。

## 4. CrossEntropyLoss 如何工作

某个位置输出 $z = [2.0, 1.0, 0.1]$，正确答案是 Token 0。先 Softmax：

$$p_i = \frac{e^{z_i}}{\sum_j e^{z_j}},\qquad p = [0.659, 0.242, 0.099]$$

只关心正确 Token 的概率 $p_{correct} = 0.659$：

$$L = -\log(p_{correct}) = -\log(0.659) \approx 0.417$$

正确 Token 概率越高，Loss 越小；越低，Loss 越大。

**PyTorch 的 `CrossEntropyLoss` 已经组合了 LogSoftmax 和 Negative Log Likelihood，不要自己先做 Softmax。**

`CrossEntropyLoss` 要求类别维度在第二维，而 logits 是 `[B, T, V]`，所以先展平：

```python
loss_fn = nn.CrossEntropyLoss()
B, T, V = logits.shape
loss = loss_fn(logits.view(B * T, V), targets.view(B * T))
```

| | 展平前 | 展平后 |
|---|---|---|
| Logits | `[2, 4, 100]` | `[8, 100]` |
| Targets | `[2, 4]` | `[8]` |
| Loss | | 标量 |

展平是把每个 Token 位置都当作一个独立的分类任务，Loss 是所有 Batch、所有位置的平均：

$$L = -\frac{1}{BT}\sum_{b=1}^{B}\sum_{t=1}^{T} \log P(y_{b,t} \mid x_{b,1:t})$$

## 5. Backpropagation：Loss 如何更新参数

```python
loss.backward()
```

按 Chain Rule 计算每个参数的梯度 $\frac{\partial L}{\partial \theta}$，梯度从后往前传：

```text
Loss → LM Head → Final LayerNorm → Transformer Block 2 → Transformer Block 1 → Embedding
```

Optimizer 用梯度更新参数。最简单的 SGD：

$$\theta_{new} = \theta_{old} - \eta \frac{\partial L}{\partial \theta}$$

θ 是参数，η 是学习率。本阶段使用 AdamW：它根据梯度一阶、二阶移动平均自适应调整更新幅度，并使用 Decoupled Weight Decay。

```python
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

每一步训练：

```python
optimizer.zero_grad()
logits = model(input_ids)
loss = loss_fn(...)
loss.backward()
optimizer.step()
```

**为什么每次都要 `optimizer.zero_grad()`？** PyTorch 默认累积梯度而不是覆盖；不清零的话，这次的梯度会叠加到上一次的上面。

## 6. GPU/XPU 执行视角：训练比推理多了什么

| Operation | Forward | Backward |
|---|---|---|
| Embedding | Lookup | Embedding 梯度累积 |
| Linear / GEMM | 矩阵乘 | 输入梯度 + 权重梯度两次 GEMM |
| Attention | QKᵀ、Softmax、PV | 对应的反向计算 |
| LayerNorm | Reduction | Reduction + Elementwise |
| GELU | Elementwise | Elementwise |
| CrossEntropy | 计算 Loss | Logits 梯度 |

推理主要只有 Forward；训练是 Forward → Loss → Backward → Update，而且要保存（或重算）Forward 的中间结果供 Backward 使用，这是训练显存通常比推理高的原因之一。

在 Intel XPU 上：Linear / GEMM 的正反向都能用矩阵单元（如 DPAS）；LayerNorm 和 Softmax 含 Reduction；Embedding Backward 要把多个 Token 对同一行的梯度累加起来；Autograd 负责调度反向算子。现阶段先把训练流程跑通，不优化 Kernel。

## 7. 完整 Training Loop

先不用真实语料，用一个循环 Token 序列：

```python
pattern = [10, 20, 30, 40, 50]
data = torch.tensor(pattern * 200, dtype=torch.long)   # 10 → 20 → 30 → 40 → 50 → 10 → ...
```

### Step A：取 Batch

```python
x, y = get_batch(data, 2, 4)
# 可能得到 x = [[10, 20, 30, 40], [20, 30, 40, 50]]
#          y = [[20, 30, 40, 50], [30, 40, 50, 10]]
```

### Step B：创建模型和优化器（复用 Phase 4 的 `MiniGPT`）

```python
device = "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
model = MiniGPT(vocab_size=100, d_model=8, n_heads=2, d_ff=32, n_layers=2, max_seq_len=16).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
```

### Step C：训练

```python
batch_size, block_size, num_steps = 8, 4, 300
model.train()
for step in range(num_steps):
    input_ids, targets = get_batch(data, batch_size, block_size, device)   # 见第 9 节
    optimizer.zero_grad()
    logits = model(input_ids)
    B, T, V = logits.shape
    loss = loss_fn(logits.reshape(B * T, V), targets.reshape(B * T))
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f"Step {step}: Loss = {loss.item():.4f}")
```

课程给的是示意趋势（4.8 → 2.1 → 1.2 → 0.7 → 0.4 → 0.3），具体数值受随机初始化和随机 Batch 影响。**重点是 Loss 总体下降。**

实测曲线（左：课程设置 300 步、5 个随机种子；右：同一设置训练到 2000 步，对数坐标）：

![exp05 training loss](../figures/exp05_training_loss.png)

这只是 Toy Dataset，模型学到的是一个周期规律，不代表学会了自然语言。

## 8. 训练后验证

```python
model.eval()
with torch.no_grad():
    logits = model(torch.tensor([[10, 20, 30, 40]], device=device))
    predicted_token = torch.argmax(logits[:, -1, :], dim=-1)
print(predicted_token)    # 理想情况：tensor([50])
```

输入 10 → 20 → 30 → 40，训练数据告诉模型下一个应该是 50。这里用 `argmax` 直接取最高分，暂不引入 Temperature、Top-K、Top-P。

## 9. XPU 注意事项

让同一份代码在 CPU 和 XPU 上都稳妥：原始 `data` 留在 CPU，取出 Batch 后再搬到设备，不要执行 `data = data.to(device)`。

```python
def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,)).tolist()
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
```

## 10. 练习（附答案）

| # | 问题 | 答案 | 解释 |
|---|---|---|---|
| 1 | 为什么 Target 要比 Input 左移一个 Token？ | B：模型用当前及之前的信息预测下一个 Token | 位置 t 的输出对应位置 t+1 的 Token |
| 2 | 为什么 `[B,T,V]` 要 reshape 成 `[B*T,V]` 再传给 CrossEntropyLoss？ | A：CrossEntropyLoss 把每一行当作一个分类样本，类别维度要在第二维 | `[B*T, V]` 或 `[B, V, T]` 都可以，`[B, T, V]` 会报错 |
| 3 | 为什么每步都要 `optimizer.zero_grad()`？ | B：清空上一次累积的梯度，避免叠加 | `.grad` 默认累加 |

完成标准：
- [x] 成功运行 Training Loop
- [x] 观察到 Loss 总体下降
- [x] 输入 `[10,20,30,40]`，预测结果为 `50`
- [x] 理解 Input/Target Shift、CrossEntropyLoss 和 Backpropagation

## 11. 本阶段实测（容器 new_transformer，torch 2.5.1 CPU）

exp05 把课程每一节写成 `assert`，全部通过：

| 章节 | 实测 |
|---|---|
| §1 | 3 个 Token 的随机联合分布上，$P(x_1)P(x_2 \mid x_1)P(x_3 \mid x_1, x_2)$ 与联合概率完全相等（0.021082） |
| §2 | `[10,20,30,40] → [20,30,40,50]`；`get_batch` 输出 `[2,4]`，`y` 恰为 `x` 左移一位，所有 (x, y) 对都符合 10→20→30→40→50→10 |
| §3 | `[2,4] → logits [2,4,100]`，targets `[2,4]` |
| §4 | `softmax([2,1,0.1]) = [0.6590, 0.2424, 0.0986]`，$-\log 0.659 = 0.417$；`CrossEntropyLoss` 与手写 $-\mathrm{mean}(\log\mathrm{softmax}[target])$、LogSoftmax + NLLLoss 三者相等；`[B,V,T]` 不展平也一样，`[B,T,V]` 直接传入报错；未训练时 Loss 4.639 ≈ ln 100 = 4.605；先做 Softmax 再算 CE 得到 0.802（Softmax 做了两次，错误） |
| §5 | `backward()` 后 37/37 个参数张量都有梯度；位置编码只有 0–3 行有梯度（T = 4）；SGD 一步与公式一致；AdamW 第一步与手算（含 decoupled weight decay）一致；不清零连续两次 backward 梯度正好翻倍 |
| §6 | Embedding 输入 `[1,2,1,1]`：第 1 行梯度是 3（累加三次），第 2 行是 1，未出现的行是 0 |
| §7 | 课程训练循环（300 步、AdamW lr 1e-3）：Loss 4.70 → 3.58 → 2.47 → 1.59 → 1.05 → 0.72 → 0.51，曲线见第 7 节的图（`docs/figures/exp05_training_loss.png`，由 exp05 运行时生成） |
| §8 | `[10,20,30,40] → 50`，P(50) = 0.664；每个位置的 argmax 为 `[20,30,40,50]`；循环的 5 种旋转都预测正确；5 个随机种子 5/5 预测正确，最终 Loss 0.38–0.56；训练到 2000 步 Loss 降到 0.005 |
| §9 | `data` 留在 CPU，Batch 搬到目标设备 |
| §10 | 三道题都用代码验证 |

补充说明：
- 课程的 Loss 趋势（300 步到 0.3）比实测略低（0.51），只是收敛快慢不同；多训一些步数 Loss 会继续下降到接近 0（这个 Toy 数据是完全确定的）。
- `get_batch` 里的 `torch.randint(len(data) - block_size - 1, ...)` 上界是开区间，最后一个合法起点（995）永远取不到（实测最大 994）。对训练没有影响，只是少用了一个窗口；写成 `len(data) - block_size` 就能覆盖全部窗口。

## 下一步：[Phase 06 — Autoregressive Inference](phase06_autoregressive_inference.md)

实现 GPT 的逐 Token 生成：

```text
Prompt [10, 20, 30] → GPT → 预测 40 → 追加 → [10, 20, 30, 40] → GPT → 预测 50 → ...
```

这也是理解 Prefill、Decode、KV Cache 和 Sampling 的基础。
