===== user =====
如何自己写一个transformer

===== user =====
Original custom instructions no longer available

===== assistant =====
如果你想自己从零写一个 Transformer，我建议不要一开始就尝试复现 Qwen3.6、DeepSeek 或 GPT-4，而是先用 **PyTorch 从零实现一个 GPT-style Decoder-only Transformer**。

这样做的好处是：你可以真正理解 Transformer 内部每个 Tensor 是怎么变化的、Attention 怎么计算、GPU 怎么执行，以及最终怎么生成下一个 Token。

结合你之前学习的 Qwen、GQA、MoE、Prefill、Decode，我建议按照下面的路线学习。

# 一、先理解：我们到底要写什么？

Transformer 可以理解成一个由多个相同结构的 Block 堆叠起来的 Neural Network。

<AsyncImage query="decoder only transformer GPT architecture diagram token embedding positional embedding masked multi head self attention feed forward residual layer norm" aspectRatio="16:9" width="100%" fit="contain"/>

我们先实现一个最简单的 GPT：

<box border radius="lg" padding={3} gap={3}>
  <title size="lg">Mini GPT Architecture</title>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Input Tokens**

    <text color="secondary" size="xs">[I, love, AI]</text>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary" size="lg"/>
  </box>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Token Embedding + Position Embedding**

    <text color="secondary" size="xs">[B, T, d_model]</text>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary" size="lg"/>
  </box>
  {#each [1,2,3] as n}
    <box border={{size:1,color:"#16A34A"}} radius="md" padding={3} gap={2}>
      <row align="center" justify="between">
        **Transformer Block {n}**
        <badge color="success">重复 N 次</badge>
      </row>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        Masked Multi-Head Self-Attention
      </box>
      <box align="center">
        <icon name="arrow-down" color="secondary"/>
      </box>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        Feed Forward Network (MLP)
      </box>
      <caption color="secondary" textAlign="center">Residual Connection + LayerNorm</caption>
    </box>
    {#if n !== 3}
      <box align="center">
        <icon name="arrow-down" color="secondary"/>
      </box>
    {/if}
  {/each}
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Final LayerNorm + LM Head**
    <text color="secondary" size="xs">[B, T, vocab_size]</text>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(234,179,8,0.12)" radius="md" padding={3} align="center">
    **Logits → Softmax → Sampling**
    <text color="secondary" size="xs">预测下一个 Token</text>
  </box>
</box>

这里我们先实现：

- Decoder-only Transformer
- Causal Self-Attention
- Multi-Head Attention (MHA)
- Feed Forward Network (FFN)
- Residual Connection
- LayerNorm
- Next Token Prediction

暂时不实现 GQA、MoE、RoPE、KV Cache。这些是第二阶段要增加的内容。

# 二、从 Model Architecture 开始

先定义一个小模型：

| Parameter | Value | 含义 |
|---|---:|---|
| vocab_size | 10000 | 词表大小 |
| d_model | 256 | Hidden Dimension |
| n_heads | 8 | Attention Heads |
| head_dim | 32 | 每个 Head 的维度 |
| n_layers | 4 | Transformer Blocks |
| max_seq_len | 512 | 最大序列长度 |
| batch_size | 2 | Batch Size |

其中：

\[
d_{model}=n_{heads}\times head_{dim}
\]

所以：

\[
256=8\times32
\]

假设输入：

```python
input_ids.shape = [2, 128]
```

意味着：

- Batch = 2
- Sequence Length = 128
- 每个位置是一个 Token ID。

经过 Embedding：

```python
x.shape = [2, 128, 256]
```

这个 `[B,T,C]` 是后面理解 Transformer 的关键。

# 三、自己写 Transformer：代码实现

下面我们用 PyTorch 实现一个可以运行的 Decoder-only Transformer。

## 1. Multi-Head Self-Attention

这是 Transformer 最核心的部分。

首先：

\[
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
\]

然后：

\[
Attention(Q,K,V)=
Softmax\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V
\]

其中 M 是 Causal Mask。

为什么需要 Causal Mask？

因为 GPT 是自回归模型（Autoregressive Model）。

例如：

```text
I love deep learning
```

当模型预测 `love` 时，只能看到 `I`，不能提前看到 `deep learning`。

<AsyncImage query="causal self attention lower triangular attention mask matrix transformer visualization" aspectRatio="16:9" width="100%" fit="contain"/>

代码：

<CodeBlock language="python" editable>
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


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

        # 1. Project Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Split into multiple heads
        q = q.view(B, T, self.n_heads, self.head_dim)
        k = k.view(B, T, self.n_heads, self.head_dim)
        v = v.view(B, T, self.n_heads, self.head_dim)

        # [B, H, T, D]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 3. Causal Self Attention
        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True
        )

        # 4. Merge heads
        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, C)

        return self.out_proj(out)
</CodeBlock>

这里重点理解 Tensor Shape：

| Tensor | Shape |
|---|---|
| Input X | [2, 128, 256] |
| Q | [2, 8, 128, 32] |
| K | [2, 8, 128, 32] |
| V | [2, 8, 128, 32] |
| Attention Output | [2, 8, 128, 32] |
| Merged Output | [2, 128, 256] |

你可以看到：

原本每个 Token 有 256 个 Features。

我们把它拆成 8 个 Attention Heads，每个 Head 负责 32 个 Features。

最后再合并回来。

## 2. Feed Forward Network (FFN)

Attention 主要负责 Token 之间的信息交互。

FFN 负责对每个 Token 的 Feature 进行非线性变换。

经典 Transformer FFN：

\[
FFN(x)=W_2\cdot ReLU(W_1x+b_1)+b_2
\]

通常 Intermediate Dimension 是 Hidden Dimension 的 4 倍。

例如：

\[
256\rightarrow1024\rightarrow256
\]

代码：

<CodeBlock language="python" editable>
class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        return self.net(x)
</CodeBlock>

注意：这里的 FFN 对每个 Token 独立计算，不会在不同 Token 之间交换信息。

## 3. Transformer Block

现在把 Attention 和 FFN 组合起来。

使用 Pre-LayerNorm 结构：

\[
x'=x+Attention(LN(x))
\]

\[
y=x'+FFN(LN(x'))
\]

为什么需要 Residual Connection？

因为当 Transformer 有几十层、上百层时，直接堆叠 Neural Network 容易出现梯度传播问题。

Residual Connection 提供一条 Identity Path，让梯度更容易向前传播。

代码：

<CodeBlock language="python" editable>
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(
            d_model, n_heads
        )

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(self, x):

        # Attention + Residual
        x = x + self.attention(self.ln1(x))

        # FFN + Residual
        x = x + self.ffn(self.ln2(x))

        return x
</CodeBlock>

## 4. 完整 GPT Model

最后将 Embedding、Transformer Blocks、LM Head 组合起来。

<CodeBlock language="python" editable>
class MiniGPT(nn.Module):
    def __init__(
        self,
        vocab_size=10000,
        d_model=256,
        n_heads=8,
        n_layers=4,
        max_seq_len=512
    ):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, d_model
        )

        self.position_embedding = nn.Embedding(
            max_seq_len, d_model
        )

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)

        self.lm_head = nn.Linear(
            d_model, vocab_size, bias=False
        )

    def forward(self, input_ids, targets=None):

        B, T = input_ids.shape

        positions = torch.arange(
            T, device=input_ids.device
        )

        # Token + Position Embedding
        x = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions)
        )

        # Transformer Blocks
        for block in self.blocks:
            x = block(x)

        # LM Head
        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1)
            )

        return logits, loss
</CodeBlock>

现在我们已经有一个完整的 Transformer 模型了。

测试一下：

```python
model = MiniGPT()

input_ids = torch.randint(0, 10000, (2, 128))

logits, loss = model(input_ids)

print(logits.shape)
```

输出：

```text
torch.Size([2, 128, 10000])
```

为什么？

\[
[B,T,V]=[2,128,10000]
\]

每一个 Token 位置都会输出一个长度为 10000 的 Vector，表示模型对整个 Vocabulary 的预测分数（Logits）。

# 四、Algorithm：模型如何训练？

我们现在有了模型，但是它还没有学会任何语言知识。

需要训练（Training）。

这里采用 Next Token Prediction。

假设原始 Token Sequence：

```text
I love machine learning
```

训练时：

| Input | Target |
|---|---|
| I | love |
| I love | machine |
| I love machine | learning |

实际上我们会将 Input 和 Target 整体 Shift 一个位置。

```python
input_ids = tokens[:, :-1]
targets = tokens[:, 1:]

logits, loss = model(input_ids, targets)

optimizer.zero_grad()

loss.backward()

optimizer.step()
```

整个过程：

<box border radius="lg" padding={3} gap={2}>
  <list connector="solid" marker="number" gap={2}>
    <list-item>
      **Forward Pass**

      输入 Token，计算 Logits。
    </list-item>
    <list-item>
      **Cross Entropy Loss**

      比较模型预测和真实 Next Token。
    </list-item>
    <list-item>
      **Backward Pass**

      通过 Backpropagation 计算每个 Parameter 的 Gradient。
    </list-item>
    <list-item>
      **Optimizer Step**

      使用 AdamW 更新 Weight。
    </list-item>
    <list-item>
      **Repeat**

      反复训练，逐渐降低 Loss。
    </list-item>
  </list>
</box>

这里有一个非常重要的区别：

**写出 Transformer Architecture ≠ 训练出一个 LLM。**

你现在完成的是模型结构的实现。要训练出真正能理解语言的模型，还需要 Tokenizer、Training Dataset、Optimizer、Learning Rate Schedule 和大量计算资源。

# 五、GPU/XPU Execution：Transformer 在 GPU 上怎么执行？

这部分对你后面研究 Intel XPU Kernel 特别重要。

我们以刚才的 Attention 为例。

\[
Q:[B,H,T,D]
\]

\[
K^T:[B,H,D,T]
\]

第一步：

\[
S=QK^T
\]

得到：

\[
S:[B,H,T,T]
\]

例如：

```text
Q  = [2, 8, 128, 32]
Kᵀ = [2, 8, 32, 128]

S  = [2, 8, 128, 128]
```

第二步：

\[
P=Softmax(S/\sqrt{32}+M)
\]

第三步：

\[
O=PV
\]

得到：

```text
O = [2, 8, 128, 32]
```

从 GPU 执行角度看：

| Operation | GPU 主要执行内容 |
|---|---|
| Q/K/V Projection | Matrix Multiplication |
| QKᵀ | GEMM |
| Scale + Mask | Elementwise |
| Softmax | Reduction |
| PV | GEMM |
| Output Projection | GEMM |

这里就涉及你之前学习的：

- DPAS：Intel XPU 上用于矩阵乘法的专用计算指令。
- GRF：General Register File，存储计算过程中使用的数据。
- SLM：Shared Local Memory，用于 Workgroup 内的数据共享。
- Subgroup：协作执行一组 SIMD 工作项。
- Workgroup：一组 Subgroup 组成的执行单元。

例如，真正实现一个高性能 Flash Attention Kernel 时，我们不会简单地在 Global Memory 中完整存储 `[B,H,T,T]` 的 Attention Matrix。

而是使用 Tiling：

\[
QK^T\rightarrow Online\ Softmax\rightarrow PV
\]

分块计算，减少 Global Memory Traffic。

这就是从 PyTorch Model Architecture 进入 Kernel Implementation 的过程。

# 六、接下来应该如何升级？

当上面的 MiniGPT 跑通后，不要马上去实现整个 Qwen。

建议按照这个顺序升级：

<box border radius="lg" padding={3} gap={3}>
  <title size="lg">Transformer 实现学习路线</title>
  <list connector="solid" marker="number" gap={3}>
    <list-item>
      **Stage 1 — Basic Transformer**

      <badge color="success">当前实现</badge>

      - Embedding
      - MHA
      - Causal Mask
      - FFN
      - Residual + LayerNorm
      - Next Token Prediction
    </list-item>
    <list-item>
      **Stage 2 — Modern Transformer**

      - RMSNorm
      - RoPE
      - SwiGLU
      - GQA / MQA
      - KV Cache

      目标：理解现代 LLM 的基本结构。
    </list-item>
    <list-item>
      **Stage 3 — Advanced LLM**

      - MoE Router
      - Expert Parallelism
      - Prefill / Decode
      - Continuous Batching
      - Speculative Decoding

      目标：理解 Qwen、DeepSeek 的模型设计。
    </list-item>
    <list-item>
      **Stage 4 — GPU/XPU Kernel**

      - Flash Attention
      - Flash Decoding
      - KV Tile / Split-KV
      - DPAS / GRF / SLM
      - Workgroup / Subgroup Optimization

      目标：从 PyTorch 实现进入 Intel XPU Kernel 优化。
    </list-item>
  </list>
</box>

# 七、我建议你先动手做一个实验

我们可以把刚才的 MiniGPT 当成一个真正的学习 Project，而不只是看代码。

{@body const [stage,setStage] = DIL.useState("basic")}
{@body const [framework,setFramework] = DIL.useState("pytorch")}
{@body const [goal,setGoal] = DIL.useState("understand")}
<box border radius="lg" padding={3} gap={3}>
  **选择你的实现方向**

  <text weight="medium" size="sm">1. 从哪个版本开始？</text>
  <radio-group direction="col" value={stage} onChange={setStage}>
    <radio value="basic">Basic Transformer：从零实现 GPT</radio>
    <radio value="modern">Modern Transformer：RoPE + RMSNorm + GQA</radio>
    <radio value="moe">MoE Transformer：实现类似 Qwen 的 MoE</radio>
    <radio value="kernel">XPU Transformer：进一步实现 GPU/XPU Kernels</radio>
  </radio-group>
  <divider color="subtle"/>
  <text weight="medium" size="sm">2. 使用什么技术栈？</text>
  <radio-group direction="col" value={framework} onChange={setFramework}>
    <radio value="pytorch">PyTorch（推荐，先理解模型）</radio>
    <radio value="numpy">NumPy（从矩阵数学开始）</radio>
    <radio value="triton">Triton / GPU Kernel</radio>
    <radio value="sycl">Intel XPU / SYCL</radio>
  </radio-group>
  <divider color="subtle"/>
  <text weight="medium" size="sm">3. 最主要的目标？</text>
  <radio-group direction="col" value={goal} onChange={setGoal}>
    <radio value="understand">理解 Transformer 数学和内部工作原理</radio>
    <radio value="train">训练一个可以真正生成文本的小 GPT</radio>
    <radio value="optimize">研究 Attention Kernel 和 GPU 性能优化</radio>
  </radio-group>
  <button block onClick={()=>GenUI.issueNewTurn("我想自己实现 Transformer。我的选择：版本="+stage+"；技术栈="+framework+"；目标="+goal+"。请按照这个方向带我一步一步从代码、数学推导、Tensor Shape 到执行原理完成项目。")}>开始实现 Transformer</button>
</box>

**我的建议：先用 PyTorch 写一个完整的 Basic GPT，然后逐步把 MHA 改成 GQA、Position Embedding 改成 RoPE、FFN 改成 SwiGLU，最后再研究 Flash Attention 和 Intel XPU Kernel。**

这样你学到的不只是怎么调用 Transformer，而是真正知道 Qwen / DeepSeek 里面的 Transformer 是怎么构建和运行的。

===== user =====
我想自己实现 Transformer。我的选择：版本=basic；技术栈=pytorch；目标=understand。请按照这个方向带我一步一步从代码、数学推导、Tensor Shape 到执行原理完成项目。

===== assistant =====
很好。我们这次不只是写一个 GPT，而是把它当成一个完整的 **Transformer From Scratch 学习项目**。

我们的目标是：最终你能够不依赖 Hugging Face、Transformers 或现成的模型实现，自己用 PyTorch 写出一个 Decoder-only Transformer，并且能够解释每一行代码背后的数学原理、Tensor Shape 和 GPU 执行过程。

我会采用一种方式：**先理解数学 → 手动推导 Tensor Shape → 自己实现代码 → 验证结果 → 分析 GPU 执行。**

不要一次性写完所有代码。我们分阶段完成，每个阶段都要能够独立运行和验证。

# 1. 项目整体规划

我们的项目叫：

<box border radius="lg" padding={3} gap={2}>
  <row align="center" justify="between">
    <title size="xl">MiniGPT From Scratch</title>
    <badge color="success">PyTorch</badge>
  </row>
  <text color="secondary" size="sm">从零实现一个 Decoder-only Transformer</text>
  <grid columns={2} gap={2}>
    <grid-item>
      <box background="surface-secondary" padding={2} radius="md">
        <title size="xl" color="default" tabularNums>256</title>
        <caption>Hidden Dimension</caption>
      </box>
    </grid-item>
    <grid-item>
      <box background="surface-secondary" padding={2} radius="md">
        <title size="xl" color="default" tabularNums>4</title>
        <caption>Transformer Layers</caption>
      </box>
    </grid-item>
    <grid-item>
      <box background="surface-secondary" padding={2} radius="md">
        <title size="xl" color="default" tabularNums>8</title>
        <caption>Attention Heads</caption>
      </box>
    </grid-item>
    <grid-item>
      <box background="surface-secondary" padding={2} radius="md">
        <title size="xl" color="default" tabularNums>32</title>
        <caption>Head Dimension</caption>
      </box>
    </grid-item>
  </grid>
  **最终要实现的能力：**
  - 输入一段文本。
  - Tokenizer 转换为 Token IDs。
  - Transformer 计算 Contextual Embeddings。
  - LM Head 计算 Logits。
  - Sampling 预测下一个 Token。
  - 自回归生成完整文本。
</box>

## 学习路线

<box border radius="lg" padding={3} gap={3}>
  <list connector="solid" marker="number" gap={3}>
    <list-item>
      **Phase 1 — PyTorch & Tensor Fundamentals**

      <badge color="success">现在开始</badge>

      - Tensor、Matrix、Vector
      - `nn.Linear`
      - `nn.Embedding`
      - Matrix Multiplication
      - Tensor Shape / transpose / reshape
    </list-item>
    <list-item>
      **Phase 2 — Self-Attention**

      - Query、Key、Value
      - QKᵀ
      - Scaling
      - Softmax
      - Attention Mask
      - Multi-Head Attention
    </list-item>
    <list-item>
      **Phase 3 — Transformer Block**

      - Feed Forward Network
      - Residual Connection
      - LayerNorm
      - Pre-LN Transformer
    </list-item>
    <list-item>
      **Phase 4 — Complete GPT**

      - Token Embedding
      - Position Embedding
      - Transformer Layers
      - LM Head
      - Logits
    </list-item>
    <list-item>
      **Phase 5 — Training**

      - Next Token Prediction
      - Cross Entropy
      - Backpropagation
      - AdamW
      - Training Loop
    </list-item>
    <list-item>
      **Phase 6 — Inference**

      - Autoregressive Generation
      - Temperature
      - Top-K / Top-P
      - Prefill / Decode
    </list-item>
  </list>
</box>

# 2. Phase 1：先理解 Transformer 的 Tensor

这是非常重要的一步。

在你后续学习 GQA、MoE、KV Cache、Flash Attention 和 XPU Kernel 时，绝大部分问题都可以追溯到 Tensor Shape。

先定义三个概念：

| 符号 | 含义 | 我们的值 |
|---|---|---:|
| B | Batch Size | 2 |
| T | Sequence Length | 4 |
| C | Hidden Dimension | 8 |

这里先故意把模型做得非常小，方便我们手动计算。

假设输入：

```python
tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80]
])
```

Shape：

\[
X=[B,T]=[2,4]
\]

这代表：

- Batch 里面有 2 条句子。
- 每条句子有 4 个 Token。
- 每个数字是一个 Token ID。

注意：Token ID 本身只是整数，不包含真正的语义信息。

## 2.1 Token Embedding：从 Token ID 到 Vector

Transformer 不能直接使用 Token ID 进行语义计算。

例如：

```text
10 → ?
20 → ?
30 → ?
```

我们需要通过 Embedding Lookup，把每个 Token ID 映射成一个 Vector。

假设：

\[
Vocab\ Size=100
\]

\[
d_{model}=8
\]

那么 Embedding Matrix：

\[
E\in\mathbb{R}^{100\times8}
\]

每个 Token 对应一个 8 维向量。

<AsyncImage query="neural network token embedding lookup matrix token IDs embedding vectors educational diagram" aspectRatio="16:9" width="100%" fit="contain"/>

代码：

```python
import torch
import torch.nn as nn

vocab_size = 100
d_model = 8

embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=d_model
)

tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80]
])

x = embedding(tokens)

print(x.shape)
```

输出：

```text
torch.Size([2, 4, 8])
```

数学上：

\[
X=Embedding(TokenIDs)
\]

Tensor Shape：

\[
[2,4]\rightarrow[2,4,8]
\]

**为什么从 `[2,4]` 变成 `[2,4,8]`？**

因为每个 Token ID 被转换成一个 8 维 Vector。

所以：

- 原来有 2 个 Batch。
- 每个 Batch 有 4 个 Token。
- 每个 Token 现在有 8 个 Features。

## 2.2 nn.Linear：理解矩阵乘法

这是后面 Q、K、V Projection 的基础。

假设：

\[
X:[2,4,8]
\]

我们创建一个 Linear Layer：

```python
linear = nn.Linear(8, 16)

y = linear(x)

print(y.shape)
```

输出：

```text
torch.Size([2, 4, 16])
```

为什么？

PyTorch 的 Linear 本质上是：

\[
Y=XW^T+b
\]

其中：

\[
X:[B,T,C_{in}]
\]

\[
W:[C_{out},C_{in}]
\]

因此：

\[
[2,4,8]\times[8,16]
=
[2,4,16]
\]

注意，`nn.Linear(8,16)` 的 Weight 实际存储 Shape 是 `[16,8]`，PyTorch 在内部执行 Linear 时会使用其转置。

这一步非常关键，因为之后：

```python
q = self.q_proj(x)
k = self.k_proj(x)
v = self.v_proj(x)
```

就是分别通过三个 Linear Layer 对输入 X 做矩阵变换。

# 3. 现在动手：第一个 PyTorch 实验

先不要写 Attention。

我们先验证自己是否真正理解 Embedding 和 Linear。

你可以直接复制运行下面的完整代码。

===== assistant =====
很好。我们这次不只是写一个 GPT，而是把它当成一个完整的 **Transformer From Scratch 学习项目**。

我们的目标是：最终你能够不依赖 Hugging Face、Transformers 或现成的模型实现，自己用 PyTorch 写出一个 Decoder-only Transformer，并且能够解释每一行代码背后的数学原理、Tensor Shape 和 GPU 执行过程。

我会采用一种方式：**先理解数学 → 手动推导 Tensor Shape → 自己实现代码 → 验证结果 → 分析 GPU 执行。**

不要一次性写完所有代码。我们分阶段完成，每个阶段都要能够独立运行和验证。

# 1. 项目整体规划

我们的项目叫：

<box border radius="lg" padding={3} gap={2}>
  <row align="center" justify="between">
    <title size="xl">MiniGPT From Scratch</title>
    <badge color="success">PyTorch</badge>
  </row>
  <text color="secondary" size="sm">从零实现一个 Decoder-only Transformer</text>
  <grid columns={2} gap={2}>
    <grid-item>
      <box background="surface-secondary" padding={2} radius="md">
        <title size="xl" color="default" tabularNums>256</title>
        <caption>Hidden Dimension</caption>
      </box>
    </grid-item>
    <grid-item>
      <box background="surface-secondary" padding={2} radius="md">
        <title size="xl" color="default" tabularNums>4</title>
        <caption>Transformer Layers</caption>
      </box>
    </grid-item>
    <grid-item>
      <box background="surface-secondary" padding={2} radius="md">
        <title size="xl" color="default" tabularNums>8</title>
        <caption>Attention Heads</caption>
      </box>
    </grid-item>
    <grid-item>
      <box background="surface-secondary" padding={2} radius="md">
        <title size="xl" color="default" tabularNums>32</title>
        <caption>Head Dimension</caption>
      </box>
    </grid-item>
  </grid>
  **最终要实现的能力：**
  - 输入一段文本。
  - Tokenizer 转换为 Token IDs。
  - Transformer 计算 Contextual Embeddings。
  - LM Head 计算 Logits。
  - Sampling 预测下一个 Token。
  - 自回归生成完整文本。
</box>

## 学习路线

<box border radius="lg" padding={3} gap={3}>
  <list connector="solid" marker="number" gap={3}>
    <list-item>
      **Phase 1 — PyTorch & Tensor Fundamentals**

      <badge color="success">现在开始</badge>

      - Tensor、Matrix、Vector
      - `nn.Linear`
      - `nn.Embedding`
      - Matrix Multiplication
      - Tensor Shape / transpose / reshape
    </list-item>
    <list-item>
      **Phase 2 — Self-Attention**

      - Query、Key、Value
      - QKᵀ
      - Scaling
      - Softmax
      - Attention Mask
      - Multi-Head Attention
    </list-item>
    <list-item>
      **Phase 3 — Transformer Block**

      - Feed Forward Network
      - Residual Connection
      - LayerNorm
      - Pre-LN Transformer
    </list-item>
    <list-item>
      **Phase 4 — Complete GPT**

      - Token Embedding
      - Position Embedding
      - Transformer Layers
      - LM Head
      - Logits
    </list-item>
    <list-item>
      **Phase 5 — Training**

      - Next Token Prediction
      - Cross Entropy
      - Backpropagation
      - AdamW
      - Training Loop
    </list-item>
    <list-item>
      **Phase 6 — Inference**

      - Autoregressive Generation
      - Temperature
      - Top-K / Top-P
      - Prefill / Decode
    </list-item>
  </list>
</box>

# 2. Phase 1：先理解 Transformer 的 Tensor

这是非常重要的一步。

在你后续学习 GQA、MoE、KV Cache、Flash Attention 和 XPU Kernel 时，绝大部分问题都可以追溯到 Tensor Shape。

先定义三个概念：

| 符号 | 含义 | 我们的值 |
|---|---|---:|
| B | Batch Size | 2 |
| T | Sequence Length | 4 |
| C | Hidden Dimension | 8 |

这里先故意把模型做得非常小，方便我们手动计算。

假设输入：

```python
tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80]
])
```

Shape：

\[
X=[B,T]=[2,4]
\]

这代表：

- Batch 里面有 2 条句子。
- 每条句子有 4 个 Token。
- 每个数字是一个 Token ID。

注意：Token ID 本身只是整数，不包含真正的语义信息。

## 2.1 Token Embedding：从 Token ID 到 Vector

Transformer 不能直接使用 Token ID 进行语义计算。

例如：

```text
10 → ?
20 → ?
30 → ?
```

我们需要通过 Embedding Lookup，把每个 Token ID 映射成一个 Vector。

假设：

\[
Vocab\ Size=100
\]

\[
d_{model}=8
\]

那么 Embedding Matrix：

\[
E\in\mathbb{R}^{100\times8}
\]

每个 Token 对应一个 8 维向量。

<AsyncImage query="neural network token embedding lookup matrix token IDs embedding vectors educational diagram" aspectRatio="16:9" width="100%" fit="contain"/>

代码：

```python
import torch
import torch.nn as nn

vocab_size = 100
d_model = 8

embedding = nn.Embedding(
    num_embeddings=vocab_size,
    embedding_dim=d_model
)

tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80]
])

x = embedding(tokens)

print(x.shape)
```

输出：

```text
torch.Size([2, 4, 8])
```

数学上：

\[
X=Embedding(TokenIDs)
\]

Tensor Shape：

\[
[2,4]\rightarrow[2,4,8]
\]

**为什么从 `[2,4]` 变成 `[2,4,8]`？**

因为每个 Token ID 被转换成一个 8 维 Vector。

所以：

- 原来有 2 个 Batch。
- 每个 Batch 有 4 个 Token。
- 每个 Token 现在有 8 个 Features。

## 2.2 nn.Linear：理解矩阵乘法

这是后面 Q、K、V Projection 的基础。

假设：

\[
X:[2,4,8]
\]

我们创建一个 Linear Layer：

```python
linear = nn.Linear(8, 16)

y = linear(x)

print(y.shape)
```

输出：

```text
torch.Size([2, 4, 16])
```

为什么？

PyTorch 的 Linear 本质上是：

\[
Y=XW^T+b
\]

其中：

\[
X:[B,T,C_{in}]
\]

\[
W:[C_{out},C_{in}]
\]

因此：

\[
[2,4,8]\times[8,16]
=
[2,4,16]
\]

注意，`nn.Linear(8,16)` 的 Weight 实际存储 Shape 是 `[16,8]`，PyTorch 在内部执行 Linear 时会使用其转置。

这一步非常关键，因为之后：

```python
q = self.q_proj(x)
k = self.k_proj(x)
v = self.v_proj(x)
```

就是分别通过三个 Linear Layer 对输入 X 做矩阵变换。

# 3. 现在动手：第一个 PyTorch 实验

先不要写 Attention。

我们先验证自己是否真正理解 Embedding 和 Linear。

你可以直接复制运行下面的完整代码。

<CodeBlock language="python" editable>
import torch
import torch.nn as nn

# =================================
# 1. Define model dimensions
# =================================

B = 2
T = 4
C = 8

vocab_size = 100

# =================================
# 2. Input Token IDs
# =================================

tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80]
])

print("Input:", tokens.shape)

# =================================
# 3. Token Embedding
# =================================

embedding = nn.Embedding(vocab_size, C)

x = embedding(tokens)

print("Embedding:", x.shape)

# =================================
# 4. Linear Projection
# =================================

linear = nn.Linear(C, 16)

y = linear(x)

print("Linear:", y.shape)

# =================================
# 5. Inspect Weights
# =================================

print("Embedding Weight:", embedding.weight.shape)
print("Linear Weight:", linear.weight.shape)

# =================================
# 6. Matrix Multiplication
# =================================

print("Input X:", x[0, 0])
print("Output Y:", y[0, 0])
</CodeBlock>

预期输出：

```text
Input: torch.Size([2, 4])
Embedding: torch.Size([2, 4, 8])
Linear: torch.Size([2, 4, 16])

Embedding Weight: torch.Size([100, 8])
Linear Weight: torch.Size([16, 8])
```

# 4. 从 GPU Execution 角度理解

我们暂时只看刚才两个操作。

**Embedding**

Embedding 本质上是一次 Lookup：

\[
X_{b,t,:}=E_{TokenID_{b,t},:}
\]

它主要是从 Embedding Matrix 中读取对应的 Row，而不是执行大型矩阵乘法。

**Linear**

Linear 本质上是 GEMM（General Matrix Multiplication）：

\[
Y=XW^T+b
\]

如果放到 Intel XPU 上：

- Input X 从 Global Memory 读取。
- Weight 从 Global Memory 读取。
- 执行矩阵乘法。
- 根据数据类型和硬件能力，可能使用 DPAS 等矩阵计算指令。
- 将结果写回 Memory。

后面我们研究 Attention Kernel 时，会反复遇到这种计算模式。

---

# 5. 本阶段需要完成的三个小练习

不要急着继续写 Attention。先验证你是否真正掌握了 Tensor Shape。

{@body const exercises = [{q:"如果把 Batch Size 从 2 改成 4，Embedding Output Shape 是多少？",a:["[4, 4, 8]","[2, 4, 8]","[4, 8, 4]"],correct:0,why:"Batch 维度变化，Sequence Length 和 Embedding Dimension 不变。"},{q:"如果 nn.Linear(8, 32)，输入 Shape 是 [2, 4, 8]，输出是什么？",a:["[2, 4, 8]","[2, 4, 32]","[2, 32, 4]"],correct:1,why:"Linear 只改变最后一个维度：8 → 32。"},{q:"nn.Linear(8, 16) 的 Weight Shape 是多少？",a:["[8, 16]","[16, 8]","[2, 4, 16]"],correct:1,why:"PyTorch Linear 的 Weight Shape 是 [out_features, in_features]。"}]}
{@body const [answers,setAnswers] = DIL.useState({})}
{@body const [checked,setChecked] = DIL.useState(false)}
<box border radius="lg" padding={3} gap={3}>
  <row align="center" justify="between">
    **Phase 1 — Knowledge Check**
    <badge color="info">3 道题</badge>
  </row>
  {#each exercises as e,i}
    <box gap={2}>
      **{i+1}. {e.q}**
      <radio-group direction="col" value={answers[i]===undefined?"":String(answers[i])} onChange={v=>{setAnswers(p=>({...p,[i]:Number(v)}));setChecked(false);}}>
        {#each e.a as a,j}
          <radio value={String(j)}>{a}</radio>
        {/each}
      </radio-group>
      {#if checked}
        <box background="surface-secondary" radius="md" padding={2} gap={1}>
          <row align="center" gap={2}>
            {#if answers[i]===e.correct}
              <icon name="check-circle-filled" color="success"/>
              **正确**
            {:else}
              <icon name="x-circle" color="danger"/>
              **正确答案：{e.a[e.correct]}**
            {/if}
          </row>
          <text size="sm" color="secondary">{e.why}</text>
        </box>
      {/if}
    </box>
    {#if i!==2}
      <divider color="subtle"/>
    {/if}
  {/each}
  <button block disabled={Object.keys(answers).length!==3} onClick={()=>setChecked(true)}>检查答案</button>
  {#if checked}
    <title size="lg" color="success">得分：{exercises.filter((e,i)=>answers[i]===e.correct).length}/3</title>
  {/if}
</box>

## 下一步：Phase 2 — Self-Attention

完成这一阶段后，我们进入整个项目最重要的部分：

**自己从零写 Multi-Head Self-Attention，不调用 `F.scaled_dot_product_attention()`。**

我们会依次推导：

1. 为什么需要 Query、Key、Value？
2. 为什么 \(QK^T\) 能计算 Token 之间的相关性？
3. 为什么要除以 \(\sqrt{d_k}\)？
4. Softmax 如何把 Score 转换成 Attention Probability？
5. Causal Mask 为什么是一个 Lower Triangular Matrix？
6. 如何把 Single-Head Attention 扩展成 Multi-Head Attention？

而且会用一个只有 4 个 Token 的例子，手工算出完整的 Attention Matrix。

**我们的原则是：每一个公式都能对应到一段 PyTorch 代码，每一段代码都能解释它的 Tensor Shape。**

先运行上面的代码，完成三个练习。把运行结果或者遇到的疑问发给我，我们就开始真正推导 Attention。

===== assistant =====
<CodeBlock language="python" editable>
import torch
import torch.nn as nn

# =================================
# 1. Define model dimensions
# =================================

B = 2
T = 4
C = 8

vocab_size = 100

# =================================
# 2. Input Token IDs
# =================================

tokens = torch.tensor([
    [10, 20, 30, 40],
    [50, 60, 70, 80]
])

print("Input:", tokens.shape)

# =================================
# 3. Token Embedding
# =================================

embedding = nn.Embedding(vocab_size, C)

x = embedding(tokens)

print("Embedding:", x.shape)

# =================================
# 4. Linear Projection
# =================================

linear = nn.Linear(C, 16)

y = linear(x)

print("Linear:", y.shape)

# =================================
# 5. Inspect Weights
# =================================

print("Embedding Weight:", embedding.weight.shape)
print("Linear Weight:", linear.weight.shape)

# =================================
# 6. Matrix Multiplication
# =================================

print("Input X:", x[0, 0])
print("Output Y:", y[0, 0])
</CodeBlock>

预期输出：

```text
Input: torch.Size([2, 4])
Embedding: torch.Size([2, 4, 8])
Linear: torch.Size([2, 4, 16])

Embedding Weight: torch.Size([100, 8])
Linear Weight: torch.Size([16, 8])
```

# 4. 从 GPU Execution 角度理解

我们暂时只看刚才两个操作。

**Embedding**

Embedding 本质上是一次 Lookup：

\[
X_{b,t,:}=E_{TokenID_{b,t},:}
\]

它主要是从 Embedding Matrix 中读取对应的 Row，而不是执行大型矩阵乘法。

**Linear**

Linear 本质上是 GEMM（General Matrix Multiplication）：

\[
Y=XW^T+b
\]

如果放到 Intel XPU 上：

- Input X 从 Global Memory 读取。
- Weight 从 Global Memory 读取。
- 执行矩阵乘法。
- 根据数据类型和硬件能力，可能使用 DPAS 等矩阵计算指令。
- 将结果写回 Memory。

后面我们研究 Attention Kernel 时，会反复遇到这种计算模式。

---

# 5. 本阶段需要完成的三个小练习

不要急着继续写 Attention。先验证你是否真正掌握了 Tensor Shape。

{@body const exercises = [{q:"如果把 Batch Size 从 2 改成 4，Embedding Output Shape 是多少？",a:["[4, 4, 8]","[2, 4, 8]","[4, 8, 4]"],correct:0,why:"Batch 维度变化，Sequence Length 和 Embedding Dimension 不变。"},{q:"如果 nn.Linear(8, 32)，输入 Shape 是 [2, 4, 8]，输出是什么？",a:["[2, 4, 8]","[2, 4, 32]","[2, 32, 4]"],correct:1,why:"Linear 只改变最后一个维度：8 → 32。"},{q:"nn.Linear(8, 16) 的 Weight Shape 是多少？",a:["[8, 16]","[16, 8]","[2, 4, 16]"],correct:1,why:"PyTorch Linear 的 Weight Shape 是 [out_features, in_features]。"}]}
{@body const [answers,setAnswers] = DIL.useState({})}
{@body const [checked,setChecked] = DIL.useState(false)}
<box border radius="lg" padding={3} gap={3}>
  <row align="center" justify="between">
    **Phase 1 — Knowledge Check**
    <badge color="info">3 道题</badge>
  </row>
  {#each exercises as e,i}
    <box gap={2}>
      **{i+1}. {e.q}**
      <radio-group direction="col" value={answers[i]===undefined?"":String(answers[i])} onChange={v=>{setAnswers(p=>({...p,[i]:Number(v)}));setChecked(false);}}>
        {#each e.a as a,j}
          <radio value={String(j)}>{a}</radio>
        {/each}
      </radio-group>
      {#if checked}
        <box background="surface-secondary" radius="md" padding={2} gap={1}>
          <row align="center" gap={2}>
            {#if answers[i]===e.correct}
              <icon name="check-circle-filled" color="success"/>
              **正确**
            {:else}
              <icon name="x-circle" color="danger"/>
              **正确答案：{e.a[e.correct]}**
            {/if}
          </row>
          <text size="sm" color="secondary">{e.why}</text>
        </box>
      {/if}
    </box>
    {#if i!==2}
      <divider color="subtle"/>
    {/if}
  {/each}
  <button block disabled={Object.keys(answers).length!==3} onClick={()=>setChecked(true)}>检查答案</button>
  {#if checked}
    <title size="lg" color="success">得分：{exercises.filter((e,i)=>answers[i]===e.correct).length}/3</title>
  {/if}
</box>

## 下一步：Phase 2 — Self-Attention

完成这一阶段后，我们进入整个项目最重要的部分：

**自己从零写 Multi-Head Self-Attention，不调用 `F.scaled_dot_product_attention()`。**

我们会依次推导：

1. 为什么需要 Query、Key、Value？
2. 为什么 \(QK^T\) 能计算 Token 之间的相关性？
3. 为什么要除以 \(\sqrt{d_k}\)？
4. Softmax 如何把 Score 转换成 Attention Probability？
5. Causal Mask 为什么是一个 Lower Triangular Matrix？
6. 如何把 Single-Head Attention 扩展成 Multi-Head Attention？

而且会用一个只有 4 个 Token 的例子，手工算出完整的 Attention Matrix。

**我们的原则是：每一个公式都能对应到一段 PyTorch 代码，每一段代码都能解释它的 Tensor Shape。**

先运行上面的代码，完成三个练习。把运行结果或者遇到的疑问发给我，我们就开始真正推导 Attention。

===== user =====
done and go next

===== assistant =====
很好，我们进入 **Phase 2 — Self-Attention**。

这一阶段是整个 Transformer 学习项目最重要的部分。你后面研究 Qwen、DeepSeek、GQA、Flash Attention、KV Cache，实际上都会不断回到这里。

先纠正一个小细节：刚才的三个练习中，你前两题正确，第三题需要注意：`nn.Linear(8,16)` 的 Weight Shape 是 `[16,8]`，而不是 `[8,16]`。这是因为 PyTorch 将 Weight 存储为 `[out_features, in_features]`。

今天我们要真正理解一个问题：

**为什么输入一组 Token，经过 Self-Attention，就能让每个 Token 获得其他 Token 的信息？**

# Phase 2.1 — Understand Self-Attention

## 1. 先理解 Self-Attention 要解决什么问题

假设输入一句话：

```text
The animal didn't cross the street because it was tired.
```

这里的 `it` 指的是 `animal`。

模型需要根据上下文判断 `it` 与哪个 Token 有关联。

传统 Embedding 的问题是：

每个 Token 刚开始只有自己的 Embedding Vector。

例如：

\[
X=[x_1,x_2,x_3,x_4]
\]

每个 \(x_i\) 都是一个独立的 Vector。

但是我们希望：

\[
Output_i=f(x_1,x_2,\ldots,x_T)
\]

也就是说，每个 Token 的输出都可以根据其他 Token 的信息进行更新。

这就是 Self-Attention 的核心思想：

**每个 Token 根据自己与其他 Token 的相关程度，决定应该从其他 Token 获取多少信息。**

<AsyncImage query="self attention transformer tokens query key value attention weighted sum educational architecture diagram" aspectRatio="16:9" width="100%" fit="contain"/>

## 2. Q、K、V 到底是什么？

这是最关键的三个概念。

我们可以用一个搜索系统来理解：

| 名称 | 全称 | 直观理解 |
|---|---|---|
| Q | Query | 我现在想寻找什么信息？ |
| K | Key | 我能提供什么信息？ |
| V | Value | 我实际提供的内容是什么？ |

假设每个 Token 都有自己的 Q、K、V。

- Query 和 Key 用来计算匹配程度。
- 匹配程度经过 Softmax，变成 Attention Weights。
- Attention Weights 决定从各个 Value 中获取多少信息。

数学公式：

首先计算：

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

其中：

- X：输入 Token Embeddings。
- \(W_Q\)：Query Projection Weight。
- \(W_K\)：Key Projection Weight。
- \(W_V\)：Value Projection Weight。

为什么需要三个不同的 Projection？

因为模型希望学习三种不同的表示：

1. Query 学习如何提出信息需求。
2. Key 学习如何表达自己是否匹配某种需求。
3. Value 学习真正应该传递什么信息。

注意：Q、K、V 并不是人为定义的固定语义，而是通过 Training 学出来的三个不同 Linear Projection。

## 3. 先确定我们的 Tensor Shape

继续使用之前的小模型。

| Parameter | Value |
|---|---:|
| Batch Size (B) | 2 |
| Sequence Length (T) | 4 |
| d_model | 8 |
| n_heads | 2 |
| head_dim | 4 |

输入：

\[
X:[2,4,8]
\]

首先经过三个 Linear：

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

三个 Projection 的 Weight：

\[
W_Q,W_K,W_V\in\mathbb{R}^{8\times8}
\]

所以：

<box border radius="lg" padding={3} gap={2}>
  **QKV Projection**
  <box background="rgba(59,130,246,0.10)" radius="md" padding={2} align="center">
    **Input X**

    [2, 4, 8]
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <grid columns={3} gap={2}>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **Wq**
        <text size="xs">[8,8]</text>
        <icon name="arrow-down" color="secondary"/>
        **Q**
        <text size="xs">[2,4,8]</text>
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **Wk**
        <text size="xs">[8,8]</text>
        <icon name="arrow-down" color="secondary"/>
        **K**
        <text size="xs">[2,4,8]</text>
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **Wv**
        <text size="xs">[8,8]</text>
        <icon name="arrow-down" color="secondary"/>
        **V**
        <text size="xs">[2,4,8]</text>
      </box>
    </grid-item>
  </grid>
</box>

到这里，我们得到：

```python
Q.shape = [2, 4, 8]
K.shape = [2, 4, 8]
V.shape = [2, 4, 8]
```

但是现在还没有真正计算 Attention。

# 4. Attention Score：为什么要计算 Q × Kᵀ？

这是数学上最重要的一步。

我们先把问题简化到一个 Head。

假设有 4 个 Token：

\[
Q=
\begin{bmatrix}
1&0\\
0&1\\
1&1\\
1&0
\end{bmatrix}
\]

\[
K=
\begin{bmatrix}
1&0\\
0&1\\
1&1\\
0&1
\end{bmatrix}
\]

这里每个 Token 的 Q 和 K 都是 2 维 Vector。

现在计算：

\[
S=QK^T
\]

为什么要转置 K？

因为我们希望计算每个 Query 与所有 Key 的 Dot Product。

\[
S_{ij}=Q_i\cdot K_j
\]

展开：

\[
S=
\begin{bmatrix}
1&0&1&0\\
0&1&1&1\\
1&1&2&1\\
1&0&1&0
\end{bmatrix}
\]

例如：

\[
S_{1,3}=[1,0]\cdot[1,1]=1
\]

\[
S_{3,3}=[1,1]\cdot[1,1]=2
\]

所以第三个 Query 和第三个 Key 的匹配分数是 2。

**这就是 Attention Score：通过 Dot Product 计算 Query 和 Key 的相似程度。**

Tensor Shape：

\[
Q:[B,T,D]
\]

\[
K^T:[B,D,T]
\]

因此：

\[
QK^T:[B,T,T]
\]

例如：

```text
Q  = [2, 4, 4]
Kᵀ = [2, 4, 4]

S  = [2, 4, 4]
```

注意这里的最后两个维度：

`[4,4]`

代表 4 个 Query 分别与 4 个 Key 进行匹配。

# 5. 为什么要除以 √dₖ？

Attention 的完整公式：

\[
S=\frac{QK^T}{\sqrt{d_k}}
\]

为什么不能直接使用 \(QK^T\)？

原因是 Dot Product 的数值可能随着向量维度增加而变大。

假设 Q 和 K 的每个元素都是独立的、均值为 0、方差为 1 的随机变量。

那么：

\[
Q\cdot K=\sum_{i=1}^{d_k}Q_iK_i
\]

它的方差大约为：

\[
Var(Q\cdot K)=d_k
\]

因此维度越大，Score 的波动通常越大。

如果直接 Softmax：

\[
Softmax([10,20,30,40])
\]

概率会非常集中，容易让 Softmax 进入梯度很小的区域。

所以我们除以：

\[
\sqrt{d_k}
\]

使 Score 的方差大致恢复到 1。

例如：

\[
d_k=64
\]

那么：

\[
\sqrt{d_k}=8
\]

这就是 Scaled Dot-Product Attention 中 Scaling 的来源。

# 6. Softmax：从 Score 到 Attention Weights

现在我们有了 Score Matrix：

\[
S=
\begin{bmatrix}
2&1&0\\
1&3&2\\
0&1&2
\end{bmatrix}
\]

先暂时忽略 Causal Mask。

Softmax 的计算：

\[
P_{ij}=
\frac{e^{S_{ij}}}
{\sum_{j=1}^{T}e^{S_{ij}}}
\]

注意：Softmax 是对每一个 Query 对应的整行 Key Score 进行归一化。

例如第一行：

\[
Softmax([2,1,0])
\]

大约得到：

\[
[0.665,0.245,0.090]
\]

意味着：

- 从第一个 Token 获取约 66.5% 的信息。
- 从第二个 Token 获取约 24.5% 的信息。
- 从第三个 Token 获取约 9% 的信息。

因此：

\[
P=Softmax(S)
\]

每一行的概率和等于 1。

# 7. 最后一步：Attention Weights × V

我们终于得到：

\[
P=Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)
\]

现在计算：

\[
Output=PV
\]

为什么？

因为 P 表示每个 Query 应该从各个 Value 获取多少信息。

假设：

\[
P=[0.7,0.2,0.1]
\]

\[
V=
\begin{bmatrix}
10&0\\
0&10\\
10&10
\end{bmatrix}
\]

那么：

\[
Output=0.7[10,0]+0.2[0,10]+0.1[10,10]
\]

最终：

\[
Output=[8,3]
\]

这意味着原来的 Query Token 现在获得了来自三个 Token 的加权信息。

这就是 Self-Attention 完整的计算逻辑：

<box border radius="lg" padding={3} gap={2}>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Input X**
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <grid columns={3} gap={2}>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **Q**
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **K**
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **V**
      </box>
    </grid-item>
  </grid>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Q × Kᵀ**
    <caption>计算 Attention Scores</caption>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Scale + Mask + Softmax**
    <caption>得到 Attention Weights</caption>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(16,185,129,0.10)" radius="md" padding={3} align="center">
    **Attention Weights × V**
    <caption>加权汇总 Value</caption>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(234,179,8,0.12)" radius="md" padding={3} align="center">
    **Attention Output**
  </box>
</box>

公式总结：

\[
\boxed{
Attention(Q,K,V)=
Softmax\left(
\frac{QK^T}{\sqrt{d_k}}+M
\right)V
}
\]

其中 M 是下一节要实现的 Causal Mask。

===== assistant =====
# 8. Causal Mask：为什么 GPT 不能看到未来的 Token？

现在我们还缺少一个非常重要的机制。

刚才的 Attention 允许每个 Token 查看所有 Token。

但 GPT 是 Autoregressive Model（自回归模型），它必须遵守一个规则：

**当前位置只能读取自己以及之前 Token 的信息，不能读取未来 Token。**

假设输入：

```text
I love deep learning
```

我们希望 Attention Matrix 是这样的：

<box border radius="lg" padding={3} gap={2}>
  **Causal Attention Mask**
  <grid columns={5} gap={1}>
    <grid-item/>
    {#each ["I","love","deep","learning"] as w}
      <grid-item>
        <box background="surface-secondary" padding={1} radius="xs" align="center">
          <text size="xs" weight="medium">{w}</text>
        </box>
      </grid-item>
    {/each}
    {#each ["I","love","deep","learning"] as word,i}
      <grid-item>
        <box background="surface-secondary" padding={2} radius="xs" justify="center">
          <text size="xs" weight="medium">{word}</text>
        </box>
      </grid-item>
      {#each [0,1,2,3] as j}
        <grid-item>
          <box radius="xs" padding={2} background={j<=i?"rgba(22,163,74,0.20)":"rgba(220,38,38,0.12)"} align="center">
            {#if j<=i}
              <icon name="check" color="success" size="sm"/>
            {:else}
              <icon name="x" color="danger" size="sm"/>
            {/if}
          </box>
        </grid-item>
      {/each}
    {/each}
  </grid>
  <row align="center" gap={3}>
    <row align="center" gap={1}>
      <box size="10px" radius="xs" background="rgba(22,163,74,0.5)"/>
      <caption>允许读取</caption>
    </row>
    <row align="center" gap={1}>
      <box size="10px" radius="xs" background="rgba(220,38,38,0.4)"/>
      <caption>禁止读取</caption>
    </row>
  </row>
</box>

对应的 Mask：

\[
M=
\begin{bmatrix}
0&-\infty&-\infty&-\infty\\
0&0&-\infty&-\infty\\
0&0&0&-\infty\\
0&0&0&0
\end{bmatrix}
\]

为什么使用 \(-\infty\)？

因为：

\[
e^{-\infty}=0
\]

经过 Softmax 后，被 Mask 的位置概率就变成 0。

例如：

\[
Softmax([2,-\infty,-\infty])
=[1,0,0]
\]

这就是 Causal Mask 的数学原理。

## 8.1 用 PyTorch 实现 Mask

```python
T = 4

mask = torch.triu(
    torch.ones(T, T),
    diagonal=1
).bool()

print(mask)
```

结果：

```text
tensor([
    [False,  True,  True,  True],
    [False, False,  True,  True],
    [False, False, False,  True],
    [False, False, False, False]
])
```

注意：

- `True`：禁止 Attention。
- `False`：允许 Attention。

实际计算时：

```python
scores = scores.masked_fill(
    mask,
    float("-inf")
)
```

这样未来 Token 就不会影响当前 Token 的 Attention。

---

# 9. 真正动手：自己实现 Multi-Head Attention

前面我们理解的是 Single-Head Attention。

现在进入 Multi-Head Attention（MHA）。

为什么要有多个 Heads？

因为不同 Head 可以学习不同的 Attention Patterns。

例如：

- Head 1 可能更关注相邻 Token。
- Head 2 可能更关注语义关联。
- Head 3 可能更关注某种句法关系。

这些只是直观例子，实际每个 Head 学到什么，是由训练决定的。

## 9.1 从 Single Head 到 Multi-Head

我们设置：

\[
d_{model}=8
\]

\[
n_{heads}=2
\]

因此：

\[
d_k=\frac{8}{2}=4
\]

原来的：

\[
Q:[B,T,8]
\]

拆成两个 Head：

\[
Q:[B,2,T,4]
\]

同理：

\[
K,V:[B,2,T,4]
\]

每个 Head 独立计算 Attention：

\[
O_h=Attention(Q_h,K_h,V_h)
\]

最后合并：

\[
O=Concat(O_1,O_2)
\]

再通过 Output Projection：

\[
Y=OW_O
\]

<AsyncImage query="multi head attention transformer split heads concatenate heads output projection architecture diagram" aspectRatio="16:9" width="100%" fit="contain"/>

## 9.2 完整 Tensor Shape 变化

这是我们接下来写代码时最重要的参考：

| Operation | Tensor Shape |
|---|---|
| Input X | `[2,4,8]` |
| Q Projection | `[2,4,8]` |
| K Projection | `[2,4,8]` |
| V Projection | `[2,4,8]` |
| Split Heads | `[2,2,4,4]` |
| QKᵀ | `[2,2,4,4]` |
| Softmax | `[2,2,4,4]` |
| Attention × V | `[2,2,4,4]` |
| Merge Heads | `[2,4,8]` |
| Output Projection | `[2,4,8]` |

这里最容易出错的是：

```python
[B, T, H, D]
```

变成：

```python
[B, H, T, D]
```

对应代码：

```python
q = q.view(B, T, n_heads, head_dim)
q = q.transpose(1, 2)
```

为什么要这样做？

因为我们希望 Attention 的矩阵乘法在每个 Head 内部独立执行。

## 9.3 自己实现完整 Attention

这次不使用：

```python
F.scaled_dot_product_attention()
```

我们自己实现 QKᵀ、Scaling、Mask、Softmax 和 PV。

<CodeBlock language="python" editable>
import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()

        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Q, K, V projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):

        B, T, C = x.shape

        # =================================
        # 1. Q, K, V Projection
        # =================================

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # =================================
        # 2. Split Heads
        # [B, T, C] -> [B, H, T, D]
        # =================================

        q = q.view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        # =================================
        # 3. QK^T
        # =================================

        scores = q @ k.transpose(-2, -1)

        # =================================
        # 4. Scaling
        # =================================

        scores = scores / math.sqrt(self.head_dim)

        # =================================
        # 5. Causal Mask
        # =================================

        mask = torch.triu(
            torch.ones(T, T, device=x.device),
            diagonal=1
        ).bool()

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        # =================================
        # 6. Softmax
        # =================================

        attn_weights = torch.softmax(
            scores,
            dim=-1
        )

        # =================================
        # 7. Attention @ V
        # =================================

        out = attn_weights @ v

        # =================================
        # 8. Merge Heads
        # =================================

        out = out.transpose(1, 2).contiguous()

        out = out.view(B, T, C)

        # =================================
        # 9. Output Projection
        # =================================

        out = self.out_proj(out)

        return out
</CodeBlock>

## 9.4 运行测试

```python
torch.manual_seed(42)

B = 2
T = 4
d_model = 8
n_heads = 2

x = torch.randn(B, T, d_model)

attention = MultiHeadAttention(
    d_model,
    n_heads
)

output = attention(x)

print("Input:", x.shape)
print("Output:", output.shape)
```

预期结果：

```text
Input:  torch.Size([2, 4, 8])
Output: torch.Size([2, 4, 8])
```

输入和输出 Shape 相同。

但它们的数值不同，因为每个 Token 的输出已经融合了其他允许访问的 Token 的信息。

---

# 10. GPU Execution：这段代码在 GPU 上做了什么？

现在我们从 Model Architecture 进入 Kernel Execution。

刚才的 Attention 可以拆成五类操作：

| PyTorch Operation | 底层计算 |
|---|---|
| `q_proj(x)` | GEMM |
| `k_proj(x)` | GEMM |
| `v_proj(x)` | GEMM |
| `q @ k.transpose()` | Batched GEMM |
| `softmax()` | Reduction + Elementwise |
| `attn_weights @ v` | Batched GEMM |
| `out_proj()` | GEMM |

这里有一个重要观察：

假设：

\[
B=2,\ H=2,\ T=4,\ D=4
\]

那么 QKᵀ 的计算是：

\[
[2,2,4,4]\times[2,2,4,4]
\]

其中每个 Batch、每个 Head 都有一组独立的矩阵乘法。

在 Intel XPU 上，这些 GEMM 可以进一步映射到矩阵计算硬件，例如适用情况下使用 DPAS。

而 Softmax 需要对最后一个维度进行 Reduction。

后面你研究 Flash Attention 时，会发现它的核心优化不是改变 Attention 的数学结果，而是改变这些操作的数据流和 Memory Access：

- 不再把完整的 Attention Matrix 写入 Global Memory。
- 使用 Q/K/V Tiles。
- 使用 Online Softmax。
- 尽可能让中间数据留在寄存器或适当的片上存储中。

这也是为什么我们现在必须先理解原始 Attention。

# 11. 本阶段实验：验证你真的理解了 Attention

下面有三个实验。

**实验 A：改变 Head 数量**

保持：

```python
d_model = 8
```

分别测试：

```python
n_heads = 1
n_heads = 2
n_heads = 4
n_heads = 8
```

观察输出 Shape。

你应该发现：

\[
d_k=d_{model}/n_{heads}
\]

但是最终输出 Shape 始终是 `[2,4,8]`。

**实验 B：打印 Attention Weights**

临时修改 forward，在返回结果时也返回 `attn_weights`：

```python
return out, attn_weights
```

然后：

```python
out, weights = attention(x)

print(weights.shape)
print(weights[0, 0])
```

预期：

```text
torch.Size([2, 2, 4, 4])
```

观察第一行：

```text
[1.0000, 0.0000, 0.0000, 0.0000]
```

为什么？

因为第一个 Token 只能看到自己。

观察第二行：

```text
[probability, probability, 0.0000, 0.0000]
```

因为第二个 Token 只能看到前两个 Token。

**实验 C：验证每一行的概率之和**

```python
print(weights.sum(dim=-1))
```

结果应该接近：

```text
tensor([
    [
        [1., 1., 1., 1.],
        [1., 1., 1., 1.]
    ],
    [
        [1., 1., 1., 1.],
        [1., 1., 1., 1.]
    ]
])
```

这是验证 Softmax 和 Causal Mask 是否正确的一个非常有用的方法。

===== assistant =====
很好，我们进入 **Phase 2 — Self-Attention**。

这一阶段是整个 Transformer 学习项目最重要的部分。你后面研究 Qwen、DeepSeek、GQA、Flash Attention、KV Cache，实际上都会不断回到这里。

先纠正一个小细节：刚才的三个练习中，你前两题正确，第三题需要注意：`nn.Linear(8,16)` 的 Weight Shape 是 `[16,8]`，而不是 `[8,16]`。这是因为 PyTorch 将 Weight 存储为 `[out_features, in_features]`。

今天我们要真正理解一个问题：

**为什么输入一组 Token，经过 Self-Attention，就能让每个 Token 获得其他 Token 的信息？**

# Phase 2.1 — Understand Self-Attention

## 1. 先理解 Self-Attention 要解决什么问题

假设输入一句话：

```text
The animal didn't cross the street because it was tired.
```

这里的 `it` 指的是 `animal`。

模型需要根据上下文判断 `it` 与哪个 Token 有关联。

传统 Embedding 的问题是：

每个 Token 刚开始只有自己的 Embedding Vector。

例如：

\[
X=[x_1,x_2,x_3,x_4]
\]

每个 \(x_i\) 都是一个独立的 Vector。

但是我们希望：

\[
Output_i=f(x_1,x_2,\ldots,x_T)
\]

也就是说，每个 Token 的输出都可以根据其他 Token 的信息进行更新。

这就是 Self-Attention 的核心思想：

**每个 Token 根据自己与其他 Token 的相关程度，决定应该从其他 Token 获取多少信息。**

<AsyncImage query="self attention transformer tokens query key value attention weighted sum educational architecture diagram" aspectRatio="16:9" width="100%" fit="contain"/>

## 2. Q、K、V 到底是什么？

这是最关键的三个概念。

我们可以用一个搜索系统来理解：

| 名称 | 全称 | 直观理解 |
|---|---|---|
| Q | Query | 我现在想寻找什么信息？ |
| K | Key | 我能提供什么信息？ |
| V | Value | 我实际提供的内容是什么？ |

假设每个 Token 都有自己的 Q、K、V。

- Query 和 Key 用来计算匹配程度。
- 匹配程度经过 Softmax，变成 Attention Weights。
- Attention Weights 决定从各个 Value 中获取多少信息。

数学公式：

首先计算：

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

其中：

- X：输入 Token Embeddings。
- \(W_Q\)：Query Projection Weight。
- \(W_K\)：Key Projection Weight。
- \(W_V\)：Value Projection Weight。

为什么需要三个不同的 Projection？

因为模型希望学习三种不同的表示：

1. Query 学习如何提出信息需求。
2. Key 学习如何表达自己是否匹配某种需求。
3. Value 学习真正应该传递什么信息。

注意：Q、K、V 并不是人为定义的固定语义，而是通过 Training 学出来的三个不同 Linear Projection。

## 3. 先确定我们的 Tensor Shape

继续使用之前的小模型。

| Parameter | Value |
|---|---:|
| Batch Size (B) | 2 |
| Sequence Length (T) | 4 |
| d_model | 8 |
| n_heads | 2 |
| head_dim | 4 |

输入：

\[
X:[2,4,8]
\]

首先经过三个 Linear：

\[
Q=XW_Q
\]

\[
K=XW_K
\]

\[
V=XW_V
\]

三个 Projection 的 Weight：

\[
W_Q,W_K,W_V\in\mathbb{R}^{8\times8}
\]

所以：

<box border radius="lg" padding={3} gap={2}>
  **QKV Projection**
  <box background="rgba(59,130,246,0.10)" radius="md" padding={2} align="center">
    **Input X**

    [2, 4, 8]
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <grid columns={3} gap={2}>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **Wq**
        <text size="xs">[8,8]</text>
        <icon name="arrow-down" color="secondary"/>
        **Q**
        <text size="xs">[2,4,8]</text>
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **Wk**
        <text size="xs">[8,8]</text>
        <icon name="arrow-down" color="secondary"/>
        **K**
        <text size="xs">[2,4,8]</text>
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **Wv**
        <text size="xs">[8,8]</text>
        <icon name="arrow-down" color="secondary"/>
        **V**
        <text size="xs">[2,4,8]</text>
      </box>
    </grid-item>
  </grid>
</box>

到这里，我们得到：

```python
Q.shape = [2, 4, 8]
K.shape = [2, 4, 8]
V.shape = [2, 4, 8]
```

但是现在还没有真正计算 Attention。

# 4. Attention Score：为什么要计算 Q × Kᵀ？

这是数学上最重要的一步。

我们先把问题简化到一个 Head。

假设有 4 个 Token：

\[
Q=
\begin{bmatrix}
1&0\\
0&1\\
1&1\\
1&0
\end{bmatrix}
\]

\[
K=
\begin{bmatrix}
1&0\\
0&1\\
1&1\\
0&1
\end{bmatrix}
\]

这里每个 Token 的 Q 和 K 都是 2 维 Vector。

现在计算：

\[
S=QK^T
\]

为什么要转置 K？

因为我们希望计算每个 Query 与所有 Key 的 Dot Product。

\[
S_{ij}=Q_i\cdot K_j
\]

展开：

\[
S=
\begin{bmatrix}
1&0&1&0\\
0&1&1&1\\
1&1&2&1\\
1&0&1&0
\end{bmatrix}
\]

例如：

\[
S_{1,3}=[1,0]\cdot[1,1]=1
\]

\[
S_{3,3}=[1,1]\cdot[1,1]=2
\]

所以第三个 Query 和第三个 Key 的匹配分数是 2。

**这就是 Attention Score：通过 Dot Product 计算 Query 和 Key 的相似程度。**

Tensor Shape：

\[
Q:[B,T,D]
\]

\[
K^T:[B,D,T]
\]

因此：

\[
QK^T:[B,T,T]
\]

例如：

```text
Q  = [2, 4, 4]
Kᵀ = [2, 4, 4]

S  = [2, 4, 4]
```

注意这里的最后两个维度：

`[4,4]`

代表 4 个 Query 分别与 4 个 Key 进行匹配。

# 5. 为什么要除以 √dₖ？

Attention 的完整公式：

\[
S=\frac{QK^T}{\sqrt{d_k}}
\]

为什么不能直接使用 \(QK^T\)？

原因是 Dot Product 的数值可能随着向量维度增加而变大。

假设 Q 和 K 的每个元素都是独立的、均值为 0、方差为 1 的随机变量。

那么：

\[
Q\cdot K=\sum_{i=1}^{d_k}Q_iK_i
\]

它的方差大约为：

\[
Var(Q\cdot K)=d_k
\]

因此维度越大，Score 的波动通常越大。

如果直接 Softmax：

\[
Softmax([10,20,30,40])
\]

概率会非常集中，容易让 Softmax 进入梯度很小的区域。

所以我们除以：

\[
\sqrt{d_k}
\]

使 Score 的方差大致恢复到 1。

例如：

\[
d_k=64
\]

那么：

\[
\sqrt{d_k}=8
\]

这就是 Scaled Dot-Product Attention 中 Scaling 的来源。

# 6. Softmax：从 Score 到 Attention Weights

现在我们有了 Score Matrix：

\[
S=
\begin{bmatrix}
2&1&0\\
1&3&2\\
0&1&2
\end{bmatrix}
\]

先暂时忽略 Causal Mask。

Softmax 的计算：

\[
P_{ij}=
\frac{e^{S_{ij}}}
{\sum_{j=1}^{T}e^{S_{ij}}}
\]

注意：Softmax 是对每一个 Query 对应的整行 Key Score 进行归一化。

例如第一行：

\[
Softmax([2,1,0])
\]

大约得到：

\[
[0.665,0.245,0.090]
\]

意味着：

- 从第一个 Token 获取约 66.5% 的信息。
- 从第二个 Token 获取约 24.5% 的信息。
- 从第三个 Token 获取约 9% 的信息。

因此：

\[
P=Softmax(S)
\]

每一行的概率和等于 1。

# 7. 最后一步：Attention Weights × V

我们终于得到：

\[
P=Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)
\]

现在计算：

\[
Output=PV
\]

为什么？

因为 P 表示每个 Query 应该从各个 Value 获取多少信息。

假设：

\[
P=[0.7,0.2,0.1]
\]

\[
V=
\begin{bmatrix}
10&0\\
0&10\\
10&10
\end{bmatrix}
\]

那么：

\[
Output=0.7[10,0]+0.2[0,10]+0.1[10,10]
\]

最终：

\[
Output=[8,3]
\]

这意味着原来的 Query Token 现在获得了来自三个 Token 的加权信息。

这就是 Self-Attention 完整的计算逻辑：

<box border radius="lg" padding={3} gap={2}>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Input X**
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <grid columns={3} gap={2}>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **Q**
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **K**
      </box>
    </grid-item>
    <grid-item>
      <box background="rgba(16,185,129,0.10)" padding={2} radius="md" align="center">
        **V**
      </box>
    </grid-item>
  </grid>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Q × Kᵀ**
    <caption>计算 Attention Scores</caption>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(59,130,246,0.10)" radius="md" padding={3} align="center">
    **Scale + Mask + Softmax**
    <caption>得到 Attention Weights</caption>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(16,185,129,0.10)" radius="md" padding={3} align="center">
    **Attention Weights × V**
    <caption>加权汇总 Value</caption>
  </box>
  <box align="center">
    <icon name="arrow-down" color="secondary"/>
  </box>
  <box background="rgba(234,179,8,0.12)" radius="md" padding={3} align="center">
    **Attention Output**
  </box>
</box>

公式总结：

\[
\boxed{
Attention(Q,K,V)=
Softmax\left(
\frac{QK^T}{\sqrt{d_k}}+M
\right)V
}
\]

其中 M 是下一节要实现的 Causal Mask。

# 8. Causal Mask：为什么 GPT 不能看到未来的 Token？

现在我们还缺少一个非常重要的机制。

刚才的 Attention 允许每个 Token 查看所有 Token。

但 GPT 是 Autoregressive Model（自回归模型），它必须遵守一个规则：

**当前位置只能读取自己以及之前 Token 的信息，不能读取未来 Token。**

假设输入：

```text
I love deep learning
```

我们希望 Attention Matrix 是这样的：

<box border radius="lg" padding={3} gap={2}>
  **Causal Attention Mask**
  <grid columns={5} gap={1}>
    <grid-item/>
    {#each ["I","love","deep","learning"] as w}
      <grid-item>
        <box background="surface-secondary" padding={1} radius="xs" align="center">
          <text size="xs" weight="medium">{w}</text>
        </box>
      </grid-item>
    {/each}
    {#each ["I","love","deep","learning"] as word,i}
      <grid-item>
        <box background="surface-secondary" padding={2} radius="xs" justify="center">
          <text size="xs" weight="medium">{word}</text>
        </box>
      </grid-item>
      {#each [0,1,2,3] as j}
        <grid-item>
          <box radius="xs" padding={2} background={j<=i?"rgba(22,163,74,0.20)":"rgba(220,38,38,0.12)"} align="center">
            {#if j<=i}
              <icon name="check" color="success" size="sm"/>
            {:else}
              <icon name="x" color="danger" size="sm"/>
            {/if}
          </box>
        </grid-item>
      {/each}
    {/each}
  </grid>
  <row align="center" gap={3}>
    <row align="center" gap={1}>
      <box size="10px" radius="xs" background="rgba(22,163,74,0.5)"/>
      <caption>允许读取</caption>
    </row>
    <row align="center" gap={1}>
      <box size="10px" radius="xs" background="rgba(220,38,38,0.4)"/>
      <caption>禁止读取</caption>
    </row>
  </row>
</box>

对应的 Mask：

\[
M=
\begin{bmatrix}
0&-\infty&-\infty&-\infty\\
0&0&-\infty&-\infty\\
0&0&0&-\infty\\
0&0&0&0
\end{bmatrix}
\]

为什么使用 \(-\infty\)？

因为：

\[
e^{-\infty}=0
\]

经过 Softmax 后，被 Mask 的位置概率就变成 0。

例如：

\[
Softmax([2,-\infty,-\infty])
=[1,0,0]
\]

这就是 Causal Mask 的数学原理。

## 8.1 用 PyTorch 实现 Mask

```python
T = 4

mask = torch.triu(
    torch.ones(T, T),
    diagonal=1
).bool()

print(mask)
```

结果：

```text
tensor([
    [False,  True,  True,  True],
    [False, False,  True,  True],
    [False, False, False,  True],
    [False, False, False, False]
])
```

注意：

- `True`：禁止 Attention。
- `False`：允许 Attention。

实际计算时：

```python
scores = scores.masked_fill(
    mask,
    float("-inf")
)
```

这样未来 Token 就不会影响当前 Token 的 Attention。

---

# 9. 真正动手：自己实现 Multi-Head Attention

前面我们理解的是 Single-Head Attention。

现在进入 Multi-Head Attention（MHA）。

为什么要有多个 Heads？

因为不同 Head 可以学习不同的 Attention Patterns。

例如：

- Head 1 可能更关注相邻 Token。
- Head 2 可能更关注语义关联。
- Head 3 可能更关注某种句法关系。

这些只是直观例子，实际每个 Head 学到什么，是由训练决定的。

## 9.1 从 Single Head 到 Multi-Head

我们设置：

\[
d_{model}=8
\]

\[
n_{heads}=2
\]

因此：

\[
d_k=\frac{8}{2}=4
\]

原来的：

\[
Q:[B,T,8]
\]

拆成两个 Head：

\[
Q:[B,2,T,4]
\]

同理：

\[
K,V:[B,2,T,4]
\]

每个 Head 独立计算 Attention：

\[
O_h=Attention(Q_h,K_h,V_h)
\]

最后合并：

\[
O=Concat(O_1,O_2)
\]

再通过 Output Projection：

\[
Y=OW_O
\]

<AsyncImage query="multi head attention transformer split heads concatenate heads output projection architecture diagram" aspectRatio="16:9" width="100%" fit="contain"/>

## 9.2 完整 Tensor Shape 变化

这是我们接下来写代码时最重要的参考：

| Operation | Tensor Shape |
|---|---|
| Input X | `[2,4,8]` |
| Q Projection | `[2,4,8]` |
| K Projection | `[2,4,8]` |
| V Projection | `[2,4,8]` |
| Split Heads | `[2,2,4,4]` |
| QKᵀ | `[2,2,4,4]` |
| Softmax | `[2,2,4,4]` |
| Attention × V | `[2,2,4,4]` |
| Merge Heads | `[2,4,8]` |
| Output Projection | `[2,4,8]` |

这里最容易出错的是：

```python
[B, T, H, D]
```

变成：

```python
[B, H, T, D]
```

对应代码：

```python
q = q.view(B, T, n_heads, head_dim)
q = q.transpose(1, 2)
```

为什么要这样做？

因为我们希望 Attention 的矩阵乘法在每个 Head 内部独立执行。

## 9.3 自己实现完整 Attention

这次不使用：

```python
F.scaled_dot_product_attention()
```

我们自己实现 QKᵀ、Scaling、Mask、Softmax 和 PV。

<CodeBlock language="python" editable>
import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, n_heads):
        super().__init__()

        assert d_model % n_heads == 0

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Q, K, V projections
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)

        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x):

        B, T, C = x.shape

        # =================================
        # 1. Q, K, V Projection
        # =================================

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # =================================
        # 2. Split Heads
        # [B, T, C] -> [B, H, T, D]
        # =================================

        q = q.view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            B, T, self.n_heads, self.head_dim
        ).transpose(1, 2)

        # =================================
        # 3. QK^T
        # =================================

        scores = q @ k.transpose(-2, -1)

        # =================================
        # 4. Scaling
        # =================================

        scores = scores / math.sqrt(self.head_dim)

        # =================================
        # 5. Causal Mask
        # =================================

        mask = torch.triu(
            torch.ones(T, T, device=x.device),
            diagonal=1
        ).bool()

        scores = scores.masked_fill(
            mask,
            float("-inf")
        )

        # =================================
        # 6. Softmax
        # =================================

        attn_weights = torch.softmax(
            scores,
            dim=-1
        )

        # =================================
        # 7. Attention @ V
        # =================================

        out = attn_weights @ v

        # =================================
        # 8. Merge Heads
        # =================================

        out = out.transpose(1, 2).contiguous()

        out = out.view(B, T, C)

        # =================================
        # 9. Output Projection
        # =================================

        out = self.out_proj(out)

        return out
</CodeBlock>

## 9.4 运行测试

```python
torch.manual_seed(42)

B = 2
T = 4
d_model = 8
n_heads = 2

x = torch.randn(B, T, d_model)

attention = MultiHeadAttention(
    d_model,
    n_heads
)

output = attention(x)

print("Input:", x.shape)
print("Output:", output.shape)
```

预期结果：

```text
Input:  torch.Size([2, 4, 8])
Output: torch.Size([2, 4, 8])
```

输入和输出 Shape 相同。

但它们的数值不同，因为每个 Token 的输出已经融合了其他允许访问的 Token 的信息。

---

# 10. GPU Execution：这段代码在 GPU 上做了什么？

现在我们从 Model Architecture 进入 Kernel Execution。

刚才的 Attention 可以拆成五类操作：

| PyTorch Operation | 底层计算 |
|---|---|
| `q_proj(x)` | GEMM |
| `k_proj(x)` | GEMM |
| `v_proj(x)` | GEMM |
| `q @ k.transpose()` | Batched GEMM |
| `softmax()` | Reduction + Elementwise |
| `attn_weights @ v` | Batched GEMM |
| `out_proj()` | GEMM |

这里有一个重要观察：

假设：

\[
B=2,\ H=2,\ T=4,\ D=4
\]

那么 QKᵀ 的计算是：

\[
[2,2,4,4]\times[2,2,4,4]
\]

其中每个 Batch、每个 Head 都有一组独立的矩阵乘法。

在 Intel XPU 上，这些 GEMM 可以进一步映射到矩阵计算硬件，例如适用情况下使用 DPAS。

而 Softmax 需要对最后一个维度进行 Reduction。

后面你研究 Flash Attention 时，会发现它的核心优化不是改变 Attention 的数学结果，而是改变这些操作的数据流和 Memory Access：

- 不再把完整的 Attention Matrix 写入 Global Memory。
- 使用 Q/K/V Tiles。
- 使用 Online Softmax。
- 尽可能让中间数据留在寄存器或适当的片上存储中。

这也是为什么我们现在必须先理解原始 Attention。

# 11. 本阶段实验：验证你真的理解了 Attention

下面有三个实验。

**实验 A：改变 Head 数量**

保持：

```python
d_model = 8
```

分别测试：

```python
n_heads = 1
n_heads = 2
n_heads = 4
n_heads = 8
```

观察输出 Shape。

你应该发现：

\[
d_k=d_{model}/n_{heads}
\]

但是最终输出 Shape 始终是 `[2,4,8]`。

**实验 B：打印 Attention Weights**

临时修改 forward，在返回结果时也返回 `attn_weights`：

```python
return out, attn_weights
```

然后：

```python
out, weights = attention(x)

print(weights.shape)
print(weights[0, 0])
```

预期：

```text
torch.Size([2, 2, 4, 4])
```

观察第一行：

```text
[1.0000, 0.0000, 0.0000, 0.0000]
```

为什么？

因为第一个 Token 只能看到自己。

观察第二行：

```text
[probability, probability, 0.0000, 0.0000]
```

因为第二个 Token 只能看到前两个 Token。

**实验 C：验证每一行的概率之和**

```python
print(weights.sum(dim=-1))
```

结果应该接近：

```text
tensor([
    [
        [1., 1., 1., 1.],
        [1., 1., 1., 1.]
    ],
    [
        [1., 1., 1., 1.],
        [1., 1., 1., 1.]
    ]
])
```

这是验证 Softmax 和 Causal Mask 是否正确的一个非常有用的方法。

# 12. 本阶段完成标准

你完成下面这些内容，就算真正掌握了 Basic Self-Attention：

- [ ] 理解 Q、K、V 的作用。
- [ ] 能够推导 \(QK^T\) 的 Shape。
- [ ] 理解为什么要除以 \(\sqrt{d_k}\)。
- [ ] 理解 Softmax 如何生成 Attention Weights。
- [ ] 理解 Causal Mask 为什么使用 \(-\infty\)。
- [ ] 独立实现 Multi-Head Attention。
- [ ] 能够解释 `[B,T,C] → [B,H,T,D] → [B,T,C]`。

## 下一阶段预告

<box border radius="lg" padding={3} gap={2}>
  <badge color="success">Phase 3</badge>
  <title size="xl">Transformer Block</title>
  <AsyncImage query="pre layer normalization transformer decoder block residual connections multi head attention feed forward network architecture diagram" aspectRatio="16:9" width="100%" fit="contain"/>
  接下来我们把 Attention 放进真正的 Transformer Block。

  重点学习：

  1. Residual Connection：为什么需要 \(x+Attention(x)\)？
  2. LayerNorm：为什么需要 Normalization？
  3. Pre-LN vs Post-LN：两种架构有什么区别？
  4. FFN：为什么 Attention 后面还需要一个 MLP？
  5. GELU：非线性激活函数在这里做什么？
  6. Backpropagation：Residual Connection 如何帮助梯度传播？

  最后我们会把这些模块组合成一个完整的 Transformer Block。
</box>

**现在先完成上面的三个实验，尤其是实验 B：打印 Attention Weights。**

我希望你能亲眼看到 Attention Matrix 的 Lower Triangular 结构，而不只是记住公式。

完成后告诉我 `done`，我们进入 Phase 3。

---

If you want, I can:

- 继续完成 Multi-Head Attention 代码
- 解释 Multi-Head Attention 每步计算
- 举例说明自回归模型中的因果掩码

===== assistant =====
# 12. 本阶段完成标准

你完成下面这些内容，就算真正掌握了 Basic Self-Attention：

- [ ] 理解 Q、K、V 的作用。
- [ ] 能够推导 \(QK^T\) 的 Shape。
- [ ] 理解为什么要除以 \(\sqrt{d_k}\)。
- [ ] 理解 Softmax 如何生成 Attention Weights。
- [ ] 理解 Causal Mask 为什么使用 \(-\infty\)。
- [ ] 独立实现 Multi-Head Attention。
- [ ] 能够解释 `[B,T,C] → [B,H,T,D] → [B,T,C]`。

## 下一阶段预告

<box border radius="lg" padding={3} gap={2}>
  <badge color="success">Phase 3</badge>
  <title size="xl">Transformer Block</title>
  <AsyncImage query="pre layer normalization transformer decoder block residual connections multi head attention feed forward network architecture diagram" aspectRatio="16:9" width="100%" fit="contain"/>
  接下来我们把 Attention 放进真正的 Transformer Block。

  重点学习：

  1. Residual Connection：为什么需要 \(x+Attention(x)\)？
  2. LayerNorm：为什么需要 Normalization？
  3. Pre-LN vs Post-LN：两种架构有什么区别？
  4. FFN：为什么 Attention 后面还需要一个 MLP？
  5. GELU：非线性激活函数在这里做什么？
  6. Backpropagation：Residual Connection 如何帮助梯度传播？

  最后我们会把这些模块组合成一个完整的 Transformer Block。
</box>

**现在先完成上面的三个实验，尤其是实验 B：打印 Attention Weights。**

我希望你能亲眼看到 Attention Matrix 的 Lower Triangular 结构，而不只是记住公式。

完成后告诉我 `done`，我们进入 Phase 3。
