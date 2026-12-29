**English** | [中文](../chinese/part3_phase03_chat_inference.md)

# Part 3 / Phase 03 — Evaluate & Chat Inference

> Experiment: [`part3_exp03_chat_inference.py`](../../experiments/part3_phase3_chat_inference/part3_exp03_chat_inference.py), output: [`part3_exp03_chat_inference.log`](../../result_logs/part3_exp03_chat_inference.log).
> This is the lesson's **SFT Phase 4 — Evaluate & Chat Inference**. It uses the SFT model `outputs/minigpt_sft.pth` from [Part 3 / Phase 02](part3_phase02_sft_training_loop.md), the base model from Part 2, and the KV cache from [Phase 07](phase07_kv_cache.md).

After SFT the question becomes: how do we make MiniGPT actually answer the user like a chat assistant? This phase is about inference, not more training.

## 1. Three models, three behaviours

| Model | Training | Behaviour on a question |
|---|---|---|
| Random MiniGPT | random initialisation | essentially random tokens |
| Pretrained base model | pretraining | tends to continue the text |
| SFT model | pretraining + SFT | tends to follow the instruction |

Asked `What is a Transformer?`, a base model may continue `What is a Transformer? A Transformer is a neural network... The Transformer architecture was introduced...`; it learned language modelling, not to answer as an assistant. An SFT model more likely answers `A Transformer is a neural network architecture that uses self-attention...`. SFT does not change the GPT architecture; it changes the parameters so the model learns to recognise user and assistant messages, answer the instruction, and know when to stop.

## 2. The chat template at inference

Training uses the whole conversation:

```text
<|im_start|>user
What is a Transformer?<|im_end|>
<|im_start|>assistant
A Transformer is a neural network architecture.<|im_end|>
```

At inference the answer is what we want the model to produce, so it cannot be in the input:

```text
<|im_start|>user
What is a Transformer?<|im_end|>
<|im_start|>assistant
```

The trailing `<|im_start|>assistant` is the **generation prompt**: "now it is the assistant's turn, continue from here".

| | `add_generation_prompt` | Sequence |
|---|---|---|
| Training | `False` | user message → assistant header → assistant response → EOS (the response exists; the model learns to predict it) |
| Inference | `True` | user message → assistant header → ? (the model generates the response) |

## 3. Autoregressive generation

Prompt `input_ids = [101, 205, 307, 450]`, shape $[B, T] = [1, 4]$; $X = \mathrm{Embedding}(\text{input\_ids})$, $\text{logits} = \mathrm{GPT}(X)$ of shape $[1, 4, V]$ with $V = 6400$. Only the last position is needed:

```python
next_token_logits = logits[:, -1, :]     # [1, 6400]
input_ids = torch.cat([input_ids, next_token], dim=1)   # [101, 205, 307, 450, 520] -> [1, 5]
```

Forward again, pick again, until EOS or the length limit: prompt tokens `[1, T]` → GPT forward → logits `[1, T, V]` → last position `[1, V]` → sampling → append → repeat. The simplest version re-runs the full forward each step; the KV cache from Phase 07 removes that.

## 4. Greedy decoding

$$\text{token}_{\text{next}} = \arg\max_i \text{logits}_i$$

```python
next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
```

`logits = [0.1, 0.8, 2.5, 0.3]` → `next_token = 2`. Simple and deterministic, always the locally most likely token; but it tends to repeat itself, lacks diversity, and the local optimum is not necessarily the best text.

## 5. Temperature sampling

$$P_i = \mathrm{Softmax}\!\left(\frac{\text{logits}_i}{T}\right)$$

| Temperature | Effect |
|---|---|
| 0.1 | very deterministic, close to greedy |
| 0.7 | fairly stable, some diversity |
| 1.0 | the original softmax distribution |
| 1.5 | more random, may produce unreasonable text |

`logits = [[1.0, 2.0, 3.0]]`: $T = 1$ gives $\mathrm{Softmax}([1, 2, 3])$, $T = 0.5$ gives $\mathrm{Softmax}([2, 4, 6])$, which is more concentrated on the largest logit.

```python
probs = torch.softmax(logits / temperature, dim=-1)
next_token = torch.multinomial(probs, num_samples=1)
```

## 6. Top-k and top-p

- **Top-k**: keep only the K most likely tokens (e.g. `top_k = 50` of 6400), zero the rest, renormalise.
- **Top-p (nucleus)**: keep the smallest set of most likely tokens whose cumulative probability reaches p (e.g. `top_p = 0.9`) and sample within it.

Top-k has a fixed number of candidates, top-p a dynamic one; temperature changes how sharp the distribution is. Real systems often combine temperature + top-k or temperature + top-p.

## 7. MiniGPT generation

Assumptions: `model` holds the SFT checkpoint, `tokenizer` supports the chat template, `model` takes `[B, T]` input ids, `tokenizer.eos_token_id` is the right end token.

```python
@torch.no_grad()
def generate(model, tokenizer, messages, max_new_tokens=128, temperature=0.7, top_k=50):
    model.eval()
    # 1. construct the chat prompt
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # 2. tokenize
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(next(model.parameters()).device)
    # 3. autoregressive generation
    for _ in range(max_new_tokens):
        logits = model(input_ids)                       # full forward (no KV cache yet)
        logits = logits[:, -1, :]                       # last-token prediction
        logits = logits / max(temperature, 1e-5)        # temperature
        if top_k is not None:                           # top-k filtering
            values, _ = torch.topk(logits, top_k)
            threshold = values[:, -1, None]
            logits = logits.masked_fill(logits < threshold, float("-inf"))
        probs = torch.softmax(logits, dim=-1)           # sampling
        next_token = torch.multinomial(probs, num_samples=1)
        if next_token.item() == tokenizer.eos_token_id: # stop at EOS
            break
        input_ids = torch.cat([input_ids, next_token], dim=1)
    # 4. decode
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


messages = [{"role": "user", "content": "Explain what a Transformer is."}]
print(generate(model, tokenizer, messages))
```

This is a teaching version. Real chat templates may use other EOS / end-of-turn tokens; production code also handles `max_seq_len`, other stop tokens, padding and the KV cache. Top-p is not implemented here.

## 8. Inference on a GPU / XPU

The loop above recomputes the whole sequence for every new token: with $B = 1$, $T = 1024$, $d_{\text{model}} = 256$, each step redoes attention and FFN for all 1024 tokens. With the KV cache:

| Operation | Full forward | KV-cache decode |
|---|---|---|
| Input | `[1, T]` | `[1, 1]` |
| Q | whole sequence | the new token |
| K / V | whole sequence | only the new token |
| Past K / V | recomputed | read from the cache |
| Attention | full sequence | query against the cache |

On an Intel XPU, DPAS runs the QKV projections and FFN matrix products, GRF holds tiles, accumulators and intermediates, SLM shares data within a workgroup, subgroups do cooperative compute and reductions, and memory bandwidth (reading the KV cache during decode) can become the bottleneck. Inference depends on kernels and memory layout, not only on the model structure.

## 9. Exercises (with answers)

| # | Question | Answer |
|---|---|---|
| 1 | Why set `add_generation_prompt=True` at inference? | it appends the assistant generation header after the user message |
| 2 | Logits are `[B, T, V]`; why use `logits[:, -1, :]`? | only the last position's next-token distribution is needed |
| 3 | Core difference between top-k and top-p? | top-k keeps a fixed number of candidates, top-p a set sized by cumulative probability |
| 4 | With a KV cache, what does each decode step mainly compute? | only the new token's Q / K / V, attending to the cached history |

With this phase Part 3 is complete: pretrained model → SFT dataset → chat template + label masking → SFT training → SFT checkpoint → chat template (inference) → autoregressive generation → assistant response.

## 10. Measured in this repo (container new_transformer, torch 2.5.1 CPU)

Models: random init (N(0, 0.02), seed 0), the Part 2 base model, and the Part 3 Phase 02 SFT model (lr 3e-4). Held-out prompts are first user turns from the 1,000 validation conversations, which SFT never saw.

| Section | Measured |
|---|---|
| §1 | SFT val loss on 200 held-out conversations: random **8.809** (≈ ln 6400 = 8.764), base **5.042**, SFT **1.978**. Random init repeats one token (`产产产…`), the base model emits a numbered-list skeleton, the SFT model answers as an assistant and stops |
| §2 | the real template with `add_generation_prompt=True` ends with `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` (23 tokens vs 12 without); 46/50 replies end with `<\|im_end\|>`. With the lesson's bare header `<\|im_start\|>assistant\n` the model first writes `<think>…` itself (35/50 start that way) and stops 39/50; with no generation prompt at all it jumps straight to `<think>` (never a new `<\|im_start\|>`) and stops 41/50 |
| §3 | `[1, 23] → [1, 23, 6400] → [1, 6400]`; the greedy tokens from the full-forward loop and the KV-cache decode are identical |
| §4 | greedy is deterministic; on 100 held-out prompts distinct-2 **0.250** and **50/100** outputs contain a repeated 8-gram, against 0.628 and 8/100 for the reference answers |
| §5 | softmax([1,2,3]) = [0.090, 0.245, 0.665]; at T = 0.5 [0.016, 0.117, 0.867]. See the temperature table below |
| §6 | top-p 0.9 at T = 0.7 over 1,129 steps: candidates min 1, median 2, p90 37, max 450; 39% of steps leave a single candidate. Temperature never changes the top-k set |
| §7 | the lesson's `generate()` runs; `eos_token_id = 2 = <\|im_end\|>` is right for this template; but it **returns the prompt too** (`'user\n什么是Transformer？\nassistant\n<think>…'`), because it decodes `input_ids[0]` instead of the new tokens; `temperature=0` becomes greedy through `max(T, 1e-5)`; nothing stops it from running past `max_seq_len` 512 |
| §8 | prompt 300 + 200 new tokens: full forward 172 tok/s, KV cache 683 tok/s (4.0×) |
| §9 | on 96 held-out questions that are not about identity, 6 greedy replies are MiniMind's identity answer (`我是…` / jingyaogong); 4.6% of the training answers mention jingyaogong. 39.5% of the SFT model's 8-grams appear verbatim in the training answers vs 30.2% for the held-out reference answers |

| T | entropy of the first token | top-1 prob | distinct-2 | outputs with a repeated 8-gram | end with EOS |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.02 | 0.992 | 0.377 | 23/50 | 38/50 |
| 0.7 | 0.47 | 0.894 | 0.614 | 3/50 | 40/50 |
| 1.0 | 1.27 | 0.788 | 0.761 | 0/50 | 41/50 |
| 1.5 | 4.15 | 0.471 | 0.973 | 0/50 | 14/50 |

Findings:
- **SFT works, at 5 M parameters.** Loss on held-out conversations drops from 5.04 to 1.98, and held-out answers stay on topic (`人工智能对文化遗产保护的伦理挑战…` → `人工智能在文化遗产保护中面临伦理挑战，如数据隐私、算法偏见…`).
- **The template must match training exactly.** MiniMind's template always inserts an empty `<think>` block; the lesson's bare `<|im_start|>assistant\n` header is off-distribution, so the model spends its first tokens writing the block itself and stops less often. Always build the prompt with `apply_chat_template(..., add_generation_prompt=True)`.
- **Greedy decoding is the wrong default for a small model.** Half the greedy replies loop; T = 0.7 reduces loops to 3/50 with similar EOS rate. T = 1.5 is too random: distinct-2 near 1 but only 14/50 replies ever stop.
- **Top-p adapts.** Most steps are nearly deterministic (median 2 candidates), but at open points the nucleus grows to hundreds of tokens; a fixed top-k 50 is either too wide or too narrow.
- **Memorisation is partial, not total.** The model's text is more training-like than a real held-out answer (39.5% vs 30.2% shared 8-grams) and it sometimes falls back to the identity reply (6/96), but most replies address the question; there is no train / val loss gap (1.963 / 1.975 in Phase 02).
- Fix for the lesson's `generate()`: decode only `input_ids[0, prompt_len:]`, stop at `max_seq_len`, and use the KV cache; the experiment's `generate_ids` does this and adds top-p.

## Next: [Part 4 / Phase 01 — LoRA](part4_phase01_lora.md)

Part 3 (SFT) is done. Part 4 covers advanced training techniques: LoRA, MoE and knowledge distillation, starting with LoRA (low-rank adaptation) on the MiniGPT base model.
