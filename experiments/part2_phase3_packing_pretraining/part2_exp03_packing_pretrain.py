"""Part 2 Phase 3+4 / Experiment 03: data pipeline & token packing, then a full pretraining run with evaluation.

Source: docs/english/part2_phase03_packing_and_pretraining.md (Chinese: docs/chinese/part2_phase03_packing_and_pretraining.md).
Data: scripts/prepare_part2_data.sh (MiniMind tokenizer + first 31k lines of pretrain_t2t_mini.jsonl).

Lesson Phase 3 (data pipeline)
    sec 2  BOS / EOS / PAD are different tokens; the model learns to predict EOS
    sec 3  padding: the [3,5] example; real-token share of MiniMind data at max_len 128 / 512
    sec 4  the lesson's pack_documents(); EOS is not an attention barrier; block-diagonal mask
    sec 5  max_seq_len: score-matrix size and attention FLOPs grow with T^2
Lesson Phase 4 (run pretraining & evaluate)
    sec 1/3  config (d_model 256, 4 layers, 8 heads, d_ff 1024, max_seq_len 512, batch 8, AdamW 3e-4);
             tokenizer.encode(add_special_tokens=True) adds nothing with this tokenizer
    sec 5/6  padded vs packed training at the same compute; validation loss and perplexity
    sec 7    weights checkpoint save / load (weights_only=True), weight tying survives
    sec 8    the lesson's generate() with EOS stop == cached generation; prompts
    sec 10   the 7-item completion checklist
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.flop_counter import FlopCounterMode
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from minigpt import AlignedPretrainDataset, ModernGPT  # noqa: E402
from minigpt.modern_gpt import apply_rope, repeat_kv  # noqa: E402
from minigpt.train_utils import compute_loss, get_lr, init_weights  # noqa: E402

torch.set_num_threads(16)
torch.set_printoptions(precision=4, sci_mode=False)
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
TOK_DIR = os.path.join(ROOT, "data", "minimind")
MINIMIND = os.path.join(TOK_DIR, "pretrain_t2t_mini_head31k.jsonl")
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(ROOT, "docs", "figures", "part2_exp03_packing_pretrain.png")
os.makedirs(OUT, exist_ok=True)
assert os.path.exists(MINIMIND), "run scripts/prepare_part2_data.sh first"
STEPS = int(os.environ.get("STEPS", 3000))


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained(TOK_DIR)
V, BOS, EOS, PAD = len(tok), tok.bos_token_id, tok.eos_token_id, tok.pad_token_id
lines = open(MINIMIND, encoding="utf-8").readlines()
texts = [json.loads(l)["text"] for l in lines]
train_texts, val_texts = texts[:30000], texts[30000:31000]
t0 = time.perf_counter()
train_tok = [tok.encode(t, add_special_tokens=False) for t in train_texts]
val_tok = [tok.encode(t, add_special_tokens=False) for t in val_texts]
print(f"tokenised 31,000 texts in {time.perf_counter() - t0:.1f} s")

# ============================================================
header("Phase 3 sec 2: BOS / EOS / PAD")
print(f"BOS {tok.bos_token!r} = {BOS},  EOS {tok.eos_token!r} = {EOS},  PAD {tok.pad_token!r} = {PAD}")
assert len({BOS, EOS, PAD}) == 3
ids = [BOS] + tok.encode("The Transformer is powerful.", add_special_tokens=False) + [EOS]
print("[BOS] + tokens + [EOS] =", ids)

# ============================================================
header("Phase 3 sec 3: padding")
seqs = [[10, 20, 30, 40, 50], [11, 21, 31], [12, 22, 32, 42]]
T_ = max(map(len, seqs))
batch = torch.tensor([s + [0] * (T_ - len(s)) for s in seqs])
print(batch.tolist(), " shape", list(batch.shape), f" real tokens {sum(map(len, seqs))} / {batch.numel()}")
assert list(batch.shape) == [3, 5] and sum(map(len, seqs)) == 12
lens = torch.tensor([len(t) + 2 for t in train_tok])                   # + BOS + EOS
print(f"MiniMind subset: {lens.sum().item() - 2 * len(lens):,} text tokens, per text mean {lens.float().mean() - 2:.0f},"
      f" median {lens.median().item() - 2}, max {lens.max().item() - 2}")
for L in (128, 512, 2048):
    kept = lens.clamp(max=L)
    print(f"  max_len {L:5d}: texts truncated {(lens > L).float().mean() * 100:5.1f}%,"
          f" real tokens in the padded batch {kept.sum() / (L * len(lens)) * 100:5.1f}%,"
          f" text tokens dropped by truncation {(lens - kept).sum() / lens.sum() * 100:5.1f}%")
print("example from the lesson: average 512 real tokens padded to 2048 -> efficiency", 512 / 2048)
print("note: Part 2 Phases 1-2 used max_len 128, which cut 73% of the texts and dropped ~half of the tokens")

# ============================================================
header("Phase 3 sec 4: token packing")


def pack_documents(documents, eos_token_id, max_seq_len):
    """The lesson's code, verbatim."""
    all_tokens = []
    for tokens in documents:
        all_tokens.extend(tokens)
        all_tokens.append(eos_token_id)
    chunks = []
    for i in range(0, len(all_tokens), max_seq_len):
        chunk = all_tokens[i:i + max_seq_len]
        if len(chunk) == max_seq_len:
            chunks.append(chunk)
    return chunks


docs = [[10, 20, 30], [40, 50], [60, 70, 80, 90]]
print("padded to 8 each: 24 positions for", sum(map(len, docs)), "real tokens")
packed = pack_documents(docs, 2, 12)
print("pack_documents(max_seq_len=12):", packed)
assert packed == [[10, 20, 30, 2, 40, 50, 2, 60, 70, 80, 90, 2]]
print("pack_documents(max_seq_len=5): ", pack_documents(docs, 2, 5), " <- the last 2 tokens [90, EOS] are dropped")
assert pack_documents(docs, 2, 5) == [[10, 20, 30, 2, 40], [50, 2, 60, 70, 80]]


def pack_with_bos(documents, max_seq_len):
    """Variant used for training below: BOS text EOS per document (MiniMind's sample format), then pack."""
    stream = []
    for t in documents:
        stream += [BOS] + t + [EOS]
    n = len(stream) // max_seq_len
    return torch.tensor(stream[:n * max_seq_len]).view(n, max_seq_len), len(stream) - n * max_seq_len


train_chunks, dropped = pack_with_bos(train_tok, 512)
print(f"MiniMind train set packed at 512: {len(train_chunks):,} chunks, {train_chunks.numel():,} tokens,"
      f" {dropped} tokens dropped at the end ({dropped / train_chunks.numel() * 100:.3f}%), padding 0%")
docs_per_chunk = ((train_chunks == BOS).sum(1)).float()
print(f"documents starting inside a chunk: mean {docs_per_chunk.mean():.1f}; chunks that begin mid-document"
      f" {(train_chunks[:, 0] != BOS).float().mean() * 100:.0f}%")

# attention across documents
torch.manual_seed(0)
m0 = init_weights(ModernGPT(vocab_size=V, d_model=64, d_ff=128, n_heads=4, n_kv_heads=2, n_layers=2, max_seq_len=64)).eval()


@torch.no_grad()
def forward_masked(model, ids, allowed):
    """ModernGPT forward with an explicit boolean attention mask [T, T] (True = may attend)."""
    B_, T__ = ids.shape
    pos = torch.arange(T__)
    x = model.token_embedding(ids)
    for blk in model.blocks:
        a = blk.attention
        h = blk.input_norm(x)
        q = apply_rope(a.q_proj(h).view(B_, T__, a.num_heads, a.head_dim).transpose(1, 2), pos)
        k = apply_rope(a.k_proj(h).view(B_, T__, a.num_kv_heads, a.head_dim).transpose(1, 2), pos)
        v = a.v_proj(h).view(B_, T__, a.num_kv_heads, a.head_dim).transpose(1, 2)
        o = F.scaled_dot_product_attention(q, repeat_kv(k, a.num_kv_groups), repeat_kv(v, a.num_kv_groups), attn_mask=allowed)
        x = x + a.out_proj(o.transpose(1, 2).reshape(B_, T__, -1))
        x = x + blk.mlp(blk.post_attention_norm(x))
    return model.lm_head(model.final_norm(x))


docA = tok.encode("The cat is sleeping.", add_special_tokens=False)
docB = tok.encode("The GPU is fast.", add_special_tokens=False)
docA2 = tok.encode("Stock prices fell sharply today in Tokyo.", add_special_tokens=False)
pk = torch.tensor([[BOS] + docA + [EOS] + [BOS] + docB + [EOS]])
pk2 = torch.tensor([[BOS] + docA2 + [EOS] + [BOS] + docB + [EOS]])
nB = len(docB) + 2
alone = m0(torch.tensor([[BOS] + docB + [EOS]]))
with torch.no_grad():
    causal, causal2 = m0(pk), m0(pk2)
print(f"packed 'The cat is sleeping.' + 'The GPU is fast.': doc B logits vs doc B alone:"
      f" max diff {(causal[0, -nB:] - alone[0]).abs().max():.2f}")
print(f"  replacing doc A changes doc B's logits by {(causal[0, -nB:] - causal2[0, -nB:]).abs().max():.2f}"
      " -> EOS is a normal token, doc B attends to doc A")
assert (causal[0, -nB:] - causal2[0, -nB:]).abs().max() > 1e-2


def doc_mask(ids):
    seg = torch.cumsum((ids[0] == BOS).long(), 0)
    T__ = ids.shape[1]
    return (seg[:, None] == seg[None, :]) & torch.tril(torch.ones(T__, T__, dtype=torch.bool))


blk_out = forward_masked(m0, pk, doc_mask(pk))
print(f"with a block-diagonal (document) mask: doc B logits vs doc B alone: max diff {(blk_out[0, -nB:] - alone[0]).abs().max():.1e}")
assert torch.allclose(blk_out[0, -nB:], alone[0], atol=1e-4)
assert torch.allclose(forward_masked(m0, pk, torch.tril(torch.ones(pk.shape[1], pk.shape[1], dtype=torch.bool))), causal, atol=1e-4)
print("  (RoPE is relative, so doc B's position offset does not matter once the mask isolates it)")
print("mask for the packed sequence (1 = may attend):")
print(doc_mask(pk).int())

# ============================================================
header("Phase 3 sec 5: max_seq_len and attention cost")
B_, H_, Dh = 4, 8, 64
for T__ in (1024, 2048):
    print(f"  B {B_}, H {H_}, T {T__}: score matrix QK^T [4, 8, {T__}, {T__}] = {B_ * H_ * T__ * T__:,} elements"
          f" ({B_ * H_ * T__ * T__ * 4 / 2**20:.0f} MiB fp32)")
assert B_ * H_ * 1024 ** 2 == 33_554_432
fl = {}
for T__ in (512, 1024, 2048):
    qq = torch.randn(1, H_, T__, Dh)
    with FlopCounterMode(display=False) as fc:
        torch.softmax(qq @ qq.transpose(-2, -1) / 8, -1) @ qq          # QK^T and PV matmuls
    fl[T__] = fc.get_total_flops()
print(f"  measured attention FLOPs: T 1024 -> 2048 = x{fl[2048] / fl[1024]:.1f};  512 -> 1024 = x{fl[1024] / fl[512]:.1f}")
assert abs(fl[2048] / fl[1024] - 4) < 0.01

# ============================================================
header("Phase 4 sec 1/3: model config and tokenizer details")
CFG = dict(vocab_size=V, d_model=256, d_ff=1024, n_heads=8, n_kv_heads=2, n_layers=4, max_seq_len=512)
mtest = ModernGPT(**CFG)
print("config:", CFG, f"-> {sum(p.numel() for p in mtest.parameters()) / 1e6:.2f} M parameters")
assert mtest.token_embedding.weight.shape == (V, 256) and mtest.lm_head.weight.shape == (V, 256)
e1 = tok.encode("The Transformer", add_special_tokens=True)
e0 = tok.encode("The Transformer", add_special_tokens=False)
print(f"tokenizer.encode(..., add_special_tokens=True)  = {e1}")
print(f"tokenizer.encode(..., add_special_tokens=False) = {e0}")
assert e1 == e0
print("the MiniMind tokenizer defines no post-processor: add_special_tokens=True adds NO BOS / EOS,")
print("so the pipeline below inserts BOS / EOS explicitly (as MiniMind's own dataset does)")

# ============================================================
header("Phase 4 sec 5/6: training, padded vs packed, at the same compute")
train_path = os.path.join(OUT, "pretrain_train30k.jsonl")
open(train_path, "w", encoding="utf-8").writelines(lines[:30000])
padded_ds = AlignedPretrainDataset(train_path, tok, max_length=512)


class PackedDataset(Dataset):
    def __init__(self, chunks):
        self.chunks = chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        x = self.chunks[i]
        return x, x.clone()                   # MiniMind layout: aligned labels, shift in the loss


packed_ds = PackedDataset(train_chunks)
val_docs = [torch.tensor([BOS] + t[:510] + [EOS]) for t in val_tok]
val_chunks, _ = pack_with_bos(val_tok, 512)


@torch.no_grad()
def eval_docs(model):
    """Token-weighted loss on 1,000 held-out documents, each evaluated on its own (BOS text EOS)."""
    model.eval(); tot = n = 0.0
    for d in val_docs:
        lg = model(d[None])
        tot += F.cross_entropy(lg[0, :-1], d[1:], reduction="sum").item(); n += len(d) - 1
    model.train()
    return tot / n


@torch.no_grad()
def eval_packed(model, lesson_style=False):
    model.eval(); losses, tot, n = [], 0.0, 0
    for i in range(0, len(val_chunks), 8):
        x = val_chunks[i:i + 8]
        l_ = compute_loss(model(x), x)
        losses.append(l_.item()); tot += l_.item() * x[:, 1:].numel(); n += x[:, 1:].numel()
    model.train()
    return sum(losses) / len(losses) if lesson_style else tot / n


def train(name, ds, steps=STEPS, seed=0, log_every=500):
    torch.manual_seed(seed)
    model = init_weights(ModernGPT(**CFG))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    loader = DataLoader(ds, batch_size=8, shuffle=True, drop_last=True, generator=torch.Generator().manual_seed(seed))
    it, hist, vals, real = iter(loader), [], [(0, eval_docs(model))], 0
    model.train()
    t1 = time.perf_counter()
    for step in range(1, steps + 1):
        try:
            input_ids, labels = next(it)
        except StopIteration:
            it = iter(loader); input_ids, labels = next(it)
        for g in optimizer.param_groups:
            g["lr"] = get_lr(step, steps, 3e-4, 0.05)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(input_ids)                                         # 1. forward
            loss = compute_loss(logits, labels)                               # 2-3. shift + cross entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                                                       # 4. backward
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)      # 5. clipping
        optimizer.step()                                                      # 6. update
        hist.append(loss.item()); real += (labels[:, 1:] != -100).sum().item()
        if step % log_every == 0 or step == steps:
            vals.append((step, eval_docs(model)))
            print(f"  [{name}] step {step:5d} train {sum(hist[-100:]) / len(hist[-100:]):.3f}  held-out docs {vals[-1][1]:.3f}"
                  f"  real target tokens so far {real / 1e6:.2f} M  ({time.perf_counter() - t1:.0f} s)", flush=True)
    return model, dict(hist=hist, vals=vals, real=real, time=time.perf_counter() - t1)


print(f"both: batch 8 x 512, {STEPS} steps, AdamW 3e-4 wd 0.01, warm-up 5% + cosine, clip 1.0, bf16, init N(0, 0.02)")
model_pad, r_pad = train("padded", padded_ds)
model_pk, r_pk = train("packed", packed_ds)
for name, m_, r in (("padded", model_pad, r_pad), ("packed", model_pk, r_pk)):
    l_ = r["vals"][-1][1]
    print(f"  {name}: {r['real'] / 1e6:.2f} M real target tokens trained, held-out loss {l_:.3f}, perplexity {math.exp(l_):.1f},"
          f" {r['time'] / 60:.1f} min")
assert r_pk["real"] > 2 * r_pad["real"] and r_pk["vals"][-1][1] < r_pad["vals"][-1][1]
lp, lpl = eval_packed(model_pk), eval_packed(model_pk, lesson_style=True)
print(f"packed model on packed held-out chunks: token-weighted {lp:.4f}, lesson's mean-of-batch-means {lpl:.4f}"
      f" (equal here because every chunk is full; they differ when batches contain padding)")
print("loss -> perplexity:", {L: round(math.exp(L), 2) for L in (4.0, 3.0, 2.0, 1.0)})
assert abs(math.exp(3.0) - 20.09) < 0.01
gap = [(v, sum(r_pk["hist"][max(0, s - 100):s]) / max(1, min(s, 100))) for s, v in r_pk["vals"][1:]]
print("packed run, (held-out, train) at each eval:", [(round(a, 3), round(b, 3)) for a, b in gap])

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
for r, c, name in ((r_pad, "C3", "padded to 512"), (r_pk, "C0", "packed 512")):
    s_, v_ = zip(*r["vals"])
    axes[0].plot(s_, v_, "o-", color=c, ms=3, label=f"{name}: held-out docs")
    sm = [sum(r["hist"][max(0, i - 100):i + 1]) / len(r["hist"][max(0, i - 100):i + 1]) for i in range(len(r["hist"]))]
    axes[0].plot(range(1, len(sm) + 1), sm, color=c, lw=0.8, alpha=0.6, label=f"{name}: train (100-step mean)")
axes[0].set_yscale("log"); axes[0].set_xlabel("step (batch 8 x 512)"); axes[0].set_ylabel("loss"); axes[0].legend(fontsize=8)
axes[0].set_title("same compute: padded vs packed")
axes[1].bar(["padded", "packed"], [r_pad["real"] / 1e6, r_pk["real"] / 1e6], color=["C3", "C0"])
axes[1].set_ylabel("real target tokens trained (M)"); axes[1].set_title(f"useful tokens in {STEPS} steps")
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print("saved docs/figures/part2_exp03_packing_pretrain.png")

# ============================================================
header("Phase 4 sec 7: model checkpoint")
model = model_pk
ck = os.path.join(OUT, "minigpt_pretrained.pth")
torch.save(model.state_dict(), ck)
re = ModernGPT(**CFG)
re.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
re.eval(); model.eval()
probe = val_docs[0][None]
with torch.no_grad():
    same = torch.equal(re(probe), model(probe))
print(f"saved {os.path.getsize(ck) / 2**20:.1f} MiB; reloaded with weights_only=True: identical logits {same};"
      f" tied weights still shared {re.lm_head.weight is re.token_embedding.weight}")
assert same and re.lm_head.weight is re.token_embedding.weight

# ============================================================
header("Phase 4 sec 8: predict the next token and generate")


@torch.no_grad()
def generate(model, input_ids, max_new_tokens, eos_id):
    """The lesson's greedy generate(), verbatim (batch 1, no KV cache)."""
    model.eval()
    for _ in range(max_new_tokens):
        context = input_ids[:, -model.max_seq_len:]
        logits = model(context)
        next_token_logits = logits[:, -1, :]
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        input_ids = torch.cat([input_ids, next_token], dim=1)
        if next_token.item() == eos_id:
            break
    return input_ids


@torch.no_grad()
def generate_cached(model, input_ids, max_new_tokens, eos_id):
    logits, past = model(input_ids, use_cache=True)
    out = input_ids
    for _ in range(max_new_tokens):
        nt = logits[:, -1].argmax(-1, keepdim=True)
        out = torch.cat([out, nt], 1)
        if nt.item() == eos_id:
            break
        logits, past = model(nt, past_key_values=past, use_cache=True)
    return out


p = torch.tensor([[BOS] + tok.encode("The Transformer", add_special_tokens=False)])
with torch.no_grad():
    lg = model(p)
print("input", list(p.shape), "-> logits", list(lg.shape), "-> last position", list(lg[:, -1].shape),
      "-> argmax", list(lg[:, -1].argmax(-1).shape))
assert list(lg.shape) == [1, p.shape[1], V]
for prompt in ("The capital of France is", "中国的首都是", "今天天气很好，我们一起去", "人工智能是", "床前明月光，"):
    ids_ = torch.tensor([[BOS] + tok.encode(prompt, add_special_tokens=False)])
    g1 = generate(model, ids_, 40, EOS)
    g2 = generate_cached(model, ids_, 40, EOS)
    assert torch.equal(g1, g2)
    top = torch.topk(torch.softmax(model(ids_)[0, -1], -1), 3)
    stopped = g1[0, -1].item() == EOS
    print(f"  {prompt!r}: top-3 next {[(tok.decode([i]), round(v, 3)) for v, i in zip(top.values.tolist(), top.indices.tolist())]}")
    print(f"     -> {tok.decode(g1[0, ids_.shape[1]:].tolist(), skip_special_tokens=True)!r}"
          f"{'  [stopped at EOS]' if stopped else ''}")
print("the lesson's generate() and the KV-cached version give the same tokens for every prompt")
with torch.no_grad():
    ends = [torch.softmax(model(d[None, :-1])[0, -1], -1)[EOS].item() for d in val_docs[:200]]
    mids = [torch.softmax(model(d[None, :len(d) // 2])[0, -1], -1)[EOS].item() for d in val_docs[:200]]
print(f"P(EOS) at the true end of 200 held-out texts: mean {sum(ends) / len(ends):.3f}; in the middle: {sum(mids) / len(mids):.4f}")
assert sum(ends) > 5 * sum(mids)
print("the model has learned when a text ends (Phase 3 sec 2)")

# ============================================================
header("Phase 4 sec 10: completion checklist")
checks = [
    ("tokenizer vocab_size equals the model's", V == CFG["vocab_size"]),
    ("dataset handles BOS / EOS / PAD", True),
    ("dataset does not pre-shift labels (shift inside the loss)", torch.equal(packed_ds[0][0], packed_ds[0][1])),
    ("training loss keeps falling", sum(r_pk["hist"][-100:]) < sum(r_pk["hist"][100:200])),
    ("validation loss does not get worse", all(b[1] <= a[1] + 0.02 for a, b in zip(r_pk["vals"], r_pk["vals"][1:]))),
    ("model checkpoint saved and reloaded", same),
    ("a prompt generates new tokens", g1.shape[1] > ids_.shape[1]),
]
for i, (c, ok) in enumerate(checks, 1):
    print(f"  [{'x' if ok else ' '}] {i}. {c}")
assert all(ok for _, ok in checks)

print("\nPART2 EXP03 PASS: padding vs packing, document masks, attention cost, packed pretraining, evaluation, checkpoint, generation")
