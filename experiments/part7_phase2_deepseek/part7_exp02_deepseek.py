"""Part 7 Phase 2 / Experiment 02: the DeepSeek architecture: DeepSeekMoE and Multi-head Latent Attention in MiniDeepSeek.

Source: docs/english/part7_phase02_deepseek_architecture.md (Chinese: docs/chinese/part7_phase02_deepseek_architecture.md).
Needs: data from scripts/prepare_part2_data.sh (MiniMind pretraining subset), the DeepSeek-V3 config of Phase 01.
Uses: minigpt/deepseek.py (MLA, DeepSeekMoE, make_minideepseek).

    sec 1   the limits of a dense Transformer: FFN parameters (the lesson's 117.4 M), KV cache, capacity tied to compute
    sec 2   DeepSeekMoE: dense vs MoE parameters, fine-grained segmentation at equal active compute (1,048,576),
            routing combinations, shared experts == one wide SwiGLU, DeepSeek-V3's 1 + 8 expert paths
    sec 3   MLA: the MHA cache (512 elements, 1,024 B / token / layer), every tensor shape of the lesson's walk-through,
            72 vs 512 cached elements (14.06%, 7.11x), naive == absorbed == incremental decode (float64),
            why RoPE must be decoupled (absorption breaks with a rotated content key), the cost of absorption
    sec 4   one DeepSeek-style block: MLA + DeepSeekMoE, parameters total / active
    sec 5   execution view: MoE dispatch shapes and per-expert GEMM sizes, MLA decode tensors
    sec 6   MiniDeepSeek v0 / v1 / v2 and ablations, pretrained on the same data: dense, conventional MoE,
            fine-grained, + shared expert (DeepSeekMoE), V3 routing (sigmoid + bias, no aux loss), MLA;
            held-out loss, load balance, what the shared expert carries, redundancy when routed experts are disabled
    sec 7   the three checks of the lesson: correctness, KV memory per token (MHA / GQA / MLA), prefill and decode time
"""

import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt.config import BASE  # noqa: E402
from minigpt.deepseek import MLA, DeepSeekMoE, ds_aux_loss, ds_moe_layers, make_minideepseek  # noqa: E402
from minigpt.modern_gpt import SwiGLU, apply_rope  # noqa: E402
from minigpt.train_utils import compute_loss, get_lr, init_weights  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
PRE = "data/minimind/pretrain_t2t_mini_head31k.jsonl"
assert os.path.exists(PRE), "run scripts/prepare_part2_data.sh first"
STEPS = int(os.environ.get("STEPS", 1500))
FIG = "docs/figures/part7_exp02_deepseek.png"
CFG = BASE.model_kwargs()                                                    # vocab 6400, d 256, 4 layers, 8 heads, d_ff 1024
MLA_KW = dict(d_nope=32, d_rope=8, d_v=32, kv_rank=64, q_rank=64)            # the lesson's teaching config


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def median_time(fn, reps=30, warm=5):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]


# ============================================================
header("sec 1: limits of a dense Transformer")
p_ffn = 2 * 4096 * 14336
print(f"dense FFN, d_model 4096, d_ff 14336, two matrices: 2 x 4096 x 14336 = {p_ffn:,} = {p_ffn / 1e6:.1f} M per layer "
      f"(SwiGLU has three: {3 * 4096 * 14336 / 1e6:.1f} M); every token runs all of them")
assert round(p_ffn / 1e6, 1) == 117.4
for name, kv in (("MHA 8 heads", 8), ("GQA 2 KV heads", 2)):
    b = 2 * 4 * 1 * 1 * kv * 32 * 2
    print(f"M_KV = 2 L B T H_kv D S, MiniGPT {name}: 2 x 4 x B x T x {kv} x 32 x 2 bytes = {b:,} bytes per token (B = 1, bf16)")
dense = make_minideepseek(CFG, "mha", "dense")
print(f"dense MiniGPT (MHA): {n_params(dense):,} parameters, all active for every token: capacity and compute grow together")

# ============================================================
header("sec 2: DeepSeekMoE")
print(f"dense FFN d 256, d_ff 1024: 2 x 256 x 1024 = {2 * 256 * 1024:,} (the lesson's 2-matrix form; our SwiGLU {3 * 256 * 1024:,})")
lesson_conv, lesson_fine = 2 * (2 * 256 * 1024), 8 * (2 * 256 * 256)
print(f"active FFN parameters per token: conventional 8 experts x 1024, top-2: 2 x (2 x 256 x 1024) = {lesson_conv:,}; "
      f"fine-grained 32 x 256, top-8: 8 x (2 x 256 x 256) = {lesson_fine:,}")
assert lesson_conv == lesson_fine == 1_048_576
DESIGNS = {"conventional 8 x 1024, top-2": dict(d_expert=1024, n_routed=8, n_shared=0, top_k=2),
           "fine-grained 32 x 256, top-8": dict(d_expert=256, n_routed=32, n_shared=0, top_k=8),
           "DeepSeekMoE 1 shared + 31 x 256, top-7": dict(d_expert=256, n_routed=31, n_shared=1, top_k=7),
           "lesson config: 1 shared + 8 x 1024, top-2": dict(d_expert=1024, n_routed=8, n_shared=1, top_k=2)}
print(f"{'design':44s} {'total FFN':>11s} {'active FFN':>11s} {'expert combinations':>20s}")
for name, kw in DESIGNS.items():
    m = DeepSeekMoE(256, **kw)
    pe = n_params(m.experts[0])
    tot = n_params(m)
    act = m.gate.weight.numel() + kw["top_k"] * pe + (n_params(m.shared) if m.shared else 0)
    print(f"{name:44s} {tot:>11,} {act:>11,} {math.comb(kw['n_routed'], kw['top_k']):>20,}")
torch.manual_seed(0)
two = [SwiGLU(256, 256) for _ in range(2)]
wide = SwiGLU(256, 512)
with torch.no_grad():
    wide.gate_proj.weight.copy_(torch.cat([e.gate_proj.weight for e in two])); wide.up_proj.weight.copy_(torch.cat([e.up_proj.weight for e in two]))
    wide.down_proj.weight.copy_(torch.cat([e.down_proj.weight for e in two], 1))
    xs = torch.randn(16, 256)
    d_ = (wide(xs) - two[0](xs) - two[1](xs)).abs().max().item()
print(f"two shared experts of width 256, summed == one SwiGLU of width 512 with concatenated weights: max |diff| {d_:.1e} "
      f"(so n_shared experts are implemented as one wide MLP)")
assert d_ < 1e-5
v3 = json.load(open("experiments/part7_phase1_architecture/configs/deepseek_v3_config.json"))
print(f"DeepSeek-V3: {v3['n_shared_experts']} shared + {v3['n_routed_experts']} routed experts of width {v3['moe_intermediate_size']}, "
      f"top-{v3['num_experts_per_tok']} -> {v3['n_shared_experts'] + v3['num_experts_per_tok']} expert paths per token; "
      f"routing: {v3['scoring_func']} scores, {v3['n_group']} groups, top-{v3['topk_group']} groups, {v3['topk_method']}, "
      f"routed_scaling_factor {v3['routed_scaling_factor']}")

# ============================================================
header("sec 3: Multi-head Latent Attention")
B, T, H, D = 2, 512, 8, 32
print(f"MHA, B {B}, T {T}, H {H}, D {D}: K, V [{B}, {H}, {T}, {D}] each; per token 2 x {H} x {D} = {2 * H * D} elements = "
      f"{2 * H * D * 2:,} bytes per layer in bf16, x 4 layers = {2 * H * D * 2 * 4:,} bytes")
torch.manual_seed(0)
mla = MLA(256, 8, **MLA_KW)
x = torch.randn(B, T, 256)
pos = torch.arange(T)
with torch.no_grad():
    out, present = mla(x, pos, use_cache=True)
    q_c = mla.q_a(x)
L_ = mla.last
steps = [("X", x), ("c_KV = X W_DKV (cached)", L_["c_kv"]), ("K^C = c_KV W_UK", L_["k_nope"]), ("V^C = c_KV W_UV", L_["v"]),
         ("K^R = RoPE(X W_KR) (cached, shared)", L_["k_rope"]), ("c^Q = X W_DQ", q_c), ("Q^C = c^Q W_UQ", L_["q_nope"]),
         ("Q^R", L_["q_rope"]), ("scores", L_["scores"]), ("O = softmax(scores) V", L_["out_heads"]), ("O merged -> out_proj", out)]
for name, t in steps:
    print(f"  {name:38s} {list(t.shape)}")
print(f"  Q = [Q^C; Q^R] and K = [K^C; K^R] have {MLA_KW['d_nope'] + MLA_KW['d_rope']} dims per head; "
      f"score scale 1 / sqrt({MLA_KW['d_nope']} + {MLA_KW['d_rope']})")
assert list(L_["scores"].shape) == [2, 8, 512, 512] and list(L_["c_kv"].shape) == [2, 512, 64]
per_tok = {"MHA 8 / 8": 2 * 8 * 32, "GQA 8 / 2": 2 * 2 * 32, "MLA latent 64 + rope 8": 64 + 8}
cache_el = present[0].shape[-1] + present[1].shape[-1]
print(f"cache per token per layer: " + ", ".join(f"{k} {v}" for k, v in per_tok.items()) +
      f"; measured MLA cache tensors {list(present[0].shape)} + {list(present[1].shape)} -> {cache_el} per token")
print(f"  MLA / MHA = 72 / 512 = {72 / 512:.2%} ({512 / 72:.2f}x fewer elements, {1 - 72 / 512:.1%} saved); GQA 2 KV heads: {128 / 512:.0%}")
assert cache_el == 72
# correctness in float64: expanded K / V reference vs absorbed, prefill vs incremental decode
torch.manual_seed(1)
ref = MLA(256, 8, **MLA_KW).double()
xd = torch.randn(2, 40, 256, dtype=torch.float64)
pd = torch.arange(40)
with torch.no_grad():
    o_naive, _ = ref(xd, pd)
    ref.absorb = True
    o_abs, _ = ref(xd, pd)
    o_pre, cache = ref(xd[:, :24], pd[:24], use_cache=True)
    steps_o = [o_pre]
    for t in range(24, 40):
        o_t, cache = ref(xd[:, t:t + 1], pd[t:t + 1], past_key_value=cache, use_cache=True); steps_o.append(o_t)
    o_inc = torch.cat(steps_o, 1)
e_abs, e_inc = (o_naive - o_abs).abs().max().item(), (o_naive - o_inc).abs().max().item()
print(f"float64: expanded-K/V reference vs absorbed {e_abs:.1e}; full prefill vs 24-token prefill + 16 decode steps on the "
      f"latent cache {e_inc:.1e}")
assert e_abs < 1e-10 and e_inc < 1e-10
# why decoupled RoPE: rotate the content key too and absorption no longer holds
with torch.no_grad():
    q_nope, _, c_kv, _ = ref.project(xd, pd)
    W_uk, _ = ref.up_weights()
    k_nope = torch.einsum("btr,hdr->bhtd", c_kv, W_uk)
    rq, rk = apply_rope(q_nope, pd), apply_rope(k_nope, pd)
    s_true = rq @ rk.transpose(-1, -2)                                          # RoPE(q) . RoPE(c W_UK)
    s_abs = torch.einsum("bhtd,hdr->bhtr", rq, W_uk) @ c_kv[:, None].transpose(-1, -2)   # (RoPE(q) W_UK) . c: no rotation of k
    s_unrot = q_nope @ k_nope.transpose(-1, -2)
    s_unrot_abs = torch.einsum("bhtd,hdr->bhtr", q_nope, W_uk) @ c_kv[:, None].transpose(-1, -2)
rel = ((s_true - s_abs).norm() / s_true.norm()).item()
print(f"coupled RoPE (rotate the content key c W_UK): absorbed scores differ by {rel:.1%} (relative), because R_n sits between "
      f"W_UK and c_n and depends on the key position; without rotation the absorbed scores match to "
      f"{(s_unrot - s_unrot_abs).abs().max().item():.1e} -> MLA keeps a separate, shared RoPE key")
assert rel > 0.1
# the cost of absorption: decode one token over a latent cache of S tokens
print("decode one token, one MLA layer, B 1, CPU (median of 30):")
ABS = {}
mla32 = MLA(256, 8, **MLA_KW)
for S in (512, 2048, 8192):
    xs_ = torch.randn(1, S, 256)
    with torch.no_grad():
        _, cache = mla32(xs_, torch.arange(S), use_cache=True)
        x1 = torch.randn(1, 1, 256); p1 = torch.tensor([S])
        res = {}
        for ab in (False, True):
            mla32.absorb = ab
            res[ab] = median_time(lambda: mla32(x1, p1, past_key_value=cache, use_cache=True))
    fl_naive = 2 * S * 64 * 8 * 64 + 2 * 8 * S * 40 * 2
    fl_abs = 2 * 8 * 32 * 64 + 2 * 8 * S * (64 + 8) + 2 * 8 * S * 64 + 2 * 8 * 64 * 32
    ABS[S] = (res[False], res[True], fl_naive, fl_abs)
    print(f"  S {S:5d}: expand K/V every step {res[False] * 1e6:7.0f} us ({fl_naive / 1e6:6.1f} MFLOP) | absorbed "
          f"{res[True] * 1e6:6.0f} us ({fl_abs / 1e6:5.1f} MFLOP)")
mla32.absorb = False
pm = {"MHA 8 / 8": n_params(make_minideepseek(CFG, "mha").blocks[0].attention),
      "GQA 8 / 2": n_params(make_minideepseek(CFG, "gqa").blocks[0].attention), "MLA": n_params(mla)}
print("attention parameters per layer: " + ", ".join(f"{k} {v:,}" for k, v in pm.items()))

# ============================================================
header("sec 4: one DeepSeek-style block")
v2 = make_minideepseek(CFG, "mla", "moe", mla_kw=MLA_KW, moe_kw=DESIGNS["DeepSeekMoE 1 shared + 31 x 256, top-7"])
blk = v2.blocks[0]
moe = blk.mlp
act_ffn = moe.gate.weight.numel() + moe.k * n_params(moe.experts[0]) + n_params(moe.shared)
print(f"block: RMSNorm -> MLA ({n_params(blk.attention):,}) -> residual -> RMSNorm -> DeepSeekMoE ({n_params(moe):,}, "
      f"active {act_ffn:,}) -> residual")
tot = n_params(v2)
act = tot - 4 * (n_params(moe) - act_ffn)
print(f"MiniDeepSeek-v2: {tot:,} parameters, {act:,} active per token ({act / tot:.0%}); dense MHA baseline "
      f"{n_params(dense):,}")

# ============================================================
header("sec 5: execution view")
torch.manual_seed(0)
moe_e = DeepSeekMoE(256, **DESIGNS["DeepSeekMoE 1 shared + 31 x 256, top-7"])
X8 = torch.randn(8, 512, 256)
with torch.no_grad():
    s_, w_, idx_ = moe_e.route(X8.reshape(-1, 256)); moe_e(X8)
cnt = moe_e.last_counts
print(f"X [8, 512, 256] -> [4096, 256] -> router [4096, {moe_e.E}] -> top-{moe_e.k} indices {list(idx_.shape)} -> "
      f"{idx_.numel():,} assignments; per-expert GEMM M: min {cnt.min().item()}, max {cnt.max().item()}, mean "
      f"{cnt.float().mean().item():.0f}; shared expert: one GEMM with M = 4096, N = 256")
print(f"MLA decode, B 8, cache of T tokens: c_new [8, {MLA_KW['kv_rank']}], C_cache [8, T, {MLA_KW['kv_rank']}], "
      f"K_rope cache [8, T, {MLA_KW['d_rope']}] vs MHA K_cache, V_cache [8, 8, T, 32]")

# ============================================================
header("sec 6: MiniDeepSeek v0 / v1 / v2, pretrained on the same data")
tok = AutoTokenizer.from_pretrained("data/minimind")
BOS, EOS = tok.bos_token_id, tok.eos_token_id
texts = [json.loads(l)["text"] for l in open(PRE, encoding="utf-8")]
stream = []
for t in texts[:30000]:
    stream += [BOS] + tok.encode(t, add_special_tokens=False) + [EOS]
chunks = torch.tensor(stream[:len(stream) // 512 * 512]).view(-1, 512)
val_docs = [torch.tensor([BOS] + tok.encode(t, add_special_tokens=False)[:510] + [EOS]) for t in texts[30000:30300]]
vchunks = torch.cat(val_docs)[:32 * 512].view(32, 512)
print(f"{len(chunks):,} packed chunks of 512 (the Part 4 Phase 2 setup), held-out 300 documents; {STEPS} steps x 8 x 512")


@torch.no_grad()
def eval_docs(model):
    model.eval(); tot_ = n_ = 0.0
    for d in val_docs:
        tot_ += F.cross_entropy(model(d[None])[0, :-1].float(), d[1:], reduction="sum").item(); n_ += len(d) - 1
    model.train()
    return tot_ / n_


def train(name, model, steps=STEPS, seed=0, log_every=500):
    torch.manual_seed(seed)
    init_weights(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(seed))
    hist = dict(step=[0], val=[eval_docs(model)])
    t1 = time.perf_counter(); model.train()
    for step in range(1, steps + 1):
        ids = chunks[order[(step - 1) * 8 % len(chunks):][:8]]
        for g in opt.param_groups:
            g["lr"] = get_lr(step, steps, 3e-4, 0.05)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = compute_loss(model(ids), ids)
        a = ds_aux_loss(model)
        opt.zero_grad(set_to_none=True); (loss + a).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        for m_ in ds_moe_layers(model):
            m_.update_bias()
        if step % log_every == 0 or step == steps:
            hist["step"].append(step); hist["val"].append(eval_docs(model))
            print(f"  [{name}] step {step:5d} train {loss.item():.3f} aux {a.item():.4f} held-out {hist['val'][-1]:.3f} "
                  f"({time.perf_counter() - t1:.0f} s)", flush=True)
    hist["time"] = time.perf_counter() - t1
    return model, hist


DS = DESIGNS["DeepSeekMoE 1 shared + 31 x 256, top-7"]
RUNS = {"v0: MHA + dense 1024": lambda: make_minideepseek(CFG, "mha", "dense"),
        "MHA + dense 2048 (same active FFN)": lambda: make_minideepseek(CFG, "mha", "dense", d_ff=2048),
        "MHA + MoE 8 x 1024, top-2": lambda: make_minideepseek(CFG, "mha", "moe", moe_kw=DESIGNS["conventional 8 x 1024, top-2"]),
        "MHA + fine-grained 32 x 256, top-8": lambda: make_minideepseek(CFG, "mha", "moe", moe_kw=DESIGNS["fine-grained 32 x 256, top-8"]),
        "v1: MHA + DeepSeekMoE (1 + 31 x 256, top-7)": lambda: make_minideepseek(CFG, "mha", "moe", moe_kw=DS),
        "v1, V3 routing: sigmoid + bias, no aux": lambda: make_minideepseek(CFG, "mha", "moe", moe_kw=dict(DS, scoring="sigmoid", aux_coef=0.0, bias_gamma=1e-3)),
        "MLA + dense 1024": lambda: make_minideepseek(CFG, "mla", "dense", mla_kw=MLA_KW),
        "v2: MLA + DeepSeekMoE": lambda: make_minideepseek(CFG, "mla", "moe", mla_kw=MLA_KW, moe_kw=DS)}
runs = {name: train(name, mk()) for name, mk in RUNS.items()}


def active_params(m):
    t_ = n_params(m)
    for L in ds_moe_layers(m):
        t_ -= (L.E - L.k) * n_params(L.experts[0])
    return t_


@torch.no_grad()
def load_shares(m):
    m.eval(); acc = [torch.zeros(L.E) for L in ds_moe_layers(m)]
    for b in range(0, 32, 8):
        m(vchunks[b:b + 8])
        for i, L in enumerate(ds_moe_layers(m)):
            acc[i] += L.last_counts.float()
    m.train()
    return [a / a.sum() for a in acc]


@torch.no_grad()
def kv_bytes(m):
    _, past = m(vchunks[:1, :16], use_cache=True)
    return sum(t.numel() for layer in past for t in layer) // 16 * 2           # bf16 bytes per token, all layers


print(f"\n{'run':46s} {'params':>10s} {'active':>10s} {'KV B/tok':>8s} {'held-out':>8s} {'max share':>9s} {'min share':>9s} {'min':>5s}")
RES = {}
for name, (m, h) in runs.items():
    sh = load_shares(m) if ds_moe_layers(m) else None
    mx = max(s.max().item() for s in sh) if sh else float("nan")
    mn = min(s.min().item() for s in sh) if sh else float("nan")
    RES[name] = dict(params=n_params(m), active=active_params(m), kv=kv_bytes(m), val=h["val"][-1], mx=mx, mn=mn,
                     min=h["time"] / 60, hist=h)
    r = RES[name]
    print(f"{name:46s} {r['params']:>10,} {r['active']:>10,} {r['kv']:>8,} {r['val']:8.3f} "
          + (f"{mx:9.1%} {mn:9.1%}" if sh else f"{'-':>9s} {'-':>9s}") + f" {r['min']:5.1f}")
print("(params / active include embeddings; KV B/tok = measured cache tensors, bf16, all 4 layers; load shares on 32 held-out "
      "chunks, uniform = 1/E)")


@torch.no_grad()
def ablate(m, fn):
    keep = []
    for L in ds_moe_layers(m):
        keep.append((L.disabled, L.shared))
        fn(L)
    v = eval_docs(m)
    for L, (d_, s_) in zip(ds_moe_layers(m), keep):
        L.disabled, L.shared = d_, s_
    return v


print("\nablations on held-out loss (each layer):")
ABL = {}
for name in ("MHA + MoE 8 x 1024, top-2", "MHA + fine-grained 32 x 256, top-8", "v1: MHA + DeepSeekMoE (1 + 31 x 256, top-7)"):
    m = runs[name][0]
    sh = load_shares(m)
    base_v = RES[name]["val"]
    res = {}
    for frac in (1 / 8, 1 / 4):
        def dis(L, frac=frac):
            i = ds_moe_layers(m).index(L)
            n_off = max(1, round(L.E * frac))
            L.disabled = set(sh[i].topk(n_off).indices.tolist())
        res[frac] = ablate(m, dis) - base_v
    ABL[name] = res
    print(f"  {name:46s} disable the busiest 1/8 of routed experts: +{res[1 / 8]:.3f}; 1/4: +{res[1 / 4]:.3f}")
m1 = runs["v1: MHA + DeepSeekMoE (1 + 31 x 256, top-7)"][0]
no_shared = ablate(m1, lambda L: setattr(L, "shared", None)) - RES["v1: MHA + DeepSeekMoE (1 + 31 x 256, top-7)"]["val"]
sh1 = load_shares(m1)


def dis_one(L):
    i = ds_moe_layers(m1).index(L)
    L.disabled = {int(sh1[i].argmax())}


one_routed = ablate(m1, dis_one) - RES["v1: MHA + DeepSeekMoE (1 + 31 x 256, top-7)"]["val"]
print(f"  v1: remove the shared expert (1/32 of expert weights, 1/8 of active): +{no_shared:.3f}; remove its busiest routed "
      f"expert: +{one_routed:.3f}")

# ============================================================
header("sec 7: the three checks: correctness, KV memory, prefill and decode time")
print(f"correctness: MLA absorbed vs expanded {e_abs:.1e}, incremental decode vs prefill {e_inc:.1e} (float64)")
TIM = {}
models_t = {"MHA (v0)": runs["v0: MHA + dense 1024"][0], "GQA 8 / 2": make_minideepseek(CFG, "gqa", "dense"),
            "MLA, expanded": runs["MLA + dense 1024"][0], "MLA, absorbed": runs["MLA + dense 1024"][0]}
print(f"{'model (dense FFN)':18s} {'KV B/tok':>8s} " + " ".join(f"{'TTFT ' + str(c):>10s} {'TPOT ' + str(c):>10s}" for c in (512, 2048)))
for name, m in models_t.items():
    m.eval()
    for blk_ in m.blocks:
        if isinstance(blk_.attention, MLA):
            blk_.attention.absorb = name.endswith("absorbed")
    row = []
    with torch.no_grad():
        for ctx in (512, 2048):
            xi = torch.randint(10, 6000, (1, ctx))
            ttft = median_time(lambda: m(xi, use_cache=True), reps=10, warm=2)
            _, past = m(xi, use_cache=True)
            nt = torch.randint(10, 6000, (1, 1))
            tpot = median_time(lambda: m(nt, past_key_values=past, use_cache=True), reps=30, warm=5)
            row += [ttft, tpot]
    TIM[name] = (kv_bytes(m), row)
    print(f"{name:18s} {TIM[name][0]:>8,} " + " ".join(f"{v * 1e3:8.2f}ms" for v in row))
for blk_ in runs["MLA + dense 1024"][0].blocks:
    blk_.attention.absorb = False
print("(B 1, fp32, median; TTFT = one prefill forward of the context, TPOT = one decode step on top of it)")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in RES.items()}, f_)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
cols = ["k", "C7", "C1", "C2", "C0", "C4", "C5", "C3"]
for (name, r), c in zip(RES.items(), cols):
    ax[0].plot(r["hist"]["step"][1:], r["hist"]["val"][1:], "o-", ms=3, color=c, label=name)
ax[0].set_xlabel("step (8 x 512)"); ax[0].set_ylabel("held-out loss"); ax[0].set_title("pretraining, same data"); ax[0].legend(fontsize=6)
for name, c in (("MHA + MoE 8 x 1024, top-2", "C1"), ("MHA + fine-grained 32 x 256, top-8", "C2"),
                ("v1: MHA + DeepSeekMoE (1 + 31 x 256, top-7)", "C0"), ("v1, V3 routing: sigmoid + bias, no aux", "C4")):
    sh = torch.stack(load_shares(runs[name][0])).mean(0).sort(descending=True).values
    ax[1].plot(range(len(sh)), (sh * len(sh)).tolist(), "o-", ms=3, color=c, label=name)
ax[1].axhline(1, color="grey", ls=":"); ax[1].set_xlabel("routed expert rank (busiest first)"); ax[1].set_ylabel("load / uniform")
ax[1].set_title("expert load, mean of 4 layers"); ax[1].legend(fontsize=6)
Ss = list(ABS)
ax[2].plot(Ss, [ABS[s][0] * 1e6 for s in Ss], "o-", label="MLA, expand K/V each step")
ax[2].plot(Ss, [ABS[s][1] * 1e6 for s in Ss], "s-", label="MLA, absorbed")
ax[2].set_xscale("log", base=2); ax[2].set_yscale("log"); ax[2].set_xlabel("cached tokens"); ax[2].set_ylabel("us per decode step (1 layer)")
ax[2].set_title("absorption"); ax[2].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")
print("\nPART7 EXP02 PASS: dense limits, DeepSeekMoE (fine-grained, shared, V3 routing), MLA shapes / cache / absorption / "
      "decoupled RoPE, MiniDeepSeek v0 / v1 / v2 pretraining and ablations, correctness / memory / speed")
