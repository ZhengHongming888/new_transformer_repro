"""Part 7 Phase 4 / Experiment 04: Qwen-style hybrid attention: Gated DeltaNet + gated attention in MiniQwen.

Source: docs/english/part7_phase04_qwen_hybrid_attention.md (Chinese: docs/chinese/part7_phase04_qwen_hybrid_attention.md).
Needs: data from scripts/prepare_part2_data.sh, the Qwen3.6 config and tensor shapes of Phase 01.
Uses: minigpt/qwen.py (GatedDeltaNet, GatedAttention, MiniQwen, the recurrent and the chunkwise gated delta rule).
The lesson's source notes go from Part 7 Phase 3 directly to "Phase 5: hybrid attention" (the Phase 4 GDN deep dive was
not delivered); this repo phase covers the hybrid architecture and implements the Gated DeltaNet it needs.

    sec 1   why hybrid: a compressed state vs a cache of every token: recall error and rank of a d_k x d_v delta-rule
            state after N writes (random and orthogonal keys) vs softmax attention over the cached pairs
    sec 2   Qwen3.6-35B-A3B's block layout from its config: 10 x (3 GDN + 1 gated attention), each with an MoE FFN
    sec 3   gated attention at Qwen3.6's size: our module's tensors == the checkpoint's, GQA 16 / 2, every shape of the
            lesson, partial RoPE (64 of 256), the output gate
    sec 4   cache vs state: 1,024 KV elements per token per layer, 20 KiB / token, 5 GiB at 262,144; GDN state
            32 x 128 x 128 = 2 MiB per layer in fp32, 60 MiB for 30 layers, plus the conv state; our GDN module at
            Qwen3.6's size == the checkpoint's tensors
    sec 5   prefill vs decode: chunkwise == token-by-token (float64), speed; prefill -> decode hand-off; decode shapes
    sec 6   the GDN decode kernel: S^T k, the error, the rank-1 update, S'^T q; the lesson's form vs Qwen's decay order;
            FLOPs and bytes per token, where a GDN step costs more than reading the KV cache
    sec 7   MiniGPT -> MiniQwen: the teaching config (8 layers GGGAGGGA), pretrained against all-attention and all-GDN
            on the same data; MoE FFN swapped in (stage 3)
    sec 8   the four tests of the lesson + the prefill 1024 / decode 1 scenario
"""

import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt.deepseek import DeepSeekMoE  # noqa: E402
from minigpt.modern_gpt import repeat_kv  # noqa: E402
from minigpt.qwen import (GatedAttention, GatedDeltaNet, MiniQwen, cache_bytes, gated_delta_rule_chunk,  # noqa: E402
                          gated_delta_rule_recurrent, l2norm)
from minigpt.train_utils import compute_loss, get_lr, init_weights  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
PRE = "data/minimind/pretrain_t2t_mini_head31k.jsonl"
STEPS = int(os.environ.get("STEPS", 1500))
FIG = "docs/figures/part7_exp04_qwen_hybrid.png"
QCFG = json.load(open("experiments/part7_phase1_architecture/configs/qwen3_6_35b_a3b_config.json"))["text_config"]
QSHAPES = json.load(open("experiments/part7_phase1_architecture/configs/qwen3_6_35b_a3b_shapes.json"))


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def median_time(fn, reps=20, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]


def ckpt_shapes(prefix):
    return {p["name"].split(prefix)[-1]: p["shape"] for p in QSHAPES["patterns"]
            if p["name"].startswith("model.language_model.layers.N." + prefix)}


# ============================================================
header("sec 1: why hybrid: a compressed state vs a cache of every token")
torch.manual_seed(0)
dk = dv = 32
print(f"write N key / value pairs (random unit keys, beta 1, no decay) into one {dk} x {dv} delta-rule state, then read every "
      f"key back; softmax attention over the same N cached pairs (scale 16) for comparison")
CAP = {}
for N in (8, 16, 32, 64, 128):
    K = l2norm(torch.randn(1, N, 1, dk, dtype=torch.float64)); V = torch.randn(1, N, 1, dv, dtype=torch.float64)
    _, S = gated_delta_rule_recurrent(K, K, V, torch.zeros(1, N, 1, dtype=torch.float64), torch.ones(1, N, 1, dtype=torch.float64))
    rec = torch.einsum("nk,kv->nv", K[0, :, 0], S[0, 0])
    err_d = ((rec - V[0, :, 0]).norm(dim=-1) / V[0, :, 0].norm(dim=-1)).mean().item()
    att = torch.softmax(16 * K[0, :, 0] @ K[0, :, 0].T, -1) @ V[0, :, 0]
    err_a = ((att - V[0, :, 0]).norm(dim=-1) / V[0, :, 0].norm(dim=-1)).mean().item()
    err_o = float("nan")
    if N <= dk:                                                               # orthogonal keys: no interference
        Ko = torch.linalg.qr(torch.randn(dk, dk, dtype=torch.float64))[0][:N].view(1, N, 1, dk)
        _, So = gated_delta_rule_recurrent(Ko, Ko, V, torch.zeros(1, N, 1, dtype=torch.float64), torch.ones(1, N, 1, dtype=torch.float64))
        err_o = ((torch.einsum("nk,kv->nv", Ko[0, :, 0], So[0, 0]) - V[0, :, 0]).norm(dim=-1) / V[0, :, 0].norm(dim=-1)).mean().item()
    CAP[N] = (err_d, err_a, err_o)
    print(f"  N {N:3d}: delta-rule state relative error {err_d:.3f} (random keys; the last one is always exact), "
          + (f"{err_o:.1e} (orthogonal keys)" if N <= dk else "no orthogonal set of this size") +
          f" | attention over the cached pairs {err_a:.3f} | state {dk * dv:,} values vs cache {2 * N * dk:,}")

rk = {N: torch.linalg.matrix_rank(gated_delta_rule_recurrent(*(l2norm(torch.randn(1, N, 1, dk, dtype=torch.float64)) for _ in range(2)),
                                                           torch.randn(1, N, 1, dv, dtype=torch.float64), torch.zeros(1, N, 1, dtype=torch.float64),
                                                           torch.ones(1, N, 1, dtype=torch.float64))[1][0, 0]).item() for N in (8, 32, 128)}
print(f"  rank of the state after N writes: {rk} -> at most d_k = {dk} independent associations per head; a KV cache keeps all N")


# ============================================================
header("sec 2: Qwen3.6-35B-A3B's block layout")
lt = QCFG["layer_types"]
lay = "".join("A" if t == "full_attention" else "G" for t in lt)
print(f"{len(lt)} layers: {lay}; = {lay.count('G')} Gated DeltaNet + {lay.count('A')} gated attention; groups of 4: "
      f"{sorted(set(lay[i:i + 4] for i in range(0, 40, 4)))} x {len(lt) // 4}; every layer has an MoE FFN "
      f"(mlp.gate [256, 2048] in all 40 layers: {sum(p['count'] for p in QSHAPES['patterns'] if p['name'].endswith('layers.N.mlp.gate.weight'))})")
print("  for group in range(10): 3 x (h = gated_delta_net(h); h = moe(h)); h = gated_attention(h); h = moe(h)")

# ============================================================
header("sec 3: gated attention at Qwen3.6's size")
Hq, Hkv, hd = QCFG["num_attention_heads"], QCFG["num_key_value_heads"], QCFG["head_dim"]
rot = int(hd * QCFG["partial_rotary_factor"])
ga = GatedAttention(QCFG["hidden_size"], Hq, Hkv, hd, rotary_dim=rot)
mine = {"q_proj.weight": list(ga.q_proj.weight.shape), "k_proj.weight": list(ga.k_proj.weight.shape),
        "v_proj.weight": list(ga.v_proj.weight.shape), "o_proj.weight": list(ga.o_proj.weight.shape),
        "q_norm.weight": list(ga.q_norm.weight.shape), "k_norm.weight": list(ga.k_norm.weight.shape)}
ck = ckpt_shapes("self_attn.")
print("  tensor           ours                checkpoint")
for kname, s in mine.items():
    print(f"  {kname:16s} {str(s):18s}  {ck[kname]}")
    assert s == ck[kname]
print(f"  {n_params(ga):,} parameters per gated-attention layer (Phase 01 formula: 27.3 M)")
torch.manual_seed(0)
x = torch.randn(2, 128, QCFG["hidden_size"])
with torch.no_grad():
    y, kv = ga(x, torch.arange(128), use_cache=True)
L_ = ga.last
print(f"  X [2, 128, 2048] -> q_proj [2, 128, {Hq}, {2 * hd}] = query [2, 128, {Hq}, {hd}] + gate [2, 128, {Hq}, {hd}]; "
      f"K, V {list(kv[0].transpose(1, 2).shape)}; scores {list(L_['scores'].shape)}; O [2, 128, {Hq}, {hd}]; output {list(y.shape)}")
print(f"  GQA {Hq} / {Hkv} = {Hq // Hkv}: query heads -> KV head {repeat_kv(torch.arange(Hkv).float().view(1, Hkv, 1, 1), Hq // Hkv).flatten().int().tolist()}")
with torch.no_grad():                                                         # the gate: attention output * sigmoid(gate)
    qg = ga.q_proj(x[:, :4]).view(2, 4, Hq, 2 * hd)
    print(f"  output gate sigmoid(W_z x) on 4 tokens: mean {torch.sigmoid(qg[..., hd:]).mean():.3f}, range "
          f"[{torch.sigmoid(qg[..., hd:]).min():.3f}, {torch.sigmoid(qg[..., hd:]).max():.3f}] (random init); RoPE on "
          f"{rot} of {hd} dims per head")

# ============================================================
header("sec 4: KV cache vs recurrent state")
kv_el = 2 * Hkv * hd
nA, nG = lay.count("A"), lay.count("G")
print(f"full attention: 2 x {Hkv} x {hd} = {kv_el:,} elements per token per layer; x {nA} layers = {nA * kv_el:,} = "
      f"{nA * kv_el * 2:,} bytes per token (bf16); at {QCFG['max_position_embeddings']:,} tokens "
      f"{nA * kv_el * 2 * QCFG['max_position_embeddings'] / 2**30:.2f} GiB per sequence")
nvh, nkh, dkq, dvq = QCFG["linear_num_value_heads"], QCFG["linear_num_key_heads"], QCFG["linear_key_head_dim"], QCFG["linear_value_head_dim"]
gdn_q = GatedDeltaNet(QCFG["hidden_size"], nkh, nvh, dkq, dvq, QCFG["linear_conv_kernel_dim"])
mine = {"in_proj_qkv.weight": gdn_q.in_proj_qkv.weight.shape, "in_proj_z.weight": gdn_q.in_proj_z.weight.shape,
        "in_proj_b.weight": gdn_q.in_proj_b.weight.shape, "in_proj_a.weight": gdn_q.in_proj_a.weight.shape,
        "conv1d.weight": gdn_q.conv1d.weight.shape, "A_log": gdn_q.A_log.shape, "dt_bias": gdn_q.dt_bias.shape,
        "norm.weight": gdn_q.norm.weight.shape, "out_proj.weight": gdn_q.out_proj.weight.shape}
ck = ckpt_shapes("linear_attn.")
print("  GDN tensor          ours                  checkpoint")
for kname, s in mine.items():
    print(f"  {kname:19s} {str(list(s)):20s}  {ck[kname]}")
    assert list(s) == ck[kname]
print(f"  {n_params(gdn_q):,} parameters per GDN layer (Phase 01 formula: 33.7 M)")
with torch.no_grad():
    _, (conv_s, S) = gdn_q(torch.randn(1, 16, QCFG["hidden_size"]), use_cache=True)
print(f"  state per sequence and layer: S {list(S.shape)} = {S[0].numel():,} values = {S[0].numel() * 4 / 2**20:.1f} MiB "
      f"fp32 ({QCFG['mamba_ssm_dtype']}), conv state {list(conv_s.shape)} = {conv_s[0].numel() * 2 / 1024:.0f} KiB bf16; "
      f"x {nG} layers: {nG * S[0].numel() * 4 / 2**20:.0f} MiB + {nG * conv_s[0].numel() * 2 / 2**20:.2f} MiB, independent of T")
print(f"  total cache per sequence: 4K tokens {(nA * kv_el * 2 * 4096 + nG * (S[0].numel() * 4 + conv_s[0].numel() * 2)) / 2**20:.0f} MiB, "
      f"256K tokens {(nA * kv_el * 2 * 262144 + nG * (S[0].numel() * 4 + conv_s[0].numel() * 2)) / 2**30:.2f} GiB; "
      f"if all 40 layers were full attention: {40 * kv_el * 2 * 262144 / 2**30:.0f} GiB")

# ============================================================
header("sec 5: prefill vs decode")
torch.manual_seed(1)
B, T, H = 2, 512, 4
q_, k_ = (l2norm(torch.randn(B, T, H, 32, dtype=torch.float64)) for _ in range(2))
v_ = torch.randn(B, T, H, 32, dtype=torch.float64)
g_ = -F.softplus(torch.randn(B, T, H, dtype=torch.float64)) * 0.1
b_ = torch.rand(B, T, H, dtype=torch.float64)
o_r, s_r = gated_delta_rule_recurrent(q_, k_, v_, g_, b_)
for c in (16, 64, 128):
    o_c, s_c = gated_delta_rule_chunk(q_, k_, v_, g_, b_, chunk=c)
    print(f"  chunk {c:3d} vs token by token (float64, T {T}): outputs {(o_r - o_c).abs().max().item():.1e}, final state "
          f"{(s_r - s_c).abs().max().item():.1e}")
    assert (o_r - o_c).abs().max() < 1e-10
PRE_T = {}
for Tt in (512, 2048, 4096):
    qf, kf = (l2norm(torch.randn(1, Tt, 4, 32)) for _ in range(2)); vf = torch.randn(1, Tt, 4, 32)
    gf = -torch.rand(1, Tt, 4) * 0.1; bf = torch.rand(1, Tt, 4)
    tr = median_time(lambda: gated_delta_rule_recurrent(qf, kf, vf, gf, bf), reps=3, warm=1)
    tc = median_time(lambda: gated_delta_rule_chunk(qf, kf, vf, gf, bf, chunk=64), reps=5, warm=1)
    PRE_T[Tt] = (tr, tc)
    print(f"  prefill T {Tt:5d}, 4 heads x 32: token-by-token {tr * 1e3:7.1f} ms | chunkwise (64) {tc * 1e3:6.1f} ms "
          f"({tr / tc:.0f}x)")
torch.manual_seed(2)
mq = MiniQwen().double().eval()
xx = torch.randint(10, 6000, (2, 80))
with torch.no_grad():
    full = mq(xx)
    lg, cache = mq(xx[:, :64], use_cache=True); outs = [lg]
    for t in range(64, 80):
        lg, cache = mq(xx[:, t:t + 1], past_key_values=cache, use_cache=True); outs.append(lg)
print(f"  MiniQwen (GGGAGGGA): prefill 64 tokens (chunkwise) + 16 decode steps (recurrent) vs one forward of 80: max |diff| "
      f"{(full - torch.cat(outs, 1)).abs().max().item():.1e} (float64)")
print(f"  decode shapes, full attention: Q [B, 1, {Hq}, {hd}] over K, V [B, T, {Hkv}, {hd}]; GDN: S [B, {nvh}, {dkq}, {dvq}] "
      f"updated in place, the same size at T = 4096 and 4097")

# ============================================================
header("sec 6: the GDN decode kernel")
torch.manual_seed(3)
S0 = torch.randn(128, 128, dtype=torch.float64) * 0.1
kd, vd, qd = l2norm(torch.randn(128, dtype=torch.float64)), torch.randn(128, dtype=torch.float64), l2norm(torch.randn(128, dtype=torch.float64))
al, be = 0.9, 0.5
v_hat = S0.T @ kd; e = vd - v_hat; S_l = al * S0 + be * torch.outer(kd, e); o_l = S_l.T @ qd          # the lesson's order
o_q, S_q = gated_delta_rule_recurrent(qd.view(1, 1, 1, 128) * math.sqrt(128), kd.view(1, 1, 1, 128), vd.view(1, 1, 1, 128),
                                      torch.full((1, 1, 1), math.log(al), dtype=torch.float64), torch.full((1, 1, 1), be, dtype=torch.float64),
                                      S0.clone().view(1, 1, 128, 128))
S_q2 = al * S0 + be * torch.outer(kd, vd - al * S0.T @ kd)
print(f"  v_hat = S^T k [128]; e = v - v_hat; S' = alpha S + beta k e^T [128, 128]; o = S'^T q [128]")
print(f"  the lesson writes e = v - S^T k; Qwen / the Gated DeltaNet paper decay first, e = v - alpha S^T k: our kernel equals "
      f"the latter to {(S_q[0, 0] - S_q2).abs().max().item():.1e}; the two forms differ by {(S_l - S_q2).abs().max().item():.3f} "
      f"(= beta (1 - alpha) |k (S^T k)^T|max) and agree only when alpha = 1")
fl = 2 * 128 * 128 * 3 + 2 * 128 * 128                                        # S^T k, rank-1 update, S'^T q, decay
by = 128 * 128 * 4 * 2
print(f"  per head and token: {fl:,} FLOPs, {by / 1024:.0f} KiB of state read + written (fp32): {fl / by:.2f} FLOP / byte, "
      f"bandwidth-bound matrix-vector work, not DPAS GEMM")
st_traffic = nG * nvh * by
print(f"  Qwen3.6 per generated token and sequence: 30 GDN layers move {st_traffic / 2**20:.0f} MiB of state; 10 attention "
      f"layers read {nA * kv_el * 2 / 1024:.0f} KiB of KV per cached token -> the KV read exceeds the state traffic beyond "
      f"{st_traffic / (nA * kv_el * 2):,.0f} tokens of context")

# ============================================================
header("sec 7: MiniGPT -> MiniQwen, pretrained on the same data")
tok = AutoTokenizer.from_pretrained("data/minimind")
BOS, EOS = tok.bos_token_id, tok.eos_token_id
texts = [json.loads(l)["text"] for l in open(PRE, encoding="utf-8")]
stream = []
for t in texts[:30000]:
    stream += [BOS] + tok.encode(t, add_special_tokens=False) + [EOS]
chunks = torch.tensor(stream[:len(stream) // 512 * 512]).view(-1, 512)
val_docs = [torch.tensor([BOS] + tok.encode(t, add_special_tokens=False)[:510] + [EOS]) for t in texts[30000:30300]]


@torch.no_grad()
def eval_docs(model):
    model.eval(); tot = n_ = 0.0
    for d in val_docs:
        tot += F.cross_entropy(model(d[None])[0, :-1].float(), d[1:], reduction="sum").item(); n_ += len(d) - 1
    model.train()
    return tot / n_


def train(name, model, steps=STEPS, log_every=500):
    torch.manual_seed(0); init_weights(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(0))
    hist = dict(step=[0], val=[eval_docs(model)])
    t1 = time.perf_counter(); model.train()
    for step in range(1, steps + 1):
        ids = chunks[order[(step - 1) * 8 % len(chunks):][:8]]
        for g in opt.param_groups:
            g["lr"] = get_lr(step, steps, 3e-4, 0.05)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = compute_loss(model(ids), ids)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % log_every == 0 or step == steps:
            hist["step"].append(step); hist["val"].append(eval_docs(model))
            print(f"  [{name}] step {step:5d} train {loss.item():.3f} held-out {hist['val'][-1]:.3f} ({time.perf_counter() - t1:.0f} s)", flush=True)
    hist["time"] = time.perf_counter() - t1
    return model, hist


LAYOUTS = {"MiniQwen hybrid GGGAGGGA": "GGGAGGGA", "all gated attention AAAAAAAA": "AAAAAAAA", "all GDN GGGGGGGG": "GGGGGGGG"}
PT = {}
for name, layout in LAYOUTS.items():
    m, h = train(name, MiniQwen(layout=layout))
    PT[name] = (m, h)


@torch.no_grad()
def decode_bench(m, ctx, Bc=1):
    m.eval()
    x_ = torch.randint(10, 6000, (Bc, ctx))
    ttft = median_time(lambda: m(x_, use_cache=True), reps=5, warm=1)
    _, c_ = m(x_, use_cache=True)
    nt = torch.randint(10, 6000, (Bc, 1))
    tpot = median_time(lambda: m(nt, past_key_values=c_, use_cache=True), reps=20, warm=3)
    kvb, stb = cache_bytes(c_, 2)
    return ttft, tpot, kvb, stb


print(f"\n{'model (8 layers, d 256, dense FFN 1024)':38s} {'params':>9s} {'held-out':>8s} {'train min':>9s} " +
      " ".join(f"{'TPOT@' + str(c):>9s} {'cache@' + str(c):>10s}" for c in (512, 4096)))
BEN = {}
for name, (m, h) in PT.items():
    row = []
    for ctx in (512, 4096):
        ttft, tpot, kvb, stb = decode_bench(m, ctx)
        row.append((ttft, tpot, kvb, stb))
    BEN[name] = row
    print(f"{name:38s} {n_params(m):>9,} {h['val'][-1]:8.3f} {h['time'] / 60:9.1f} " +
          " ".join(f"{r[1] * 1e3:7.2f}ms {(r[2] + r[3]) / 1024:8.0f}KiB" for r in row))
print("(B 1, fp32 compute, cache counted at 2 bytes per element: KV grows with the context, GDN state does not; "
      "4096 > the trained 512 tokens, used here for speed and memory only)")
for name, row in BEN.items():
    print(f"  {name:38s} cache at 512: KV {row[0][2] / 1024:6.0f} KiB + state {row[0][3] / 1024:4.0f} KiB | at 4096: KV "
          f"{row[1][2] / 1024:6.0f} KiB + state {row[1][3] / 1024:4.0f} KiB")
moe_q = MiniQwen(layout="GGGAGGGA", mlp_factory=lambda: DeepSeekMoE(256, d_expert=256, n_routed=15, n_shared=1, top_k=3))
with torch.no_grad():
    lo = moe_q(torch.randint(10, 6000, (2, 32)))
print(f"stage 3, MoE FFN (1 shared + 15 routed x 256, top-3, Qwen-style shared + routed): {n_params(moe_q):,} parameters, "
      f"forward {list(lo.shape)}; attention layers unchanged")

# ============================================================
header("sec 8: the four tests")
print(f"  GDN reference: recurrent form vs the lesson's explicit kernel for one head: {(S_q[0, 0] - S_q2).abs().max().item():.1e}")
print(f"  GDN prefill: chunkwise vs token by token {(o_r - gated_delta_rule_chunk(q_, k_, v_, g_, b_, chunk=64)[0]).abs().max().item():.1e}")
torch.manual_seed(4)
gat = GatedAttention(256, 8, 2, 32).double()
xa = torch.randn(2, 40, 256, dtype=torch.float64)
with torch.no_grad():
    ya, _ = gat(xa, torch.arange(40))
    La = gat.last
    ref = F.scaled_dot_product_attention(La["q"], repeat_kv(La["k"], 4), repeat_kv(La["v"], 4), is_causal=True)
    ref = gat.o_proj((ref.transpose(1, 2) * torch.sigmoid(La["gate"])).reshape(2, 40, 256))
print(f"  attention: gated GQA vs PyTorch scaled_dot_product_attention with expanded KV: {(ya - ref).abs().max().item():.1e}")
mq32 = PT["MiniQwen hybrid GGGAGGGA"][0].eval()
xp = torch.randint(10, 6000, (1, 1025))
with torch.no_grad():
    lg1, c1 = mq32(xp[:, :1024], use_cache=True)
    states_before = [l[1].clone() for l, k in zip(c1["layers"], mq32.layout) if k == "G"]
    kv_len = [l[0].size(2) for l, k in zip(c1["layers"], mq32.layout) if k == "A"]
    lg2, c2 = mq32(xp[:, 1024:], past_key_values=c1, use_cache=True)
    changed = [(l[1] - s).abs().max().item() > 0 for l, s in zip([l for l, k in zip(c2["layers"], mq32.layout) if k == "G"], states_before)]
    kv_len2 = [l[0].size(2) for l, k in zip(c2["layers"], mq32.layout) if k == "A"]
    full_ = mq32(xp)
print(f"  hybrid, prefill 1,024 tokens: {mq32.layout.count('G')} GDN states {list(c1['layers'][0][1].shape)} + conv states "
      f"{list(c1['layers'][0][0].shape)}, KV caches of length {kv_len}; decode 1: states updated {changed} (same shapes), KV "
      f"length {kv_len2}, logits {list(lg2.shape)}; hand-off vs one forward of 1,025 tokens: "
      f"{(lg2[0, -1] - full_[0, -1]).abs().max().item():.1e} (fp32)")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump(dict(CAP={str(k): v for k, v in CAP.items()}, PT={k: h for k, (_, h) in PT.items()},
                   BEN=BEN, PRE_T={str(k): v for k, v in PRE_T.items()}), f_)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
Ns = list(CAP)
ax[0].plot(Ns, [CAP[n][0] for n in Ns], "o-", color="C2", label="delta-rule state 32 x 32, random keys")
ax[0].plot(Ns, [CAP[n][1] for n in Ns], "s-", color="C0", label="softmax attention over the cached pairs")
ax[0].axvline(dk, color="grey", ls=":"); ax[0].set_xscale("log", base=2); ax[0].set_xlabel("key / value pairs written")
ax[0].set_ylabel("relative recall error"); ax[0].set_title("compressed state vs cache"); ax[0].legend(fontsize=7)
for (name, (_, h)), c in zip(PT.items(), ("C0", "C3", "C2")):
    ax[1].plot(h["step"][1:], h["val"][1:], "o-", color=c, label=name)
ax[1].set_xlabel("step (8 x 512)"); ax[1].set_ylabel("held-out loss"); ax[1].set_title("pretraining, same data"); ax[1].legend(fontsize=7)
ctx = [2 ** i for i in range(9, 19)]
kvt = nA * kv_el * 2
stt = nG * (nvh * dkq * dvq * 4 + QCFG["linear_conv_kernel_dim"] * 0)
ax[2].plot(ctx, [(kvt * c + nG * S[0].numel() * 4) / 2**30 for c in ctx], "o-", label="Qwen3.6 hybrid: 10 KV layers + 30 GDN states")
ax[2].plot(ctx, [40 * kv_el * 2 * c / 2**30 for c in ctx], "s--", label="if all 40 layers were full attention")
ax[2].set_xscale("log", base=2); ax[2].set_yscale("log"); ax[2].set_xlabel("context length"); ax[2].set_ylabel("GiB per sequence")
ax[2].set_title("Qwen3.6-35B-A3B cache"); ax[2].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")
print("\nPART7 EXP04 PASS: state capacity and recall, Qwen3.6 layout, gated attention and GDN == checkpoint tensors, cache vs "
      "state, chunkwise == recurrent, prefill -> decode hand-off, decode kernel, MiniQwen pretraining, the four tests")
