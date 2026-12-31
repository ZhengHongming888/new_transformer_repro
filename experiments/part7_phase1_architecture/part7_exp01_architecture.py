"""Part 7 Phase 1 / Experiment 01: architecture evolution, MiniGPT vs DeepSeek-V3 / R1 vs Qwen3.6-35B-A3B.

Source: docs/english/part7_phase01_architecture_evolution.md (Chinese: docs/chinese/part7_phase01_architecture_evolution.md).
Needs: the configs and tensor-shape summaries in experiments/part7_phase1_architecture/configs/ (config.json from
Hugging Face; shapes from scripts/fetch_part7_model_shapes.py, which reads only the safetensors headers). No weights.

    sec 1   architecture vs training: DeepSeek-R1 has DeepSeek-V3's config and tensor shapes, byte for byte
    sec 2   DeepSeek-V3 from its config: MLA, dense + MoE layers, MTP; parameter count from formulas == from the
            checkpoint's tensor shapes; total vs active parameters per token
    sec 3   Qwen3.6-35B-A3B from its config: the 3:1 Gated DeltaNet / gated-attention layout, GQA 16 / 2, partial RoPE,
            256 + 1 experts; formulas == checkpoint; total vs active
    sec 4   the three models side by side: our MiniGPT (already GQA + RoPE + RMSNorm + SwiGLU), KV cache / recurrent
            state per token and at long contexts, FLOPs per token
    sec 5   attention O(T^2 D) vs a recurrent state O(T D^2): a toy gated delta rule with S [2, 4, 32, 32]; linear
            attention == its recurrence; the delta rule overwrites; decode cost and memory vs context length
    sec 6   the two tracks' first steps on our code: GRPO advantages [1, -1, 1, -1], GQA groups, MoE routing shapes
    sec 7   architecture and training are separate: one RL pipeline runs MHA, GQA and MoE models unchanged
    sec 8   checks against the lesson's tables
"""

import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE, build_model, count_parameters  # noqa: E402
from minigpt.grpo import compute_group_advantages  # noqa: E402
from minigpt.modern_gpt import repeat_kv  # noqa: E402
from minigpt.moe import MoEFFN  # noqa: E402
from minigpt.rl_pipeline import rollout, token_advantages, update  # noqa: E402
from minigpt.train_utils import init_weights  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
CFG_DIR = "experiments/part7_phase1_architecture/configs"
FIG = "docs/figures/part7_exp01_architecture.png"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


def load(name):
    return json.load(open(os.path.join(CFG_DIR, name)))


def fmt(n):
    return f"{n / 1e9:.2f} B" if n >= 1e9 else f"{n / 1e6:.2f} M"


def from_shapes(summary, keep=lambda name: True):
    return sum(math.prod(p["shape"]) * p["count"] for p in summary["patterns"]
               if keep(p["name"]) and not p["name"].endswith("weight_scale_inv"))


# ============================================================
header("sec 1: a reasoning model is not a new Transformer")
v3, r1 = load("deepseek_v3_config.json"), load("deepseek_r1_config.json")
diff = {k: (v3.get(k), r1.get(k)) for k in set(v3) | set(r1) if v3.get(k) != r1.get(k)}
s_v3, s_r1 = load("deepseek_v3_shapes.json"), load("deepseek_r1_shapes.json")
print(f"DeepSeek-R1 config.json vs DeepSeek-V3: {len(set(v3) | set(r1))} keys, differing: {diff}")
print(f"checkpoint tensors: V3 {s_v3['n_tensors']:,}, R1 {s_r1['n_tensors']:,}; md5 of all (name, shape, dtype): "
      f"V3 {s_v3['md5']}, R1 {s_r1['md5']}")
assert list(diff) == ["transformers_version"] and s_v3["md5"] == s_r1["md5"]
print("-> same architecture, same tensor shapes; R1 differs only in its weights, i.e. in its training")

# ============================================================
header("sec 2: DeepSeek-V3 / R1 from its config")
c = v3
h, H, dn, dr, dv = c["hidden_size"], c["num_attention_heads"], c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
ql, kl, V = c["q_lora_rank"], c["kv_lora_rank"], c["vocab_size"]
L, kd, E, k_act, ns = c["num_hidden_layers"], c["first_k_dense_replace"], c["n_routed_experts"], c["num_experts_per_tok"], c["n_shared_experts"]
mla = (h * ql + ql + ql * H * (dn + dr)                        # q_a_proj, q_a_layernorm, q_b_proj
       + h * (kl + dr) + kl + kl * H * (dn + dv)               # kv_a_proj_with_mqa, kv_a_layernorm, kv_b_proj
       + H * dv * h)                                           # o_proj
dense_ffn = 3 * h * c["intermediate_size"]
expert = 3 * h * c["moe_intermediate_size"]
router = h * E + E                                             # gate weight + e_score_correction_bias
moe = router + (E + ns) * expert
layer_dense, layer_moe = mla + 2 * h + dense_ffn, mla + 2 * h + moe
emb = V * h
main = 2 * emb + h + kd * layer_dense + (L - kd) * layer_moe    # untied embedding / LM head, final norm
mtp_block = 2 * h + 2 * h * h + layer_moe + h                    # enorm, hnorm, eh_proj, one MoE block, shared_head.norm
mtp_stored = mtp_block + 2 * emb                                 # the checkpoint stores its own copies of embedding + head
ckpt = from_shapes(s_v3)
print(f"MLA per layer {mla / 1e6:.1f} M (q_lora {ql}, kv_lora {kl}, {H} heads, nope {dn} + rope {dr}, v {dv}); dense FFN "
      f"{dense_ffn / 1e6:.1f} M; one expert {expert / 1e6:.2f} M; MoE layer {E} routed + {ns} shared = {moe / 1e9:.2f} B")
print(f"layers: {kd} dense + {L - kd} MoE; embedding {emb / 1e9:.3f} B (x 2, untied)")
print(f"main model from the config: {main:,} = {fmt(main)}; MTP module {fmt(mtp_block)} (+ {fmt(2 * emb)} stored copies "
      f"of embedding / head); main + MTP block = {fmt(main + mtp_block)}")
print(f"checkpoint (safetensors headers, without the FP8 scale tensors): {ckpt:,} = {fmt(ckpt)}; "
      f"config formulas incl. stored MTP copies: {main + mtp_stored:,}")
assert ckpt == main + mtp_stored
act = emb + L * (mla + 2 * h) + kd * dense_ffn + (L - kd) * (router + (k_act + ns) * expert) + h
print(f"active per token: attention {fmt(L * mla)}, dense FFNs {fmt(kd * dense_ffn)}, {k_act} routed + {ns} shared experts x "
      f"{L - kd} layers {fmt((L - kd) * (k_act + ns) * expert)}, LM head {fmt(emb)} -> {fmt(act)} "
      f"({act / main:.1%} of the main model); with the input embedding counted too {fmt(act + emb)}")
DS = dict(total=main, active=act, mla=mla, L=L)

# ============================================================
header("sec 3: Qwen3.6-35B-A3B from its config")
q = load("qwen3_6_35b_a3b_config.json")["text_config"]
s_q = load("qwen3_6_35b_a3b_shapes.json")
hq = q["hidden_size"]
lt = q["layer_types"]
n_full, n_lin = lt.count("full_attention"), lt.count("linear_attention")
pattern = "".join("A" if t == "full_attention" else "G" for t in lt)
print(f"{len(lt)} layers: {pattern}  (G = Gated DeltaNet / linear attention, A = gated full attention); "
      f"full_attention_interval {q['full_attention_interval']} -> {n_lin} G + {n_full} A = 10 x (3 G + 1 A)")
assert pattern == "GGGA" * 10
Hq, Hkv, hd = q["num_attention_heads"], q["num_key_value_heads"], q["head_dim"]
rot = int(hd * q["partial_rotary_factor"])
full = hq * Hq * hd * 2 + 2 * hq * Hkv * hd + Hq * hd * hq + 2 * hd      # q_proj (query + output gate), k, v, o, q/k norm
nk, nv, dk_, dv_ = q["linear_num_key_heads"], q["linear_num_value_heads"], q["linear_key_head_dim"], q["linear_value_head_dim"]
key_dim, val_dim = nk * dk_, nv * dv_
conv_dim = 2 * key_dim + val_dim
lin = (hq * conv_dim + hq * val_dim + 2 * hq * nv                       # in_proj_qkv, in_proj_z, in_proj_b, in_proj_a
       + conv_dim * q["linear_conv_kernel_dim"] + 2 * nv + dv_ + val_dim * hq)   # conv1d, A_log + dt_bias, norm, out_proj
Eq, kq, de = q["num_experts"], q["num_experts_per_tok"], q["moe_intermediate_size"]
moe_q = hq * Eq + Eq * 3 * hq * de + 3 * hq * q["shared_expert_intermediate_size"] + hq
emb_q = q["vocab_size"] * hq
main_q = 2 * emb_q + hq + n_full * (full + 2 * hq + moe_q) + n_lin * (lin + 2 * hq + moe_q)
mtp_q = 2 * hq * hq + 2 * hq + full + 2 * hq + moe_q + hq                # fc, pre_fc norms, one A + MoE layer, norm
ckpt_q = from_shapes(s_q, lambda n: "visual" not in n)
vis_q = from_shapes(s_q, lambda n: "visual" in n)
print(f"gated attention: {Hq} query / {Hkv} KV heads of {hd} (GQA group {Hq // Hkv}), output gate, RoPE on {rot} of {hd} "
      f"dims (partial_rotary_factor {q['partial_rotary_factor']}): {full / 1e6:.1f} M per layer")
print(f"Gated DeltaNet: {nk} key heads x {dk_}, {nv} value heads x {dv_}, causal conv kernel {q['linear_conv_kernel_dim']}: "
      f"{lin / 1e6:.1f} M per layer; recurrent state per layer {nv} x {dk_} x {dv_} = {nv * dk_ * dv_:,} values")
print(f"MoE: {Eq} experts x width {de} + shared width {q['shared_expert_intermediate_size']}, top-{kq}: {moe_q / 1e6:.0f} M per layer")
print(f"text model from the config {main_q:,} = {fmt(main_q)}; MTP {fmt(mtp_q)}; checkpoint text tensors {ckpt_q:,} "
      f"(formulas {main_q + mtp_q:,}); vision encoder {fmt(vis_q)}; all {fmt(ckpt_q + vis_q)}")
assert ckpt_q == main_q + mtp_q
act_q = emb_q + n_full * (full + 2 * hq) + n_lin * (lin + 2 * hq) + len(lt) * (hq * Eq + (kq * 3 * de + 3 * de) * hq + hq) + hq
print(f"active per token: {fmt(act_q)} ({act_q / main_q:.1%}); with the input embedding {fmt(act_q + emb_q)}")
QW = dict(total=main_q, active=act_q)

# ============================================================
header("sec 4: three models side by side")
mg = ModernGPT(**BASE.model_kwargs())
n_mg = count_parameters(mg)["total"]
blk = mg.blocks[0]
print(f"our MiniGPT (ModernGPT, Part 1 Phase 10): {n_mg:,} parameters; attention {BASE.n_heads} query / "
      f"{blk.attention.num_kv_heads} KV heads of {BASE.head_dim} (GQA, not MHA), RoPE, RMSNorm, SwiGLU, tied embedding: "
      f"{mg.lm_head.weight is mg.token_embedding.weight}")
rows = [("parameters, total", fmt(n_mg), fmt(DS["total"]), fmt(QW["total"])),
        ("parameters, active / token", fmt(n_mg), fmt(DS["active"]), fmt(QW["active"])),
        ("active / total", "100%", f"{DS['active'] / DS['total']:.1%}", f"{QW['active'] / QW['total']:.1%}"),
        ("hidden size x layers", f"{BASE.d_model} x {BASE.n_layers}", f"{h} x {L}", f"{hq} x {len(lt)}"),
        ("attention", f"GQA {BASE.n_heads}/{BASE.n_kv_heads}", f"MLA, {H} heads", f"3 GDN : 1 gated GQA {Hq}/{Hkv}"),
        ("FFN", "dense SwiGLU", f"{kd} dense + MoE {E}+{ns}, top-{k_act}", f"MoE {Eq}+1, top-{kq}"),
        ("vocabulary", f"{BASE.vocab_size:,}", f"{V:,}", f"{q['vocab_size']:,}"),
        ("context (config)", f"{BASE.max_seq_len}", f"{c['max_position_embeddings']:,} (YaRN x{c['rope_scaling']['factor']})",
         f"{q['max_position_embeddings']:,}"),
        ("MTP modules", "0", f"{c['num_nextn_predict_layers']}", f"{q['mtp_num_hidden_layers']}")]
print(f"{'':28s} {'MiniGPT':>16s} {'DeepSeek-V3/R1':>26s} {'Qwen3.6-35B-A3B':>26s}")
for r in rows:
    print(f"{r[0]:28s} {r[1]:>16s} {r[2]:>26s} {r[3]:>26s}")
mg_kv = BASE.n_layers * 2 * BASE.n_kv_heads * BASE.head_dim                     # elements / token
mg_mha = BASE.n_layers * 2 * BASE.n_heads * BASE.head_dim
ds_kv = L * (kl + dr)                                                          # MLA latent + shared RoPE key
ds_mha = L * H * (dn + dr + dv)                                                # expanded per-head K (192) and V (128)
qw_kv = n_full * 2 * Hkv * hd
qw_state = n_lin * (nv * dk_ * dv_ * 4 + conv_dim * (q["linear_conv_kernel_dim"] - 1) * 2)   # fp32 state + bf16 conv state, bytes
print("\nKV cache (bf16) per token, and per sequence at long contexts:")
KV = {}
for name, el, extra in (("MiniGPT, GQA 8/2", mg_kv, 0), ("MiniGPT if MHA 8/8", mg_mha, 0),
                        ("DeepSeek-V3, MLA latent 512 + rope 64", ds_kv, 0), ("DeepSeek-V3 if per-head K/V were cached", ds_mha, 0),
                        ("Qwen3.6, 10 full-attention layers", qw_kv, qw_state)):
    b = el * 2
    KV[name] = b
    print(f"  {name:40s} {el:>9,} elements = {b / 1024:9.2f} KiB/token | 32K: {(b * 32768 + extra) / 2**30:8.2f} GiB | "
          f"128K: {(b * 131072 + extra) / 2**30:8.2f} GiB" + (f"  (+ GDN state {extra / 2**20:.1f} MiB / sequence, constant)" if extra else ""))
print(f"  MLA caches {ds_kv / ds_mha:.2%} of the expanded K/V ({ds_mha / ds_kv:.1f}x less); Qwen's 30 GDN layers keep a "
      f"{qw_state / 2**20:.1f} MiB state that does not grow with T")
fl = {"MiniGPT": 2 * n_mg, "DeepSeek-V3": 2 * DS["active"], "Qwen3.6-35B-A3B": 2 * QW["active"]}
print("matmul FLOPs per token (2 x active weights, attention scores excluded): " +
      ", ".join(f"{k} {v / 1e9:.3f} GFLOP" for k, v in fl.items()) +
      f"; DeepSeek / MiniGPT {fl['DeepSeek-V3'] / fl['MiniGPT']:,.0f}x, Qwen / MiniGPT {fl['Qwen3.6-35B-A3B'] / fl['MiniGPT']:,.0f}x")

# ============================================================
header("sec 5: full attention vs a recurrent state (toy gated delta rule)")
B, Hh, D = 2, 4, 32


def gdn_step(S, q_, k_, v_, alpha, beta):
    """S [B, H, Dk, Dv]; q, k, v [B, H, D]; alpha, beta [B, H]. Gated delta rule (preview; derived in Phase 04):
    S <- alpha * (S - beta * k (k^T S)) + beta * k v^T ;  o = q^T S."""
    kS = torch.einsum("bhk,bhkv->bhv", k_, S)                                  # what the memory returns for key k
    S = alpha[..., None, None] * (S - beta[..., None, None] * torch.einsum("bhk,bhv->bhkv", k_, kS)) \
        + beta[..., None, None] * torch.einsum("bhk,bhv->bhkv", k_, v_)
    return S, torch.einsum("bhk,bhkv->bhv", q_, S)


T = 128
g = torch.Generator().manual_seed(0)
Q, K, Vv = (torch.randn(B, Hh, T, D, generator=g) for _ in range(3))
K = F.normalize(K, dim=-1)
S = torch.zeros(B, Hh, D, D)
print(f"teaching config B {B}, T {T}, H {Hh}, D {D}: state S {list(S.shape)} = {S.numel():,} values for all {T} tokens; "
      f"a KV cache for the same tokens holds {2 * B * Hh * T * D:,}")
# (a) linear attention (no delta, no gate) == its recurrence
S_lin = torch.zeros(B, Hh, D, D); outs = []
for t in range(T):
    S_lin = S_lin + torch.einsum("bhk,bhv->bhkv", K[:, :, t], Vv[:, :, t]); outs.append(torch.einsum("bhk,bhkv->bhv", Q[:, :, t], S_lin))
rec = torch.stack(outs, 2)
par = ((Q @ K.transpose(-1, -2)) * torch.tril(torch.ones(T, T))) @ Vv
print(f"(a) linear attention: recurrence S += k v^T, o = q^T S  vs  parallel (QK^T * causal mask) V: max |diff| "
      f"{(rec - par).abs().max().item():.1e} -> attention without softmax can be carried in a fixed-size state")
assert (rec - par).abs().max() < 1e-3
# (b) the delta rule overwrites the value stored under a key, plain linear attention adds
kx = F.normalize(torch.randn(1, 1, D, generator=g), dim=-1); v1, v2 = torch.randn(1, 1, D, generator=g), torch.randn(1, 1, D, generator=g)
one, z = torch.ones(1, 1), torch.zeros(1, 1, D, D)
Sd, _ = gdn_step(z, kx, kx, v1, one, one); Sd, rd = gdn_step(Sd, kx, kx, v2, one, one)
rl = torch.einsum("bhk,bhkv->bhv", kx, torch.einsum("bhk,bhv->bhkv", kx, v1) + torch.einsum("bhk,bhv->bhkv", kx, v2))
print(f"(b) write v1 then v2 under the same key, read with that key: delta rule returns v2 (|err| {(rd - v2).abs().max().item():.1e}); "
      f"linear attention returns v1 + v2 (|err vs v2| {(rl - v2).abs().max().item():.2f})")
assert (rd - v2).abs().max() < 1e-5
# (c) the gate alpha forgets
Sg, _ = gdn_step(z, kx, kx, v1, one, one)
for _ in range(10):
    Sg, rg = gdn_step(Sg, kx, torch.zeros_like(kx), torch.zeros_like(v1), torch.full((1, 1), 0.9), torch.zeros(1, 1))
print(f"(c) gate alpha 0.9 for 10 steps without writes: the stored value shrinks to {rg.norm().item() / v1.norm().item():.3f} "
      f"of its size (0.9^10 = {0.9 ** 10:.3f})")
# (d) decode cost and memory vs context length
print("(d) one decode step, B 2 x H 4 x D 32, CPU (median of 50): attention reads the whole cache, GDN updates S")
DEC = {}
for Tc in (512, 2048, 8192, 32768):
    kc, vc = torch.randn(B, Hh, Tc, D), torch.randn(B, Hh, Tc, D)
    q1, k1, v1_ = torch.randn(B, Hh, 1, D), F.normalize(torch.randn(B, Hh, D), dim=-1), torch.randn(B, Hh, D)
    al, be = torch.full((B, Hh), 0.95), torch.full((B, Hh), 0.5)

    def att():
        return torch.softmax(q1 @ kc.transpose(-1, -2) / math.sqrt(D), -1) @ vc

    def gdn():
        return gdn_step(S, q1[:, :, 0], k1, v1_, al, be)

    res = []
    for fn in (att, gdn):
        for _ in range(5):
            fn()
        ts = []
        for _ in range(50):
            t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
        res.append(sorted(ts)[25])
    DEC[Tc] = (res[0], res[1], 2 * B * Hh * Tc * D * 4, S.numel() * 4)
    print(f"    T {Tc:6d}: attention {res[0] * 1e6:8.1f} us, KV cache {2 * B * Hh * Tc * D * 4 / 2**20:6.2f} MiB | "
          f"GDN step {res[1] * 1e6:6.1f} us, state {S.numel() * 4 / 1024:.0f} KiB")
fl_att = {Tc: 4 * Tc * Tc * D for Tc in (512, 8192, 131072)}
fl_gdn = {Tc: 6 * Tc * D * D for Tc in (512, 8192, 131072)}
print("    FLOPs per head for a whole sequence: softmax attention ~4 T^2 D, gated delta rule ~6 T D^2: " +
      ", ".join(f"T {Tc}: {fl_att[Tc] / fl_gdn[Tc]:.0f}x" for Tc in fl_att))

# ============================================================
header("sec 6: the first steps of the two tracks, on our code")
r = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
print(f"Track A, GRPO on 17 x 23 (rewards {r.tolist()[0]}): mean 0.5, std 0.5 -> advantages "
      f"{[round(v, 4) for v in compute_group_advantages(r).tolist()[0]]}")
kvh = torch.arange(2).float().view(1, 2, 1, 1).expand(1, 2, 1, 1)
print(f"Track B, GQA H_q 8 / H_kv 2 (group 4): query head -> KV head {repeat_kv(kvh, 4).flatten().int().tolist()}; "
      f"our MiniGPT already has it (Part 1 Phase 8): KV cache {mg_mha // mg_kv}x smaller than MHA")
moe_ = MoEFFN(256, 1024, 8, 2)
xm = torch.randn(8, 512, 256)
with torch.no_grad():
    probs, wts, idx = moe_.route(xm.reshape(-1, 256)); _ = moe_(xm)
print(f"MoE (Part 4): X [8, 512, 256] -> flatten {list(xm.reshape(-1, 256).shape)} -> router {list(probs.shape)} -> top-2 "
      f"indices {list(idx.shape)} -> {idx.numel():,} token-expert assignments; per-expert counts {moe_.last_counts.tolist()}")
assert idx.numel() == 8192

# ============================================================
header("sec 7: architecture and training are separate")
random.seed(0); torch.manual_seed(0)
variants = {"MHA 8/8, dense": ModernGPT(**{**BASE.model_kwargs(), "n_kv_heads": 8}),
            "GQA 8/2, dense (MiniGPT)": ModernGPT(**BASE.model_kwargs()),
            "GQA 8/2, MoE 8 x 512 top-2": build_model(BASE, ffn="moe", num_experts=8, top_k=2, d_ff_expert=512)}
prompts = [[1] + [random.randrange(10, 6000) for _ in range(12)] for _ in range(4)]
for name, m in variants.items():
    init_weights(m); m.train()
    before = [p_.detach().clone() for p_ in m.parameters()]
    b = rollout(m, prompts, 4, 16, 2, lambda i, resp: sum(t < 3200 for t in resp) / len(resp), temperature=1.0,
                generator=torch.Generator().manual_seed(0))                 # reward: share of low token ids (toy)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.0)
    st = update(m, opt, b, "grpo", token_advantages(b), epochs=2)
    moved = sum((p_ - q_).abs().sum().item() > 0 for p_, q_ in zip(m.parameters(), before))
    print(f"  {name:28s} {fmt(count_parameters(m)['total']):>8s}: rollout {b.shapes()['actions']}, rewards {list(b.rewards.shape)}, "
          f"reward std {b.rewards.std().item():.3f}, GRPO grad norm {st['grad_norm']:.3f}, {moved} / {len(before)} parameter "
          f"tensors changed")
print("  the trainer uses two model interfaces only: logits = model(ids) for log-probs, and "
      "model(ids, past_key_values, use_cache) for sampling; MLA (Phase 02) and GDN (Phase 04) must provide both")

# ============================================================
header("sec 8: the lesson's tables, checked")
checks = [("DeepSeek-V3 total 671B, active 37B", f"{fmt(DS['total'])} / {fmt(DS['active'] + emb)} (incl. input embedding)"),
          ("256 routed + shared expert, top-8", f"{E} routed + {ns} shared, top-{k_act}, sigmoid scores, "
                                                f"{c['n_group']} groups / top-{c['topk_group']} groups, aux-loss-free ({c['topk_method']})"),
          ("context up to 128K", f"max_position_embeddings {c['max_position_embeddings']:,} = 4,096 x YaRN {c['rope_scaling']['factor']}"),
          ("Qwen3.6: 35B total, ~3B active", f"{fmt(QW['total'] + mtp_q + vis_q)} incl. MTP and vision / {fmt(QW['active'] + emb_q)}"),
          ("hidden 2048, 40 layers, 10 x (3 GDN + 1 GA)", f"{hq}, {len(lt)}, {pattern[:4]} x 10"),
          ("16 Q / 2 KV heads, head dim 256", f"{Hq} / {Hkv} / {hd}, RoPE on {rot} dims"),
          ("256 routed + 1 shared, 8 active", f"{Eq} + 1, top-{kq}, expert width {de}"),
          ("context 262,144 native", f"{q['max_position_embeddings']:,}"),
          ("MiniGPT: standard MHA, learned / RoPE position", f"this repo: GQA 8/2 + RoPE since Part 1 Phase 8 / 9")]
for a, b in checks:
    print(f"  lesson: {a:48s} measured: {b}")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
ctx = [2 ** i for i in range(9, 19)]
for key, c_ in (("MiniGPT, GQA 8/2", "C0"), ("DeepSeek-V3, MLA latent 512 + rope 64", "C3"),
               ("DeepSeek-V3 if per-head K/V were cached", "C7"), ("Qwen3.6, 10 full-attention layers", "C2")):
    extra = qw_state if key.startswith("Qwen") else 0
    ax[0].plot(ctx, [(KV[key] * t + extra) / 2**30 for t in ctx], "o-", ms=3, color=c_, label=key + (" + GDN state" if extra else ""))
ax[0].set_xscale("log", base=2); ax[0].set_yscale("log"); ax[0].set_xlabel("context length (tokens)"); ax[0].set_ylabel("GiB per sequence (bf16)")
ax[0].set_title("KV cache / state per sequence"); ax[0].legend(fontsize=7)
ts_ = list(DEC)
ax[1].plot(ts_, [DEC[t][0] * 1e6 for t in ts_], "o-", label="softmax attention (reads KV cache)")
ax[1].plot(ts_, [DEC[t][1] * 1e6 for t in ts_], "s-", label="gated delta rule (updates S)")
ax[1].set_xscale("log", base=2); ax[1].set_yscale("log"); ax[1].set_xlabel("context length"); ax[1].set_ylabel("us per decode step")
ax[1].set_title("decode step, B 2 x H 4 x D 32 (CPU)"); ax[1].legend(fontsize=7)
names = ["MiniGPT", "DeepSeek-V3", "Qwen3.6-35B-A3B"]
tot = [n_mg, DS["total"], QW["total"]]; ac = [n_mg, DS["active"], QW["active"]]
ax[2].bar(names, tot, color="C7", alpha=0.4, label="total"); ax[2].bar(names, ac, color="C0", label="active / token")
ax[2].set_yscale("log"); ax[2].set_ylabel("parameters"); ax[2].set_title("total vs active parameters"); ax[2].legend(fontsize=7)
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")
print("\nPART7 EXP01 PASS: R1 = V3 architecture, parameter counts from config == checkpoint shapes for both models, "
      "KV cache / state, gated delta rule recurrence, the two tracks on our code, one RL pipeline for three architectures")
