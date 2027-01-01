"""Part 7 Phase 6 / Experiment 06: multi-token prediction and speculative decoding.

Source: docs/english/part7_phase06_mtp_speculative.md (Chinese: docs/chinese/part7_phase06_mtp_speculative.md).
Needs: Part 2 data and outputs/minigpt_pretrained.pth (part2_exp03), outputs/part5_moe_sft.pth (part5_exp03),
the DeepSeek-V3 / Qwen3.6 tensor shapes of Phase 01. Uses: minigpt/mtp.py (MTPModule, mtp_forward, mtp_loss).
The lesson's "Phase 6: Advanced MoE + MTP" is split in this repo: Phase 05 is the MoE half, this is the MTP half.

    sec 5   sequential vs parallel MTP, the module at DeepSeek-V3's and Qwen3.6's sizes == their checkpoints
    sec 6   the lesson's tensor shapes (B 2, T 4, d 256, V 6400, depth 2); the shift: a depth-1 module on the frozen
            Part 2 model trained with the correct input (x_{t+1}), the current token (x_t) and the target itself (x_{t+2})
    sec 5.4 joint pretraining on the same data: no MTP, sequential depth 1, sequential depth 2, parallel depth 2;
            main-head loss (does MTP hurt or help the main model?), per-depth loss and top-1 accuracy
    sec 7   speculative decoding with the MTP modules as the draft: greedy outputs identical to plain greedy decoding,
            acceptance per depth, tokens per main-model forward, time; speculative sampling keeps the target distribution
    sec 8   cost: the lesson's 3 logits tensors (37.5 MiB), verification through an MoE layer (1 vs 3 tokens)
    sec 9   the final designs: MiniDeepSeek (MLA + DeepSeekMoE + MTP) and MiniQwen (hybrid + MoE + MTP)
"""

import json
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE, CKPT, build_model, load_checkpoint  # noqa: E402
from minigpt.deepseek import DeepSeekMoE, MLA, make_minideepseek  # noqa: E402
from minigpt.modern_gpt import ModernTransformerBlock  # noqa: E402
from minigpt.moe import moe_layers  # noqa: E402
from minigpt.mtp import MTPModule, mtp_forward, mtp_loss, trunk  # noqa: E402
from minigpt.qwen import MiniQwen, MiniQwenBlock  # noqa: E402
from minigpt.train_utils import compute_loss, get_lr, init_weights  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
STEPS = int(os.environ.get("STEPS", 1500))
SHIFT_STEPS = int(os.environ.get("SHIFT_STEPS", 300))
N_SPEC = int(os.environ.get("N_SPEC", 40))
FIG = "docs/figures/part7_exp06_mtp.png"
CFG = BASE.model_kwargs()
LAM = 0.3


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def block():
    return ModernTransformerBlock(256, 1024, 8, 2)


def shapes(name):
    d = json.load(open(f"experiments/part7_phase1_architecture/configs/{name}_shapes.json"))
    return {p["name"]: p["shape"] for p in d["patterns"]}


# ============================================================
header("sec 5: sequential and parallel MTP; the module at real sizes")
ds, qw = shapes("deepseek_v3"), shapes("qwen3_6_35b_a3b")
for name, d, ck in (("DeepSeek-V3 eh_proj", 7168, ds["model.layers.N.eh_proj.weight"]), ("Qwen3.6 mtp.fc", 2048, qw["mtp.fc.weight"])):
    proj = nn.Linear(2 * d, d, bias=False, device="meta")
    print(f"  {name}: our M_k = Linear(2 x {d}, {d}) has weight {list(proj.weight.shape)}, the checkpoint {ck}")
    assert list(proj.weight.shape) == ck
print(f"  DeepSeek-V3 MTP also stores enorm {ds['model.layers.N.enorm.weight']}, hnorm {ds['model.layers.N.hnorm.weight']}, "
      f"one MoE block and shared_head.norm {ds['model.layers.N.shared_head.norm.weight']}; Qwen3.6: pre_fc_norm_embedding / "
      f"pre_fc_norm_hidden {qw['mtp.pre_fc_norm_hidden.weight']}, one full-attention + MoE layer, norm {qw['mtp.norm.weight']}")

# ============================================================
header("sec 6: tensor shapes (B 2, T 4, d 256, V 6400, depth 2)")
torch.manual_seed(0)
main = ModernGPT(**CFG)
mtp2 = nn.ModuleList([MTPModule(256, block()) for _ in range(2)])
ids = torch.randint(10, 6000, (2, 4))
H = trunk(main, ids)
E1 = main.token_embedding(ids[:, 1:])
U1 = torch.cat([mtp2[0].hnorm(H[:, :3]), mtp2[0].enorm(E1)], -1)
lg = mtp_forward(main, mtp2, ids)
print(f"  H {list(H.shape)}; Emb(X) {list(main.token_embedding(ids).shape)}; module 1: Emb(X_t+1) {list(E1.shape)}, "
      f"U^1 = [H; Emb] {list(U1.shape)}, M_1 weight {list(mtp2[0].proj.weight.shape)} (maps 512 -> 256), H^1 and logits^1 "
      f"{list(lg[1].shape)} -> targets X_t+2; module 2: logits^2 {list(lg[2].shape)} -> X_t+3")
print(f"  (depth k has T - k positions: with T = 4 the lesson's [2, 4, ...] become [2, 3, ...] and [2, 2, ...], because "
      f"position 3 has no x_4 to embed)")
n_el = 3 * 8 * 128 * 6400
print(f"  memory, lesson: main + 2 MTP logits [8, 128, 6400] = {n_el:,} elements = {n_el * 2 / 2**20:.1f} MiB in bf16")

tok = AutoTokenizer.from_pretrained("data/minimind")
BOS, EOS = tok.bos_token_id, tok.eos_token_id
texts = [json.loads(l)["text"] for l in open("data/minimind/pretrain_t2t_mini_head31k.jsonl", encoding="utf-8")]
stream = []
for t in texts[:30000]:
    stream += [BOS] + tok.encode(t, add_special_tokens=False) + [EOS]
chunks = torch.tensor(stream[:len(stream) // 512 * 512]).view(-1, 512)
val_docs = [torch.tensor([BOS] + tok.encode(t, add_special_tokens=False)[:510] + [EOS]) for t in texts[30000:30300]]


@torch.no_grad()
def eval_mtp(model, mtp):
    """held-out CE and top-1 accuracy of the main head and of every depth."""
    model.eval(); mtp.eval()
    D = len(mtp)
    ce = [0.0] * (D + 1); acc = [0.0] * (D + 1); n = [0] * (D + 1)
    for d in val_docs:
        lgs = mtp_forward(model, mtp, d[None])
        for k, lg_ in enumerate(lgs):
            tgt = d[k + 1:]
            l_ = lg_[0, :len(tgt)].float()
            ce[k] += F.cross_entropy(l_, tgt, reduction="sum").item(); acc[k] += (l_.argmax(-1) == tgt).sum().item(); n[k] += len(tgt)
    model.train(); mtp.train()
    return [c / m for c, m in zip(ce, n)], [a / m for a, m in zip(acc, n)]


# the shift, on the frozen Part 2 model
frozen = load_checkpoint(ModernGPT(**CFG), CKPT["pretrained"]).eval()
for p_ in frozen.parameters():
    p_.requires_grad_(False)
SHIFT = {}
for name, off in (("correct: Emb(x_t+1)", 1), ("bug: current token Emb(x_t)", 0), ("bug: target itself Emb(x_t+2)", 2)):
    torch.manual_seed(0)
    m1 = MTPModule(256, block()); init_weights(m1)
    opt = torch.optim.AdamW(m1.parameters(), lr=1e-3, weight_decay=0.0)
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(1))

    def dl(idsb):
        with torch.no_grad():
            h = trunk(frozen, idsb)
        n = idsb.size(1) - 2
        hk = m1(h[:, :n], frozen.token_embedding(idsb[:, off:off + n]), torch.arange(n))
        return F.cross_entropy(frozen.lm_head(m1.norm(hk)).reshape(-1, 6400).float(), idsb[:, 2:2 + n].reshape(-1))

    t0 = time.perf_counter()
    for step in range(1, SHIFT_STEPS + 1):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = dl(chunks[order[step * 8:(step + 1) * 8]])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        vl = sum(dl(d[None]).item() * (len(d) - 3) for d in val_docs[:100]) / sum(len(d) - 3 for d in val_docs[:100])
    SHIFT[name] = vl
    print(f"  depth-1 module on the frozen Part 2 model, {SHIFT_STEPS} steps, input {name:32s}: held-out CE for x_t+2 "
          f"{vl:.3f} ({time.perf_counter() - t0:.0f} s)")
if SHIFT_STEPS >= 100:
    assert SHIFT["bug: target itself Emb(x_t+2)"] < SHIFT["correct: Emb(x_t+1)"] < SHIFT["bug: current token Emb(x_t)"]
frozen_mtp = None

# ============================================================
header("sec 5.4: joint pretraining with MTP")


def train(name, D, parallel=False, steps=STEPS, log_every=500):
    torch.manual_seed(0)
    model = init_weights(ModernGPT(**CFG))
    mtp = nn.ModuleList([MTPModule(256, block(), parallel=parallel) for _ in range(D)]); init_weights(mtp)
    params = list(model.parameters()) + list(mtp.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    order = torch.randperm(len(chunks), generator=torch.Generator().manual_seed(0))
    t1 = time.perf_counter()
    for step in range(1, steps + 1):
        idsb = chunks[order[(step - 1) * 8 % len(chunks):][:8]]
        for g in opt.param_groups:
            g["lr"] = get_lr(step, steps, 3e-4, 0.05)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss, lm, ld = mtp_loss(model, mtp, idsb, LAM) if D else (compute_loss(model(idsb), idsb),) * 2 + ([],)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % log_every == 0 or step == steps:
            ce, acc = eval_mtp(model, mtp)
            print(f"  [{name}] step {step:5d} train main {lm.item():.3f} depths {[round(v.item(), 3) for v in ld]} | held-out "
                  f"CE {[round(v, 3) for v in ce]} top-1 {[f'{v:.1%}' for v in acc]} ({time.perf_counter() - t1:.0f} s)", flush=True)
    return model, mtp, dict(ce=ce, acc=acc, time=time.perf_counter() - t1, params=n_params(model) + n_params(mtp))


RUNS = {"no MTP": dict(D=0), "sequential MTP, depth 1": dict(D=1), "sequential MTP, depth 2": dict(D=2),
        "parallel heads, depth 2": dict(D=2, parallel=True)}
TR = {name: train(name, **kw) for name, kw in RUNS.items()}
print(f"\n{'run':28s} {'params':>9s} {'main CE':>8s} {'depth CE':>16s} {'main top-1':>10s} {'depth top-1':>16s} {'min':>5s}")
for name, (_, _, r) in TR.items():
    print(f"{name:28s} {r['params']:>9,} {r['ce'][0]:8.3f} {str([round(v, 3) for v in r['ce'][1:]]):>16s} {r['acc'][0]:10.1%} "
          f"{str([f'{v:.1%}' for v in r['acc'][1:]]):>16s} {r['time'] / 60:5.1f}")
print(f"(lambda {LAM}, loss = main + lambda x mean over depths; held-out: 300 documents; depth k predicts x_t+k+1)")

# ============================================================
header("sec 7: speculative decoding with the MTP draft")


def run_main(model, ids, past):
    past_len = 0 if past is None else past[0][0].size(-2)
    pos = torch.arange(past_len, past_len + ids.size(1))
    x = model.token_embedding(ids); pres = []
    for i, blk in enumerate(model.blocks):
        x, pr = blk(x, pos, past_key_value=None if past is None else past[i], use_cache=True); pres.append(pr)
    return model.lm_head(model.final_norm(x)), x, pres


@torch.no_grad()
def greedy(model, prompt, n):
    lg_, _, past = run_main(model, prompt, None); out = []; calls = 1
    nt = lg_[0, -1].argmax().item()
    while len(out) < n:
        out.append(nt)
        lg_, _, past = run_main(model, torch.tensor([[nt]]), past); calls += 1
        nt = lg_[0, -1].argmax().item()
    return out, calls


@torch.no_grad()
def speculative(model, mtp, prompt, n):
    """Greedy speculative decoding: the main model's next token + D MTP drafts, verified in one main forward."""
    lg_, H0, past = run_main(model, prompt, None); calls = 1
    seq = prompt[0].tolist()
    nt = lg_[0, -1].argmax().item()
    out, acc_depth, steps = [], [0] * len(mtp), 0
    while len(out) < n:
        L = len(seq)
        toks = torch.tensor([seq + [nt]])
        drafts, h = [], H0
        for k, m in enumerate(mtp, 1):                                          # draft x_{L+k}
            hk = m(h[:, :L], model.token_embedding(toks[:, k:k + L]), torch.arange(L))
            dk = model.lm_head(m.norm(hk[:, -1])).argmax(-1).item()
            drafts.append(dk); toks = torch.cat([toks, torch.tensor([[dk]])], 1)
            h = hk if not m.parallel else H0
        v, hv, past = run_main(model, torch.tensor([[nt] + drafts]), past); calls += 1; steps += 1
        a = 0
        while a < len(drafts) and v[0, a].argmax().item() == drafts[a]:
            acc_depth[a] += 1; a += 1
        commit = [nt] + drafts[:a]
        out += commit; seq += commit
        past = [(k_[:, :, :len(seq)], v_[:, :, :len(seq)]) for k_, v_ in past]  # drop the rejected positions
        H0 = torch.cat([H0, hv[:, :1 + a]], 1)
        nt = v[0, a].argmax().item()
    return out[:n], calls, steps, acc_depth


SPEC = {}
prompts = [d[:32][None] for d in val_docs[:N_SPEC]]
for name in ("sequential MTP, depth 1", "sequential MTP, depth 2", "parallel heads, depth 2"):
    model, mtp, _ = TR[name]; model.eval(); mtp.eval()
    same = 0; calls_g = calls_s = steps_t = 0; acc_d = [0] * len(mtp); tg = ts = 0.0
    for pr in prompts:
        t0 = time.perf_counter(); g_out, cg = greedy(model, pr, 64); tg += time.perf_counter() - t0
        t0 = time.perf_counter(); s_out, cs, st, ad = speculative(model, mtp, pr, 64); ts += time.perf_counter() - t0
        same += g_out == s_out; calls_g += cg; calls_s += cs; steps_t += st
        acc_d = [x + y for x, y in zip(acc_d, ad)]
    SPEC[name] = dict(same=same, calls_g=calls_g, calls_s=calls_s, acc=[a / steps_t for a in acc_d], tok_per_call=N_SPEC * 64 / (calls_s - N_SPEC),
                      tg=tg, ts=ts)
    print(f"  {name:26s}: {same}/{len(prompts)} outputs identical to greedy; main-model forwards {calls_g:,} -> {calls_s:,} "
          f"({calls_g / calls_s:.2f}x fewer); draft accepted at depth 1..D {[f'{a / steps_t:.1%}' for a in acc_d]}; "
          f"{N_SPEC * 64 / (calls_s - N_SPEC):.2f} tokens per verification; CPU time {tg:.1f} s -> {ts:.1f} s")
    assert same == len(prompts)

# speculative sampling keeps the target distribution
torch.manual_seed(5)
p_t = F.softmax(torch.randn(10) * 1.5, -1); q_d = F.softmax(torch.randn(10) * 1.5, -1)
Nmc = 200_000
xq = torch.multinomial(q_d, Nmc, replacement=True)
accept = torch.rand(Nmc) < (p_t[xq] / q_d[xq]).clamp(max=1)
resid = (p_t - q_d).clamp(min=0); resid = resid / resid.sum()
final = torch.where(accept, xq, torch.multinomial(resid, Nmc, replacement=True))
emp = torch.bincount(final, minlength=10).float() / Nmc
print(f"  speculative sampling (accept x ~ q with min(1, p/q), else resample from (p - q)+): TV(output, target p) "
      f"{0.5 * (emp - p_t).abs().sum():.4f}, TV(draft q, p) {0.5 * (q_d - p_t).abs().sum():.3f}; acceptance "
      f"{accept.float().mean():.3f} = sum min(p, q) = {torch.minimum(p_t, q_d).sum():.3f}")

# ============================================================
header("sec 8: cost of verification through an MoE layer")
moe_m = load_checkpoint(build_model(BASE, ffn="moe", d_ff_expert=1024, top_k=2), CKPT["moe"]).eval()
L0 = moe_layers(moe_m)[0]
with torch.no_grad():
    for ntok in (1, 2, 3, 8, 24):
        xt = torch.randn(1, ntok, 256)
        for _ in range(5):
            L0(xt)
        tt = []
        for _ in range(50):
            t0 = time.perf_counter(); L0(xt); tt.append(time.perf_counter() - t0)
        print(f"  MoE layer (8 x 1024, top-2), {ntok:2d} tokens ({2 * ntok:2d} assignments, experts hit "
              f"{(L0.last_counts > 0).sum().item()}): {sorted(tt)[25] * 1e6:6.0f} us")

# ============================================================
header("sec 9: the final designs")
MLA_KW = dict(d_nope=32, d_rope=8, d_v=32, kv_rank=64, q_rank=64)
DS_KW = dict(d_expert=256, n_routed=31, n_shared=1, top_k=7)
mds = make_minideepseek(CFG, "mla", "moe", mla_kw=MLA_KW, moe_kw=DS_KW)
b_ds = ModernTransformerBlock(256, 1024, 8, 2); b_ds.attention = MLA(256, 8, **MLA_KW); b_ds.mlp = DeepSeekMoE(256, **DS_KW)
mtp_ds = nn.ModuleList([MTPModule(256, b_ds)])
mqw = MiniQwen(layout="GGGAGGGA", mlp_factory=lambda: DeepSeekMoE(256, d_expert=256, n_routed=15, n_shared=1, top_k=3))
b_qw = MiniQwenBlock("A", 256, 1024, {}, dict(n_heads=8, n_kv_heads=2, head_dim=32),
                     mlp=DeepSeekMoE(256, d_expert=256, n_routed=15, n_shared=1, top_k=3))
mtp_qw = nn.ModuleList([MTPModule(256, b_qw)])
xx = torch.randint(10, 6000, (2, 64))
for m_ in (mds, mtp_ds, mqw, mtp_qw):
    init_weights(m_)
for name, m, mt in (("MiniDeepSeek: MLA + DeepSeekMoE (1 + 31 x 256, top-7) + MTP depth 1 (MLA + MoE block)", mds, mtp_ds),
                    ("MiniQwen: GGGAGGGA + MoE (1 + 15 x 256, top-3) + MTP depth 1 (gated attention + MoE block)", mqw, mtp_qw)):
    with torch.no_grad():
        loss, lm, ld = mtp_loss(m, mt, xx, LAM)
    print(f"  {name}: {n_params(m):,} + MTP {n_params(mt):,} parameters; untrained loss main {lm.item():.2f} (ln 6400 = "
          f"{math.log(6400):.2f}), depth 1 {ld[0].item():.2f}")

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

with open(FIG.replace(".png", "_hist.json"), "w") as f_:
    json.dump(dict(SHIFT=SHIFT, TR={k: r for k, (_, _, r) in TR.items()}, SPEC=SPEC), f_)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
names = list(TR)
ax[0].bar(range(len(names)), [TR[k][2]["ce"][0] for k in names], color="C0")
ax[0].set_ylim(min(TR[k][2]["ce"][0] for k in names) - 0.1, max(TR[k][2]["ce"][0] for k in names) + 0.05)
ax[0].set_xticks(range(len(names))); ax[0].set_xticklabels(names, fontsize=7, rotation=12); ax[0].set_title("main-head held-out CE")
for k, c in zip(names[1:], ("C1", "C2", "C3")):
    ax[1].plot(range(1, len(TR[k][2]["acc"])), TR[k][2]["acc"][1:], "o-", color=c, label=k)
ax[1].plot([0], [TR["no MTP"][2]["acc"][0]], "ks", label="main head (next token)")
ax[1].set_xlabel("depth (0 = main head)"); ax[1].set_ylabel("held-out top-1 accuracy"); ax[1].set_title("prediction accuracy by depth")
ax[1].legend(fontsize=7)
sn = list(SPEC)
ax[2].bar(range(len(sn)), [SPEC[k]["tok_per_call"] for k in sn], color="C2")
ax[2].set_xticks(range(len(sn))); ax[2].set_xticklabels(sn, fontsize=7, rotation=12); ax[2].set_ylabel("tokens per main forward")
ax[2].set_title("speculative decoding (greedy, identical output)")
for a in ax:
    a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(FIG, dpi=120)
print(f"saved {FIG}")
print("\nPART7 EXP06 PASS: MTP shapes == DeepSeek / Qwen checkpoints, the shift, joint MTP pretraining, speculative decoding "
      "identical to greedy, speculative sampling, MoE verification cost, final designs")
