"""Part 5 Phase 1 / Experiment 01: project architecture and experiment setup.

Source: docs/english/part5_phase01_project_setup.md (Chinese: docs/chinese/part5_phase01_project_setup.md).
Needs: data from scripts/prepare_part2_data.sh, outputs/minigpt_pretrained.pth (part2_exp03),
       outputs/minigpt_sft.pth and outputs/sft_{train19k,val1k}.jsonl (part3_exp02).

    sec 1   one factory for every model of the project: dense, LoRA, MoE, LoRA + MoE, student
    sec 2   the unified config and the tensor shapes at B = 8, T = 512 (measured with hooks)
    sec 3   checkpoint compatibility: LoRA keeps W's shape but renames the keys; dense -> MoE cannot load;
            strict=False silently leaves random experts; upcycling copies the dense FFN into every expert
    sec 4   the lesson's project layout mapped to this repository
    sec 5   cost of each component on CPU (QKV, attention, FFN, router, experts, LoRA branch, KD softmax + KL)
    sec 6   the three exercises
"""

import os
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from minigpt import ModernGPT  # noqa: E402
from minigpt.config import BASE, CKPT, STUDENT, MiniGPTConfig, build_model, count_parameters, load_checkpoint  # noqa: E402
from minigpt.lora import ATTN, FFN, LoRALinear, apply_lora, merge_lora  # noqa: E402
from minigpt.moe import MoEFFN, upcycle_dense_to_moe  # noqa: E402
from minigpt.sft_runner import load_sft_tensors, pre_val, pretrain_val_docs, sft_val  # noqa: E402

torch.set_num_threads(16)
os.chdir(ROOT)
for p in (CKPT["pretrained"], CKPT["sft"]):
    assert os.path.exists(p), f"missing {p}"


def header(s):
    print("\n" + "=" * 64 + f"\n{s}\n" + "=" * 64, flush=True)


tok = AutoTokenizer.from_pretrained("data/minimind")
D = load_sft_tensors(tok)
VX, VY = D["val"][0][:200], D["val"][1][:200]
docs = pretrain_val_docs(tok, 200)
print(f"SFT tensors: train {list(D['train'][0].shape)}, val {list(D['val'][0].shape)} (cached in outputs/part5_sft_512.pt)")

# ============================================================
header("sec 1: one factory for every model")
zoo = {"dense": build_model(), "dense + LoRA q,k,v,o r8": build_model(lora_targets=ATTN),
       "MoE 8 x d_ff 512 top-2": build_model(ffn="moe", d_ff_expert=512),
       "MoE + LoRA in every expert r8": build_model(ffn="moe", d_ff_expert=512, lora_targets=FFN),
       "student d_model 128": build_model(STUDENT)}
print(f"{'model':32s} {'total':>11s} {'trainable':>11s} {'frozen':>11s}")
for k, m in zoo.items():
    c = count_parameters(m)
    print(f"{k:32s} {c['total']:>11,} {c['trainable']:>11,} {c['frozen']:>11,}")
mm = zoo["MoE + LoRA in every expert r8"]
n_lora_exp = sum(1 for m in mm.modules() if isinstance(m, LoRALinear))
print(f"LoRA + MoE: {n_lora_exp} LoRALinear modules = 4 layers x 8 experts x 3 projections; the routers stay frozen too")
assert n_lora_exp == 4 * 8 * 3

# ============================================================
header("sec 2: the config and the tensor shapes at B = 8, T = 512")
print("config:", BASE, f"head_dim = {BASE.d_model} / {BASE.n_heads} = {BASE.head_dim}")
print("the lesson's MiniGPTConfig uses MHA and dropout 0.1; this repo's ModernGPT uses GQA (n_kv_heads 2) and no dropout")
m = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]).eval()
shapes = {}


def hook(name):
    def f(mod, inp, out):
        shapes.setdefault(name, tuple((out[0] if isinstance(out, tuple) else out).shape))
    return f


a0 = m.blocks[0].attention
hs = [m.token_embedding.register_forward_hook(hook("embedding")), a0.q_proj.register_forward_hook(hook("q_proj out")),
      a0.k_proj.register_forward_hook(hook("k_proj out")), m.blocks[0].mlp.gate_proj.register_forward_hook(hook("FFN hidden")),
      m.lm_head.register_forward_hook(hook("logits"))]
x = D["train"][0][:8]
with torch.no_grad():
    m(x)
for h in hs:
    h.remove()
B, T = x.shape
H, Hk, hd = BASE.n_heads, BASE.n_kv_heads, BASE.head_dim
rows = [("input ids", (B, T)), ("embedding", shapes["embedding"]),
        ("Q (heads)", (B, H, T, hd)), ("K / V (GQA heads)", (B, Hk, T, hd)), ("attention scores", (B, H, T, T)),
        ("FFN hidden", shapes["FFN hidden"]), ("logits", shapes["logits"])]
assert shapes["q_proj out"] == (B, T, H * hd) and shapes["k_proj out"] == (B, T, Hk * hd)
for k, s in rows:
    print(f"  {k:20s} {list(s)}")
print(f"  (with the lesson's MHA K / V would be {[B, H, T, hd]}; GQA stores 4x less)")
print(f"  attention scores of one layer in fp32: {B * H * T * T * 4 / 2 ** 20:.0f} MiB; logits {B * T * 6400 * 4 / 2 ** 20:.0f} MiB")

# ============================================================
header("sec 3: checkpoint compatibility")
sd = torch.load(CKPT["pretrained"], map_location="cpu", weights_only=True)
base_pre = pre_val(m, docs)
print(f"pretrained checkpoint: {len(sd)} tensors, pretraining val loss {base_pre:.3f}")

# LoRA: shapes compatible, names not
lora_m = build_model(lora_targets=ATTN)
r = lora_m.load_state_dict(sd, strict=False)
print(f"LoRA model built first, then load_state_dict(strict=False): {len(r.missing_keys)} missing "
      f"(e.g. {r.missing_keys[0]}), {len(r.unexpected_keys)} unexpected (e.g. {r.unexpected_keys[0]})")
print(f"   -> the base weights are NOT loaded; pretraining val loss {pre_val(lora_m.eval(), docs):.3f} instead of {base_pre:.3f}")
remap = {}
for k, v in sd.items():
    parts = k.split(".")
    remap[".".join(parts[:-1] + ["base", parts[-1]]) if parts[-2] in ATTN else k] = v
r2 = lora_m.load_state_dict(remap, strict=False)
print(f"with keys remapped to *.base.weight: missing {len(r2.missing_keys)} (all lora_A / lora_B: "
      f"{all('lora_' in k for k in r2.missing_keys)}), unexpected {len(r2.unexpected_keys)}; val loss {pre_val(lora_m, docs):.3f}")
la = apply_lora(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]), ATTN).eval()
print(f"simplest: load the dense checkpoint, THEN wrap (apply_lora): val loss {pre_val(la, docs):.3f}; "
      f"W_Q shape {list(la.blocks[0].attention.q_proj.base.weight.shape)} unchanged, adds A {list(la.blocks[0].attention.q_proj.lora_A.shape)} "
      f"and B {list(la.blocks[0].attention.q_proj.lora_B.shape)}")
assert abs(pre_val(la, docs) - base_pre) < 1e-6
plain = ModernGPT(**BASE.model_kwargs())
plain.load_state_dict(merge_lora(la).state_dict(), strict=True)
print("after merge_lora the state_dict loads into the plain model with strict=True")

# MoE: layout changes
moe = build_model(ffn="moe", d_ff_expert=BASE.d_ff)
try:
    moe.load_state_dict(sd)
    raise SystemExit("expected a failure")
except RuntimeError as e:
    msg = str(e)
    print(f"dense checkpoint into the MoE model (strict): fails, {msg.count('Missing key')} section(s) of missing keys "
          f"e.g. 'blocks.0.mlp.gate.weight', 'blocks.0.mlp.experts.0.gate_proj.weight'; unexpected 'blocks.0.mlp.gate_proj.weight'")
r3 = moe.load_state_dict(sd, strict=False)
silent = pre_val(moe.eval(), docs)
print(f"strict=False: {len(r3.missing_keys)} missing (router + experts stay at their default init), "
      f"{len(r3.unexpected_keys)} unexpected (the dense FFN is dropped); pretraining val loss {silent:.3f} vs {base_pre:.3f}")
assert silent > base_pre + 1.0
for top_k in (2, 1):
    up = upcycle_dense_to_moe(load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["pretrained"]),
                              build_model(ffn="moe", d_ff_expert=BASE.d_ff, top_k=top_k)).eval()
    with torch.no_grad():
        diff = (up(x[:2]) - m(x[:2])).abs().max().item()
    print(f"upcycling (dense FFN copied into all 8 experts, top-{top_k}): logits vs dense max diff {diff:.1e}, "
          f"pretraining val {pre_val(up, docs):.3f}")
    assert diff < 1e-3
upn = upcycle_dense_to_moe(m, build_model(ffn="moe", d_ff_expert=BASE.d_ff), noise=0.01).eval()
print(f"upcycling with 1% weight noise (to break the symmetry): pretraining val {pre_val(upn, docs):.3f}")
sft_d = load_checkpoint(ModernGPT(**BASE.model_kwargs()), CKPT["sft"]).eval()
print(f"for reference: the Part 3 SFT model, SFT val {sft_val(sft_d, VX, VY):.3f}; the base model {sft_val(m, VX, VY):.3f}")

# ============================================================
header("sec 4: the lesson's layout in this repository")
LAYOUT = [("config.py", "minigpt/config.py"), ("model.py", "minigpt/modern_gpt.py"), ("tokenizer.py", "data/minimind (MiniMind tokenizer)"),
          ("dataset/pretrain_dataset.py", "minigpt/dataset.py"), ("dataset/sft_dataset.py", "minigpt/sft.py"),
          ("modules/attention.py, feedforward.py", "minigpt/modern_gpt.py"), ("modules/lora.py", "minigpt/lora.py"),
          ("modules/moe.py", "minigpt/moe.py"), ("trainers/*.py", "minigpt/train_utils.py, minigpt/sft_runner.py, experiments/"),
          ("checkpoints/", "outputs/ (git-ignored)"), ("evaluation/perplexity.py, benchmark.py", "experiments/part5_phase5_evaluation/")]
for a, b in LAYOUT:
    path = b.split(" ")[0].rstrip(",")
    ok = os.path.exists(path) or path.startswith("experiments/part5_phase5")
    print(f"  {a:42s} -> {b}{'' if ok else '  (missing!)'}")
    assert ok

# ============================================================
header("sec 5: cost of each component on CPU ([8, 512], fp32, one layer, 16 threads)")


def bench(f, n=10):
    with torch.no_grad():
        f(); t = time.perf_counter()
        for _ in range(n):
            f()
    return (time.perf_counter() - t) / n * 1000


h = torch.randn(8, 512, 256)
att = m.blocks[0].attention
q = torch.randn(8, 8, 512, 32); k = torch.randn(8, 8, 512, 32)
mlp = m.blocks[0].mlp
moe_l = MoEFFN(256, 512, 8, 2, aux_coef=0).eval()
lo = LoRALinear(torch.nn.Linear(256, 256, bias=False))
lg_s, lg_t = torch.randn(4096, 6400), torch.randn(4096, 6400)
pos = torch.arange(512)
costs = [("QKV projections (GEMM)", lambda: (att.q_proj(h), att.k_proj(h), att.v_proj(h)), 2 * 4096 * 256 * (256 + 64 + 64)),
         ("attention core QK^T, softmax, PV", lambda: torch.softmax(q @ k.transpose(-1, -2), -1) @ k, 2 * 2 * 8 * 8 * 512 * 512 * 32),
         ("whole attention module", lambda: att(h, pos), None),
         ("dense SwiGLU FFN d_ff 1024", lambda: mlp(h), 2 * 4096 * 3 * 256 * 1024),
         ("MoE router GEMM + softmax + top-2", lambda: torch.topk(torch.softmax(moe_l.gate(h.view(-1, 256)), -1), 2, -1), 2 * 4096 * 256 * 8),
         ("MoE FFN 8 x d_ff 512, top-2", lambda: moe_l(h), 2 * 4096 * 2 * 3 * 256 * 512),
         ("q_proj with LoRA r8 (unmerged)", lambda: lo(h), 2 * 4096 * (256 * 256 + 2 * 256 * 8)),
         ("plain q_proj", lambda: lo.base(h), 2 * 4096 * 256 * 256),
         ("KD: softmax + log_softmax + KL over 6400", lambda: F.kl_div(F.log_softmax(lg_s, -1), F.softmax(lg_t, -1), reduction="sum"), None)]
print(f"{'component':42s} {'ms':>7s} {'GFLOP':>7s} {'GFLOP/s':>8s}")
for name, f, fl in costs:
    ms = bench(f)
    print(f"{name:42s} {ms:7.2f} " + (f"{fl / 1e9:7.3f} {fl / 1e9 / (ms / 1000):8.1f}" if fl else f"{'':7s} {'':8s}"))

# ============================================================
header("sec 6: exercises")
print("Q1 B: LoRA freezes the base model and trains only the low-rank adapter (sec 3: W_Q keeps its shape)")
print("Q2 C: dense -> MoE changes the parameter layout and count (sec 3: strict load fails, strict=False leaves random experts)")
print("Q3 A: LoRA and MoE combine (sec 1: 96 LoRALinear modules inside the experts)")
print("\nPART5 EXP01 PASS: model factory, config shapes, checkpoint compatibility, upcycling, layout, component costs")
