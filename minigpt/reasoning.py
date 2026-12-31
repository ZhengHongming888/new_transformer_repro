"""Part 6: the verifiable 3-digit-addition task of Phase 05, as a module (used by Phase 06 and later).

Source: docs/english/part6_phase05_reasoning.md. Same prompts, reply formats, verifier, step checker and problem
splits as experiments/part6_phase5_reasoning/part6_exp05_reasoning.py (seed 0, same draw order), so models and
numbers carry over between the two experiments.
"""

import random
import re

import torch

from .sft import generate_labels

ANS = re.compile(r"答案：(\d+)")


class AdditionTask:
    def __init__(self, tok):
        self.tok = tok
        self.eos = tok.eos_token_id
        self.sep = [i for i in range(len(tok)) if "；" in tok.decode([i])]       # step separators
        rng = random.Random(0)
        seen = set()

        def problems(n, lo=100, hi=999):
            out = []
            while len(out) < n:
                a, b = rng.randint(lo, hi), rng.randint(lo, hi)
                if (a, b) not in seen:
                    seen.add((a, b)); out.append((a, b))
            return out

        self.test3 = problems(300)
        self.test4 = problems(200, 1000, 9999)
        self.train = problems(40000)
        self.rl = problems(5000)

    # ------------------------------------------------------------ text
    @staticmethod
    def cot_text(a, b):
        da, db = str(a)[::-1], str(b)[::-1]
        n = max(len(da), len(db)); c = 0; steps = []
        for i in range(n):
            x = int(da[i]) if i < len(da) else 0
            y = int(db[i]) if i < len(db) else 0
            s = x + y + c
            steps.append(f"{x}+{y}+{c}={s}，写{s % 10}进{s // 10}")
            c = s // 10
        return "；".join(steps) + f"；答案：{a + b}"

    @staticmethod
    def direct_text(a, b):
        return f"答案：{a + b}"

    def prompt_ids(self, a, b):
        return self.tok(self.tok.apply_chat_template([{"role": "user", "content": f"计算：{a}+{b}=？"}], tokenize=False,
                                                     add_generation_prompt=True)).input_ids

    @staticmethod
    def answer_of(text):
        m = ANS.findall(text)
        return int(m[-1]) if m else None

    def verify(self, a, b, text):
        """Strict outcome verifier: the last '答案：' equals the sum."""
        return 1.0 if self.answer_of(text) == a + b else 0.0

    def check_steps(self, a, b, text):
        """Rule-based process reward: 1 / 0 for every step, the last 'step' is the answer."""
        ref = self.cot_text(a, b).split("；")
        return [1.0 if k < len(ref) and p.strip() == ref[k] else 0.0 for k, p in enumerate(text.split("；"))]

    def token_step_index(self, resp_ids):
        """k(t): number of step separators before token t."""
        out, k = [], 0
        for t in resp_ids:
            out.append(k)
            if t in self.sep:
                k += 1
        return out

    # ------------------------------------------------------------ SFT data
    def encode(self, pairs, fmt):
        tok = self.tok
        header_ids = tok(tok.bos_token + "assistant\n", add_special_tokens=False).input_ids
        eos_ids = tok(tok.eos_token, add_special_tokens=False).input_ids
        rows, L = [], 0
        for a, b in pairs:
            reply = self.cot_text(a, b) if fmt == "cot" else self.direct_text(a, b)
            ids = tok(tok.apply_chat_template([{"role": "user", "content": f"计算：{a}+{b}=？"},
                                               {"role": "assistant", "content": reply}], tokenize=False)).input_ids
            rows.append(ids); L = max(L, len(ids))
        xs, ys = [], []
        for ids in rows:
            lab = generate_labels(ids, header_ids, eos_ids)
            xs.append(ids + [0] * (L - len(ids))); ys.append(lab + [-100] * (L - len(ids)))
        return torch.tensor(xs), torch.tensor(ys)

    # ------------------------------------------------------------ evaluation
    @torch.no_grad()
    def greedy(self, model, p, n=80):
        lg, past = model(torch.tensor([p]), use_cache=True); out = []
        for _ in range(n):
            nt = lg[:, -1].argmax(-1, keepdim=True)
            if nt.item() == self.eos:
                break
            out.append(nt.item()); lg, past = model(nt, past_key_values=past, use_cache=True)
        return out

    @torch.no_grad()
    def evaluate(self, model, pairs, n=None):
        was = model.training
        model.eval(); ok = steps_ok = steps_n = faithful_bad = toks = 0
        pairs = pairs[:n] if n else pairs
        for a, b in pairs:
            out = self.greedy(model, self.prompt_ids(a, b), 80 if len(str(a)) <= 3 else 100)
            t = self.tok.decode(out); toks += len(out)
            good = self.answer_of(t) == a + b; ok += good
            if "；" in t:
                st = self.check_steps(a, b, t)[:-1]
                steps_ok += sum(st); steps_n += len(st)
                faithful_bad += good and len(st) > 0 and min(st) == 0
        if was:
            model.train()
        return dict(acc=ok / len(pairs), step_acc=steps_ok / max(steps_n, 1), unfaithful=faithful_bad / len(pairs),
                    tokens=toks / len(pairs))
