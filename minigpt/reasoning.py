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


# ---------------------------------------------------------------- Part 7 Phase 3: the DeepSeek-R1 output format
R1_FMT = re.compile(r"<think>\n(.+?)\n</think>\n\n<answer>(\d+)</answer>", re.S)
R1_ANS = re.compile(r"<answer>(\d+)</answer>")


class R1AdditionTask(AdditionTask):
    """The same problems in DeepSeek-R1's format: the prompt ends at 'assistant\\n' and the model itself writes
    '<think>\\n{digit steps}\\n</think>\\n\\n<answer>{sum}</answer>' (<think> / </think> are special tokens of the
    MiniMind tokenizer; <answer> is plain text). MiniMind's own generation prompt pre-fills an empty think block."""

    def prompt_ids(self, a, b, q="计算：{a}+{b}=？"):
        text = self.tok.apply_chat_template([{"role": "user", "content": q.format(a=a, b=b)}], tokenize=False)
        return self.tok(text + "<|im_start|>assistant\n").input_ids

    @staticmethod
    def r1_text(a, b, reasoning=None):
        steps = reasoning if reasoning is not None else AdditionTask.cot_text(a, b).rsplit("；答案", 1)[0]
        return f"<think>\n{steps}\n</think>\n\n<answer>{a + b}</answer>"

    @staticmethod
    def answer_of(text):
        m = R1_ANS.findall(text)
        return int(m[-1]) if m else None

    @staticmethod
    def format_ok(text):
        """Rule-based format reward: non-empty reasoning in <think>, then exactly one <answer> with a number, nothing else."""
        m = R1_FMT.fullmatch(text.removesuffix("<|im_end|>").strip())
        return 1.0 if m and m.group(1).strip() else 0.0

    def accuracy(self, a, b, text):
        return 1.0 if self.answer_of(text) == a + b else 0.0

    def verify(self, a, b, text):
        """The strict reward: 1 only if the answer is right AND the format is valid."""
        return self.accuracy(a, b, text) * self.format_ok(text)

    def check_steps(self, a, b, text):
        m = R1_FMT.fullmatch(text.removesuffix("<|im_end|>").strip())
        if not m:
            return []
        ref = self.cot_text(a, b).rsplit("；答案", 1)[0].split("；")
        return [1.0 if k < len(ref) and p.strip() == ref[k] else 0.0 for k, p in enumerate(m.group(1).split("；"))]

    def encode_texts(self, items):
        """items: (a, b, reply text) -> padded ids / labels; labels cover the reply and <|im_end|>."""
        tok = self.tok
        header = tok(tok.bos_token + "assistant\n", add_special_tokens=False).input_ids
        eos = tok(tok.eos_token, add_special_tokens=False).input_ids
        rows = [self.prompt_ids(a, b) + tok(t, add_special_tokens=False).input_ids + eos for a, b, t in items]
        L = max(map(len, rows))
        xs, ys = [], []
        for ids in rows:
            lab = generate_labels(ids, header, eos)
            xs.append(ids + [0] * (L - len(ids))); ys.append(lab + [-100] * (L - len(ids)))
        return torch.tensor(xs), torch.tensor(ys)

    def encode(self, pairs, fmt="r1"):
        return self.encode_texts([(a, b, self.r1_text(a, b)) for a, b in pairs])

    @torch.no_grad()
    def evaluate(self, model, pairs, n=None):
        was = model.training
        model.eval(); ok = fmt = steps_ok = steps_n = toks = 0
        pairs = pairs[:n] if n else pairs
        for a, b in pairs:
            t = self.tok.decode(self.greedy(model, self.prompt_ids(a, b), 90))
            toks += len(self.tok(t, add_special_tokens=False).input_ids)
            ok += self.verify(a, b, t); fmt += self.format_ok(t)
            st = self.check_steps(a, b, t)
            steps_ok += sum(st); steps_n += len(st)
        if was:
            model.train()
        return dict(acc=ok / len(pairs), fmt=fmt / len(pairs), step_acc=steps_ok / max(steps_n, 1), tokens=toks / len(pairs))
