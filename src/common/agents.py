"""Agent wrapper: load an MLX model once, build chat prompts, score letters, generate greedily."""
import gc
import math
import os
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

import mlx.core as mx  # noqa: E402
import yaml  # noqa: E402
from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

from src.common.prompts import DIRECT_PREFILL, LETTERS, user_turn  # noqa: E402

GREEDY = make_sampler(temp=0.0)


def agent_specs(path=ROOT / "config/models.yaml"):
    return {a["agent_id"]: a for a in yaml.safe_load(open(path))["agents"]}


class Agent:
    def __init__(self, spec):
        self.spec = spec
        self.agent_id = spec["agent_id"]
        t = time.time()
        self.model, self.tok = load(spec["repo"], revision=spec["revision"])
        self.load_s = time.time() - t
        self.no_think = spec["family"] in ("qwen", "smollm")  # hybrid-reasoning templates: thinking off
        if spec["family"] == "gemma":
            self.tok.add_eos_token("<end_of_turn>")  # gemma-3-1b config stops only at <eos>
        self._letter_ids = {}
        self.letter_fallback = False
        for L in LETTERS:
            ids = []
            for s in (L, " " + L):
                enc = self.tok.encode(s, add_special_tokens=False)
                if len(enc) != 1:
                    self.letter_fallback = True  # use first sub-token
                ids.append(enc[0])
            self._letter_ids[L] = sorted(set(ids))

    # ---- prompts
    def chat(self, user: str, prefill: str = "") -> str:
        msgs = [{"role": "user", "content": user}]
        kw = {"enable_thinking": False} if self.no_think else {}
        s = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        return s + prefill

    def encode(self, text: str):
        return self.tok.encode(text, add_special_tokens=False)  # templates already carry BOS

    # ---- calls
    def direct(self, item):
        prompt = self.chat(user_turn(item, "direct"), DIRECT_PREFILL)
        ids = self.encode(prompt)
        t0 = time.time()
        logits = self.model(mx.array([ids]))[0, -1].astype(mx.float32)
        lp = logits - mx.logsumexp(logits)
        n = int(item["n_options"])
        scores = []
        for L in LETTERS[:n]:
            scores.append(mx.logsumexp(lp[mx.array(self._letter_ids[L])]).item())
        t1 = time.time()
        m = max(scores)
        ex = [math.exp(s - m) for s in scores]
        z = sum(ex)
        probs = [e / z for e in ex]
        k = max(range(n), key=lambda i: probs[i])
        return dict(pred_letter=LETTERS[k], option_probs=probs, implicit_conf=probs[k],
                    prompt_tokens=len(ids), latency_s=t1 - t0, t_start=t0, t_end=t1)

    def gen(self, user: str, max_tokens: int, prefill: str = ""):
        prompt = self.chat(user, prefill)
        ids = self.encode(prompt)
        t0 = time.time()
        out = generate(self.model, self.tok, prompt=ids, max_tokens=max_tokens, sampler=GREEDY, verbose=False)
        t1 = time.time()
        n_gen = len(self.encode(out))
        return dict(text=out, prompt_tokens=len(ids), gen_tokens=n_gen, latency_s=t1 - t0,
                    t_start=t0, t_end=t1, truncated=n_gen >= max_tokens)

    def close(self):
        del self.model, self.tok
        gc.collect()
        mx.clear_cache()


# ---- parsers
def parse_bid(text: str):
    m = re.search(r"\d{1,3}", text)
    if not m or int(m.group()) > 100:
        return float("nan"), False
    return float(m.group()), True


_FINAL = re.compile(r"final answer", re.I)
_BOXED = re.compile(r"\\boxed\{([^{}]*)\}")


def _final_segment(text: str):
    """Text right after the last 'Final answer', with markdown/LaTeX wrappers removed; else last \\boxed{}."""
    ms = list(_FINAL.finditer(text))
    if ms:
        seg = text[ms[-1].end():ms[-1].end() + 60]
    else:
        bx = _BOXED.findall(text)
        if not bx:
            return None
        seg = bx[-1]
    seg = re.sub(r"\\(boxed|text|textbf|mathrm)\{", " ", seg)
    return re.sub(r"[*$<>{}()\[\]:\\]", " ", seg)


def parse_final(text: str, task_type: str, n_options: int = 10):
    """Return (pred, parse_ok). MCQ -> letter, GSM8K -> float.
    parse_ok=True iff an explicit final-answer marker ('Final answer', or \\boxed{}) yields a value;
    otherwise fall back to the last letter/number in the text."""
    seg = _final_segment(text)
    if task_type == "gsm8k":
        if seg is not None:
            m = re.search(r"-?\d[\d,]*\.?\d*", seg)
            if m:
                return float(m.group().replace(",", "").rstrip(".")), True
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        return (float(nums[-1].replace(",", "").rstrip(".")) if nums else float("nan")), False
    valid = LETTERS[:n_options]
    if seg is not None:
        m = re.search(rf"(?<![A-Za-z0-9_])([{valid}])(?![A-Za-z0-9_])", seg)
        if m:
            return m.group(1), True
    lets = re.findall(rf"\b([{valid}])\b", text)
    return (lets[-1] if lets else None), False
