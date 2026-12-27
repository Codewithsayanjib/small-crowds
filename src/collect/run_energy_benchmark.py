"""Same-session energy measurement for all advising conditions.

Why: power draw differed between collection days (GPU speed cap), so energies of the
conditions collected on different days are not comparable. Here every call type needed to cost each
condition is measured on the same items in one sitting, interleaved.

Items: 45 test items (15 per dataset, fixed seed), split into 3 rounds of 15. In each round every model is
loaded once (one in memory at a time; order rotated by round); within qwen3-8b the call types are rotated
per item. Peer texts come from the existing raw logs, so prompts equal the original ones.
Output (append-only): data/raw/energy_sbs/<agent_id>/part_<block>.parquet + idle_*.parquet. No accuracy is
taken from this run. Resumable: skips (agent_id, call, item_id) already present.
Usage: python -m src.collect.run_energy_benchmark
"""
import argparse
import gc
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.collect.run import DATASET_ORDER, ROOT, idle_baseline, log, therm
from src.collect.run_advise import PEERS
from src.collect.run_advise import prompt as advise_prompt
from src.collect.run_advise import texts
from src.collect.run_advising_4b import CONDITIONS, build_prompt, check_power_fresh
from src.collect.run_debate import prompt as debate_prompt
from src.collect.run_debate import round0
from src.collect.run_sc import TEMP, TOP_P, seed_for
from src.common.prompts import user_turn

SEED, PER_DS, ROUNDS = 20261124, 15, 3
J4 = "qwen3-4b-8bit"
CALLS = {"qwen3-8b": ["cot", "sc", "adv_self", "adv_samefam", "adv_cross2", "adv_cross4"],
         J4: ["cot", "adv_judge4b"], "qwen3-4b": ["cot"], "llama3.2-3b": ["cot"], "gemma3-4b": ["cot"],
         "smollm3-3b": ["cot"], "phi4-mini": ["cot"]}


def pick(items):
    rng = np.random.default_rng(SEED)
    out = []
    for ds in DATASET_ORDER:
        ids = np.sort(items[(items.dataset == ds) & (items.split == "test")].item_id.to_numpy())
        if len(ids):
            ch = rng.choice(ids, PER_DS, replace=False)
            out += [(i, k % ROUNDS) for k, i in enumerate(ch)]
    r = pd.DataFrame(out, columns=["item_id", "round"])
    return r.merge(items, on="item_id").sample(frac=1, random_state=SEED).reset_index(drop=True)


def make_prompt(call, it, R, R0):
    if call in ("cot", "sc"):
        return user_turn(it, "cot")
    if call == "adv_cross4":
        return debate_prompt(it, "qwen3-8b", R0.loc[it["item_id"]])
    if call == "adv_judge4b":
        return build_prompt(it, R.loc[it["item_id"], J4],
                            [R0.loc[it["item_id"], a] for a in CONDITIONS["judge_4b8bit"]["advisers"]])
    return advise_prompt(it, {"adv_self": "self", "adv_samefam": "samefam", "adv_cross2": "cross"}[call],
                         R.loc[it["item_id"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "data/raw/energy_sbs"))
    ap.add_argument("--limit", type=int, default=None, help="debug: items per round")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--idle-s", type=int, default=300)
    ap.add_argument("--warmup-s", type=int, default=600, help="unrecorded generation to reach steady heat")
    ap.add_argument("--dry", action="store_true", help="build all prompts, load no model")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "config/experiment.yaml"))
    max_tok = cfg.get("decoding", {}).get("cot_max_tokens", 320)
    specs = {s["agent_id"]: s for s in cfg["agents"]}
    items = pd.read_parquet(ROOT / "data/processed/items.parquet")
    items = pick(items[items.item_id.isin(set(cfg["item_ids"])) & items.cot_subset])
    assert PEERS["cross"] == ["llama3.2-3b", J4] and PEERS["samefam"] == ["qwen3-4b", J4]
    R, R0 = texts(), round0()
    if a.dry:
        n = [len(make_prompt(c, it, R, R0)) for _, it in items.iterrows() for cs in CALLS.values() for c in cs]
        print(items.groupby(["round", "dataset"]).size().to_dict(), "prompts", len(n), "min/max chars", min(n), max(n))
        return

    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    from src.common.agents import Agent
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pw = ROOT / "data/power"
    check_power_fresh(pw, 90)
    done = set()
    for p in out.glob("*/part_*.parquet"):
        if not p.name.startswith("._"):
            x = pd.read_parquet(p, columns=["agent_id", "call", "item_id"])
            done |= set(zip(x.agent_id, x.call, x.item_id))
    log(f"energy side-by-side: {len(items)} items, {len(done)} calls already done")
    if a.idle_s > 0:
        idle_baseline(out, a.idle_s)
    if a.warmup_s > 0:
        log(f"warm-up {a.warmup_s}s (not recorded)")
        ag, t0, k = Agent(specs["qwen3-8b"]), time.time(), 0
        while time.time() - t0 < a.warmup_s:
            ag.gen(make_prompt("cot", items.iloc[k % len(items)], R, R0), max_tok)
            k += 1
        ag.close()
        del ag
    sampler = make_sampler(temp=TEMP, top_p=TOP_P)
    models = list(CALLS)
    for r in range(a.rounds):
        top = subprocess.run(["ps", "-Aro", "pcpu,comm"], capture_output=True, text=True).stdout.splitlines()[1:6]
        log(f"round {r}: therm={therm()!r} top cpu={[t.strip()[:70] for t in top]}")
        sub = items[items["round"] == r]
        if a.limit:
            sub = sub.head(a.limit)
        for aid in models[2 * r:] + models[:2 * r]:
            todo = [(j, it, c) for j, (_, it) in enumerate(sub.iterrows())
                    for c in np.roll(CALLS[aid], -j) if (aid, c, it["item_id"]) not in done]
            if not todo:
                continue
            check_power_fresh(pw, 90)
            ag = Agent(specs[aid])
            bid, rows = f"{aid}__sbs__r{r}__{uuid.uuid4().hex[:10]}", []
            ag.gen("Say OK.", 8)  # compile/allocate outside the measured calls
            for j, it, c in todo:
                pr = make_prompt(c, it, R, R0)
                if c == "sc":  # sample 1 of the original self-consistency run
                    ids = ag.encode(ag.chat(pr))
                    mx.random.seed(seed_for(aid, it["item_id"], 1))
                    t0 = time.time()
                    txt = generate(ag.model, ag.tok, prompt=ids, max_tokens=max_tok, sampler=sampler, verbose=False)
                    g = dict(text=txt, prompt_tokens=len(ids), gen_tokens=len(ag.encode(txt)), t_start=t0, t_end=time.time())
                else:
                    g = ag.gen(pr, max_tok)
                rows.append(dict(agent_id=aid, call=str(c), item_id=it["item_id"], dataset=it["dataset"], round=r,
                                 pos=len(rows), raw_text=g["text"], prompt_tokens=g["prompt_tokens"],
                                 gen_tokens=g["gen_tokens"], latency_s=g["t_end"] - g["t_start"],
                                 t_start=g["t_start"], t_end=g["t_end"], block_id=bid))
            (out / aid).mkdir(exist_ok=True)
            pd.DataFrame(rows).to_parquet(out / aid / f"part_{bid}.parquet", index=False)
            log(f"round {r} {aid}: {len(rows)} calls in {rows[-1]['t_end'] - rows[0]['t_start']:.0f}s")
            ag.close()
            del ag
            gc.collect()
            mx.clear_cache()
    log("ALL DONE")


if __name__ == "__main__":
    main()
