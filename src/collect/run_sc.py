"""Self-consistency collection.

For each agent and each CoT-subset item (calib + test), draw --n-samples extra CoT chains with
temperature sampling (temp/top_p below). Combined with the existing greedy CoT answer, this gives
self-consistency votes of size 1..n+1. Seeds are deterministic per (agent, item, sample).
Prompts, items and max tokens are identical to the main CoT call.

Output (append-only): data/raw/sc/<agent_id>/part_<block>.parquet, one row per (agent, item, sample)
plus data/raw/sc/blocks/ block records (for energy attribution, same format as run.py).
Resumable: skips (item_id, sample) keys already present.

Usage:
  python -m src.collect.run_sc --agents qwen3-8b qwen3-4b --n-samples 4
"""
import argparse
import gc
import hashlib
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.collect.run import BLOCK, DATASET_ORDER, ROOT, idle_baseline, log, therm, therm_warning
from src.common.prompts import user_turn

TEMP, TOP_P = 0.7, 0.95


def seed_for(aid, item_id, s):
    return int(hashlib.sha256(f"20261124|{aid}|{item_id}|{s}".encode()).hexdigest()[:8], 16)


def done(out, aid):
    d = out / aid
    if not d.exists():
        return set()
    k = set()
    for p in d.glob("part_*.parquet"):
        if not p.name.startswith("._"):
            x = pd.read_parquet(p, columns=["item_id", "sample"])
            k.update(zip(x.item_id, x["sample"]))
    return k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--items", default=str(ROOT / "data/processed/items.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/raw/sc"))
    ap.add_argument("--agents", nargs="+", default=["qwen3-8b", "qwen3-4b"])
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="debug: items per dataset")
    ap.add_argument("--idle-s", type=int, default=300)
    a = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    from src.common.agents import Agent, parse_final

    cfg = yaml.safe_load(open(a.config))
    max_tok = cfg.get("decoding", {}).get("cot_max_tokens", 320)
    specs = {s["agent_id"]: s for s in cfg["agents"]}
    items = pd.read_parquet(a.items)
    items = items[items.item_id.isin(set(cfg["item_ids"])) & items.cot_subset]
    out = Path(a.out)
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    sampler = make_sampler(temp=TEMP, top_p=TOP_P)
    log(f"SC: agents={a.agents} n={a.n_samples} items={len(items)} temp={TEMP} top_p={TOP_P} max_tok={max_tok}")
    if a.idle_s > 0:
        idle_baseline(out, a.idle_s)

    for aid in a.agents:
        dk = done(out, aid)
        agent = Agent(specs[aid])
        log(f"{aid} loaded; {len(dk)} rows already done")
        for ds in DATASET_ORDER:
            sub = items[items.dataset == ds]
            if a.limit:
                sub = sub.head(a.limit)
            jobs = [(it, s) for _, it in sub.iterrows() for s in range(1, a.n_samples + 1)
                    if (it["item_id"], s) not in dk]
            for i in range(0, len(jobs), BLOCK):
                chunk = jobs[i:i + BLOCK]
                th = therm()
                flag = therm_warning(th)
                if flag:
                    log(f"thermal warning -> pausing 5 min: {th!r}")
                    time.sleep(300)
                bid = f"{aid}__sc__{ds}__{uuid.uuid4().hex[:10]}"
                rows, tb0 = [], time.time()
                for it, s in chunk:
                    ids = agent.encode(agent.chat(user_turn(it, "cot")))
                    mx.random.seed(seed_for(aid, it["item_id"], s))
                    t0 = time.time()
                    txt = generate(agent.model, agent.tok, prompt=ids, max_tokens=max_tok, sampler=sampler,
                                   verbose=False)
                    t1 = time.time()
                    ng = len(agent.encode(txt))
                    pred, ok = parse_final(txt, it["task_type"], int(it["n_options"]) or 10)
                    if it["task_type"] == "gsm8k":
                        good = pred is not None and not np.isnan(pred) and abs(pred - it["gold_number"]) < 1e-6
                        pred = None if pred is None or np.isnan(pred) else repr(pred)
                    else:
                        good = pred == it["gold_letter"]
                    rows.append(dict(agent_id=aid, item_id=it["item_id"], dataset=ds, sample=s, temp=TEMP,
                                     top_p=TOP_P, raw_text=txt, pred=pred, correct=bool(good), parse_ok=ok,
                                     truncated=ng >= max_tok, prompt_tokens=len(ids), gen_tokens=ng,
                                     latency_s=t1 - t0, t_start=t0, t_end=t1, block_id=bid))
                tb1 = time.time()
                df = pd.DataFrame(rows)
                (out / aid).mkdir(parents=True, exist_ok=True)
                df.to_parquet(out / aid / f"part_{bid}.parquet", index=False)
                pd.DataFrame([dict(block_id=bid, agent_id=aid, call="sc", dataset=ds, n_items=len(df),
                                   t_start=tb0, t_end=tb1, sum_prompt_tokens=int(df.prompt_tokens.sum()),
                                   sum_gen_tokens=int(df.gen_tokens.sum()), therm=th, thermal_flag=flag)]
                             ).to_parquet(out / "blocks" / f"part_{bid}.parquet", index=False)
                log(f"{aid} sc {ds}: block of {len(df)} in {tb1 - tb0:.1f}s")
        agent.close()
        del agent
        gc.collect()
        mx.clear_cache()
        time.sleep(60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
