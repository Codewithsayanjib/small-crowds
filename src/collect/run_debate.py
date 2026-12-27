"""One-round debate.

Round 0 = the existing greedy CoT answers (data/raw/cot). In round 1 each debater sees the question, its own
round-0 response and the round-0 responses of the other debaters, then answers again with the same CoT
instruction (greedy). The debate answer is the plurality of round-1 answers (analysis step).
Debaters: the strongest agent of each family (by calib CoT accuracy), fixed below.

Output (append-only): data/raw/debate/<agent_id>/part_<block>.parquet + data/raw/debate/blocks/
Resumable: skips item_ids already present.
Usage: python -m src.collect.run_debate
"""
import argparse
import gc
import glob
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.collect.run import BLOCK, DATASET_ORDER, ROOT, idle_baseline, log, therm, therm_warning
from src.common.prompts import COT_GSM8K, COT_MCQ, question_block

DEBATERS = ["qwen3-8b", "gemma3-4b", "smollm3-3b", "llama3.2-3b", "phi4-mini"]
MAX_PEER_CHARS = 700


def round0():
    parts = []
    for a in DEBATERS:
        for p in glob.glob(str(ROOT / f"data/raw/cot/{a}/part_*.parquet")):
            if "/._" not in p:
                parts.append(pd.read_parquet(p, columns=["agent_id", "item_id", "raw_text"]))
    r = pd.concat(parts).drop_duplicates(["agent_id", "item_id"])
    return r.pivot(index="item_id", columns="agent_id", values="raw_text")


def prompt(it, me, r0):
    instr = COT_GSM8K if it["task_type"] == "gsm8k" else COT_MCQ
    def clip(t):  # keep the start and the final answer
        t = (t or "").strip()
        return t if len(t) <= MAX_PEER_CHARS else t[:MAX_PEER_CHARS - 200] + " [...] " + t[-200:]
    others = [a for a in DEBATERS if a != me]
    peers = "\n\n".join(f"Agent {i + 1}: {clip(r0[a])}" for i, a in enumerate(others))
    return (f"{question_block(it)}\n\nYour earlier answer:\n{clip(r0[me])}\n\n"
            f"Other agents answered:\n{peers}\n\n"
            f"Consider their reasoning and your own, then give your updated answer. {instr}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--items", default=str(ROOT / "data/processed/items.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/raw/debate"))
    ap.add_argument("--agents", nargs="+", default=DEBATERS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--idle-s", type=int, default=300)
    a = ap.parse_args()

    import mlx.core as mx

    from src.common.agents import Agent, parse_final

    cfg = yaml.safe_load(open(a.config))
    max_tok = cfg.get("decoding", {}).get("cot_max_tokens", 320)
    specs = {s["agent_id"]: s for s in cfg["agents"]}
    items = pd.read_parquet(a.items)
    items = items[items.item_id.isin(set(cfg["item_ids"])) & items.cot_subset]
    R0 = round0()
    out = Path(a.out)
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    log(f"debate: agents={a.agents} items={len(items)} max_tok={max_tok}")
    if a.idle_s > 0:
        idle_baseline(out, a.idle_s)
    for aid in a.agents:
        d = out / aid
        done = set()
        if d.exists():
            for p in d.glob("part_*.parquet"):
                if not p.name.startswith("._"):
                    done.update(pd.read_parquet(p, columns=["item_id"]).item_id)
        agent = Agent(specs[aid])
        log(f"{aid} loaded; {len(done)} done")
        for ds in DATASET_ORDER:
            sub = items[(items.dataset == ds) & ~items.item_id.isin(done)]
            if a.limit:
                sub = sub.head(a.limit)
            for i in range(0, len(sub), BLOCK):
                chunk = sub.iloc[i:i + BLOCK]
                th = therm()
                flag = therm_warning(th)
                if flag:
                    log(f"thermal warning -> pausing 5 min: {th!r}")
                    time.sleep(300)
                bid = f"{aid}__debate__{ds}__{uuid.uuid4().hex[:10]}"
                rows, tb0 = [], time.time()
                for _, it in chunk.iterrows():
                    g = agent.gen(prompt(it, aid, R0.loc[it["item_id"]]), max_tok)
                    pred, ok = parse_final(g["text"], it["task_type"], int(it["n_options"]) or 10)
                    if it["task_type"] == "gsm8k":
                        good = pred is not None and not np.isnan(pred) and abs(pred - it["gold_number"]) < 1e-6
                        pred = None if pred is None or np.isnan(pred) else repr(pred)
                    else:
                        good = pred == it["gold_letter"]
                    rows.append(dict(agent_id=aid, item_id=it["item_id"], dataset=ds, round=1, raw_text=g["text"],
                                     pred=pred, correct=bool(good), parse_ok=ok, truncated=g["truncated"],
                                     prompt_tokens=g["prompt_tokens"], gen_tokens=g["gen_tokens"],
                                     latency_s=g["latency_s"], t_start=g["t_start"], t_end=g["t_end"], block_id=bid))
                tb1 = time.time()
                df = pd.DataFrame(rows)
                d.mkdir(parents=True, exist_ok=True)
                df.to_parquet(d / f"part_{bid}.parquet", index=False)
                pd.DataFrame([dict(block_id=bid, agent_id=aid, call="debate", dataset=ds, n_items=len(df),
                                   t_start=tb0, t_end=tb1, sum_prompt_tokens=int(df.prompt_tokens.sum()),
                                   sum_gen_tokens=int(df.gen_tokens.sum()), therm=th, thermal_flag=flag)]
                             ).to_parquet(out / "blocks" / f"part_{bid}.parquet", index=False)
                log(f"{aid} debate {ds}: block of {len(df)} in {tb1 - tb0:.1f}s")
        agent.close()
        del agent
        gc.collect()
        mx.clear_cache()
        time.sleep(60)
    log("ALL DONE")


if __name__ == "__main__":
    main()
