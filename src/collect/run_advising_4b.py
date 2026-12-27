"""Peer advising with a 4B judge.

Tests the four critical causal ablations for Asymmetric / Disagreement-Gated Peer Advising (DG-PA)
using ONLY already-collected Round-0 CoT responses (data/raw/cot/) and SC chains (data/raw/sc/):

  1. self_advise   : judge=qwen3-8b reads its OWN 4 sampled SC chains (single-agent self-synthesis vs multi-agent)
  2. same_family   : judge=qwen3-8b reads 4 same-family peers (qwen3-4b-8bit, qwen3-4b, qwen3-1.7b, qwen3-0.6b)
  3. sparse2_cross : judge=qwen3-8b reads top-2 calib-rescue cross-family peers (llama3.2-3b, phi4-mini)
  4. judge_4b8bit  : judge=qwen3-4b-8bit reads the 4 cross-family peers (gemma3-4b, smollm3-3b, llama3.2-3b, phi4-mini)

Prompt template, clipping (700 chars keeping start+end), greedy decoding, max_tokens (320),
50-item blocks, thermal checks, and powermetrics energy attribution match src/collect/run_debate.py
identically so every comparison is apples-to-apples.

Output (append-only, never overwrites existing data):
  data/raw/advising/<condition>/part_<block_id>.parquet
  data/raw/advising/blocks/part_<block_id>.parquet
  data/raw/advising/idle_<ts>.parquet

Resumable: skips item_ids already present per condition.
Includes a power-file staleness guard (--power-guard-s, default 90s when --require-power is set).

Usage:
  python -m src.collect.run_advising_4b --conditions self_advise same_family sparse2_cross judge_4b8bit --require-power
  python -m src.collect.run_advising_4b --limit 2 --idle-s 0 --out /tmp/test_adv  # dry run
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

MAX_PEER_CHARS = 700

# All adviser lists fixed from calibration split (adviser_selection.csv) BEFORE running!
CONDITIONS = {
    "self_advise": dict(
        judge="qwen3-8b",
        source="sc",  # judge's own 4 SC chains (samples 1..4)
        advisers=["sc_1", "sc_2", "sc_3", "sc_4"],
    ),
    "same_family": dict(
        judge="qwen3-8b",
        source="cot",
        advisers=["qwen3-4b-8bit", "qwen3-4b", "qwen3-1.7b", "qwen3-0.6b"],
    ),
    "sparse2_cross": dict(
        judge="qwen3-8b",
        source="cot",
        # Top-2 non-Qwen advisers by calibration conditional rescue P(j right | 8b wrong) in adviser_selection.csv
        advisers=["llama3.2-3b", "phi4-mini"],
    ),
    "judge_4b8bit": dict(
        judge="qwen3-4b-8bit",
        source="cot",
        advisers=["gemma3-4b", "smollm3-3b", "llama3.2-3b", "phi4-mini"],
    ),
}


# Items already collected by src/collect/run_advise.py with the identical prompt, SC chains (1..4),
# judge and greedy decoding. Counted as done so they are not re-generated.
PRIOR = {"self_advise": ROOT / "data/raw/advise/self"}


def load_round0_cot(agent_ids):
    parts = []
    for a in sorted(set(agent_ids)):
        for p in glob.glob(str(ROOT / f"data/raw/cot/{a}/part_*.parquet")):
            if "/._" not in p:
                parts.append(pd.read_parquet(p, columns=["agent_id", "item_id", "raw_text"]))
    r = pd.concat(parts, ignore_index=True).drop_duplicates(["agent_id", "item_id"])
    return r.pivot(index="item_id", columns="agent_id", values="raw_text")


def load_sc_chains(agent_id):
    parts = []
    for p in glob.glob(str(ROOT / f"data/raw/sc/{agent_id}/part_*.parquet")):
        if "/._" not in p:
            parts.append(pd.read_parquet(p, columns=["item_id", "sample", "raw_text"]))
    r = pd.concat(parts, ignore_index=True).drop_duplicates(["item_id", "sample"])
    piv = r.pivot(index="item_id", columns="sample", values="raw_text")
    return piv.rename(columns={j: f"sc_{j}" for j in piv.columns})


def clip(t):
    t = (t or "").strip()
    return t if len(t) <= MAX_PEER_CHARS else t[:MAX_PEER_CHARS - 200] + " [...] " + t[-200:]


def build_prompt(it, own_text, peer_texts):
    instr = COT_GSM8K if it["task_type"] == "gsm8k" else COT_MCQ
    peers = "\n\n".join(f"Agent {i + 1}: {clip(txt)}" for i, txt in enumerate(peer_texts))
    return (f"{question_block(it)}\n\nYour earlier answer:\n{clip(own_text)}\n\n"
            f"Other agents answered:\n{peers}\n\n"
            f"Consider their reasoning and your own, then give your updated answer. {instr}")


def check_power_fresh(power_dir: Path, max_age_s: float):
    files = [f for f in power_dir.glob("power_*.txt") if not f.name.startswith("._")]
    if not files:
        raise RuntimeError(f"No power_*.txt found in {power_dir}; start sudo ./tools/power_logger.sh first.")
    newest = max(files, key=lambda f: f.stat().st_mtime)
    age = time.time() - newest.stat().st_mtime
    if age > max_age_s:
        raise RuntimeError(f"Power file {newest.name} is stale ({age:.0f}s > {max_age_s}s). Aborting to protect energy data.")
    return newest.name, age


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    ap.add_argument("--items", default=str(ROOT / "data/processed/items.parquet"))
    ap.add_argument("--out", default=str(ROOT / "data/raw/advising"))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS.keys()), choices=list(CONDITIONS.keys()))
    ap.add_argument("--limit", type=int, default=None, help="debug: cap items per dataset")
    ap.add_argument("--idle-s", type=int, default=300)
    ap.add_argument("--cooldown-s", type=int, default=60)
    ap.add_argument("--require-power", action="store_true", help="abort if data/power/power_*.txt is stale")
    ap.add_argument("--power-guard-s", type=float, default=90.0)
    a = ap.parse_args()

    power_dir = ROOT / "data/power"
    if a.require_power:
        fn, age = check_power_fresh(power_dir, a.power_guard_s)
        log(f"power guard OK: {fn} (age {age:.1f}s)")

    import mlx.core as mx
    from src.common.agents import Agent, parse_final

    cfg = yaml.safe_load(open(a.config))
    max_tok = cfg.get("decoding", {}).get("cot_max_tokens", 320)
    specs = {s["agent_id"]: s for s in cfg["agents"]}
    items = pd.read_parquet(a.items)
    items = items[items.item_id.isin(set(cfg["item_ids"])) & items.cot_subset]

    # Pre-load Round-0 texts needed
    needed_cot = set()
    need_sc = False
    for cname in a.conditions:
        c = CONDITIONS[cname]
        needed_cot.add(c["judge"])
        if c["source"] == "cot":
            needed_cot.update(c["advisers"])
        else:
            need_sc = True
    R0 = load_round0_cot(needed_cot)
    SC8 = load_sc_chains("qwen3-8b") if need_sc else None

    out = Path(a.out)
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    log(f"advising ablations: conditions={a.conditions} items={len(items)} max_tok={max_tok}")
    if a.idle_s > 0:
        idle_baseline(out, a.idle_s)

    # Group conditions by judge so we only load each model ONCE!
    by_judge = {}
    for cname in a.conditions:
        by_judge.setdefault(CONDITIONS[cname]["judge"], []).append(cname)

    first_model = True
    for judge_id, cnames in by_judge.items():
        # Check if anything left to do for this judge
        todo_by_cond = {}
        for cname in cnames:
            d = out / cname
            done = set()
            for dd in [d, PRIOR.get(cname)]:
                if dd is None or not dd.exists():
                    continue
                for p in dd.glob("part_*.parquet"):
                    if not p.name.startswith("._"):
                        done.update(pd.read_parquet(p, columns=["item_id"]).item_id)
            rem = items[~items.item_id.isin(done)]
            if a.limit:
                rem = rem.groupby("dataset", sort=False).head(a.limit)
            todo_by_cond[cname] = rem
        if sum(len(v) for v in todo_by_cond.values()) == 0:
            log(f"judge {judge_id}: all conditions complete, skipping")
            continue

        if not first_model and a.cooldown_s > 0:
            log(f"cool-down {a.cooldown_s}s")
            time.sleep(a.cooldown_s)
        first_model = False

        mx.reset_peak_memory()
        agent = Agent(specs[judge_id])
        log(f"judge {judge_id} loaded in {agent.load_s:.1f}s; todo=" +
            ", ".join(f"{k}:{len(v)}" for k, v in todo_by_cond.items()))

        for cname in cnames:
            cspec = CONDITIONS[cname]
            sub_all = todo_by_cond[cname]
            d = out / cname
            d.mkdir(parents=True, exist_ok=True)
            for ds in DATASET_ORDER:
                sub = sub_all[sub_all.dataset == ds]
                for i in range(0, len(sub), BLOCK):
                    if a.require_power:
                        check_power_fresh(power_dir, a.power_guard_s)
                    chunk = sub.iloc[i:i + BLOCK]
                    th = therm()
                    flag = therm_warning(th)
                    if flag:
                        log(f"thermal warning -> pausing 5 min: {th!r}")
                        time.sleep(300)
                    bid = f"{cname}__{judge_id}__{ds}__{uuid.uuid4().hex[:10]}"
                    rows, tb0 = [], time.time()
                    for _, it in chunk.iterrows():
                        iid = it["item_id"]
                        own = R0.loc[iid, judge_id]
                        if cspec["source"] == "sc":
                            ptxts = [SC8.loc[iid, col] for col in cspec["advisers"]]
                        else:
                            ptxts = [R0.loc[iid, col] for col in cspec["advisers"]]
                        g = agent.gen(build_prompt(it, own, ptxts), max_tok)
                        pred, ok = parse_final(g["text"], it["task_type"], int(it["n_options"]) or 10)
                        if it["task_type"] == "gsm8k":
                            good = pred is not None and not np.isnan(pred) and abs(pred - it["gold_number"]) < 1e-6
                            pred = None if pred is None or np.isnan(pred) else repr(pred)
                        else:
                            good = pred == it["gold_letter"]
                        rows.append(dict(
                            condition=cname, agent_id=judge_id, item_id=iid, dataset=ds, round=1,
                            advisers="|".join(cspec["advisers"]), raw_text=g["text"], pred=pred,
                            correct=bool(good), parse_ok=ok, truncated=g["truncated"],
                            prompt_tokens=g["prompt_tokens"], gen_tokens=g["gen_tokens"],
                            latency_s=g["latency_s"], t_start=g["t_start"], t_end=g["t_end"], block_id=bid,
                        ))
                    tb1 = time.time()
                    df = pd.DataFrame(rows)
                    df.to_parquet(d / f"part_{bid}.parquet", index=False)
                    pd.DataFrame([dict(
                        block_id=bid, agent_id=judge_id, call=f"advising_{cname}", dataset=ds, n_items=len(df),
                        t_start=tb0, t_end=tb1, sum_prompt_tokens=int(df.prompt_tokens.sum()),
                        sum_gen_tokens=int(df.gen_tokens.sum()), therm=th, thermal_flag=flag,
                    )]).to_parquet(out / "blocks" / f"part_{bid}.parquet", index=False)
                    log(f"{cname} ({judge_id}) {ds}: block of {len(df)} in {tb1 - tb0:.1f}s")

        log(f"judge {judge_id} done; peak mem {mx.get_peak_memory() / 1e9:.2f} GB")
        agent.close()
        del agent
        gc.collect()
        mx.clear_cache()
    log("ALL ADVISING ABLATIONS DONE")


if __name__ == "__main__":
    main()
