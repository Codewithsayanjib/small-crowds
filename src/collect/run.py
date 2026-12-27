"""Collection runner. Agent-major; blocks of <=50 items of one (call, dataset);
resumable (skips (agent_id, item_id, call) keys already in the output); append-only part files.

Output layout (append-only, never rewritten):
  <out>/<call>/<agent_id>/part_<block_id>.parquet   one row per (agent, item, call)
  <out>/blocks/part_<block_id>.parquet               one block record
  <out>/idle_<ts>.parquet                            idle-baseline window(s)

Usage:
  python -m src.collect.run --config config/experiment.yaml                     # full run
  python -m src.collect.run --pilot --agents qwen3-0.6b llama3.2-3b qwen3-8b  # pilot
"""
import argparse
import gc
import os
import subprocess
import time
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.common.prompts import user_turn  # noqa: E402

SEED = 20261124
BLOCK = 50
CALLS_MAIN = ["direct", "bid_neutral", "bid_incentive", "cot"]
PILOT_PER_DATASET = 40
PILOT_GEN_CHECK = 100
DATASET_ORDER = ["mmlu_pro", "arc_challenge", "commonsense_qa", "hellaswag", "gsm8k", "openbookqa"]  # openbookqa: replication (items_obqa.parquet)
PILOT_DATASETS = DATASET_ORDER[:5]


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def therm():
    try:
        return subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def therm_warning(s: str) -> bool:
    import re
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", s)
    if m and int(m.group(1)) < 100:
        return True
    low = s.lower()
    return "thermal warning level" in low and "no thermal warning level" not in low


def pilot_items(items: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    cal = items[items.split == "calib"]
    picks = []
    for d in PILOT_DATASETS:
        sub = cal[cal.dataset == d]
        picks.append(sub.iloc[np.sort(rng.choice(len(sub), size=PILOT_PER_DATASET, replace=False))])
    return pd.concat(picks)


def eligible(items: pd.DataFrame, call: str, pilot: bool) -> pd.DataFrame:
    if call == "direct":
        return items[items.task_type == "mcq"]
    if call in ("bid_neutral", "bid_incentive"):
        return items
    if call == "cot":
        # pilot: every pilot item gets CoT (MCQ + GSM8K) to measure parse/truncation; full run: cot_subset
        return items if pilot else items[items.cot_subset]
    if call == "gen_check":
        return items[items.task_type == "mcq"].iloc[:PILOT_GEN_CHECK]
    raise ValueError(call)


def done_keys(out: Path, call: str, agent_id: str) -> set:
    d = out / call / agent_id
    if not d.exists():
        return set()
    keys = set()
    for p in d.glob("part_*.parquet"):
        if p.name.startswith("._"):
            continue
        keys.update(pd.read_parquet(p, columns=["item_id"]).item_id)
    return keys


def run_item(agent, call, it, max_cot_tokens):
    from src.common.agents import parse_bid, parse_final
    from src.common.prompts import BID_PREFILL, DIRECT_PREFILL
    if call == "direct":
        r = agent.direct(it)
        r["correct"] = r["pred_letter"] == it["gold_letter"]
        return r
    if call in ("bid_neutral", "bid_incentive"):
        g = agent.gen(user_turn(it, call), 6, prefill=BID_PREFILL)
        bid, ok = parse_bid(g["text"])
        return dict(raw_text=g["text"], bid=bid, parse_ok=ok, prompt_tokens=g["prompt_tokens"],
                    gen_tokens=g["gen_tokens"], latency_s=g["latency_s"], t_start=g["t_start"], t_end=g["t_end"])
    if call == "cot":
        g = agent.gen(user_turn(it, "cot"), max_cot_tokens)
        pred, ok = parse_final(g["text"], it["task_type"], int(it["n_options"]) or 10)
        if it["task_type"] == "gsm8k":
            correct = pred is not None and not np.isnan(pred) and abs(pred - it["gold_number"]) < 1e-6
            pred_s = None if pred is None or np.isnan(pred) else repr(pred)
        else:
            correct = pred == it["gold_letter"]
            pred_s = pred
        return dict(raw_text=g["text"], pred=pred_s, correct=bool(correct), parse_ok=ok, truncated=g["truncated"],
                    prompt_tokens=g["prompt_tokens"], gen_tokens=g["gen_tokens"], latency_s=g["latency_s"],
                    t_start=g["t_start"], t_end=g["t_end"])
    if call == "gen_check":
        g = agent.gen(user_turn(it, "direct"), 4, prefill=DIRECT_PREFILL)
        import re
        m = re.search(r"[A-J]", g["text"])
        return dict(raw_text=g["text"], gen_letter=m.group() if m else None, prompt_tokens=g["prompt_tokens"],
                    gen_tokens=g["gen_tokens"], latency_s=g["latency_s"], t_start=g["t_start"], t_end=g["t_end"])
    raise ValueError(call)


def idle_baseline(out: Path, seconds: int):
    log(f"idle baseline {seconds}s (power logger must be running)")
    t0 = time.time()
    time.sleep(seconds)
    t1 = time.time()
    rec = pd.DataFrame([dict(t_start=t0, t_end=t1, therm=therm())])
    rec.to_parquet(out / f"idle_{datetime.now():%Y%m%d_%H%M%S}.parquet", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/models.yaml"), help="models.yaml or experiment.yaml")
    ap.add_argument("--items", default=str(ROOT / "data/processed/items.parquet"))
    ap.add_argument("--out", default=None, help="default: data/raw (data/raw/pilot with --pilot)")
    ap.add_argument("--agents", nargs="*", help="agent ids (default: all, config order)")
    ap.add_argument("--calls", nargs="*", help="calls to run (default: direct, bids, cot [+gen_check in pilot])")
    ap.add_argument("--pilot", action="store_true", help="pilot: 40 calib items per dataset")
    ap.add_argument("--limit", type=int, default=None, help="debug: cap items per call (dry runs only)")
    ap.add_argument("--max-cot-tokens", type=int, default=None)
    ap.add_argument("--idle-s", type=int, default=300)
    ap.add_argument("--cooldown-s", type=int, default=60)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    specs = cfg["agents"]
    if "prompts" in cfg:  # experiment.yaml: code prompts must match exactly
        from src.collect.write_experiment_config import prompt_dict
        assert prompt_dict() == cfg["prompts"], "prompts in code differ from experiment.yaml"
    if "items_parquet_sha256" in cfg:
        import hashlib
        h = hashlib.sha256(Path(a.items).read_bytes()).hexdigest()
        assert h == cfg["items_parquet_sha256"], "items.parquet differs from the recorded hash"
    max_cot = a.max_cot_tokens or cfg.get("decoding", {}).get("cot_max_tokens", 320)
    out = Path(a.out) if a.out else ROOT / ("data/raw/pilot" if a.pilot else "data/raw")
    out.mkdir(parents=True, exist_ok=True)
    (out / "blocks").mkdir(exist_ok=True)

    items = pd.read_parquet(a.items)
    if a.pilot:
        items = pilot_items(items)
    elif "item_ids" in cfg:
        items = items[items.item_id.isin(set(cfg["item_ids"]))]
    items = items.assign(_o=items.dataset.map({d: i for i, d in enumerate(DATASET_ORDER)})).sort_values(["_o"], kind="stable")
    calls = a.calls or (CALLS_MAIN + (["gen_check"] if a.pilot else []))
    if a.agents:
        specs = [s for s in specs if s["agent_id"] in a.agents]
    log(f"out={out} agents={[s['agent_id'] for s in specs]} calls={calls} items={len(items)} cot_max={max_cot}")

    if a.idle_s > 0:
        idle_baseline(out, a.idle_s)

    from src.common.agents import Agent
    import mlx.core as mx

    for si, spec in enumerate(specs):
        aid = spec["agent_id"]
        todo = {}
        for call in calls:
            el = eligible(items, call, a.pilot)
            if a.limit:
                el = el.groupby("dataset", sort=False).head(a.limit)
            dk = done_keys(out, call, aid)
            todo[call] = el[~el.item_id.isin(dk)]
        if sum(len(v) for v in todo.values()) == 0:
            log(f"{aid}: complete, skipping")
            continue
        if si > 0 and a.cooldown_s > 0:
            log(f"cool-down {a.cooldown_s}s")
            time.sleep(a.cooldown_s)
        mx.reset_peak_memory()
        agent = Agent(spec)
        log(f"{aid}: loaded in {agent.load_s:.1f}s; todo " + ", ".join(f"{k}={len(v)}" for k, v in todo.items()))
        for call in calls:
            for ds in DATASET_ORDER:
                sub = todo[call][todo[call].dataset == ds]
                for i in range(0, len(sub), BLOCK):
                    chunk = sub.iloc[i:i + BLOCK]
                    th = therm()
                    flag = therm_warning(th)
                    if flag:
                        log(f"thermal warning -> pausing 5 min: {th!r}")
                        time.sleep(300)
                    block_id = f"{aid}__{call}__{ds}__{uuid.uuid4().hex[:10]}"
                    rows, tb0 = [], time.time()
                    for _, it in chunk.iterrows():
                        r = run_item(agent, call, it, max_cot)
                        r.update(agent_id=aid, item_id=it["item_id"], call=call, dataset=ds, block_id=block_id)
                        rows.append(r)
                    tb1 = time.time()
                    df = pd.DataFrame(rows)
                    (out / call / aid).mkdir(parents=True, exist_ok=True)
                    df.to_parquet(out / call / aid / f"part_{block_id}.parquet", index=False)
                    pd.DataFrame([dict(
                        block_id=block_id, agent_id=aid, call=call, dataset=ds, n_items=len(df),
                        t_start=tb0, t_end=tb1, sum_prompt_tokens=int(df.prompt_tokens.sum()),
                        sum_gen_tokens=int(df.get("gen_tokens", pd.Series([0])).sum()),
                        therm=th, thermal_flag=flag)]).to_parquet(out / "blocks" / f"part_{block_id}.parquet", index=False)
                    log(f"{aid} {call} {ds}: block of {len(df)} in {tb1 - tb0:.1f}s")
        log(f"{aid}: done; peak mem {mx.get_peak_memory() / 1e9:.2f} GB")
        agent.close()
        del agent
        gc.collect()
        mx.clear_cache()
    log("ALL DONE")


if __name__ == "__main__":
    main()
