"""Check that every agent loads, answers 3 MCQ (direct) + 1 GSM8K (CoT); peak memory < 11 GB.
Writes results/main/agents.csv. One model in memory at a time.

Usage: python -m src.collect.check_agents [--only AGENT_ID ...]
"""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HOME", str(ROOT / "hf_cache"))

import mlx.core as mx  # noqa: E402
import pandas as pd  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

from src.common.agents import Agent, agent_specs, parse_final  # noqa: E402
from src.common.prompts import user_turn  # noqa: E402

PEAK_LIMIT_GB = 11.0


def dir_size_gb(p):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file() and not f.name.startswith("._")) / 1e9


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    items = pd.read_parquet(ROOT / "data/processed/items.parquet")
    cal = items[items.split == "calib"]
    mcq = pd.concat([cal[cal.dataset == d].iloc[:1] for d in ["mmlu_pro", "arc_challenge", "commonsense_qa"]])
    gsm = cal[cal.dataset == "gsm8k"].iloc[0]
    rows = []
    for aid, spec in agent_specs().items():
        if a.only and aid not in a.only:
            continue
        mx.reset_peak_memory()
        row = dict(agent_id=aid, repo=spec["repo"], revision=spec["revision"], family=spec["family"],
                   params_b=spec["params_b"], bits=spec["bits"])
        try:
            path = snapshot_download(spec["repo"], revision=spec["revision"], local_files_only=True)
            row["disk_gb"] = round(dir_size_gb(path), 3)
            ag = Agent(spec)
            row["load_s"] = round(ag.load_s, 2)
            row["letter_fallback"] = ag.letter_fallback
            mc = [ag.direct(it) for _, it in mcq.iterrows()]
            row["mcq_preds"] = "".join(r["pred_letter"] for r in mc)
            row["mcq_gold"] = "".join(mcq.gold_letter)
            row["mcq_conf_mean"] = round(sum(r["implicit_conf"] for r in mc) / 3, 3)
            g = ag.gen(user_turn(gsm, "cot"), 320)
            pred, ok = parse_final(g["text"], "gsm8k")
            row.update(gsm_pred=pred, gsm_gold=gsm.gold_number, gsm_parse_ok=ok, gsm_gen_tokens=g["gen_tokens"],
                       gsm_tok_per_s=round(g["gen_tokens"] / g["latency_s"], 1))
            ag.close()
            row["peak_mem_gb"] = round(mx.get_peak_memory() / 1e9, 2)
            row["ok"] = row["peak_mem_gb"] < PEAK_LIMIT_GB
        except Exception as e:  # noqa: BLE001
            row["ok"] = False
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        print(row, flush=True)
        rows.append(row)
        mx.clear_cache()
    df = pd.DataFrame(rows)
    out = ROOT / "results/main/agents.csv"
    if a.only and out.exists():
        old = pd.read_csv(out)
        df = pd.concat([old[~old.agent_id.isin(df.agent_id)], df])
    df.to_csv(out, index=False)
    print(df.drop(columns=["repo", "revision"], errors="ignore").to_string())
    print("CHECK:", "PASS" if df.ok.all() else "FAIL")


if __name__ == "__main__":
    main()
