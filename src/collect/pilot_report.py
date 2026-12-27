"""Validity checks on the pilot. Writes results/extra/pilot_checks.csv
and prints a projected full-run time.

Usage: python -m src.collect.pilot_report [--raw data/raw/pilot] [--no-energy]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.energy import attribute, item_energy, read_parts

ROOT = Path(__file__).resolve().parents[2]
CHANCE = {"mmlu_pro": None, "arc_challenge": 0.25, "commonsense_qa": 0.2, "hellaswag": 0.25}
# full-run counts: items per call
N_MCQ, N_ALL, N_COT = 4893, 5393, 1500


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=str(ROOT / "data/raw/pilot"))
    ap.add_argument("--no-energy", action="store_true")
    ap.add_argument("--bids-raw", default=None, help="folder with re-piloted bid calls (overrides --raw for bids)")
    a = ap.parse_args()
    raw = Path(a.raw)
    items = pd.read_parquet(ROOT / "data/processed/items.parquet").set_index("item_id")
    braw = Path(a.bids_raw) if a.bids_raw else raw
    d = {c: read_parts((braw if c.startswith("bid") else raw) / c)
         for c in ["direct", "bid_neutral", "bid_incentive", "cot", "gen_check"]}
    # re-parse stored CoT text with the current parser (derived; raw untouched)
    from src.common.agents import parse_final
    cot = d["cot"]
    rp = [parse_final(t, items.task_type[i], int(items.n_options[i]) or 10) for t, i in zip(cot.raw_text, cot.item_id)]
    cot["parse_ok"] = [ok for _, ok in rp]
    gold = [items.gold_number[i] if items.task_type[i] == "gsm8k" else items.gold_letter[i] for i in cot.item_id]
    cot["correct"] = [(p is not None and p == p and (abs(p - g) < 1e-6 if isinstance(g, float) else p == g))
                      for (p, _), g in zip(rp, gold)]
    checks = []

    def add(name, agent, value, thr, ok):
        checks.append(dict(check=name, agent_id=agent, value=round(float(value), 4), threshold=thr, ok=bool(ok)))

    # 1. direct vs generated letter agreement
    m = d["gen_check"].merge(d["direct"][["agent_id", "item_id", "pred_letter"]], on=["agent_id", "item_id"])
    for aid, g in m.groupby("agent_id"):
        v = (g.gen_letter == g.pred_letter).mean()
        add("direct_vs_generated_agreement", aid, v, ">=0.90", v >= 0.90)
    # 2. bid parse rate
    for c in ["bid_neutral", "bid_incentive"]:
        for aid, g in d[c].groupby("agent_id"):
            add(f"{c}_parse_rate", aid, g.parse_ok.mean(), ">=0.90", g.parse_ok.mean() >= 0.90)
    # 3. CoT parse & truncation
    for aid, g in d["cot"].groupby("agent_id"):
        add("cot_parse_rate", aid, g.parse_ok.mean(), ">=0.90", g.parse_ok.mean() >= 0.90)
        add("cot_truncation_rate", aid, g.truncated.mean(), "<=0.10", g.truncated.mean() <= 0.10)
    # 4. accuracy above chance for >=2 of 3 agents per MCQ dataset
    dd = d["direct"].copy()
    dd["n_opt"] = dd.item_id.map(items.n_options)
    for ds, g in dd.groupby("dataset"):
        per = g.groupby("agent_id").apply(lambda x: (x.correct.mean(), (1 / x.n_opt).mean()), include_groups=False)
        n_above = sum(acc > ch for acc, ch in per)
        add(f"above_chance_agents[{ds}]", "*", n_above, ">=2", n_above >= 2)
        for aid, (acc, ch) in per.items():
            checks.append(dict(check=f"acc_direct[{ds}]", agent_id=aid, value=round(acc, 4), threshold=f"chance {ch:.3f}", ok=None))
    for aid, g in d["cot"].groupby("agent_id"):
        for ds, gg in g.groupby("dataset"):
            checks.append(dict(check=f"acc_cot[{ds}]", agent_id=aid, value=round(gg.correct.mean(), 4), threshold="", ok=None))

    # 5. energy
    if not a.no_energy:
        b = attribute(raw)
        if a.bids_raw:  # bid blocks from the re-pilot (its own idle baseline)
            bb = attribute(braw)
            b = pd.concat([b[~b.call.str.startswith("bid")], bb], ignore_index=True)
        add("energy_attributed_blocks", "*", b.energy_ok.mean(), ">=0.95", b.energy_ok.mean() >= 0.95)
        e = {}
        for c in ["direct", "bid_neutral", "cot"]:
            x = d[c].copy()
            x = x[x.block_id.isin(b.block_id)]
            x["E"] = item_energy(x, b)
            e[c] = x.groupby("agent_id").E.mean()
            for aid, v in e[c].items():
                checks.append(dict(check=f"E_item_J[{c}]", agent_id=aid, value=round(v, 4), threshold="", ok=None))
        sizes = pd.read_csv(ROOT / "results/main/agents.csv").set_index("agent_id").params_b
        ed = e["direct"].sort_index(key=lambda s: s.map(sizes))
        mono = bool(np.all(np.diff(ed.to_numpy()) > 0))
        add("sanity_E_direct_rises_with_size", "*", float(mono), "true", mono)
        ratio = (e["cot"] / e["direct"]).min()
        add("sanity_E_cot_over_E_direct_min", "*", ratio, ">3", ratio > 3)

    # 6. throughput projection: mean seconds per item per call per agent -> full run
    lat = {c: d[c].groupby("agent_id").latency_s.mean() for c in ["direct", "bid_neutral", "bid_incentive", "cot"]}
    proj = {}
    for aid in lat["direct"].index:
        s = lat["direct"][aid] * N_MCQ + (lat["bid_neutral"][aid] + lat["bid_incentive"][aid]) * N_ALL + lat["cot"][aid] * N_COT
        proj[aid] = s / 3600
        checks.append(dict(check="projected_hours_full_run", agent_id=aid, value=round(proj[aid], 2), threshold="", ok=None))

    out = pd.DataFrame(checks)
    out.to_csv(ROOT / "results/extra/pilot_checks.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string())
    gated = out[out.ok.notna()]
    print("\nCHECK:", "PASS" if gated.ok.astype(bool).all() else "FAIL: " + ", ".join(
        f"{r.check}/{r.agent_id}" for r in gated[~gated.ok.astype(bool)].itertuples()))


if __name__ == "__main__":
    main()
