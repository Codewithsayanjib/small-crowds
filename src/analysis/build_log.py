"""Build data/processed/log.parquet from data/raw. Raw is read-only here.

One row per (agent_id, item_id, mode in {direct, cot}) with: correct, pred, option_probs, implicit_conf,
bid_neutral, bid_incentive, E_answer, E_bid (mean of the two framings), E_direct, latency_s, plus item and
agent metadata. Also writes data/processed/blocks_energy.parquet and an integrity report.

Energy for blocks whose power window is missing can be taken from a
re-collection folder: --energy-raw data/raw_energy_rerun (used only where the primary block has no energy;
the re-run's predictions are compared with the primary ones as a reproducibility check, never substituted).

Usage:
  python -m src.analysis.build_log [--raw data/raw] [--energy-raw DIR ...]
  dev only: python -m src.analysis.build_log --raw data/raw/pilot --bids-raw data/raw/pilot_bidv2 \
            --dev-split-half --out <scratch>/log.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.common import ROOT, SEED
from src.common.energy import idle_power_w, load_power, read_parts, window_energy

CALLS = ["direct", "cot", "bid_neutral", "bid_incentive"]
KEY = ["agent_id", "item_id", "call"]


def energize(raw: Path, p: pd.DataFrame, calls_from=None):
    """Read rows for every call under `raw` and attach per-item energy (NaN where the block is not covered)."""
    p_idle = idle_power_w(raw, p)
    blocks = read_parts(raw / "blocks")
    res = [window_energy(p, r.t_start, r.t_end, p_idle) for r in blocks.itertuples()]
    blocks["energy_J"] = [r[0] for r in res]
    blocks["mean_W"] = [r[1] for r in res]
    blocks["energy_ok"] = [r[2] for r in res]
    blocks["p_idle_W"] = p_idle
    blocks["source"] = str(raw)
    extra = {str(s) for s in (calls_from or {}).values() if s and Path(s) != raw}
    for s in sorted(extra):  # calls from a separate folder carry their own blocks/idle
        blocks = pd.concat([blocks, energize_blocks(Path(s), p)], ignore_index=True)
    b = blocks.drop_duplicates("block_id").set_index("block_id")
    rows = {}
    for c in CALLS:
        src = (calls_from or {}).get(c, raw)
        d = read_parts(Path(src) / c)
        if d.empty:
            rows[c] = d
            continue
        ok = d.block_id.map(b.energy_ok).fillna(False).astype(bool)
        share = d.latency_s / d.groupby("block_id").latency_s.transform("sum")
        d["E"] = np.where(ok, d.block_id.map(b.energy_J) * share, np.nan)
        rows[c] = d
    return rows, blocks


def energize_blocks(raw: Path, p: pd.DataFrame):
    p_idle = idle_power_w(raw, p)
    blocks = read_parts(raw / "blocks")
    res = [window_energy(p, r.t_start, r.t_end, p_idle) for r in blocks.itertuples()]
    blocks["energy_J"], blocks["mean_W"], blocks["energy_ok"] = zip(*res) if res else ([], [], [])
    blocks["p_idle_W"], blocks["source"] = p_idle, str(raw)
    return blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--power", default=str(ROOT / "data/power"))
    ap.add_argument("--energy-raw", nargs="*", default=[], help="re-collection folders used only to fill missing energy")
    ap.add_argument("--bids-raw", default=None, help="dev: take bid calls from another folder (pilot_bidv2)")
    ap.add_argument("--out", default=str(ROOT / "data/processed/log.parquet"))
    ap.add_argument("--items", default=str(ROOT / "data/processed/items.parquet"),
                    help="item table (replication: data/processed/items_obqa.parquet)")
    ap.add_argument("--dev-split-half", action="store_true", help="dev only: re-split items 50/50 calib/test")
    ap.add_argument("--dev-fake-energy", action="store_true",
                    help="dev only: skip power parsing; E = latency_s x 10 W (keeps CPU idle during collection)")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = []

    if a.dev_fake_energy:
        g = globals()
        g["idle_power_w"] = lambda raw, p: 0.0
        g["window_energy"] = lambda p, t0, t1, pi: (10.0 * (t1 - t0), 10.0, True)
        p = None
        report.append("DEV: fake energy = 10 W x block time")
    else:
        p = load_power(a.power)
    calls_from = {c: a.bids_raw for c in ("bid_neutral", "bid_incentive")} if a.bids_raw else None
    rows, blocks = energize(Path(a.raw), p, calls_from)
    report.append(f"primary {a.raw}: {len(blocks)} blocks, energy_ok {blocks.energy_ok.mean():.1%}, "
                  f"idle {blocks.p_idle_W.iloc[0]:.3f} W")

    # fill missing energy from re-collection folders (keyed by agent, item, call)
    for er in a.energy_raw:
        rr, bb = energize(Path(er), p)
        blocks = pd.concat([blocks, bb], ignore_index=True)
        for c in CALLS:
            if rows[c].empty or rr[c].empty:
                continue
            e2 = rr[c].drop_duplicates(KEY).set_index(KEY)
            d = rows[c]
            k = pd.MultiIndex.from_frame(d[KEY])
            fill = d.E.isna() & k.isin(e2.index)
            d.loc[fill, "E"] = e2.E.reindex(k[fill]).to_numpy()
            d.loc[fill, "E_source"] = er
            # reproducibility: same outputs under greedy decoding?
            col = {"direct": "pred_letter", "cot": "raw_text", "bid_neutral": "raw_text", "bid_incentive": "raw_text"}[c]
            both = d.set_index(KEY)[[col]].join(e2[[col]], rsuffix="_rerun", how="inner")
            if len(both):
                agree = (both[col] == both[col + "_rerun"]).mean()
                report.append(f"rerun {er} {c}: filled {int(fill.sum())} energies; output identical on {agree:.2%} of {len(both)}")

    # duplicates: keep the earliest row per key, report
    for c in CALLS:
        d = rows[c]
        if d.empty:
            continue
        n0 = len(d)
        d = d.sort_values("t_start").drop_duplicates(KEY, keep="first")
        if len(d) < n0:
            report.append(f"{c}: dropped {n0 - len(d)} duplicate rows (kept earliest)")
        rows[c] = d

    items = pd.read_parquet(a.items).set_index("item_id")
    if a.dev_split_half:
        rng = np.random.default_rng(SEED)
        items["split"] = np.where(rng.random(len(items)) < 0.5, "calib", "test")
        report.append("DEV: splits re-drawn 50/50 (dry-run only)")
    ag = pd.read_csv(table_path("agents")).set_index("agent_id")[["family", "params_b", "bits"]]

    def bids(c):
        d = rows[c]
        if d.empty:  # call not collected (e.g. replication has neutral bids only)
            return pd.DataFrame(columns=[c, c + "_parse_ok", "E_" + c],
                                index=pd.MultiIndex.from_arrays([[], []], names=["agent_id", "item_id"]))
        return d.set_index(["agent_id", "item_id"])[["bid", "parse_ok", "E"]].rename(
            columns={"bid": c, "parse_ok": c + "_parse_ok", "E": "E_" + c})

    bid = bids("bid_neutral").join(bids("bid_incentive"), how="outer")
    bid["E_bid"] = bid[["E_bid_neutral", "E_bid_incentive"]].mean(axis=1, skipna=False)
    dr = rows["direct"].set_index(["agent_id", "item_id"])

    parts = []
    d = dr.rename(columns={"pred_letter": "pred", "E": "E_answer"}).copy()
    d["mode"], d["parse_ok"], d["truncated"] = "direct", True, False
    d["E_direct"] = d.E_answer
    parts.append(d)
    if not rows["cot"].empty:
        c = rows["cot"].set_index(["agent_id", "item_id"]).rename(columns={"E": "E_answer"}).copy()
        c["mode"] = "cot"
        c = c.join(dr[["implicit_conf", "option_probs", "E"]].rename(columns={"E": "E_direct"}), how="left")
        c["option_probs_direct"] = c.pop("option_probs")
        parts.append(c)
    keep = ["mode", "pred", "correct", "parse_ok", "truncated", "option_probs", "implicit_conf", "E_answer",
            "E_direct", "latency_s", "prompt_tokens", "gen_tokens", "block_id"]
    log = pd.concat([x[[k for k in keep if k in x.columns]] for x in parts]).join(bid, how="left").reset_index()
    log["pred"] = log.pred.astype("string")
    log["correct"] = log.correct.astype(bool)
    log = log.join(items[["dataset", "split", "task_type", "n_options", "subject"]], on="item_id")
    log = log.join(ag, on="agent_id")
    log = log.sort_values(["agent_id", "mode", "item_id"]).reset_index(drop=True)

    # integrity checks
    dup = log.duplicated(["agent_id", "item_id", "mode"]).sum()
    report.append(f"duplicate (agent,item,mode) keys: {dup}")
    for col in ["E_answer", "E_bid"]:
        v = log[col]
        report.append(f"{col}: present {v.notna().mean():.1%}, >0 among present {(v[v.notna()] > 0).mean():.2%}")
    cnt = log.groupby(["agent_id", "mode"]).size().unstack()
    report.append("rows per agent x mode:\n" + cnt.to_string())
    miss_bid = log.bid_neutral.isna().mean()
    report.append(f"rows without a neutral bid: {miss_bid:.2%}")

    log.to_parquet(out, index=False)
    blocks.to_parquet(out.parent / "blocks_energy.parquet", index=False)
    rep = "\n".join(report)
    (out.parent / "log_integrity.txt").write_text(rep + "\n")
    print(rep)
    print(f"wrote {out} ({len(log)} rows)")


if __name__ == "__main__":
    main()
