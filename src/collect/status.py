"""Coverage table: rows per agent x call against expected.

Usage: python -m src.collect.status [--raw data/raw] [--config config/experiment.yaml]
"""
import argparse
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--config", default=str(ROOT / "config/experiment.yaml"))
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    items = pd.read_parquet(ROOT / "data/processed/items.parquet")
    exp = {"direct": int((items.task_type == "mcq").sum()), "bid_neutral": len(items),
           "bid_incentive": len(items), "cot": int(items.cot_subset.sum())}
    raw = Path(a.raw)
    rows = []
    for ag in cfg["agents"]:
        r = {"agent_id": ag["agent_id"]}
        for c, n in exp.items():
            d = raw / c / ag["agent_id"]
            got = 0
            if d.exists():
                ids = set()
                for p in d.glob("part_*.parquet"):
                    if not p.name.startswith("._"):
                        ids.update(pd.read_parquet(p, columns=["item_id"]).item_id)
                got = len(ids)
            r[c] = f"{got}/{n}"
            r[c + "_pct"] = got / n
        rows.append(r)
    df = pd.DataFrame(rows)
    pct = df[[c + "_pct" for c in exp]]
    print(df[["agent_id", *exp]].to_string(index=False))
    tot = sum(float(x) for x in pct.values.ravel()) / pct.size
    print(f"\noverall coverage: {tot:.1%}")


if __name__ == "__main__":
    main()
