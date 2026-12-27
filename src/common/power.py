"""Parse `powermetrics` text output into (timestamp, combined_mW) rows.

Usage: python -m src.common.power data/power/power_X.txt [--out file.parquet]
"""
import argparse
import re
from datetime import datetime

import pandas as pd

HDR = re.compile(r"\*\*\* Sampled system activity \((.+?)\) \((\d+(?:\.\d+)?)ms elapsed\) \*\*\*")
COMB = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*(\d+(?:\.\d+)?)\s*mW")


def _parse_ts(s: str) -> datetime:
    s = re.sub(r"\s+", " ", s.strip())
    for fmt in ("%a %b %d %H:%M:%S %Y %z", "%a %b %d %H:%M:%S %Y"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    raise ValueError(f"unparseable timestamp: {s!r}")


def parse_text(text: str) -> pd.DataFrame:
    """Return DataFrame[timestamp (tz-aware UTC epoch s), elapsed_ms, combined_mW].

    timestamp = sample header time (end of sampling interval)."""
    rows, cur = [], None
    for line in text.splitlines():
        m = HDR.search(line)
        if m:
            cur = (_parse_ts(m.group(1)), float(m.group(2)))
            continue
        m = COMB.search(line)
        if m and cur is not None:
            ts, el = cur
            rows.append({"timestamp": ts.timestamp(), "elapsed_ms": el, "combined_mW": float(m.group(1))})
            cur = None
    return pd.DataFrame(rows, columns=["timestamp", "elapsed_ms", "combined_mW"])


def parse_file(path: str) -> pd.DataFrame:
    with open(path, errors="replace") as f:
        return parse_text(f.read())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path")
    ap.add_argument("--out")
    a = ap.parse_args()
    df = parse_file(a.path)
    print(df.describe())
    if a.out:
        df.to_parquet(a.out)


if __name__ == "__main__":
    main()
