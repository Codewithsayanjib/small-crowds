"""Energy attribution.

Power samples come from powermetrics text files (src/common/power.py). Header timestamps have
1 s resolution, so sample times are reconstructed from cumulative elapsed_ms, anchored to the
headers by the median offset (per file). Sample i covers (t_i - elapsed_i, t_i].

Block energy (J) = ∫ (P_combined − P_idle) dt over [t_start, t_end], trapezoid on samples.
Item energy     = block energy × item latency / Σ latencies in the block.

Usage: python -m src.common.energy --raw data/raw/pilot [--out data/processed/pilot_blocks_energy.parquet]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.power import parse_file

ROOT = Path(__file__).resolve().parents[2]
RELEASED = ROOT / "data/processed/power.parquet"  # samples around the self-consistency, debate, advising and energy runs
MAX_GAP_S = 1.0  # a block is energy_ok only if no sample gap > 1 s inside it


def load_power(power_dir=ROOT / "data/power") -> pd.DataFrame:
    """Power samples from your own powermetrics logs, or the released table if there are none."""
    if not any(Path(power_dir).glob("power_*.txt")) and RELEASED.exists():
        return pd.read_parquet(RELEASED)
    frames = []
    for f in sorted(Path(power_dir).glob("power_*.txt")):
        df = parse_file(str(f))
        if df.empty:
            continue
        cum = df.elapsed_ms.cumsum().to_numpy() / 1000.0
        offset = np.median(df.timestamp.to_numpy() - cum)
        # header ts is truncated to the second -> true end time is ~0.5 s later on average
        df["t"] = offset + cum + 0.5
        df["file"] = f.name
        frames.append(df[["t", "elapsed_ms", "combined_mW", "file"]])
    if not frames:
        return pd.DataFrame(columns=["t", "elapsed_ms", "combined_mW", "file"])
    return pd.concat(frames).sort_values("t").reset_index(drop=True)


def window_energy(p: pd.DataFrame, t0: float, t1: float, p_idle_w: float):
    """Return (energy_J above idle, mean_W, ok)."""
    t = p.t.to_numpy()
    w = p.combined_mW.to_numpy() / 1000.0
    lo, hi = np.searchsorted(t, t0), np.searchsorted(t, t1)
    # include one sample beyond each edge so the window is covered
    lo2, hi2 = max(lo - 1, 0), min(hi + 1, len(t))
    tt, ww = t[lo2:hi2], w[lo2:hi2]
    if len(tt) < 2 or tt[0] > t0 or tt[-1] < t1:
        return np.nan, np.nan, False
    if np.max(np.diff(tt)) > MAX_GAP_S:
        ok = False
    else:
        ok = True
    grid = np.concatenate([[t0], tt[(tt > t0) & (tt < t1)], [t1]])
    wg = np.interp(grid, tt, ww)
    e_total = np.trapezoid(wg, grid)
    return e_total - p_idle_w * (t1 - t0), e_total / (t1 - t0), ok


def idle_power_w(raw: Path, p: pd.DataFrame) -> float:
    vals = []
    for f in sorted(raw.glob("idle_*.parquet")):
        for _, r in pd.read_parquet(f).iterrows():
            # skip the first 30 s of the idle window (settling)
            m = (p.t >= r.t_start + 30) & (p.t <= r.t_end)
            if m.sum() > 10:
                vals.append(p.combined_mW[m].median() / 1000.0)
    if not vals:
        raise RuntimeError("no idle baseline covered by power samples")
    return float(np.median(vals))


def read_parts(d: Path) -> pd.DataFrame:
    fs = [f for f in d.rglob("part_*.parquet") if not f.name.startswith("._")]
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def attribute(raw: Path, power_dir=ROOT / "data/power"):
    p = load_power(power_dir)
    p_idle = idle_power_w(raw, p)
    blocks = read_parts(raw / "blocks")
    res = [window_energy(p, r.t_start, r.t_end, p_idle) for r in blocks.itertuples()]
    blocks["energy_J"] = [r[0] for r in res]
    blocks["mean_W"] = [r[1] for r in res]
    blocks["energy_ok"] = [r[2] for r in res]
    blocks["p_idle_W"] = p_idle
    return blocks


def item_energy(rows: pd.DataFrame, blocks: pd.DataFrame) -> pd.Series:
    b = blocks.set_index("block_id").energy_J
    lat_sum = rows.groupby("block_id").latency_s.transform("sum")
    return rows.block_id.map(b) * rows.latency_s / lat_sum


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(ROOT / "data/raw"))
    ap.add_argument("--power", default=str(ROOT / "data/power"))
    ap.add_argument("--out")
    a = ap.parse_args()
    b = attribute(Path(a.raw), Path(a.power))
    print(b.groupby(["agent_id", "call"])[["energy_J", "mean_W"]].mean())
    print(f"energy_ok: {b.energy_ok.mean():.1%} of {len(b)} blocks; idle {b.p_idle_W.iloc[0]:.2f} W")
    if a.out:
        b.to_parquet(a.out, index=False)


if __name__ == "__main__":
    main()
