"""Exact numerical check of the theory propositions.

Model: C ~ BetaBinomial(k; p, rho) correct votes; the n = k - C wrong votes are exchangeable over K wrong
options: symmetric Dirichlet-multinomial(alpha) for finite K (w = (alpha+1)/(K alpha+1)), Ewens/CRP(theta) for
K = inf (w = 1/(1+theta)). P_plu = P(C > max wrong count) + P(C = max, C > 0) / (1 + #tied wrong options).
Computed exactly by summing over integer partitions of n (no Monte Carlo).

Checks:  P1  P_plu >= P_maj = P(C > k/2)                     (all grid points)
         P2  P_plu is non-increasing in w                    (all grid points, adjacent w values)
         P3  w -> 1 limit equals P(C > k - C) + 0.5 P(C = k - C)
Output: results/voting/committee_model_checks.csv
Usage: python -m src.analysis.committee_model_checks
"""
import argparse
import itertools
import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from src.analysis.common import table


def partitions(n, maxpart=None):
    maxpart = n if maxpart is None else maxpart
    if n == 0:
        yield ()
        return
    for first in range(min(n, maxpart), 0, -1):
        for rest in partitions(n - first, first):
            yield (first,) + rest


@lru_cache(maxsize=None)
def wrong_dist(n, K, w):
    """List of (prob, max_part, n_tied_at_max) for n wrong votes."""
    out = []
    for lam in partitions(n):
        ell = len(lam)
        mult = [lam.count(j) for j in set(lam)]
        if math.isinf(K):
            theta = 1.0 / w - 1.0
            lp = (math.lgamma(n + 1) + ell * math.log(theta) - (math.lgamma(theta + n) - math.lgamma(theta))
                  - sum(math.log(j) for j in lam) - sum(math.lgamma(m + 1) for m in mult))
        else:
            if ell > K:
                continue
            if w >= 1.0 - 1e-12:
                alpha = 1e-9
            elif w * K <= 1 + 1e-12:
                alpha = 1e9
            else:
                alpha = (1 - w) / (w * K - 1)
            # number of count vectors with this multiset of nonzero parts, times DM probability of one vector
            lp = (math.lgamma(K + 1) - math.lgamma(K - ell + 1) - sum(math.lgamma(m + 1) for m in mult)
                  + math.lgamma(n + 1) - sum(math.lgamma(j + 1) for j in lam)
                  + math.lgamma(K * alpha) - math.lgamma(n + K * alpha)
                  + sum(math.lgamma(j + alpha) - math.lgamma(alpha) for j in lam))
        out.append((math.exp(lp), max(lam) if lam else 0, lam.count(max(lam)) if lam else 0))
    return out


def p_plu(k, p, rho, w, K):
    c = np.arange(k + 1)
    if rho <= 0:
        pc = stats.binom(k, p).pmf(c)
    else:
        pc = stats.betabinom(k, p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho).pmf(c)
    tot = 0.0
    for ci, pr in zip(c, pc):
        if ci == 0:
            continue
        n = k - ci
        if n == 0:
            tot += pr
            continue
        win = sum(q * (1.0 if ci > M else (1.0 / (1 + t) if ci == M else 0.0)) for q, M, t in wrong_dist(n, K, w))
        tot += pr * win
    return tot


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    rows = []
    W = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99]
    for k, K, p, rho in itertools.product(range(2, 12), [2, 3, 4, 9, math.inf], [0.2, 0.35, 0.5, 0.65, 0.8, 0.9],
                                          [0.0, 0.1, 0.3, 0.6]):
        ws = [w for w in W if math.isinf(K) or w >= 1.0 / K]
        vals = [p_plu(k, p, rho, w, K) for w in ws]
        c = np.arange(k + 1)
        pc = (stats.binom(k, p) if rho <= 0 else stats.betabinom(k, p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho)).pmf(c)
        maj = pc[c > k / 2].sum()
        lim1 = pc[c > k - c].sum() + 0.5 * pc[c == k - c].sum()
        rows.append(dict(k=k, K=K, p=p, rho=rho, n_w=len(ws), P_maj=maj, P_plu_min_w=vals[0], P_plu_max_w=vals[-1],
                         P1_ok=min(vals) >= maj - 1e-9,
                         P2_ok=all(b <= a + 1e-9 for a, b in zip(vals, vals[1:])),
                         max_increase=max([b - a for a, b in zip(vals, vals[1:])] + [0.0]),
                         P3_gap=abs(p_plu(k, p, rho, 1.0 - 1e-9, K) - lim1) if not math.isinf(K) else np.nan))
    df = pd.DataFrame(rows)
    table(df, "committee_model_checks")
    print(f"grid points: {len(df)}; P1 holds: {df.P1_ok.mean():.1%}; P2 holds: {df.P2_ok.mean():.1%}; "
          f"max violation of P2: {df.max_increase.max():.2e}; max P3 gap: {df.P3_gap.max():.2e}")
    if not df.P2_ok.all():
        print(df[~df.P2_ok].groupby(["K", "k"]).size().to_string())


if __name__ == "__main__":
    main()
