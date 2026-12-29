"""Offline evaluation: success by terrain with confidence intervals, failure modes, regression gate."""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    center = (p + z * z / (2 * n)) / d
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, center - margin), min(1.0, center + margin)


def drop_interval(k0: int, n0: int, k1: int, n1: int) -> tuple[float, float]:
    """95% interval for baseline rate minus candidate rate (Newcombe's Wilson-score method)."""
    p0, p1 = k0 / n0, k1 / n1
    (l0, u0), (l1, u1) = wilson(k0, n0), wilson(k1, n1)
    d = p0 - p1
    return d - math.hypot(p0 - l0, u1 - p1), d + math.hypot(u0 - p0, p1 - l1)


def evaluate(eps: pd.DataFrame, metric: str = "success") -> pd.DataFrame:
    rows = []
    for terrain, g in eps.groupby("terrain"):
        k, n = int(g[metric].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(terrain=terrain, episodes=n, successes=k, success_rate=k / n, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


def load_episodes(path: Path) -> tuple[pd.DataFrame, int]:
    """Episodes that began standing, and how many were dropped because the simulator spawned
    the character already on the ground."""
    eps = pd.read_parquet(path)
    return eps[eps.valid_start].reset_index(drop=True), int((~eps.valid_start).sum())


def failure_breakdown(eps: pd.DataFrame) -> pd.DataFrame:
    fails = eps[~eps.success]
    counts = fails.groupby(["terrain", "outcome", "phase"]).size().rename("failures").reset_index()
    counts["share_of_terrain_failures"] = counts.failures / counts.groupby("terrain").failures.transform("sum")
    return counts.sort_values(["terrain", "failures"], ascending=[True, False], ignore_index=True)


def gate(baseline: pd.DataFrame, candidate: pd.DataFrame, margin: float, metric: str = "success") -> pd.DataFrame:
    """Per-terrain check. FAIL: the drop is significant and larger than `margin`.
    UNSURE: too few episodes to rule out a drop larger than `margin`."""
    b, c = (evaluate(x, metric).set_index("terrain") for x in (baseline, candidate))
    if missing := set(b.index) - set(c.index):
        raise ValueError(f"The candidate has no episodes for {sorted(missing)}.")
    rows = []
    for terrain in b.index:
        k0, n0, k1, n1 = (int(v) for v in (b.successes[terrain], b.episodes[terrain],
                                           c.successes[terrain], c.episodes[terrain]))
        lo, hi = drop_interval(k0, n0, k1, n1)
        drop = k0 / n0 - k1 / n1
        verdict = "FAIL" if lo > 0 and drop > margin else "PASS" if hi <= margin else "UNSURE"
        rows.append(dict(terrain=terrain, baseline=k0 / n0, candidate=k1 / n1, drop=drop,
                         drop_lo=lo, drop_hi=hi, verdict=verdict))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="episode table of the policy under test")
    ap.add_argument("--baseline", type=Path, help="episode table of the released policy; enables the gate")
    ap.add_argument("--margin", type=float, default=0.05, help="largest acceptable drop in success rate")
    ap.add_argument("--metric", choices=["success", "strict_success"], default="success")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    eps, dropped = load_episodes(a.data)
    parts = [f"# Evaluation: {eps.policy.iloc[0]} ({eps.policy_version.iloc[0]})",
             f"{len(eps)} episodes. Excluded {dropped} that spawned already on the ground."]
    for title, metric in (("Success by terrain", "success"), ("Strict success by terrain", "strict_success")):
        parts.append(f"## {title}\n\n" + evaluate(eps, metric).to_markdown(index=False, floatfmt=".3f"))
    parts.append("## Failures\n\n" + failure_breakdown(eps).to_markdown(index=False, floatfmt=".3f"))
    failed = False
    if a.baseline:
        base, _ = load_episodes(a.baseline)
        result = gate(base, eps, a.margin, a.metric)
        failed = (result.verdict == "FAIL").any()
        parts.append(f"## Gate against {base.policy.iloc[0]} ({a.metric}, margin {a.margin:.0%})\n\n"
                     + result.to_markdown(index=False, floatfmt=".3f"))
    report = "\n\n".join(parts) + "\n"
    print(report)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(report)
    if failed:
        sys.exit("REGRESSION GATE FAILED")


if __name__ == "__main__":
    main()
