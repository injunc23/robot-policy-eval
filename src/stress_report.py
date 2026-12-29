"""Success by stress condition and terrain, for one or more policies."""
import argparse
from pathlib import Path

import pandas as pd

from .eval import evaluate, load_episodes

ORDER = ["nominal", "push_0.5", "push_1.0", "wide_start", "wide_start+push_0.5", "wide_start+push_1.0"]


def table(eps: pd.DataFrame) -> pd.DataFrame:
    """One row per condition, one column per terrain: success rate, 95% interval and attempts."""
    cells = {}
    for condition, group in eps.groupby("condition"):
        for r in evaluate(group).itertuples():
            text = f"{r.success_rate:.0%} [{r.ci_lo:.0%}, {r.ci_hi:.0%}], n={r.episodes}"
            cells.setdefault(condition, {})[r.terrain] = text
    return pd.DataFrame(cells).T.reindex([c for c in ORDER if c in cells])[["flat", "log", "bridge"]].fillna("–")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tables", type=Path, nargs="+", help="episode tables from stress runs")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    loaded = [load_episodes(p) for p in a.tables]
    eps = pd.concat([e for e, _ in loaded])
    dropped = sum(d for _, d in loaded)
    parts = [f"# Stress test\n\n{len(eps)} attempts. Excluded {dropped} that spawned already on the ground."]
    parts += [f"## {name}\n\n{table(group).to_markdown()}" for name, group in eps.groupby("policy")]
    report = "\n\n".join(parts) + "\n"
    print(report)
    if a.out:
        a.out.write_text(report)


if __name__ == "__main__":
    main()
