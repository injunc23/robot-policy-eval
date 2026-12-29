"""Convert Isaac Lab rollouts (steps.npz + meta.json) to Parquet.

Writes steps/policy=<name>/terrain=<terrain>/part-<run>.parquet and one row per episode in
episodes/<run>.parquet, where <run> is the run folder's name. The episode table is small enough to commit.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BRIDGE_ROUTES = (18, 19)  # crossing_pilot.route_table: 18 log routes, then both bridge directions
OUTCOMES = ["success", "fall", "water", "outside_lane", "timeout"]


def load_steps(run: Path) -> tuple[pd.DataFrame, dict]:
    meta = json.loads((run / "meta.json").read_text())
    with np.load(run / "steps.npz") as z:
        raw = {k: z[k] for k in z.files}
    action = raw.pop("action").astype(np.float32)
    contacts = raw.pop("contacts")
    df = pd.DataFrame(raw)
    df["action_norm"] = np.linalg.norm(action, axis=1)
    df["feet_in_contact"] = contacts.reshape(-1, 2, 2).any(-1).sum(-1).astype(np.int8)
    df["speed"] = np.hypot(df.vel_x, df.vel_y)
    df["terrain"] = np.select([df.flat, df.route.isin(BRIDGE_ROUTES)], ["flat", "bridge"], "log")
    df["episode_id"] = (f"{meta["policy_name"]}-s{meta['seed']}-e" + df.env.astype(str) + "-" + df.episode.astype(str))
    names = np.array(meta.get("conditions", ["nominal"]))
    df["condition"] = names[raw.get("condition", np.zeros(len(df), int))]
    return df.sort_values(["env", "episode", "step"], ignore_index=True), meta


def summarize(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    g = df.groupby("episode_id", sort=False)
    first, last = g.first(), g.last()
    if not last.done.all():
        raise ValueError("Every recorded episode must run to its end.")
    if not (last[OUTCOMES].sum(axis=1) >= 1).all():
        raise ValueError("An episode ended without an outcome.")
    eps = last[["terrain", "condition", "env", "episode", "route", "direction"]].copy()
    # Failure flags can coincide; the first match in this order names the outcome.
    eps["outcome"] = last[OUTCOMES].idxmax(axis=1)
    eps["success"] = last.success
    # The later, stricter log rule. Other terrains have no stricter rule.
    eps["strict_success"] = last.success & ((last.terrain != "log") | (last.pelvis_cleared & last.both_feet_on_top))
    # Some reference clips start on the ground. Same thresholds as the task's own fall check.
    eps["valid_start"] = (first.upright >= 0.45) & (first.root_z >= 0.50)
    eps["phase"] = np.where(last.terrain == "flat", "flat", np.select(
        [last.progress < -last.edge, last.progress <= last.edge], ["approach", "on_obstacle"], "beyond"))
    eps["seconds"] = g.size() * meta["control_dt"]
    eps["start_distance"], eps["start_lateral"] = first.goal_distance, first.lateral
    eps["final_distance"] = last.goal_distance
    eps["mean_speed"], eps["mean_action_norm"] = g.speed.mean(), g.action_norm.mean()
    eps["policy"], eps["seed"] = meta["policy_name"], meta["seed"]
    eps["policy_version"] = meta["checkpoint_sha256"][:12]
    return eps.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    for run in a.runs:
        steps, meta = load_steps(run)
        eps = summarize(steps, meta)
        name = meta["policy_name"]
        for terrain, part in steps.groupby("terrain"):
            folder = a.out / "steps" / f"policy={name}" / f"terrain={terrain}"
            folder.mkdir(parents=True, exist_ok=True)
            part.drop(columns="terrain").to_parquet(folder / f"part-{run.name}.parquet", index=False)
        (a.out / "episodes").mkdir(parents=True, exist_ok=True)
        eps.to_parquet(a.out / "episodes" / f"{run.name}.parquet", index=False)
        print(f"{name}: {len(eps)} episodes, {len(steps)} steps")


if __name__ == "__main__":
    main()
