import json

import numpy as np

from src.ingest import OUTCOMES, load_steps, summarize


def write_run(folder):
    """Two log episodes of two steps: one success, one that spawned on the ground."""
    n = 4
    data = {k: np.zeros(n, np.float32) for k in ("vel_x", "vel_y", "lateral", "goal_distance")}
    data |= {k: np.zeros(n, bool) for k in (*OUTCOMES, "flat", "pelvis_cleared", "both_feet_on_top")}
    data |= dict(env=np.array([0, 1, 0, 1]), episode=np.zeros(n, int), step=np.array([0, 0, 1, 1]),
                 route=np.zeros(n, int), direction=np.ones(n), edge=np.full(n, 0.3),
                 progress=np.array([-1.0, -1.0, 1.5, -1.0]), upright=np.array([1.0, 0.0, 1.0, 0.0]),
                 root_z=np.array([0.9, 0.2, 0.9, 0.2]), done=np.array([False, False, True, True]),
                 action=np.ones((n, 66), np.float16), contacts=np.ones((n, 4), bool))
    data["success"][2] = data["fall"][3] = True
    np.savez(folder / "steps.npz", **data)
    (folder / "meta.json").write_text(json.dumps(
        {"policy_name": "p", "seed": 1, "control_dt": 0.5, "checkpoint_sha256": "a" * 64}))


def test_episode_summary(tmp_path):
    write_run(tmp_path)
    eps = summarize(*load_steps(tmp_path)).set_index("env")
    assert eps.outcome.to_dict() == {0: "success", 1: "fall"}
    assert eps.phase.to_dict() == {0: "beyond", 1: "approach"}
    assert eps.valid_start.to_dict() == {0: True, 1: False}
    assert eps.seconds.tolist() == [1.0, 1.0] and not eps.strict_success.any()
