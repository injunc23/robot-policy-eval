"""Run a checkpoint in Isaac Lab and log rollouts as npz (converted by `python -m src.ingest`).

Each environment contributes its FIRST K episodes. Stopping at a fixed time instead would
over-count short episodes, and falls are short.
"""
import argparse
import json
import time
from pathlib import Path

from protomotions.utils.simulator_imports import import_simulator_before_torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--policy-name", required=True)
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--episodes-per-env", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-obs", type=int, default=2048, help="policy inputs to keep for export and benchmarks")
    ap.add_argument("--stress", action="store_true", help="run the conditions in stress.py")
    a = ap.parse_args()

    launcher = import_simulator_before_torch("isaaclab")
    import numpy as np
    import torch
    from export_policy import make_module
    from setup_policy import build, closing, sha256
    from stress import CONDITIONS, Stress

    env, agent = build(a.checkpoint, a.assets, a.num_envs, a.seed, launcher)
    with closing(env):
        control = env.control_manager.components["target"]
        keys = None
        steps, obs_bank = [], []
        episode = torch.zeros(a.num_envs, dtype=torch.long, device=env.device)
        age = torch.zeros_like(episode)
        started = time.time()
        stress = Stress(env, a.seed) if a.stress else None
        # The same policy with a KV cache, which export_policy.py checks against the original.
        fast = None
        tokens = agent.model._actor.prior_with_peft.base_prior.num_tokens
        with torch.no_grad():
            env.reset()
            agent.model.reset_rollout_context(env_ids=torch.arange(a.num_envs, device=env.device))
            tick = 0
            while (episode < a.episodes_per_env).any():
                agent.pre_collect_step(tick)
                td = agent.obs_dict_to_tensordict(agent.add_agent_info_to_obs(env.get_obs()))
                if keys is None:
                    keys = {k: tuple(v.shape[1:]) for k, v in td.items()}
                    print("observations", keys, flush=True)
                if tick % 7 == 0 and sum(len(o["task_obs"]) for o in obs_bank) < a.save_obs:
                    obs_bank.append({k: v[::4].clone().cpu() for k, v in td.items()})
                # Taken before the step: these are the action's true start conditions.
                if stress:
                    fast = fast or make_module(agent.model._actor, list(keys), [w for (w,) in keys.values()], True)
                    noise = torch.rand((a.num_envs, tokens), device=env.device)
                    action = fast(torch.cat(list(td.values()), dim=1), noise)
                    stress.shove(age)
                else:
                    action = agent.inference_step(td)[agent.model.deployable_action_key].clone()
                recorded = episode < a.episodes_per_env
                _, _, dones, _, _ = env.step(action)
                row = {k: v for k, v in control.record.items()}
                row.update(env=torch.arange(a.num_envs, device=env.device), episode=episode, step=age,
                           action=action.half(), done=dones.bool())
                if stress:
                    row["condition"] = stress.index
                steps.append({k: v[recorded].cpu().numpy() for k, v in row.items()})
                age = age + 1
                ids = dones.nonzero().flatten()
                if len(ids):
                    episode = episode.clone()
                    episode[ids] += 1
                    age[ids] = 0
                    env.reset(ids)
                    agent.model.reset_rollout_context(env_ids=ids)
                tick += 1
                if tick % 100 == 0:
                    print(f"tick {tick} finished={int(episode.clamp(max=a.episodes_per_env).sum())} "
                          f"{tick / (time.time() - started):.1f} it/s", flush=True)
        a.out.mkdir(parents=True, exist_ok=True)
        np.savez(a.out / "steps.npz", **{k: np.concatenate([s[k] for s in steps]) for k in steps[0]})
        torch.save({k: torch.cat([o[k] for o in obs_bank])[:a.save_obs] for k in keys}, a.out / "obs.pt")
        (a.out / "meta.json").write_text(json.dumps(dict(
            policy_name=a.policy_name, checkpoint_sha256=sha256(a.checkpoint), seed=a.seed,
            num_envs=a.num_envs, episodes_per_env=a.episodes_per_env, control_dt=env.dt,
            observations={k: list(v) for k, v in keys.items()}, collected_at=time.time(),
            conditions=list(CONDITIONS) if stress else ["nominal"],
            simulator="Isaac Lab", wall_seconds=time.time() - started), indent=2))
        print("saved", a.out, flush=True)


if __name__ == "__main__":
    from protomotions.launch.startup import run_reporting_failures
    run_reporting_failures(main)
