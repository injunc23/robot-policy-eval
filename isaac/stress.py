"""Stress conditions, assigned to equal blocks of environments within one run.

The levels were fixed before the full runs. Do not tune them to reach a target score.
"""
from dataclasses import dataclass

import torch

ENVS_PER_PATTERN = 8  # the crossing task repeats its log/bridge/flat assignment every 8 environments
PUSH_PERIOD = 45  # control steps between pushes: 1.5 s at 30 Hz


@dataclass(frozen=True)
class Condition:
    push: float = 0.0  # m/s, horizontal, random direction
    wide_start: bool = False


CONDITIONS = {
    "nominal": Condition(),
    "push_0.5": Condition(push=0.5),
    "push_1.0": Condition(push=1.0),
    "wide_start": Condition(wide_start=True),
    "wide_start+push_0.5": Condition(push=0.5, wide_start=True),
    "wide_start+push_1.0": Condition(push=1.0, wide_start=True),
}
LANE_SHARE = 0.8  # wide starts cover this share of the lane; normal starts stay within 0.43 m of its center
FLAT_START_RADIUS = 2.0  # m from the clearing's center; normally 0.2 m along each axis


class Stress:
    def __init__(self, env, seed):
        n, self.sim = env.num_envs, env.simulator
        if n % (ENVS_PER_PATTERN * len(CONDITIONS)):
            raise ValueError(f"num_envs must be a multiple of {ENVS_PER_PATTERN * len(CONDITIONS)}")
        self.index = (torch.arange(n, device=env.device) // ENVS_PER_PATTERN) % len(CONDITIONS)
        self.push = torch.tensor([c.push for c in CONDITIONS.values()], device=env.device)[self.index]
        self.random = torch.Generator(device=env.device).manual_seed(seed)
        self.phase = torch.randint(PUSH_PERIOD, (n,), device=env.device, generator=self.random)
        self._widen_starts(torch.tensor([c.wide_start for c in CONDITIONS.values()], device=env.device)[self.index])

    def _widen_starts(self, wide):
        """Move wide starts after the task has placed the character and before the simulator writes the pose."""
        from crossing_pilot import CROSSING_START_OFFSET, flat_slots
        from protomotions.simulator.isaaclab.simulator import IsaacLabSimulator
        write, sim = IsaacLabSimulator.reset_envs, self.sim
        x, center, direction, edge, half_width, *_ = sim.crossing_routes.unbind(dim=1)
        course = torch.stack((x, center - direction * (edge + CROSSING_START_OFFSET)), dim=1)

        def reset_envs(simulator, states, objects=None, env_ids=None):
            pos = states.root_pos
            draw = torch.rand((len(env_ids), 2), device=pos.device, generator=self.random)
            route = (pos[:, None, :2] - course).square().sum(dim=-1).argmin(dim=-1)
            # The task fails an attempt whose pelvis is within 0.16 m of the lane's edge.
            lateral = x[route] + (2 * draw[:, 0] - 1) * LANE_SHARE * (half_width[route] - 0.16)
            clearing = sim.flat_clearings[(pos[:, None, :2] - sim.flat_clearings).square().sum(dim=-1).argmin(dim=-1)]
            radius, angle = FLAT_START_RADIUS * draw[:, 0].sqrt(), 2 * torch.pi * draw[:, 1]
            is_flat, is_wide = flat_slots(env_ids), wide[env_ids]
            new_x = torch.where(is_flat, clearing[:, 0] + radius * angle.cos(), lateral)
            new_y = torch.where(is_flat, clearing[:, 1] + radius * angle.sin(), pos[:, 1])
            pos[:, 0] = torch.where(is_wide, new_x, pos[:, 0])
            pos[:, 1] = torch.where(is_wide, new_y, pos[:, 1])
            self.phase[env_ids] = torch.randint(PUSH_PERIOD, (len(env_ids),), device=pos.device, generator=self.random)
            write(simulator, states, objects, env_ids)

        IsaacLabSimulator.reset_envs = reset_envs

    def shove(self, age):
        ids = ((self.push > 0) & ((age + self.phase) % PUSH_PERIOD == PUSH_PERIOD - 1)).nonzero().flatten()
        if len(ids):
            angle = 2 * torch.pi * torch.rand(len(ids), device=ids.device, generator=self.random)
            linear = self.push[ids, None] * torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), dim=1)
            self.sim._apply_root_velocity_impulse(linear, torch.zeros_like(linear), ids)
