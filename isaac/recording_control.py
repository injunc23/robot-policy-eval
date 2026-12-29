"""Crossing task that exposes per-environment outcomes and physics for logging.

Terminal success is the crossing task's original rule: both feet pass over the crest, land beyond
it, and the character settles upright at the goal. `strict` additionally tracks the later step-on
rule (pelvis clears the crest, and both feet bear weight on top at once) without ending episodes on it.
"""
from dataclasses import dataclass

import torch
from adapters.soma import ROOT_HEIGHT
from crossing_pilot import OUTCOMES, CrossingControl, CrossingControlConfig


@dataclass
class RecordingControlConfig(CrossingControlConfig):
    _target_: str = "recording_control.RecordingControl"


class RecordingControl(CrossingControl):
    def __init__(self, config, inputs):
        super().__init__(config, inputs)
        self.previous_pelvis = self.state.add("previous_pelvis", (3,), torch.float, 0)
        self.pelvis_cleared = self.state.add("pelvis_cleared", (), torch.bool, False)
        self.both_feet_on_top = self.state.add("both_feet_on_top", (), torch.bool, False)
        self.record = {}

    def reset_rows(self, env_ids, state):
        super().reset_rows(env_ids, state)
        self.previous_pelvis[env_ids] = state.rigid_body_pos[:, self.inputs.robot.anchor_body_index]

    def advance(self, state):
        anchor = self.inputs.robot.anchor_body_index
        pos = state.rigid_body_pos[:, anchor].clone()
        vel = state.rigid_body_vel[:, anchor]
        x, center, direction, edge, width, height, bridge = self.routes[self.route_ids].unbind(dim=1)
        progress = (pos[:, 1] - center) * direction
        is_log = ~(bridge.bool() | self.flat)
        crosses, crest = self._log_crest_pose(pos, progress, center, direction)
        self.pelvis_cleared.logical_or_(
            is_log & crosses & ((crest[:, 0] - x).abs() <= width - 0.16)
            & (crest[:, 2] >= height + ROOT_HEIGHT - self.config.log_pelvis_height_tolerance))
        on_top = self._feet_on_log(state, x, center, edge, width, height).all(dim=-1)
        self.both_feet_on_top.logical_or_(is_log & on_top)
        metrics = super().advance(state)
        self.record.update(
            root_x=pos[:, 0], root_y=pos[:, 1], root_z=pos[:, 2],
            vel_x=vel[:, 0], vel_y=vel[:, 1], vel_z=vel[:, 2],
            progress=progress, edge=edge, lateral=pos[:, 0] - x, direction=direction,
            upright=1 - 2 * state.rigid_body_rot[:, anchor, :2].square().sum(dim=-1),
            goal_distance=(pos[:, :2] - self.tar_pos[:, :2]).norm(dim=-1),
            contacts=state.rigid_body_contacts[:, self.foot_links],
            route=self.route_ids, flat=self.flat, maneuver=torch.where(
                bridge.bool(), self.deck_reached, self.feet_cleared.all(dim=-1)),
            landed=self.landed, pelvis_cleared=self.pelvis_cleared,
            both_feet_on_top=self.both_feet_on_top)
        self.record = {k: v.clone() for k, v in self.record.items()}
        return metrics

    def _metrics(self, log, bridge, events, *args):
        named = dict(events)
        self.record.update({name: named[name] for name in OUTCOMES})
        return super()._metrics(log, bridge, events, *args)
