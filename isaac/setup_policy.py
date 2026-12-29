"""Build the crossing environment and load a real Forest Relay checkpoint in Isaac Lab.

Every checkpoint is evaluated on the same task definition, whatever rewards it was trained with.
"""
import hashlib
import os
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def closing(env):
    """Closing Isaac Sim can end the process with status 0 before Python reports an exception."""
    try:
        yield
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    env.close()


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(checkpoint: Path, assets: Path, num_envs: int, seed: int, launcher):
    import torch
    from controllers.forest_observations import bind_forest_terrain
    from crossing_pilot import CROSSING_SIMULATOR_TARGET, CrossingTerrainConfig, curriculum_log_meshes
    from lightning.fabric import Fabric
    from protomotions.launch.inference import create_inference_parser
    from protomotions.utils import component_builder
    from protomotions.utils.experiment_configs import load_experiment_configs_from_checkpoint
    from protomotions.utils.hydra_replacement import get_class
    from protomotions.utils.inference_utils import derive_inference_configs
    from recording_control import RecordingControlConfig

    motion = assets / "motion_for_trackers/soma23_bones_seed_mini.pt"
    prior = assets / "pretrained_models/gpc_prior/soma_bones/inference_last.ckpt"
    args = create_inference_parser().parse_args([
        "--checkpoint", str(checkpoint), "--motion-file", str(motion),
        "--simulator", "isaaclab", "--headless", "--num-envs", str(num_envs)])
    training = load_experiment_configs_from_checkpoint(checkpoint)
    # No recipe hooks: the recipe's inference hook would remove the crossing task.
    configs = derive_inference_configs(training, args, {
        "simulator.num_envs": num_envs, "simulator.headless": True,
        "motion_lib.motion_file": str(motion), "motion_lib.motion_file_shard_indices": None,
        "agent.pretrained_modules.prior.checkpoint_path": str(prior)}, [])
    configs.simulator._target_ = CROSSING_SIMULATOR_TARGET
    configs.env.max_episode_length = 100_000  # the task's own deadline ends episodes
    configs.env.control_components["target"] = RecordingControlConfig(
        tar_proximity_threshold=0.45, enable_fall_termination=False)
    bind_forest_terrain(configs.env)

    default_terrain = component_builder.build_terrain_from_config

    def build_terrain(config, n, device):
        if not isinstance(config, CrossingTerrainConfig):
            return default_terrain(config, n, device)
        # Import after the app starts: this module loads Isaac's USD libraries.
        from controllers.isaac_forest import ForestTerrain
        return ForestTerrain(config, device, num_envs=n, extra_parts=curriculum_log_meshes)

    component_builder.build_terrain_from_config = build_terrain
    fabric = Fabric(accelerator="gpu", devices=1)
    fabric.launch()
    app = launcher({"headless": True, "device": str(fabric.device), "multi_gpu": False, "livestream": 0}).app
    fabric.seed_everything(seed)
    env = component_builder.build_env_from_configs(configs, fabric.device, simulation_app=app)
    agent = get_class(configs.agent._target_)(
        config=configs.agent, env=env, fabric=fabric, root_dir=checkpoint.parent)
    agent.setup(training=False)
    agent.load(str(checkpoint), load_env=False, load_training_state=False, for_inference=True)
    agent.eval()
    env.simulator.crossing_ticks = 10**9  # curriculum finished: full-height logs, full start spread
    env.simulator.spawn_random.manual_seed(seed)
    torch.manual_seed(seed)
    return env, agent
