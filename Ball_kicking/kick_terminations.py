import math
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import RigidObject

def time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length

def torso_height_below(
    env: ManagerBasedRLEnv,
    minimum_height: float = 0.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    return robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] < minimum_height

def robot_out_of_bounds(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_distance: float = 3.0,
) -> torch.Tensor:
    ball = env.scene[ball_cfg.name]
    robot = env.scene[robot_cfg.name]
    distance = torch.norm(robot.data.root_pos_w[:, :2] - ball.data.root_pos_w[:, :2], dim=-1)
    return distance > max_distance

def ball_on_ground_timeout(
    env: ManagerBasedRLEnv,
    delay_s: float = 0.0,
    ground_height: float = 0.13,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    ball: RigidObject = env.scene[ball_cfg.name]
    if hasattr(env, "ball_radius"):
        ground_height = env.ball_radius + 0.01
    on_ground = ball.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] < ground_height

    if delay_s <= 0.0:
        return on_ground

    if not hasattr(env, "ball_ground_since"):
        env.ball_ground_since = torch.full((env.num_envs,), float("inf"), device=env.device)

    t = env.episode_length_buf.float()
    newly = on_ground & torch.isinf(env.ball_ground_since)
    env.ball_ground_since = torch.where(newly, t, env.ball_ground_since)
    return (t - env.ball_ground_since) >= math.ceil(delay_s / env.step_dt)
