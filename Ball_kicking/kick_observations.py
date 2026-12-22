import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation, RigidObject

def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_xyz = q[..., 1:]
    t = 2.0 * torch.linalg.cross(q_xyz, v, dim=-1)
    return v - q[..., :1] * t + torch.linalg.cross(q_xyz, t, dim=-1)

def base_linear_velocity(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    return quat_apply_inverse(robot.data.root_quat_w, robot.data.root_link_lin_vel_w)

def base_angular_velocity(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    return quat_apply_inverse(robot.data.root_quat_w, robot.data.root_ang_vel_w)

def projected_gravity(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    gravity = env.effective_gravity if hasattr(env, "effective_gravity") else robot.data.GRAVITY_VEC_W
    return quat_apply_inverse(robot.data.root_quat_w, gravity.expand_as(robot.data.root_pos_w))

def joint_position_rel(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    return robot.data.joint_pos - robot.data.default_joint_pos

def joint_velocity(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    return robot.data.joint_vel

def last_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.action_manager.action

def ball_position_in_robot_frame(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    noise_ratio: float = 0.0,
) -> torch.Tensor:
    ball: RigidObject = env.scene[ball_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    rel_pos_w = ball.data.root_pos_w - robot.data.root_pos_w
    rel_pos_b = quat_apply_inverse(robot.data.root_quat_w, rel_pos_w)

    if noise_ratio > 0.0:
        distance = torch.linalg.vector_norm(rel_pos_b, dim=-1, keepdim=True)
        noise = torch.empty_like(rel_pos_b).uniform_(-noise_ratio, noise_ratio)
        rel_pos_b = rel_pos_b + noise * distance

    return rel_pos_b

def ball_linear_velocity_in_robot_frame(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    ball: RigidObject = env.scene[ball_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    rel_vel_w = ball.data.root_lin_vel_w - robot.data.root_link_lin_vel_w
    rel_vel_w[:, :2] = 0.0
    return quat_apply_inverse(robot.data.root_quat_w, rel_vel_w)
    # return torch.zeros((env.num_envs, 3), device=env.device)

def feet_position_in_robot_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot",
        body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
        preserve_order=True,
    ),
) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]

    if isinstance(robot_cfg.body_ids, slice) and robot_cfg.body_names:
        robot_cfg.resolve(env.scene)
    feet_pos_w = robot.data.body_pos_w[:, robot_cfg.body_ids, :]
    rel_pos_w = feet_pos_w - robot.data.root_pos_w.unsqueeze(1)
    root_quat = robot.data.root_quat_w.unsqueeze(1)

    return quat_apply_inverse(root_quat, rel_pos_w).flatten(1)

def swing_phase(
    env: ManagerBasedRLEnv,
    period: float = 0.6,
    enabled: bool = True,
    use_episode_mask: bool = False,
) -> torch.Tensor:
    if not enabled:
        return torch.zeros((env.num_envs, 1), device=env.device)

    steps_per_cycle = round(period / env.step_dt)
    phase = torch.remainder(env.episode_length_buf, steps_per_cycle)
    if use_episode_mask and hasattr(env, "phase_off"):
        phase = phase.masked_fill(env.phase_off, 0)
    return (phase.float() / steps_per_cycle).unsqueeze(1)

def last_contact_foot(env: ManagerBasedRLEnv) -> torch.Tensor:
    if not hasattr(env, "last_contact_foot"):
        env.last_contact_foot = torch.zeros((env.num_envs, 2), device=env.device)

    return env.last_contact_foot

def ball_detection_status(env: ManagerBasedRLEnv) -> torch.Tensor:
    if not hasattr(env, "ball_detection_status"):
        env.ball_detection_status = torch.zeros((env.num_envs, 2), device=env.device)
        env.ball_detection_status[:, 0] = 1.0

    return env.ball_detection_status
