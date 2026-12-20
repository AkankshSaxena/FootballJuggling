from __future__ import annotations
import torch
import math
from typing import TYPE_CHECKING
import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

from . import kick_swing

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# Regularization
def termination_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.reset_terminated.float()


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward zero base XY velocity."""
    robot: Articulation = env.scene[robot_cfg.name]
    v_xy = robot.data.root_lin_vel_w[:, :2]
    err = torch.sum(torch.square(v_xy), dim=1)
    return torch.exp(-err / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    std: float,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward zero yaw rate."""
    robot: Articulation = env.scene[robot_cfg.name]
    err = torch.square(robot.data.root_ang_vel_w[:, 2])
    return torch.exp(-err / std**2)


def lin_vel_z_l2(
    env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize vertical base velocity."""
    robot: Articulation = env.scene[robot_cfg.name]
    return torch.square(robot.data.root_lin_vel_b[:, 2])


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize foot XY velocity while that foot is in ground contact."""
    cs: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    contacts = (
        cs.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)


# Stability
def ball_robot_dist_reward(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    kick_range: float = 0.0,
    std: float = 1.0,
) -> torch.Tensor:
    ball: RigidObject = env.scene[ball_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    dist = torch.norm(
        robot.data.root_pos_w[:, :2] - ball.data.root_pos_w[:, :2], dim=-1
    )
    log = env.extras.setdefault("log", {})
    log["debug/robot_ball_dist"] = dist.mean().item()
    return torch.clamp(torch.exp(-torch.square(dist - kick_range) / std**2), max=0.655)


def one_foot_ground_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward having 1 foot on the ground."""
    cs: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = (
        cs.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
    )
    return (forces > force_threshold).any(dim=1).float()


def foot_swing_knee_extend(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot",
        body_names=[
            "left_hip_pitch_link", "left_ankle_roll_link",
            "right_hip_pitch_link", "right_ankle_roll_link",
        ],
        preserve_order=True,
    ),
    h: float = 0.7874,
    h_prime: float = 0.80,
    theta_max_deg: float = 60.0,
    swing_time: float = 0.8,
    period: float = 1.2,
    std: float = 0.15,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg(
        "contact_forces",
        body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
        preserve_order=True,
    ),
    ankle_height_at_rest: float = 0.035,
    lateral_tolerance: float = 0.025,
) -> torch.Tensor:
    """Track hip-relative X and Y and ground-relative Z throughout the swing cycle."""
    robot: Articulation = env.scene[asset_cfg.name]
    t = env.episode_length_buf.float() * env.step_dt
    t_cycle = torch.remainder(t, period)
    theta = kick_swing.swing_theta(env, theta_max_deg, swing_time, period)

    theta_c = math.acos(h / h_prime)
    phase1 = theta <= theta_c

    x_target = torch.where(phase1, h * torch.tan(theta), h_prime * torch.sin(theta))
    # The G1 ankle-roll origin is about 3.5 cm above the floor with a flat foot.
    # Add the arc's lift to that fixed height so lowering the hip cannot fake lift.
    z_target = torch.where(
        phase1,
        torch.full_like(theta, ankle_height_at_rest),
        ankle_height_at_rest + h - h_prime * torch.cos(theta),
    )

    body_pos_w = robot.data.body_pos_w[:, asset_cfg.body_ids, :]
    rel_w = body_pos_w[:, 1::2, :] - body_pos_w[:, ::2, :]
    yaw_quat = math_utils.yaw_quat(robot.data.root_quat_w)
    leg_yaw = yaw_quat[:, None, :].expand(-1, rel_w.shape[1], -1)
    ankle_from_hip = math_utils.quat_apply_inverse(leg_yaw.reshape(-1, 4), rel_w.reshape(-1, 3)).reshape_as(rel_w)
    lateral_positions = ankle_from_hip[:, :, 1]
    if not hasattr(env, "swing_start_y"):
        env.swing_start_y = lateral_positions.clone()
    else:
        starting = env.episode_length_buf <= 1
        env.swing_start_y = torch.where(starting[:, None], lateral_positions, env.swing_start_y)

    idx = torch.arange(env.num_envs, device=env.device)
    rel_b = ankle_from_hip[idx, env.leg_cmd]
    ankle_height = body_pos_w[idx, 2 * env.leg_cmd + 1, 2] - env.scene.env_origins[:, 2]

    y_target = env.swing_start_y[idx, env.leg_cmd]
    y_deviation = (rel_b[:, 1] - y_target).abs()
    y_excess = (y_deviation - lateral_tolerance).clamp_min(0.0)
    normalized_error = (
        ((rel_b[:, 0] - x_target) / std).square()
        + (y_excess / lateral_tolerance).square()
        + ((ankle_height - z_target) / std).square()
    )

    if not hasattr(env, "max_swing_x_actual"):
        env.max_swing_x_actual = torch.full((env.num_envs,), -1e9, device=env.device)
        env.max_swing_y_actual = torch.full((env.num_envs,), -1e9, device=env.device)
        env.max_swing_z_actual = torch.full((env.num_envs,), -1e9, device=env.device)
        env.max_swing_theta = torch.full((env.num_envs,), -1e9, device=env.device)

    reset_env_ids = env.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if len(reset_env_ids) > 0:
        env.max_swing_x_actual[reset_env_ids] = -1e9
        env.max_swing_y_actual[reset_env_ids] = -1e9
        env.max_swing_z_actual[reset_env_ids] = -1e9
        env.max_swing_theta[reset_env_ids] = -1e9
    env.max_swing_x_actual = torch.maximum(env.max_swing_x_actual, rel_b[:, 0])
    env.max_swing_y_actual = torch.maximum(env.max_swing_y_actual, rel_b[:, 1])
    env.max_swing_z_actual = torch.maximum(env.max_swing_z_actual, ankle_height)
    env.max_swing_theta = torch.maximum(env.max_swing_theta, theta)

    log = env.extras.setdefault("log", {})
    cs: ContactSensor = env.scene.sensors[sensor_cfg.name]
    grounded = (
        cs.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1).max(dim=1)[0] > 1.0
    )
    airborne = ~grounded
    active_swing = t_cycle < swing_time
    commanded_airborne = airborne[idx, env.leg_cmd]
    log["debug/commanded_left_fraction"] = (env.leg_cmd == 0).float().mean().item()
    log["debug/left_foot_airborne_fraction"] = airborne[:, 0].float().mean().item()
    log["debug/right_foot_airborne_fraction"] = airborne[:, 1].float().mean().item()
    log["debug/commanded_swing_airborne_fraction"] = (
        (commanded_airborne & active_swing).float().sum()
        / active_swing.float().sum().clamp(min=1.0)).item()
    log["debug/swing_theta_deg"] = math.degrees(theta.mean().item())
    log["debug/swing_x_target"] = x_target.mean().item()
    log["debug/swing_x_actual"] = rel_b[:, 0].mean().item()
    log["debug/swing_z_target"] = z_target.mean().item()
    log["debug/swing_z_actual"] = ankle_height.mean().item()
    log["debug/swing_y_actual"] = rel_b[:, 1].mean().item()
    log["debug/swing_y_abs_error"] = y_deviation.mean().item()
    log["debug/swing_y_outside_tolerance_fraction"] = (y_deviation > lateral_tolerance).float().mean().item()
    log["debug/swing_x_actual_mean_max"] = env.max_swing_x_actual.mean().item()
    log["debug/swing_y_actual_mean_max"] = env.max_swing_y_actual.mean().item()
    log["debug/swing_z_actual_mean_max"] = env.max_swing_z_actual.mean().item()
    log["debug/swing_theta_mean_max_deg"] = math.degrees(
        env.max_swing_theta.mean().item()
    )

    return torch.exp(-normalized_error)


# Juggling
def _filtered_contact_force_mag(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg
) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_cfg.name]
    forces = sensor.data.force_matrix_w_history  # (N, history, 1, 1, 3)
    return torch.norm(forces, dim=-1).sum(dim=-1).max(dim=1)[0].squeeze(-1)


def ball_foot_contact_reward(
    env: ManagerBasedRLEnv,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    min_peak_force: float = 100.0,
    min_ball_vel_z: float = 3.0,
    min_kick_interval_s: float = 0.5,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot",
        body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
        preserve_order=True,
    ),
    require_commanded_leg: bool = False,
) -> torch.Tensor:
    left_force = _filtered_contact_force_mag(env, left_sensor_cfg)
    right_force = _filtered_contact_force_mag(env, right_sensor_cfg)
    left_contact = left_force > min_peak_force
    right_contact = right_force > min_peak_force
    any_contact = left_contact | right_contact

    if not hasattr(env, "prev_ball_contact"):
        env.prev_ball_contact = torch.zeros(
            env.num_envs, dtype=torch.bool, device=env.device
        )
    new_contact = any_contact & (~env.prev_ball_contact)
    env.prev_ball_contact = any_contact.clone()
    current_contact_foot = torch.stack(
        [left_contact.float(), right_contact.float()], dim=1
    )
    if not hasattr(env, "last_contact_foot"):
        env.last_contact_foot = torch.zeros(
            (env.num_envs, 2), device=env.device, dtype=torch.float32
        )
    env.last_contact_foot = torch.where(
        any_contact.unsqueeze(-1).expand_as(current_contact_foot),
        current_contact_foot,
        env.last_contact_foot,
    )
    ball: RigidObject = env.scene["ball"]
    ball_going_up = ball.data.root_lin_vel_w[:, 2] > min_ball_vel_z

    t = env.episode_length_buf.float() * env.step_dt
    if not hasattr(env, "last_kick_time"):
        env.last_kick_time = torch.full((env.num_envs,), -1e9, device=env.device)
    refractory_ok = (t - env.last_kick_time) >= min_kick_interval_s

    scored = new_contact & ball_going_up & refractory_ok
    env.last_kick_time = torch.where(scored, t, env.last_kick_time)

    if not hasattr(env, "contact_count"):
        env.contact_count = torch.zeros(env.num_envs, device=env.device)
    env.contact_count += scored.float()

    for name in ("left_kick_count", "right_kick_count", "correct_leg_kick_count", "single_foot_kick_count"):
        if not hasattr(env, name):
            setattr(env, name, torch.zeros(env.num_envs, device=env.device))
    single_scored = scored & (left_contact ^ right_contact)
    env.left_kick_count += (single_scored & left_contact).float()
    env.right_kick_count += (single_scored & right_contact).float()
    env.single_foot_kick_count += single_scored.float()
    rewarded = scored
    if require_commanded_leg or hasattr(env, "leg_cmd"):
        correct_leg = torch.where(env.leg_cmd == 0, left_contact, right_contact)
        correct_leg_scored = single_scored & correct_leg
        env.correct_leg_kick_count += correct_leg_scored.float()
        if require_commanded_leg:
            rewarded = correct_leg_scored

    log = env.extras.setdefault("log", {})
    peak = torch.maximum(left_force, right_force)
    contacting = peak > 0.5
    log["debug/contact_peak_force_max"] = peak.max().item()
    log["debug/contact_peak_force_mean"] = (
        peak[contacting].mean().item() if contacting.any() else 0.0
    )
    log["debug/new_ball_contacts"] = new_contact.float().sum().item()
    log["debug/scored_kicks"] = scored.float().sum().item()
    log["debug/rewarded_kicks"] = rewarded.float().sum().item()
    log["debug/left_kick_count"] = env.left_kick_count.mean().item()
    log["debug/right_kick_count"] = env.right_kick_count.mean().item()
    log["debug/correct_leg_kick_fraction"] = (env.correct_leg_kick_count.sum() / env.single_foot_kick_count.sum().clamp(min=1.0)).item()
    robot: Articulation = env.scene[robot_cfg.name]
    ids = robot_cfg.body_ids
    ankle_pos_w = robot.data.body_pos_w[:, ids, :]  # (N, 2, 3)  [left, right]
    ankle_quat_w = robot.data.body_quat_w[:, ids, :]  # (N, 2, 4)

    idx = torch.arange(env.num_envs, device=env.device)
    sel = right_contact.long()  # 0=left, 1=right
    a_pos = ankle_pos_w[idx, sel]
    a_quat = ankle_quat_w[idx, sel]

    rel_foot = math_utils.quat_apply_inverse(a_quat, ball.data.root_pos_w - a_pos)

    m = scored & (left_contact ^ right_contact)
    if m.any():
        log["debug/kick_offset_x"] = rel_foot[m, 0].mean().item()
        log["debug/kick_offset_y"] = rel_foot[m, 1].mean().item()
        log["debug/kick_offset_z"] = rel_foot[m, 2].mean().item()
        log["debug/kick_offset_n"] = m.float().sum().item()

    return rewarded.float()


def ball_illegal_contact_penalty(
    env: ManagerBasedRLEnv,
    illegal_sensor_cfgs: list[SceneEntityCfg],
    force_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize ball contact on any non-foot body."""
    illegal_contact = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    log = env.extras.setdefault("log", {})
    for cfg in illegal_sensor_cfgs:
        force = _filtered_contact_force_mag(env, cfg)
        log[f"debug/illegal_force_{cfg.name}"] = force.max().item()
        illegal_contact = illegal_contact | (force > force_threshold)
    return illegal_contact.float()


def apex_height_reward(
    env: ManagerBasedRLEnv,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    apex_min: float = 0.5,
    apex_max: float = 2.0,
) -> torch.Tensor:
    ball: RigidObject = env.scene[ball_cfg.name]
    ball_pos_z = ball.data.root_pos_w[:, 2]
    ball_vel_z = ball.data.root_lin_vel_w[:, 2]

    log = env.extras.setdefault("log", {})
    log["debug/ball_vel_xy"] = (
        torch.norm(ball.data.root_lin_vel_w[:, :2], dim=-1).mean().item()
    )

    if not hasattr(env, "ball_prev_vel_z"):
        env.ball_prev_vel_z = torch.zeros(env.num_envs, device=env.device)
    at_apex = (env.ball_prev_vel_z > 0.0) & (ball_vel_z <= 0.0)
    env.ball_prev_vel_z = ball_vel_z.clone()

    within_bounds = (ball_pos_z >= apex_min) & (ball_pos_z <= apex_max)
    return (at_apex & within_bounds).float()


# Logging
def log_kinematics(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot",
        body_names=[
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_knee_link",
            "right_knee_link",
            "right_hip_pitch_link",
        ],
        preserve_order=True,
    ),
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    robot: Articulation = env.scene[robot_cfg.name]
    ids = robot_cfg.body_ids
    if not getattr(env, "_log_kinematics_order_checked", False):
        expected = [
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_knee_link",
            "right_knee_link",
            "right_hip_pitch_link",
        ]
        # resolved = [robot.data.body_names[i] for i in ids]
        resolved = list(robot_cfg.body_names)

        assert resolved == expected, (
            "log_kinematics body order mismatch — set preserve_order=True on the "
            f"robot_cfg. expected {expected}, got {resolved}"
        )
        env._log_kinematics_order_checked = True

    pos_w = robot.data.body_pos_w[:, ids, :]  # (N, 5, 3)
    root_to = pos_w - robot.data.root_pos_w.unsqueeze(1)
    yaw = (
        math_utils.yaw_quat(robot.data.root_quat_w)
        .unsqueeze(1)
        .expand(-1, pos_w.shape[1], -1)
    )
    pos_b = math_utils.quat_apply_inverse(yaw, root_to)  # (N, 5, 3)

    log = env.extras.setdefault("log", {})

    channel_names = ["left_foot", "right_foot", "left_knee", "right_knee"]
    for i, nm in enumerate(channel_names):
        log[f"debug/{nm}_x"] = pos_b[:, i, 0].mean().item()
        log[f"debug/{nm}_y"] = pos_b[:, i, 1].mean().item()
        log[f"debug/{nm}_z"] = pos_b[:, i, 2].mean().item()
    log["debug/hip_z"] = pos_w[:, 4, 2].mean().item()

    ball: RigidObject = env.scene[ball_cfg.name]
    rel = ball.data.root_pos_w - robot.data.root_pos_w
    ball_b = math_utils.quat_apply_inverse(
        math_utils.yaw_quat(robot.data.root_quat_w), rel
    )
    log["debug/ball_x"] = ball_b[:, 0].mean().item()
    log["debug/ball_y"] = ball_b[:, 1].mean().item()
    log["debug/ball_z"] = ball_b[:, 2].mean().item()

    return torch.zeros(env.num_envs, device=env.device)


def _peak_contact_vec(env, sensor_cfg):
    """(force_vec_at_peak (N,3), peak_mag (N,)) for a single-body ball-filtered sensor."""
    f = env.scene[sensor_cfg.name].data.force_matrix_w_history  # (N, hist, 1, 1, 3)
    f = f[:, :, 0, 0, :]  # (N, hist, 3)
    mag = f.norm(dim=-1)  # (N, hist)
    peak_mag, idx = mag.max(dim=1)  # (N,), (N,)
    vec = f[torch.arange(f.shape[0], device=f.device), idx]  # (N, 3) force at peak step
    return vec, peak_mag


def ball_xy_force_penalty(
    env: ManagerBasedRLEnv,
    sensor_cfgs: list[SceneEntityCfg],
    force_threshold: float = 0.1,
    lateral_force_tolerance: float | None = None,
) -> torch.Tensor:
    """Penalize horizontal contact force, with an optional Y-only deadband."""
    total = torch.zeros(env.num_envs, device=env.device)

    for cfg in sensor_cfgs:
        vec, mag = _peak_contact_vec(env, cfg)
        if lateral_force_tolerance is None:
            force = vec[:, :2].norm(dim=-1)
        else:
            force = (vec[:, 1].abs() - lateral_force_tolerance).clamp_min(0.0)

        fraction = force / (mag + 1e-6)
        total += torch.where(
            mag > force_threshold, fraction, torch.zeros_like(fraction)
        )

    env.extras.setdefault("log", {})["debug/ball_xy_force_frac"] = total.mean().item()
    return total


def track_ball_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    lateral_speed_tolerance: float | None = None,
) -> torch.Tensor:
    """Reward low horizontal speed, with an optional Y-only deadband."""
    ball = env.scene[ball_cfg.name]
    vel_xy = ball.data.root_lin_vel_w[:, :2]
    speed_xy = vel_xy.norm(dim=-1)

    if lateral_speed_tolerance is None:
        error = speed_xy.square()
    else:
        excess_y = (vel_xy[:, 1].abs() - lateral_speed_tolerance).clamp_min(0.0)
        error = excess_y.square()

    env.extras.setdefault("log", {})["debug/ball_vel_xy_mag"] = speed_xy.mean().item()
    return torch.exp(-error / std**2)


def track_ball_pos_xy_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    reach: float = 0.0,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
) -> torch.Tensor:
    """Reward the ball staying near its spawn anchor."""
    ball: RigidObject = env.scene[ball_cfg.name]
    anchor = getattr(env, "ball_anchor_xy", None)
    if anchor is None:
        return torch.ones(env.num_envs, device=env.device)
    d = torch.norm(ball.data.root_pos_w[:, :2] - anchor, dim=1)
    excess = torch.clamp(d - reach, min=0.0)
    env.extras.setdefault("log", {})["debug/ball_pos_xy_drift"] = d.mean().item()
    return torch.exp(-torch.square(excess) / std**2)


def alternate_foot_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """+1 when a scored kick uses a different foot than the previous scored kick."""
    n, dev = env.num_envs, env.device
    if not hasattr(env, "contact_count") or not hasattr(env, "last_contact_foot"):
        return torch.zeros(n, device=dev)
    if not hasattr(env, "prev_contact_count"):
        env.prev_contact_count = env.contact_count.clone()
        env.prev_kick_foot = torch.full((n,), -1, dtype=torch.long, device=dev)

    scored_now = env.contact_count > env.prev_contact_count
    env.prev_contact_count = env.contact_count.clone()

    lcf = env.last_contact_foot
    single = lcf.sum(dim=1) == 1.0
    cur_foot = torch.where(
        single, lcf.argmax(dim=1), torch.full((n,), -1, dtype=torch.long, device=dev)
    )
    valid = scored_now & single & (env.prev_kick_foot >= 0)
    alt = valid & (cur_foot != env.prev_kick_foot)

    upd = scored_now & single
    env.prev_kick_foot = torch.where(upd, cur_foot, env.prev_kick_foot)

    env.extras.setdefault("log", {})["debug/alt_foot_bonus"] = alt.float().sum().item()
    return alt.float()
