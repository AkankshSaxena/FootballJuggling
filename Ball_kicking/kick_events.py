import math
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.assets import Articulation, RigidObject
import omni.usd
from pxr import UsdGeom
from pxr import Usd


def heading_axes(q: torch.Tensor):
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((c, s), dim=-1), torch.stack((-s, c), dim=-1)

def _cpu_ids(env, env_ids):
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device="cpu", dtype=torch.int32)[slice(None) if env_ids is None else env_ids]
    return torch.as_tensor(env_ids, device="cpu", dtype=torch.int32)

def randomize_robot_material(
    env: ManagerBasedRLEnv,
    env_ids,
    static_friction_range: tuple = (0.3, 1.0),
    dynamic_friction_range: tuple = (0.3, 1.0),
    restitution_range: tuple = (0.0, 0.0),
    num_buckets: int = 64,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    robot: Articulation = env.scene[robot_cfg.name]
    view = robot.root_physx_view
    materials = view.get_material_properties()
    ids = _cpu_ids(env, env_ids)

    buckets = torch.empty((num_buckets, 3), device="cpu")
    buckets[:, 0].uniform_(*static_friction_range)
    buckets[:, 1].uniform_(*dynamic_friction_range)
    buckets[:, 2].uniform_(*restitution_range)
    buckets[:, 1] = torch.minimum(buckets[:, 0], buckets[:, 1])

    indices = torch.randint(num_buckets, materials[ids].shape[:2], device="cpu")
    materials[ids] = buckets[indices]
    view.set_material_properties(materials, ids)

def randomize_robot_mass(
    env: ManagerBasedRLEnv,
    env_ids,
    mass_range: tuple = (-1.0, 3.0),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    robot: Articulation = env.scene[robot_cfg.name]
    view = robot.root_physx_view
    ids = _cpu_ids(env, env_ids)
    torso_id = robot.data.body_names.index("torso_link")

    masses = view.get_masses()
    inertias = view.get_inertias()
    if not hasattr(env, "_torso_mass"):
        env._torso_mass = masses[:, torso_id].clone()
        env._torso_inertia = inertias[:, torso_id].clone()

    original_mass = env._torso_mass[ids]
    masses[ids, torso_id] = original_mass + torch.empty_like(original_mass).uniform_(*mass_range)
    ratio = masses[ids, torso_id] / original_mass
    inertias[ids, torso_id] = env._torso_inertia[ids] * ratio.unsqueeze(-1)

    view.set_masses(masses, ids)
    view.set_inertias(inertias, ids)

    env.robot_link_masses = masses.to(env.device)

def randomize_ball_radius(
    env: ManagerBasedRLEnv,
    env_ids,
    radius_range: tuple = (0.11, 0.12),
):
    if env.cfg.scene.replicate_physics:
        raise ValueError("Per-environment ball radii require replicate_physics=False")
    ids = _cpu_ids(env, env_ids)
    stage = omni.usd.get_context().get_stage()
    radii = torch.empty(len(ids), device="cpu").uniform_(*radius_range)

    for i, radius in zip(ids.tolist(), radii.tolist()):
        prim = stage.GetPrimAtPath(f"/World/envs/env_{i}/Ball")
        if not prim.IsValid():
            raise RuntimeError(f"Missing ball in environment {i}")
        spheres = [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Sphere)]
        if not spheres:
            raise RuntimeError(f"Missing sphere geometry in environment {i}")
        for sphere in spheres:
            if not UsdGeom.Sphere(sphere).GetRadiusAttr().Set(radius):
                raise RuntimeError(f"Could not set ball radius in environment {i}")

    if not hasattr(env, "ball_radius"):
        env.ball_radius = torch.full((env.num_envs,), float(env.cfg.scene.ball.spawn.radius), device=env.device)
    env.ball_radius[ids] = radii.to(env.device)

def randomize_ball_properties(
    env: ManagerBasedRLEnv,
    env_ids,
    mass_range: tuple = (0.40, 0.46),
    static_friction_range: tuple = (0.2, 0.6),
    dynamic_friction_range: tuple = (0.2, 0.6),
    restitution_range: tuple = (0.65, 0.85),
    num_buckets: int = 64,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
):
    ball: RigidObject = env.scene[ball_cfg.name]
    view = ball.root_physx_view
    ids = _cpu_ids(env, env_ids)

    masses = view.get_masses()
    inertias = view.get_inertias()
    if not hasattr(env, "_ball_mass"):
        env._ball_mass = masses.clone()
        env._ball_inertia = inertias.clone()

    masses[ids] = torch.empty_like(masses[ids]).uniform_(*mass_range)
    ratio = (masses[ids] / env._ball_mass[ids]).reshape(-1, 1)
    inertias[ids] = env._ball_inertia[ids] * ratio

    view.set_masses(masses, ids)
    view.set_inertias(inertias, ids)

    materials = view.get_material_properties()
    buckets = torch.empty((num_buckets, 3), device="cpu")
    buckets[:, 0].uniform_(*static_friction_range)
    buckets[:, 1].uniform_(*dynamic_friction_range)
    buckets[:, 2].uniform_(*restitution_range)
    buckets[:, 1] = torch.minimum(buckets[:, 0], buckets[:, 1])

    indices = torch.randint(num_buckets, materials[ids].shape[:2], device="cpu")
    materials[ids] = buckets[indices]
    view.set_material_properties(materials, ids)

    env.ball_mass = masses.reshape(-1).to(env.device)

def reset_base(
    env: ManagerBasedRLEnv,
    env_ids,
    position_range: tuple = (-0.5, 0.5),
    yaw_range: tuple = (-math.pi, math.pi),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    robot: Articulation = env.scene[robot_cfg.name]
    state = robot.data.default_root_state[env_ids].clone()
    state[:, :3] += env.scene.env_origins[env_ids]
    state[:, :2] += torch.empty_like(state[:, :2]).uniform_(*position_range)

    yaw = torch.empty(len(env_ids), device=env.device).uniform_(*yaw_range)
    state[:, 3] = torch.cos(yaw * 0.5)
    state[:, 4:6] = 0.0
    state[:, 6] = torch.sin(yaw * 0.5)
    state[:, 7:] = 0.0

    robot.write_root_pose_to_sim(state[:, :7], env_ids=env_ids)
    robot.write_root_velocity_to_sim(state[:, 7:], env_ids=env_ids)

def reset_robot_joints(
    env: ManagerBasedRLEnv,
    env_ids,
    position_range: tuple = (1.0, 1.0),
    velocity_range: tuple = (-1.0, 1.0),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    robot: Articulation = env.scene[robot_cfg.name]
    joint_pos = robot.data.default_joint_pos[env_ids]
    joint_vel = robot.data.default_joint_vel[env_ids]

    if position_range != (1.0, 1.0):
        joint_pos = joint_pos * torch.empty_like(joint_pos).uniform_(*position_range)

    joint_vel = joint_vel + torch.empty_like(joint_vel).uniform_(*velocity_range)
    limits = robot.data.soft_joint_pos_limits[env_ids]
    vel_limits = robot.data.soft_joint_vel_limits[env_ids]

    joint_pos = joint_pos.clamp(limits[..., 0], limits[..., 1])
    joint_vel = joint_vel.clamp(-vel_limits, vel_limits)

    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)

def push_robot(
    env: ManagerBasedRLEnv,
    env_ids,
    velocity_range: tuple = (-0.5, 0.5),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    robot: Articulation = env.scene[robot_cfg.name]
    velocity = robot.data.root_vel_w[env_ids].clone()
    velocity[:, :2] += torch.empty_like(velocity[:, :2]).uniform_(*velocity_range)
    robot.write_root_velocity_to_sim(velocity, env_ids=env_ids)

def reset_gravity_tilt(
    env: ManagerBasedRLEnv,
    env_ids,
    max_tilt_deg: float = 2.0,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    robot: Articulation = env.scene[robot_cfg.name]

    if not hasattr(env, "robot_link_masses"):
        env.robot_link_masses = robot.root_physx_view.get_masses().to(env.device)

    if not hasattr(env, "effective_gravity"):
        env.effective_gravity = torch.zeros((env.num_envs, 3), device=env.device)
        env.effective_gravity[:, 2] = -1.0

    angle = math.radians(max_tilt_deg)
    tilt = torch.empty(len(env_ids), device=env.device).uniform_(0.0, angle)
    direction = torch.empty_like(tilt).uniform_(-math.pi, math.pi)

    gravity = torch.stack((
        torch.sin(tilt) * torch.cos(direction),
        torch.sin(tilt) * torch.sin(direction),
        -torch.cos(tilt),
    ), dim=-1)

    env.effective_gravity[env_ids] = gravity

    correction = gravity.clone()
    correction[:, 2] += 1.0

    forces = 9.81 * env.robot_link_masses[env_ids].unsqueeze(-1) * correction.unsqueeze(1)
    robot.permanent_wrench_composer.set_forces_and_torques(forces, torch.zeros_like(forces), env_ids=env_ids, is_global=True)

def reset_episode_buffers(
    env: ManagerBasedRLEnv,
    env_ids,
    phase_off_probability: float = 0.0,
):
    if not 0.0 <= phase_off_probability <= 1.0:
        raise ValueError("phase_off_probability must be in [0, 1]")
    if not hasattr(env, "phase_off"):
        env.phase_off = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if phase_off_probability in (0.0, 1.0):
        env.phase_off[env_ids] = bool(phase_off_probability)
    else:
        env.phase_off[env_ids] = torch.rand(len(env_ids), device=env.device) < phase_off_probability

    if not hasattr(env, "initial_leg"):
        env.initial_leg = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        env.leg_cmd = torch.zeros_like(env.initial_leg)

    initial_leg = torch.randint(0, 2, (len(env_ids),), device=env.device)
    env.initial_leg[env_ids] = initial_leg
    env.leg_cmd[env_ids] = initial_leg

    for name in (
        "ball_prev_vel_z", "max_ball_vel_z", "last_contact_foot",
        "contact_count", "prev_contact_count", "left_kick_count",
        "right_kick_count", "correct_leg_kick_count",
        "single_foot_kick_count", "prev_ball_contact", "_drift_samples",
    ):
        if hasattr(env, name):
            getattr(env, name)[env_ids] = 0

    if hasattr(env, "prev_kick_foot"):
        env.prev_kick_foot[env_ids] = -1

    if hasattr(env, "ball_ground_since"):
        env.ball_ground_since[env_ids] = float("inf")

    if hasattr(env, "last_kick_time"):
        env.last_kick_time[env_ids] = -1e9

    if hasattr(env, "ball_detection_status"):
        env.ball_detection_status[env_ids, 0] = 1.0
        env.ball_detection_status[env_ids, 1] = 0.0

def reset_ball_state(
    env: ManagerBasedRLEnv,
    env_ids,
    distance_offset: float = 0.37,
    lateral_offset: float = 0.085,
    height_offset: float = 0.22,
    x_noise: float = 0.0,
    y_noise: float = 0.0,
    z_noise: float = 0.0,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    ball: RigidObject = env.scene[ball_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    if not hasattr(env, "ball_anchor_xy"):
        env.ball_anchor_xy = torch.zeros((env.num_envs, 2), device=env.device)
        env.ball_forward = torch.zeros_like(env.ball_anchor_xy)
        env.ball_left = torch.zeros_like(env.ball_anchor_xy)

    forward, left = heading_axes(robot.data.root_quat_w[env_ids])
    side = 1.0 - 2.0 * env.initial_leg[env_ids].float()

    dx = torch.full_like(side, distance_offset)
    dy = side * lateral_offset
    dz = torch.full_like(side, height_offset)

    if x_noise > 0.0:
        dx += torch.empty_like(dx).uniform_(-x_noise, x_noise)

    if y_noise > 0.0:
        dy += torch.empty_like(dy).uniform_(-y_noise, y_noise)

    if z_noise > 0.0:
        dz += torch.empty_like(dz).uniform_(-z_noise, z_noise)

    anchor = robot.data.root_pos_w[env_ids, :2] + forward * dx.unsqueeze(1)
    env.ball_anchor_xy[env_ids] = anchor
    env.ball_forward[env_ids] = forward
    env.ball_left[env_ids] = left

    pose = torch.zeros((len(env_ids), 7), device=env.device)
    pose[:, :2] = anchor + left * dy.unsqueeze(1)
    pose[:, 2] = env.scene.env_origins[env_ids, 2] + dz
    pose[:, 3] = 1.0

    velocity = torch.zeros((len(env_ids), 6), device=env.device)

    ball.write_root_pose_to_sim(pose, env_ids=env_ids)
    ball.write_root_velocity_to_sim(velocity, env_ids=env_ids)

def lateral_trajectory(
    env: ManagerBasedRLEnv,
    env_ids,
    period: float,
    lateral_offset: float,
    stage_one: bool,
    transfer_start: float,
    transfer_duration: float,
    contact_time: float = 0.4,
):
    steps = env.episode_length_buf[env_ids]
    cycle_steps = round(period / env.step_dt)
    initial_side = 1.0 - 2.0 * env.initial_leg[env_ids].float()

    start_steps = round((transfer_start if stage_one else contact_time) / env.step_dt)
    duration_steps = round(transfer_duration / env.step_dt) if stage_one else cycle_steps
    if not 0 < duration_steps <= cycle_steps:
        raise ValueError("Transfer duration must fit within one swing cycle")

    elapsed = (steps - start_steps).clamp_min(0)
    moving = steps >= start_steps

    cycle = torch.div(elapsed, cycle_steps, rounding_mode="floor")
    phase = torch.remainder(elapsed, cycle_steps)
    side = initial_side * (1.0 - 2.0 * torch.remainder(cycle, 2).float())

    progress = (phase.float() / duration_steps).clamp(max=1.0)
    position = side * lateral_offset * (1.0 - 2.0 * progress)

    speed = 2.0 * lateral_offset / (duration_steps * env.step_dt)
    velocity = torch.where(moving & (phase < duration_steps), -side * speed, 0.0)

    return position, velocity

def constrain_ball(
    env: ManagerBasedRLEnv,
    env_ids,
    stage_one: bool = True,
    pin_x: bool = True,
    pin_y: bool = True,
    follow_robot: bool = True,
    artificial_floor: bool = True,
    min_height: float = 0.22,
    distance_offset: float = 0.37,
    lateral_offset: float = 0.085,
    period: float = 0.6,
    transfer_start: float = 0.5,
    transfer_duration: float = 0.5,
    ball_cfg: SceneEntityCfg = SceneEntityCfg("ball"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    follow_robot_x: bool | None = None,
    follow_robot_y: bool = True,
    contact_time: float = 0.4,
):
    if not (pin_x or pin_y or artificial_floor):
        return

    if env_ids is None:
        env_ids = slice(None)
    elif isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]

    ball: RigidObject = env.scene[ball_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]

    pose = ball.data.root_state_w[env_ids, :7].clone()
    velocity = ball.data.root_state_w[env_ids, 7:13].clone()

    if stage_one or pin_y:
        cycle_steps = round(period / env.step_dt)
        cycle = torch.div(env.episode_length_buf[env_ids], cycle_steps, rounding_mode="floor")
        env.leg_cmd[env_ids] = torch.remainder(env.initial_leg[env_ids] + cycle, 2)

    if follow_robot_x is None:
        follow_robot_x = follow_robot

    root = robot.data.root_pos_w[env_ids, :2]
    forward, left = heading_axes(robot.data.root_quat_w[env_ids])
    anchor = env.ball_anchor_xy[env_ids]
    x_axis = forward if follow_robot_x else env.ball_forward[env_ids]
    y_axis = left if follow_robot_y else env.ball_left[env_ids]

    if pin_x:
        x_origin = root + forward * distance_offset if follow_robot_x else anchor
        x_error = ((pose[:, :2] - x_origin) * x_axis).sum(dim=-1, keepdim=True)
        vx = (velocity[:, :2] * x_axis).sum(dim=-1, keepdim=True)
        pose[:, :2] -= x_axis * x_error
        velocity[:, :2] -= x_axis * vx

    if pin_y:
        target_y, target_vy = lateral_trajectory(
            env, env_ids, period, lateral_offset, stage_one, transfer_start, transfer_duration, contact_time
        )
        y_origin = root if follow_robot_y else anchor
        y_error = ((pose[:, :2] - y_origin) * y_axis).sum(dim=-1) - target_y
        vy_error = (velocity[:, :2] * y_axis).sum(dim=-1) - target_vy

        direction = y_axis
        if pin_x and follow_robot_x != follow_robot_y:
            rail = torch.stack((-x_axis[:, 1], x_axis[:, 0]), dim=-1)
            alignment = (rail * y_axis).sum(dim=-1, keepdim=True)
            direction = rail * alignment / alignment.square().clamp_min(0.01)

        pose[:, :2] -= direction * y_error.unsqueeze(1)
        velocity[:, :2] -= direction * vy_error.unsqueeze(1)

    if artificial_floor:
        floor = env.scene.env_origins[env_ids, 2] + min_height
        below = pose[:, 2] < floor

        velocity[:, 2] = torch.where(below & (velocity[:, 2] < 0.0), 0.0, velocity[:, 2])
        pose[:, 2] = torch.maximum(pose[:, 2], floor)

    ids = None if isinstance(env_ids, slice) else env_ids
    ball.write_root_pose_to_sim(pose, env_ids=ids)
    ball.write_root_velocity_to_sim(velocity, env_ids=ids)
