import math
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg

def _log(
    env: ManagerBasedRLEnv,
    **metrics: torch.Tensor,
) -> None:
    log = env.extras.setdefault("log", {})
    log.update({"debug/" + key: value.detach() for key, value in metrics.items()})

def _event_means(
    env: ManagerBasedRLEnv,
    group: str,
    mask: torch.Tensor,
    **values: torch.Tensor,
) -> None:
    if not hasattr(env, "_juggle_debug"):
        env._juggle_debug = {}
    weights = mask.float()
    sums = torch.stack([weights.sum(), *((v.detach() * weights).sum() for v in values.values())])
    previous = env._juggle_debug.get(group)
    if previous is not None:
        sums = sums + math.exp(-env.step_dt) * previous
    env._juggle_debug[group] = sums
    means = sums[1:] / sums[0].clamp_min(1e-8)
    _log(env, **dict(zip(values, means.unbind())))

def _log_kinematics(env: ManagerBasedRLEnv) -> None:
    robot = env.scene["robot"].data
    ball = env.scene["ball"].data
    delta = ball.root_pos_w[:, :2] - robot.root_pos_w[:, :2]
    forward, left = _axes(robot.root_quat_w)
    _log(env, robot_ball_dist=delta.norm(dim=-1).mean(),
         ball_x=(delta * forward).sum(-1).mean(),
         ball_y=(delta * left).sum(-1).mean(),
         ball_z=(ball.root_pos_w[:, 2] - env.scene.env_origins[:, 2]).mean(),
         ball_vel_xy=ball.root_lin_vel_w[:, :2].norm(dim=-1).mean())

def _indices(env: ManagerBasedRLEnv) -> tuple:
    if not hasattr(env, "_juggle_indices"):
        robot = env.scene["robot"]
        sensor = env.scene.sensors["contact_forces"]
        sides = ("left", "right")
        def bodies(link: str) -> torch.Tensor:
            return torch.tensor([robot.body_names.index(f"{side}_{link}_link") for side in sides],
                                device=env.device)
        joints = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
        env._juggle_indices = (
            robot.body_names.index("torso_link"), bodies("hip_pitch"), bodies("knee"),
            bodies("ankle_roll"),
            torch.tensor([sensor.body_names.index(f"{s}_ankle_roll_link") for s in sides],
                         device=env.device),
            torch.tensor([[robot.joint_names.index(f"{s}_{j}_joint") for j in joints]
                          for s in sides], device=env.device),
            torch.arange(env.num_envs, device=env.device),
        )
    return env._juggle_indices

def _axes(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c, s), -1), torch.stack((-s, c), -1)

def _up(env: ManagerBasedRLEnv) -> torch.Tensor:
    if hasattr(env, "effective_gravity"):
        return -env.effective_gravity
    data = env.scene["robot"].data
    return -data.GRAVITY_VEC_W.expand_as(data.root_pos_w)

def _ground(
    env: ManagerBasedRLEnv,
    threshold: float,
) -> torch.Tensor:
    ids = _indices(env)[4]
    sensors = env.scene.sensors
    force_z = sensors["contact_forces"].data.net_forces_w[:, ids, 2]
    ball_z = torch.stack([
        sensors[f"{s}_ankle_ball_contact"].data.force_matrix_w[..., 2].flatten(1).sum(1)
        for s in ("left", "right")
    ], 1)
    return (force_z - ball_z) > threshold

#Stability and regularization
def termination_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.reset_terminated.float()

def torso_orientation_penalty(
    env: ManagerBasedRLEnv,
    pitch_deg: float = 10.0,
    roll_deg: float = 5.0,
) -> torch.Tensor:
    q = env.scene["robot"].data.body_quat_w[:, _indices(env)[0]]
    up = _up(env)
    v = 2 * torch.linalg.cross(q[:, 1:], up)
    local = up - q[:, :1] * v + torch.linalg.cross(q[:, 1:], v)
    pitch = torch.asin(local[:, 0].clamp(-1, 1)).abs()
    roll = torch.atan2(local[:, 1], local[:, 2]).abs()
    _log(env, torso_abs_pitch_deg=pitch.mean().rad2deg(), torso_abs_roll_deg=roll.mean().rad2deg())
    return ((pitch - math.radians(pitch_deg)).relu().square()
            + (roll - math.radians(roll_deg)).relu().square())

def action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (env.action_manager.action - env.action_manager.prev_action).square().sum(-1)

def lin_vel_z_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.scene["robot"].data.root_lin_vel_w[:, 2].square()

def joint_pos_limits(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    q = data.joint_pos[:, asset_cfg.joint_ids]
    limits = data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    return ((limits[..., 0] - q).relu() + (q - limits[..., 1]).relu()).sum(-1)

def joint_deviation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    return (data.joint_pos[:, asset_cfg.joint_ids]
            - data.default_joint_pos[:, asset_cfg.joint_ids]).abs().sum(-1)

def base_drift_penalty(
    env: ManagerBasedRLEnv,
    window_s: float,
    xy_deadband_m: float,
    yaw_deadband_deg: float,
) -> torch.Tensor:
    steps = round(window_s / env.step_dt)
    data = env.scene["robot"].data
    forward, _ = _axes(data.root_quat_w)
    pose = torch.cat((data.root_pos_w[:, :2], forward), dim=1)
    if not hasattr(env, "_drift_history"):
        env._drift_history = pose.new_zeros((steps, env.num_envs, 4))
        env._drift_samples = torch.zeros_like(env.episode_length_buf)

    previous = env._drift_history[env.common_step_counter % steps]
    ready = env._drift_samples >= steps
    distance = (pose[:, :2] - previous[:, :2]).norm(dim=1)
    dot = (forward * previous[:, 2:]).sum(dim=1)
    cross = previous[:, 2] * forward[:, 1] - previous[:, 3] * forward[:, 0]
    yaw = torch.atan2(cross.abs(), dot)
    previous.copy_(pose)
    env._drift_samples.add_(1)
    _event_means(env, "drift", ready, base_drift_m=distance, base_drift_deg=yaw.rad2deg())
    cost = (distance - xy_deadband_m).relu().square()
    cost += (yaw - math.radians(yaw_deadband_deg)).relu().square()
    return cost * ready

def feet_slide(
    env: ManagerBasedRLEnv,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    vel = env.scene["robot"].data.body_link_lin_vel_w[:, _indices(env)[3], :2]
    return (vel.norm(dim=-1) * _ground(env, force_threshold)).sum(1)


#Swing and support leg
def one_foot_ground_contact(
    env: ManagerBasedRLEnv,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    grounded = _ground(env, force_threshold)
    count = grounded.sum(1)
    single = (count == 1).float()
    _log(env, left_foot_airborne_fraction=(~grounded[:, 0]).float().mean(),
         right_foot_airborne_fraction=(~grounded[:, 1]).float().mean(),
         one_foot_grounded_fraction=single.mean(),
         both_feet_airborne_fraction=(count == 0).float().mean(),
         both_feet_grounded_fraction=(count == 2).float().mean())
    return single

def foot_separation_penalty(
    env: ManagerBasedRLEnv,
    min_separation: float = 0.10,
) -> torch.Tensor:
    data = env.scene["robot"].data
    feet = data.body_pos_w[:, _indices(env)[3], :2]
    left = _axes(data.root_quat_w)[1]
    separation = ((feet[:, 0] - feet[:, 1]) * left).sum(-1)
    _log(env, foot_separation_m=separation.mean(),
         feet_too_close_fraction=(separation < min_separation).float().mean(),
         feet_crossed_fraction=(separation < 0).float().mean())
    return (min_separation - separation).relu().square()

def landing_velocity_penalty(
    env: ManagerBasedRLEnv,
    height_limit: float = 0.05,
    speed_limit: float = 0.30,
    sole_offset: float = 0.035,
) -> torch.Tensor:
    d = env.scene["robot"].data
    ids = _indices(env)[3]
    w, x, y, z = d.body_quat_w[:, ids].unbind(-1)
    dx = -sole_offset * 2 * (x*z + w*y)
    dy = -sole_offset * 2 * (y*z - w*x)
    dz = -sole_offset * (1 - 2 * (x*x + y*y))
    height = d.body_pos_w[:, ids, 2] + dz - env.scene.env_origins[:, 2:3]
    omega = d.body_ang_vel_w[:, ids]
    vz = d.body_link_lin_vel_w[:, ids, 2] + omega[..., 0]*dy - omega[..., 1]*dx
    near = height < height_limit
    _log(env, fast_descent_fraction=(near & (vz < -speed_limit)).any(1).float().mean(),
         max_near_ground_descent_mps=((-vz).relu() * near).amax())
    return ((height < height_limit) * (-vz - speed_limit).relu().square()).sum(1)

def _cosine(x: torch.Tensor) -> torch.Tensor:
    return 0.5 - 0.5 * torch.cos(math.pi * x.clamp(0, 1))

def foot_swing_knee_extend(
    env: ManagerBasedRLEnv,
    period: float = 0.60,
    lift_time: float = 0.25,
    swing_time: float = 0.40,
    theta_max_deg: float = 35.0,
    angle_std_deg: float = 10.0,
    rest_std: float = 0.25,
    sole_weight: float = 0.15,
) -> torch.Tensor:
    if not 0 < lift_time < swing_time < period:
        raise ValueError("Expected 0 < lift_time < swing_time < period")
    d = env.scene["robot"].data
    _, hips, knees, feet, _, joints, rows = _indices(env)
    steps = round(period / env.step_dt)
    elapsed = (env.episode_length_buf - 1).clamp_min(0)
    cycle = elapsed // steps
    phase_step = elapsed % steps + 1
    t = phase_step.float() * env.step_dt
    leg = (env.initial_leg + cycle) % 2
    hip = d.body_pos_w[rows, hips[leg]]
    knee = d.body_pos_w[rows, knees[leg]]
    ankle = d.body_pos_w[rows, feet[leg]]
    up = _up(env)
    fwd = _axes(d.root_quat_w)[0]
    forward = torch.cat((fwd, torch.zeros_like(fwd[:, :1])), dim=-1)
    forward = torch.nn.functional.normalize(forward - (forward*up).sum(-1, True)*up, dim=-1)

    def angle(v: torch.Tensor) -> torch.Tensor:
        return torch.atan2((v * forward).sum(-1), -(v * up).sum(-1))

    thigh, shin = angle(knee - hip), angle(ankle - knee)
    if not hasattr(env, "_lift_start"):
        env._lift_start = thigh.clone()
    env._lift_start = torch.where(phase_step == 1, thigh, env._lift_start)
    peak = math.radians(theta_max_deg)
    lift = _cosine(t / lift_time)
    snap = _cosine((t - lift_time) / (swing_time - lift_time))
    thigh_target = env._lift_start + (peak - env._lift_start) * lift
    thigh_weight = torch.where(t <= lift_time, 1.0, snap.square())
    error = (thigh_weight * (thigh - thigh_target).square()
             + (shin - peak * snap).square()) / (1 + thigh_weight)
    tracking = torch.exp(-error / math.radians(angle_std_deg)**2)
    foot_q = d.body_quat_w[rows, feet[leg]]
    tilt = 2 * foot_q[:, 1:3].square().sum(-1)
    tracking = tracking - sole_weight * tilt

    joint_ids = joints[leg]
    diff = d.joint_pos[rows[:, None], joint_ids] - d.default_joint_pos[rows[:, None], joint_ids]
    ramp = _cosine((t - swing_time) / (period - swing_time))
    recovery = ramp * torch.exp(-diff.square().mean(-1) / rest_std**2)
    end = round(swing_time / env.step_dt)
    active = phase_step <= end
    airborne = ~_ground(env, 1.0)[rows, leg]
    _log(env, commanded_left_fraction=(leg == 0).float().mean(),
         commanded_swing_airborne_fraction=airborne.float().mean())
    _event_means(env, "swing", active,
                 thigh_abs_error_deg=(thigh - thigh_target).abs().rad2deg(),
                 shin_abs_error_deg=(shin - peak * snap).abs().rad2deg(),
                 sole_tilt_deg=torch.acos((1 - tilt).clamp(-1, 1)).rad2deg())
    _event_means(env, "extension", phase_step == end,
                 extension_thigh_deg=thigh.rad2deg(), extension_shin_deg=shin.rad2deg(),
                 extension_ankle_height_m=ankle[:, 2] - env.scene.env_origins[:, 2])
    _event_means(env, "recovery", phase_step == steps,
                 recovery_joint_error_rad=diff.abs().mean(-1),
                 recovery_airborne_fraction=airborne.float())
    return torch.where(active, tracking, recovery)


#Ball contact and apex
def _filtered_contact_force_mag(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene.sensors[sensor_cfg.name].data
    forces = getattr(data, "force_matrix_w_history", None)
    if forces is None:
        forces = data.force_matrix_w
    return forces.norm(dim=-1).flatten(1).amax(1)

def ball_foot_contact_reward(
    env: ManagerBasedRLEnv,
    left_sensor_cfg: SceneEntityCfg,
    right_sensor_cfg: SceneEntityCfg,
    min_peak_force: float = 10.0,
    min_ball_vel_z: float = 1.0,
    min_kick_interval_s: float = 0.50,
    require_commanded_leg: bool = False,
) -> torch.Tensor:
    if getattr(env, "_kick_step", None) == env.common_step_counter:
        return env._kick_valid.float()
    if getattr(env, "_illegal_step", None) != env.common_step_counter:
        raise RuntimeError("Enable ball_illegal_contact_penalty before ball_foot_contact")
    illegal = env._illegal_ball_contact
    ball = env.scene["ball"].data
    vz = ball.root_lin_vel_w[:, 2]
    left_force = _filtered_contact_force_mag(env, left_sensor_cfg)
    right_force = _filtered_contact_force_mag(env, right_sensor_cfg)
    left = left_force > min_peak_force
    right = right_force > min_peak_force
    contact = left | right
    foot = right.long()
    if not hasattr(env, "_kick_valid"):
        env.prev_ball_contact = torch.zeros_like(contact)
        env.last_kick_time = torch.full_like(vz, -1e9)
        env.prev_kick_foot = torch.full_like(foot, -1)
        env.ball_prev_vel_z = torch.zeros_like(vz)
        env._apex_pending = torch.zeros_like(contact)
        env.last_contact_foot = torch.zeros((env.num_envs, 2), device=env.device)
        for name in ("contact_count", "left_kick_count", "right_kick_count",
                     "single_foot_kick_count", "correct_leg_kick_count"):
            setattr(env, name, torch.zeros_like(vz))

    now = env.episode_length_buf.float() * env.step_dt
    ready = now - env.last_kick_time >= min_kick_interval_s - 1e-6
    valid = (left ^ right) & ~env.prev_ball_contact & ready & (vz > min_ball_vel_z)
    correct = foot == env.leg_cmd
    if require_commanded_leg:
        valid = valid & correct

    new_contact = contact & ~env.prev_ball_contact
    can_alternate = valid & (env.prev_kick_foot >= 0)
    env._kick_alt = valid & (env.prev_kick_foot >= 0) & (foot != env.prev_kick_foot)
    env.prev_kick_foot = torch.where(valid, foot, env.prev_kick_foot)
    env.prev_ball_contact = contact
    env.last_kick_time = torch.where(valid, now, env.last_kick_time)
    env.last_contact_foot = torch.where(valid[:, None], torch.stack((left, right), 1).float(),
                                        env.last_contact_foot)
    env.contact_count += valid.float()
    env.single_foot_kick_count += valid.float()
    env.left_kick_count += (valid & left).float()
    env.right_kick_count += (valid & right).float()
    env.correct_leg_kick_count += (valid & correct).float()
    
    if hasattr(env, "phase_off"):
        _log(env, phase_off_fraction=env.phase_off.float().mean())
        for name, group in (("phase_on", ~env.phase_off), ("phase_off", env.phase_off)):
            _event_means(env, name, group, **{name + "_kicks_per_s": valid.float() / env.step_dt})
            _event_means(env, name + "_ends", group & env.reset_buf.bool(), **{name + "_episode_steps": env.episode_length_buf.float()})
    pending = env._apex_pending & (env.episode_length_buf > 1) & (env.contact_count > 0)
    blocked = (pending | valid) & illegal
    pending = pending & ~illegal
    env._kick_apex = pending & (env.ball_prev_vel_z > 0) & (vz <= 0)
    env._apex_pending = (valid & ~illegal) | (pending & ~env._kick_apex)
    _log(env, blocked_apex_count=blocked.float().sum())
    env.ball_prev_vel_z = vz.clone()
    env._kick_valid = valid
    _log_kinematics(env)
    peak = torch.maximum(left_force, right_force)
    _log(env, contact_peak_force_max=peak.amax(),
         new_ball_contacts=new_contact.float().sum(),
         rewarded_kicks=valid.float().sum(), alt_foot_bonus=env._kick_alt.float().sum(),
         left_kick_count=env.left_kick_count.mean(), right_kick_count=env.right_kick_count.mean(),
         valid_apex_count=env._kick_apex.float().sum())
    _event_means(env, "contacts", new_contact, contact_peak_force_mean=peak,
                 contact_to_kick_fraction=valid.float(), cooldown_blocked_fraction=(~ready).float())
    _event_means(env, "alternation", can_alternate, alternate_foot_fraction=env._kick_alt.float())
    data = env.scene["robot"].data
    rows = _indices(env)[6]
    ankle = _indices(env)[3][foot]
    q = data.body_quat_w[rows, ankle]
    offset = ball.root_pos_w - data.body_pos_w[rows, ankle]
    v = 2 * torch.linalg.cross(q[:, 1:], offset)
    local = offset - q[:, :1] * v + torch.linalg.cross(q[:, 1:], v)
    _event_means(env, "kicks", valid, correct_leg_kick_fraction=correct.float(),
                 kick_velocity_z_mps=vz, kick_offset_x=local[:, 0],
                 kick_offset_y=local[:, 1], kick_offset_z=local[:, 2])
    env._kick_step = env.common_step_counter
    _event_means(env, "apex", env._kick_apex,
                 apex_height_m=ball.root_pos_w[:, 2] - env.scene.env_origins[:, 2],
                 apex_abs_y_m=_apex_y(env))
    return valid.float()

def _require_kick(env: ManagerBasedRLEnv) -> None:
    if getattr(env, "_kick_step", None) != env.common_step_counter:
        raise RuntimeError("Enable ball_foot_contact before alternation and apex terms")

def alternate_foot_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    _require_kick(env)
    return env._kick_alt.float()

def ball_illegal_contact_penalty(
    env: ManagerBasedRLEnv,
    illegal_sensor_cfgs: list[SceneEntityCfg],
    force_threshold: float = 0.1,
) -> torch.Tensor:
    illegal = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    wrist = torch.zeros_like(illegal)
    for cfg in illegal_sensor_cfgs:
        force = _filtered_contact_force_mag(env, cfg)
        hit = force > force_threshold
        illegal |= hit
        if "_wrist_" in cfg.name:
            wrist |= hit
        _log(env, **{"illegal_force_" + cfg.name: force.amax()})
    env._illegal_ball_contact = illegal
    env._illegal_step = env.common_step_counter
    _log(env, illegal_contact_fraction=illegal.float().mean(),
         wrist_contact_fraction=wrist.float().mean())
    return illegal.float()

def apex_height_reward(
    env: ManagerBasedRLEnv,
    target_height: float = 0.66,
    std: float = 0.10,
) -> torch.Tensor:
    _require_kick(env)
    height = env.scene["ball"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return env._kick_apex.float() * torch.exp(-((height - target_height) / std).square())

def _apex_y(env: ManagerBasedRLEnv) -> torch.Tensor:
    _require_kick(env)
    d = env.scene["robot"].data
    delta = env.scene["ball"].data.root_pos_w[:, :2] - d.root_pos_w[:, :2]
    return (delta * _axes(d.root_quat_w)[1]).sum(-1).abs()

def apex_y_reward(
    env: ManagerBasedRLEnv,
    radius: float = 0.085,
    sigma: float = 0.0241,
) -> torch.Tensor:
    y = _apex_y(env)
    edge = math.exp(-0.5 * (radius / sigma)**2)
    score = 0.8 * (torch.exp(-0.5 * (y / sigma).square()) - edge) / (1 - edge)
    return env._kick_apex.float() * score.relu()

def apex_y_penalty(
    env: ManagerBasedRLEnv,
    radius: float = 0.085,
) -> torch.Tensor:
    return env._kick_apex.float() * (_apex_y(env) - radius).relu().square()

def ball_robot_dist_penalty(
    env: ManagerBasedRLEnv,
    allowed_distance: float = 0.50,
) -> torch.Tensor:
    delta = env.scene["ball"].data.root_pos_w[:, :2] - env.scene["robot"].data.root_pos_w[:, :2]
    return (delta.norm(dim=-1) - allowed_distance).relu().square()
