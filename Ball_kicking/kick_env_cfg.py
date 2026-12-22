import isaaclab.sim as sim_utils
import isaaclab.envs.mdp as mdp
from isaaclab.assets import ArticulationCfg, RigidObjectCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.sensors import ContactSensorCfg
from unitree_rl_lab.assets.robots.unitree import UNITREE_G1_29DOF_CFG
from unitree_rl_lab.tasks.locomotion.mdp import (
    kick_events,
    kick_observations,
    kick_rewards,
    kick_terminations,
)

@configclass
class G1JuggleSceneCfg(InteractiveSceneCfg):

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )

    robot: ArticulationCfg = UNITREE_G1_29DOF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot.spawn.activate_contact_sensors = True

    ball: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=0.12,
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                kinematic_enabled=False,
                linear_damping=0.1,
                angular_damping=10.0,
                sleep_threshold=0.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.45),
            collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),  # True S2.1, False S1
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.0,
                dynamic_friction=0.0,
                restitution=0.8,
            ),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.42, -0.1, 0.22)),
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0),
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/(pelvis|torso_link|.*_knee_link|.*_ankle_roll_link|.*_elbow_link)",
        history_length=6,
        track_air_time=True,
    )

    left_shoulder_pitch_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_shoulder_pitch_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_shoulder_pitch_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_shoulder_pitch_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    left_shoulder_roll_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_shoulder_roll_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_shoulder_roll_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_shoulder_roll_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    left_shoulder_yaw_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_shoulder_yaw_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_shoulder_yaw_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_shoulder_yaw_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    left_elbow_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_elbow_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_elbow_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_elbow_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    left_wrist_roll_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_wrist_roll_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_wrist_roll_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_wrist_roll_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    left_wrist_pitch_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_wrist_pitch_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_wrist_pitch_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_wrist_pitch_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    left_wrist_yaw_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_wrist_yaw_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_wrist_yaw_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_wrist_yaw_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    left_ankle_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_ankle_roll_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_ankle_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_ankle_roll_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    pelvis_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    torso_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    left_knee_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/left_knee_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )
    right_knee_ball_contact = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/right_knee_link",
        history_length=6,
        track_air_time=False,
        filter_prim_paths_expr=["{ENV_REGEX_NS}/Ball.*"],
    )

@configclass
class G1JuggleObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=kick_observations.base_angular_velocity, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=kick_observations.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        joint_pos = ObsTerm(func=kick_observations.joint_position_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=kick_observations.joint_velocity, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=kick_observations.last_action)
        ball_pos_robot_frame = ObsTerm(func=kick_observations.ball_position_in_robot_frame, params={"noise_ratio": 0.02})
        ball_lin_vel_robot_frame = ObsTerm(func=kick_observations.ball_linear_velocity_in_robot_frame)
        feet_position_in_robot_frame = ObsTerm(
            func=kick_observations.feet_position_in_robot_frame,
            params={
                "robot_cfg": SceneEntityCfg("robot", 
                                            body_names=["left_ankle_roll_link", "right_ankle_roll_link"], 
                                            preserve_order=True)})
        swing_phase = ObsTerm(func=kick_observations.swing_phase, 
                              params={"period": 0.7, "enabled": True, "use_episode_mask": True})  # "enabled": False S2.1
        # ball_detection_status = ObsTerm(func=kick_observations.ball_detection_status) 

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=kick_observations.base_linear_velocity)
        base_ang_vel = ObsTerm(func=kick_observations.base_angular_velocity, scale=0.2)
        projected_gravity = ObsTerm(func=kick_observations.projected_gravity)
        joint_pos = ObsTerm(func=kick_observations.joint_position_rel)
        joint_vel = ObsTerm(func=kick_observations.joint_velocity, scale=0.05)
        last_action = ObsTerm(func=kick_observations.last_action)
        ball_pos_robot_frame = ObsTerm(func=kick_observations.ball_position_in_robot_frame)
        ball_lin_vel_robot_frame = ObsTerm(func=kick_observations.ball_linear_velocity_in_robot_frame)
        feet_position_in_robot_frame = ObsTerm(
            func=kick_observations.feet_position_in_robot_frame,
            params={"robot_cfg": SceneEntityCfg("robot", 
                                                body_names=["left_ankle_roll_link", "right_ankle_roll_link"], 
                                                preserve_order=True)})
        swing_phase = ObsTerm(func=kick_observations.swing_phase, 
                              params={"period": 0.7, "enabled": True})  # False from S2.1
        last_contact_foot = ObsTerm(func=kick_observations.last_contact_foot)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()

@configclass
class G1JuggleEventCfg:
    # ball_radius = EventTerm(
    #     func=kick_events.randomize_ball_radius,
    #     mode="prestartup",
    #     params={"radius_range": (0.11, 0.12)},
    # ) # S4

    robot_material = EventTerm(
        func=kick_events.randomize_robot_material,
        mode="startup",
        params={
            "static_friction_range": (0.3, 1.0),
            "dynamic_friction_range": (0.3, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    robot_mass = EventTerm(
        func=kick_events.randomize_robot_mass,
        mode="startup",
        params={"mass_range": (-1.0, 3.0)},
    )

    # S2.1+
    ball_properties = EventTerm(
        func=kick_events.randomize_ball_properties,
        mode="startup",
        params={
            "mass_range": (0.40, 0.46),
            "static_friction_range": (0.2, 0.6),
            "dynamic_friction_range": (0.2, 0.6),
            "restitution_range": (0.65, 0.85),
            "num_buckets": 64,
        },
    )

    reset_base = EventTerm(
        func=kick_events.reset_base,
        mode="reset",
        params={"position_range": (-0.5, 0.5), "yaw_range": (-3.14, 3.14)},
    )
    reset_robot_joints = EventTerm(
        func=kick_events.reset_robot_joints,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0)},
    )
    reset_episode_buffers = EventTerm(func=kick_events.reset_episode_buffers, mode="reset", params={"phase_off_probability": 0.3})
    reset_gravity_tilt = EventTerm(
        func=kick_events.reset_gravity_tilt,
        mode="reset",
        params={"max_tilt_deg": 2.0}, 
    )
    reset_ball = EventTerm(
        func=kick_events.reset_ball_state,
        mode="reset",
        params={
            "distance_offset": 0.42,
            "lateral_offset": 0.1,
            "height_offset": 0.22,  # 0.85 S3.2+ 
            "x_noise": 0.0,
            "y_noise": 0.0,
            "z_noise": 0.0,
        },
    )
    push_robot = EventTerm(
        func=kick_events.push_robot,
        mode="interval",
        interval_range_s=(5.0, 5.0),
        params={"velocity_range": (-0.5, 0.5)},
    )
    constrain_ball = EventTerm(
        func=kick_events.constrain_ball,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "stage_one": False,  # False S2.1+
            "pin_x": True,  # False S3.4+
            "pin_y": True,  # False S3.3+
            "follow_robot_x": True,  # False S3.1+
            "follow_robot_y": True,  # False S3.3+
            "artificial_floor": True,  # False S3.2+
            "min_height": 0.22,
            "distance_offset": 0.42,
            "lateral_offset": 0.1,
            "period": 0.7,
            "transfer_start": 0.4,  # S1
            "transfer_duration": 0.7,  # S1
            "contact_time": 0.4,  # S2+ while Y is pinned
        },
    )

@configclass
class G1JuggleRewardsCfg:
    #Stability and regularization
    termination_penalty = RewTerm(func=kick_rewards.termination_penalty, weight=-100.0)
    orientation_penalty = RewTerm(func=kick_rewards.torso_orientation_penalty, weight=-1.0, params={"pitch_deg": 10.0, "roll_deg": 5.0})
    action_rate_l2 = RewTerm(func=kick_rewards.action_rate_l2, weight=-0.025)
    lin_vel_z_l2 = RewTerm(func=kick_rewards.lin_vel_z_l2, weight=-1.5)

    dof_pos_limits = RewTerm(
        func=kick_rewards.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_ankle_.*_joint")},
    )
    joint_deviation_hip = RewTerm(
        func=kick_rewards.joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"]
            )
        },
    )
    joint_deviation_arms = RewTerm(
        func=kick_rewards.joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*_joint"]
            )
        },
    )
    joint_deviation_torso = RewTerm(
        func=kick_rewards.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["waist_yaw_joint", "waist_roll_joint"])},
    )

    feet_slide = RewTerm(func=kick_rewards.feet_slide, weight=-0.35, params={"force_threshold": 1.0})
    base_drift = RewTerm(
        func=kick_rewards.base_drift_penalty,
        weight=-0.1,
        params={"window_s": 1.4, "xy_deadband_m": 0.10, "yaw_deadband_deg": 10.0},
    )

    #Swing and support leg
    one_foot_ground_contact = RewTerm(func=kick_rewards.one_foot_ground_contact, weight=0.5, params={"force_threshold": 1.0})
    foot_separation = RewTerm(
        func=kick_rewards.foot_separation_penalty,
        weight=-50.0,  # New, provisional
        params={"min_separation": 0.10},
    )
    landing_velocity = RewTerm(
        func=kick_rewards.landing_velocity_penalty,
        weight=-1.0,  # New, provisional
        params={"height_limit": 0.05, "speed_limit": 0.30, "sole_offset": 0.035},
    )
    foot_swing_knee_extend = RewTerm(
        func=kick_rewards.foot_swing_knee_extend,
        weight=0.6,  # 4.0 S1, S2.1 0.5, S2.2+ 0.0
        params={
            "period": 0.7,
            "lift_time": 0.25,
            "swing_time": 0.40,
            "theta_max_deg": 35.0,
            "angle_std_deg": 10.0,
            "rest_std": 0.25,
            "sole_weight": 0.3,
        },
    )

    #Ball contact and apex
    ball_illegal_contact_penalty = RewTerm(
        func=kick_rewards.ball_illegal_contact_penalty,
        weight=-15.0,
        params={
            "illegal_sensor_cfgs": [
                SceneEntityCfg("pelvis_ball_contact"),
                SceneEntityCfg("torso_ball_contact"),
                SceneEntityCfg("left_knee_ball_contact"),
                SceneEntityCfg("right_knee_ball_contact"),
                SceneEntityCfg("left_shoulder_pitch_ball_contact"),
                SceneEntityCfg("right_shoulder_pitch_ball_contact"),
                SceneEntityCfg("left_shoulder_roll_ball_contact"),
                SceneEntityCfg("right_shoulder_roll_ball_contact"),
                SceneEntityCfg("left_shoulder_yaw_ball_contact"),
                SceneEntityCfg("right_shoulder_yaw_ball_contact"),
                SceneEntityCfg("left_elbow_ball_contact"),
                SceneEntityCfg("right_elbow_ball_contact"),
                SceneEntityCfg("left_wrist_roll_ball_contact"),
                SceneEntityCfg("right_wrist_roll_ball_contact"),
                SceneEntityCfg("left_wrist_pitch_ball_contact"),
                SceneEntityCfg("right_wrist_pitch_ball_contact"),
                SceneEntityCfg("left_wrist_yaw_ball_contact"),
                SceneEntityCfg("right_wrist_yaw_ball_contact"),
            ],
            "force_threshold": 0.1,
        },
    )

    ball_foot_contact = RewTerm(
        func=kick_rewards.ball_foot_contact_reward,
        weight=100.0,  # S2.1 80.0, S2.3+ 120.0
        params={
            "left_sensor_cfg": SceneEntityCfg("left_ankle_ball_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_ankle_ball_contact"),
            "min_peak_force": 30.0, 
            "min_ball_vel_z": 1.5,  
            "min_kick_interval_s": 0.6,
            "require_commanded_leg": True, 
        },
    )

    # S2.2+
    # apex_height = RewTerm(
    #     func=kick_rewards.apex_height_reward,
    #     weight=80.0,  # S2.2+ 80.0
    #     params={"target_height": 0.85, "std": 0.15},
    # )

    # S2.3+
    # alternate_foot_bonus = RewTerm(func=kick_rewards.alternate_foot_bonus, weight=150.0)
    # ball_robot_dist = RewTerm(
    #     func=kick_rewards.ball_robot_dist_penalty,
    #     weight=-0.10,  # S3.2+ -0.15, negative because this is now a cost
    #     params={"allowed_distance": 0.50},
    # )

    # S3.3+ Enable only after freeing Y. Both weights are provisional.
    # apex_y = RewTerm(
    #     func=kick_rewards.apex_y_reward,
    #     weight=50.0,
    #     params={"radius": 0.085, "sigma": 0.0241},
    # )
    # apex_y_outside = RewTerm(
    #     func=kick_rewards.apex_y_penalty,
    #     weight=-1000.0,
    #     params={"radius": 0.085},
    # )

@configclass
class G1JuggleTerminationsCfg:
    time_out = DoneTerm(func=kick_terminations.time_out, time_out=True)
    robot_falls = DoneTerm(func=kick_terminations.torso_height_below)
    robot_out_of_bounds = DoneTerm(func=kick_terminations.robot_out_of_bounds)
    # S3.2+ Enable when removing the artificial floor
    # ball_on_ground = DoneTerm(
    #     func=kick_terminations.ball_on_ground_timeout,
    #     time_out=False,
    #     params={"delay_s": 0.2, "ground_height": 0.13},
    # )


@configclass
class G1JuggleActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True
    )


@configclass
class G1JuggleEnvCfg(ManagerBasedRLEnvCfg):
    scene: G1JuggleSceneCfg = G1JuggleSceneCfg(num_envs=4096, env_spacing=2.0, replicate_physics=True)  # False S4 
    observations: G1JuggleObservationsCfg = G1JuggleObservationsCfg()
    events: G1JuggleEventCfg = G1JuggleEventCfg()
    rewards: G1JuggleRewardsCfg = G1JuggleRewardsCfg()
    terminations: G1JuggleTerminationsCfg = G1JuggleTerminationsCfg()
    actions: G1JuggleActionsCfg = G1JuggleActionsCfg()

    def __post_init__(self):
        self.episode_length_s = 25.0
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physx.solver_type = 1
        self.scene.robot.spawn.articulation_props.solver_position_iteration_count = 8
        self.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = 1
        self.scene.ball.spawn.rigid_props.solver_position_iteration_count = 8
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.gpu_collision_stack_size = 2**26
