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
    """Scene: robot, ball, ground, contact sensors."""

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
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.0,
                dynamic_friction=0.0,
                restitution=0.8,
            ),
        ),
        # init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 3.0)),   #s1
        # init_state=RigidObjectCfg.InitialStateCfg(pos=(0.37, -0.085, 0.22)),  # s2
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.55, -0.085, 2.0)),  # s3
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
    """Policy observations."""

    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        joint_pos = ObsTerm(func=mdp.joint_pos)
        joint_vel = ObsTerm(func=mdp.joint_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)

        ball_pos_robot_frame = ObsTerm(
            func=kick_observations.ball_position_in_robot_frame
        )
        ball_lin_vel_robot_frame = ObsTerm(
            func=kick_observations.ball_linear_velocity_in_robot_frame
        )
        feet_position_in_robot_frame = ObsTerm(
            func=kick_observations.feet_position_in_robot_frame,
            params={
                "robot_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                    preserve_order=True,
                )
            },
        )
        knees_position_in_robot_frame = ObsTerm(
            func=kick_observations.knees_position_in_robot_frame,
            params={
                "robot_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["left_knee_link", "right_knee_link"],
                    preserve_order=True,
                )
            },
        )

        swing_phase = ObsTerm(
            func=kick_observations.swing_phase,
            params={
                "theta_max_deg": 45,
                "swing_time": 0.8,
                "period": 1.2,
            },
        )
        last_contact_foot = ObsTerm(func=kick_observations.last_contact_foot)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class G1JuggleEventCfg:
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0)},
    )

    reset_leg_cmd = EventTerm(
        func=kick_events.reset_leg_cmd,
        mode="reset",
        params={"lateral_offset": 0.085},
    )

    reset_ball = EventTerm(
        func=kick_events.reset_ball_state,
        mode="reset",
        params={
            "distance_offset": 0.37, #0.37
            "lateral_offset": 0.085,   #0.085,
            "height_offset": 2.00,  # s3+, #0.22 s2, #3 s1
        },
    )

    constrain_ball = EventTerm(
        func=kick_events.constrain_ball_to_z_axis,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        params={
            "ball_cfg": SceneEntityCfg("ball"),
            "robot_cfg": SceneEntityCfg("robot"),
            "min_height": 0.22,  # 0.0 s3,  # 0.22 s2, # 3.0 s1
            "follow_robot": True, # False 2.3+
            "pin_x": True,
            "pin_y": False,
        },
    )

    # For stage 1, 2.1
    # resample_leg_cmd = EventTerm(
    #     func=kick_events.resample_leg_cmd,
    #     mode="interval",
    #     interval_range_s=(0.0, 0.0),
    #     params={"period": 1.2, "lateral_offset": 0.085, "switch_offset": 0.4},
    # ) 

    # For stage 2.2, 2.3
    # ball_superposition = EventTerm(
    #     func=kick_events.ball_superposition,
    #     mode="interval",
    #     interval_range_s=(0.0, 0.0),
    #     params={
    #         "ball_cfg": SceneEntityCfg("ball"),
    #         "robot_cfg": SceneEntityCfg("robot"),
    #         "left_sensor_cfg": SceneEntityCfg("left_ankle_ball_contact"),
    #         "right_sensor_cfg": SceneEntityCfg("right_ankle_ball_contact"),
    #     },
    # )

    # ball_gravity = EventTerm(
    #     func=kick_events.ball_gravity_scale,
    #     mode="interval",
    #     interval_range_s=(0.0, 0.0),
    #     params={"ball_cfg": SceneEntityCfg("ball"), "k": 1.0},
    # )


@configclass
class G1JuggleRewardsCfg:
    # Regularization
    termination_penalty = RewTerm(func=kick_rewards.termination_penalty, weight=-100.0)
    orientation_penalty = RewTerm(func=mdp.flat_orientation_l2, weight=-1.0)
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    lin_vel_z_l2 = RewTerm(func=kick_rewards.lin_vel_z_l2, weight=-1.5)

    dof_pos_limits = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*_ankle_.*_joint")},
    )
    joint_deviation_hip = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_hip_yaw_joint", ".*_hip_roll_joint"]
            )
        },
    )
    joint_deviation_arms = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*_joint"]
            )
        },
    )
    joint_deviation_torso = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*_joint")},
    )
    feet_slide = RewTerm(
        func=kick_rewards.feet_slide,
        weight=-0.35,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*ankle_roll_link"),
            "asset_cfg": SceneEntityCfg("robot", body_names=".*ankle_roll_link"),
        },
    )
    track_ang_vel_z = RewTerm(
        func=kick_rewards.track_ang_vel_z_exp, weight=1.0, params={"std": 0.5}
    )
    track_lin_vel_xy = RewTerm(
        func=kick_rewards.track_lin_vel_xy_exp, weight=1.0, params={"std": 0.5}
    )

    # Stability
    ball_robot_dist = RewTerm(
        func=kick_rewards.ball_robot_dist_reward,
        weight= 0.15,   #0.15,  # s3.2+, #0.1 s3.1,  #0.1 s2.3,  #0.0,
        params={"kick_range": 0.0, "std": 1.0},
    )
    one_foot_ground_contact = RewTerm(
        func=kick_rewards.one_foot_ground_contact,
        weight=0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_ankle_roll_link"),
            "force_threshold": 1.0,
        },
    )
    foot_swing_knee_extend = RewTerm(
        func=kick_rewards.foot_swing_knee_extend,
        weight= 0.0,   #0.0,  # s2.2+, #1.0 s2.1, #4 s1
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=[
                    "left_hip_pitch_link", "left_ankle_roll_link",
                    "right_hip_pitch_link", "right_ankle_roll_link",
                ],
                preserve_order=True,
            ),
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
            "h": 0.6493,
            "h_prime": 0.6561,
            "theta_max_deg": 45,
            "swing_time": 0.8,
            "period": 1.2,
            "std": 0.15,
        },
    )

    # Juggling
    ball_foot_contact = RewTerm(
        func=kick_rewards.ball_foot_contact_reward,
        weight= 120.0,   #120.0,  # s2.3+, #80.0 s2.2, #40 s2.1, #0.0 s1,
        params={
            "left_sensor_cfg": SceneEntityCfg("left_ankle_ball_contact"),
            "right_sensor_cfg": SceneEntityCfg("right_ankle_ball_contact"),
            "min_peak_force": 100.0,  # s2.3+, # 100 s2.2, # 10.0 s2.1,
            "min_ball_vel_z": 4.0,  # s2.3+,# 4 s2.2, # 0.5 s2.1,
            "min_kick_interval_s": 0.8,  # s2.3+, # 0.8 s2.2, # 0.5 s2.1,
            "require_commanded_leg": False, #only for S2.2 else False
            "robot_cfg": SceneEntityCfg(
                "robot",
                body_names=["left_ankle_roll_link", "right_ankle_roll_link"],
                preserve_order=True,
            ),
        },
    )
    ball_illegal_contact_penalty = RewTerm(
        func=kick_rewards.ball_illegal_contact_penalty,
        weight= -15.0,   #-15.0,  # -15.0 s2.2, s2.1, #0.0 s1,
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
            ],
            "force_threshold": 0.1,
        },
    )
    apex_height = RewTerm(
        func=kick_rewards.apex_height_reward,
        weight= 80.0,    #80.0,  # s2.3+  # 50.0 s2.2,  #0.0 s2.1, #0.0 s1,
        params={"apex_min": 1.2, "apex_max": 2.8},
    )

    # Debug
    log_kinematics = RewTerm(func=kick_rewards.log_kinematics, weight=1.0)

    # Later stage rewards
    ball_xy_force_penalty = RewTerm(
        func=kick_rewards.ball_xy_force_penalty,
        weight= -2.0,  #-2.0, s3.1+,  # 0.0,
        params={
            "sensor_cfgs": [
                SceneEntityCfg("left_ankle_ball_contact"),
                SceneEntityCfg("right_ankle_ball_contact"),
            ],
            "force_threshold": 0.1,
            "lateral_force_tolerance": 10.0,
        },
    )
    track_ball_vel_xy = RewTerm(
        func=kick_rewards.track_ball_vel_xy_exp,
        weight= 1.0,  #1.0, s3.1+,  # 0.0,
        params={"std": 0.5, "lateral_speed_tolerance": 0.4},
    )
    track_ball_pos_xy = RewTerm(
        func=kick_rewards.track_ball_pos_xy_exp,
        weight= 1.0,  #1.0, s3.1+,  # 0.0,
        params={"std": 0.5, "reach": 0.5},
    )
    alternate_foot_bonus = RewTerm(
        func=kick_rewards.alternate_foot_bonus,
        weight=150.0,
    )


@configclass
class G1JuggleTerminationsCfg:
    time_out = DoneTerm(func=kick_terminations.time_out, time_out=True)
    robot_falls = DoneTerm(func=kick_terminations.torso_height_below)
    robot_out_of_bounds = DoneTerm(func=kick_terminations.robot_out_of_bounds)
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
    scene: G1JuggleSceneCfg = G1JuggleSceneCfg(num_envs=4096, env_spacing=2.0)
    observations: G1JuggleObservationsCfg = G1JuggleObservationsCfg()
    events: G1JuggleEventCfg = G1JuggleEventCfg()
    rewards: G1JuggleRewardsCfg = G1JuggleRewardsCfg()
    terminations: G1JuggleTerminationsCfg = G1JuggleTerminationsCfg()
    actions: G1JuggleActionsCfg = G1JuggleActionsCfg()

    def __post_init__(self):
        self.episode_length_s = 25.0
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.physx.solver_type = 1
        self.scene.robot.spawn.articulation_props.solver_position_iteration_count = 8
        self.scene.robot.spawn.articulation_props.solver_velocity_iteration_count = 1
        self.scene.ball.spawn.rigid_props.solver_position_iteration_count = 8
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.gpu_collision_stack_size = 2**26
