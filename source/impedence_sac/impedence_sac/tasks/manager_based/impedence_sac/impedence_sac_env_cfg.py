# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
import sys

# 追加路径到模块搜索路径末尾
sys.path.append('/home/user/sly/impedence_sac/source/impedence_sac')
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg

from . import mdp

##
# Pre-defined configs
##

from impedence_sac.aseets.config.ur5_set import UR5_CFG  # isort:skip

##
# Scene definition
##


@configclass
class ImpedenceSacSceneCfg(InteractiveSceneCfg):
    """Configuration for a cart-pole scene."""

    # ground plane
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    # robot
    robot: ArticulationCfg = UR5_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=3000.0),
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/end_tool",  # 正则匹配所有足部关节
        update_period=0.0,           # 每物理步都更新（200Hz）
        history_length=6,            # 保留最近6次接触数据
        debug_vis=True ,              # 显示接触力矢量
        filter_prim_paths_expr =["{ENV_REGEX_NS}/Workpiece"],  # 只检测与工件的接触
        track_pose = True
    )

    workpiece = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/workpiece",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"/home/user/sly/impedence_sac/source/impedence_sac/impedence_sac/aseets/usd/workpiece.usd", 
            scale=(1.0, 1.0, 1.0)
            
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0, 0.45, 0))
    )
    

##
# MDP settings
##
@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    force_target = mdp.ForceTrackCommandCfg(
        asset_name="robot",
        body_name="wrist_3_link",
        sensor_name="contact_forces",
        task_dim=1,# 期望跟踪力的维度
        force_epsilon=0.1,  # 期望力容错率
        force_direct=[[0.0, 0.0, 1.0]],#期望力维度的方向,沿z轴正方向
        force_value=[10.0],# 期望力大小 
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
    )

@configclass
class ActionsCfg:
    """Action specifications for the MDP."""
    joint_effort_base_impedence = mdp.Force2effortActionCfg(
        asset_name="robot", 
        joint_names=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"], 
        scale=100.0,
        sensor_name="contact_forces",
        end_tool_name="wrist_3_link",
        robot_stiffness=[50.0, 50.0, 0, 12.0, 12.0, 12.0],
        robot_damping=[15.0, 15.0, 15.0, 2.0, 2.0, 2.0],
        desried_force = - 5.0,#z方向期望力大小
        #根据场景进行定义（注意速度和位置的关系，dt=1/60）
        #等待设置
        x_way_reference=[0.3,0.55,0.01],#定义x方向上末端位置的初始点、终点、速度，单位m和m/s
        z_way_reference=[0.3,0.3,0.0],#定义z方向上末端位置的初始点、终点、速度，单位m和m/s
        y_way_reference=[0.3,0.3,0.0],#定义y方向上末端位置的初始点、终点、速度，单位m和m/s
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        #用于计算动作
        #文献中包括：上一轮更新后的控制律、当前末端位置

        # observation terms (order preserved)
        impedence_alpha = ObsTerm(func=mdp.impedence_alpha_last)
        end_pos = ObsTerm(func=mdp.end_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", body_names=["wrist_3_link"])})
        
        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
    
    @configclass
    class criticCfg(ObsGroup):
        #用于进行价值函数计算
        #文献中包括：当前位置和力偏差
        force_err = ObsTerm(func=mdp.force_err, params={"sensor_name": "contact_forces", "command_name": "force_target"})
        end_pos = ObsTerm(func=mdp.end_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", body_names=["wrist_3_link"])})

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: criticCfg = criticCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    # 重置机械臂位置
    reset_end_position = EventTerm(
        func=mdp.reset_endpos_by_offset,
        mode="reset",
        params={
            "joint_value":{
                "shoulder_pan_joint": 0.3288,
                "shoulder_lift_joint": -1.6306,
                "elbow_joint": 1.8851,
                "wrist_1_joint": -0.2545,
                "wrist_2_joint": 0.3288,
                "wrist_3_joint": -3.1416,
            }     # 末端位置为(0.3,0.3,0.32)欧拉角xyz(-pi/2,0,0)
        },
    )

    #重置接触环境
    # reset_contact_env = EventTerm(
    #     func=mdp.reset_env_by_radom,
    #     mode="reset",
    #     params={
    #         "init_workpiece_position": (0.3,0.3,0.3),#工件初始刀具位置的坐标
    #         "workpiece_range": {
    #             "x": (0.3,0.6),
    #             "y": (0.35,0.45),
    #             "z": (0.1,0.5)
    #         },#xyz方向工件大小
    #     },
    # )
    
@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # (1) Constant running reward
    alive = RewTerm(func=mdp.is_alive, weight=1.0)
    # (2) Failure penalty
    terminating = RewTerm(func=mdp.is_terminated, weight=-2.0)
    # (3) Primary task: keep pole upright
    force_track = RewTerm(
        func=mdp.force_target_reward,
        weight=1.0,
        params={
            "r_const": 5,
            "r_weight": [0,0,5],  # 权重列表，长度与期望力维度相同
            "sensor_name": "contact_forces",
            "command_name": "force_target"},
    )
    


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # (1) Time out
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # (2) Cart out of bounds
    # cart_out_of_bounds = DoneTerm(
    #     func=mdp.joint_pos_out_of_manual_limit,
    #     params={"asset_cfg": SceneEntityCfg("robot", joint_names=["slider_to_cart"]), "bounds": (-3.0, 3.0)},
    # )

##
# Environment configuration
##


@configclass
class ImpedenceSacEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: ImpedenceSacSceneCfg = ImpedenceSacSceneCfg(
        num_envs=2, env_spacing=4.0)
    # Basic settings
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    # Post initialization
    def __post_init__(self) -> None:
        """Post initialization."""
        # general settings
        self.decimation = 2
        self.episode_length_s = 5
        # viewer settings
        self.viewer.eye = (8.0, 0.0, 5.0)
        # simulation settings
        self.sim.dt = 1 / 30
        self.sim.render_interval = self.decimation

class ImpedenceSacEnvCfg_play(ImpedenceSacEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.episode_length_s = 5
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.scene.replicate_physics=False
        # disable randomization for play
        self.observations.policy.enable_corruption = False