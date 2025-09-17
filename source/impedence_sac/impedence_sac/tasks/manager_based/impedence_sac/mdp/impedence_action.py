from __future__ import annotations

import pinocchio as pin
import torch
import numpy as np
from collections.abc import Sequence
from typing import TYPE_CHECKING

import carb
import omni.log
import isaaclab.utils.string as string_utils
from isaaclab.assets.articulation import Articulation
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_mul, quat_conjugate, normalize, combine_frame_transforms, quat_error_magnitude, quat_mul
from pinocchio.robot_wrapper import RobotWrapper
from . import impedence_config as imp_cfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from . import impedence_action_cfg


class JointAction(ActionTerm):

    cfg: impedence_action_cfg.JointActionCfg
    """The configuration of the action term."""
    _asset: Articulation
    """The articulation asset on which the action term is applied."""
    _scale: torch.Tensor | float
    """The scaling factor applied to the input action."""
    _offset: torch.Tensor | float
    """The offset applied to the input action."""
    pos_rel_last: torch.Tensor | float
    """The last relative position of the joints, used for relative position actions."""

    def __init__(self, cfg: impedence_action_cfg.JointActionCfg, env: ManagerBasedEnv,asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),) -> None:
        # initialize the action term
        super().__init__(cfg, env)
        self.robot_asset: Articulation = env.scene[asset_cfg.name]
        self.sensor_asset: Articulation = env.scene[cfg.sensor_name]
        self.ur5_urdf_path = "/home/user/sly/impedence_sac/source/impedence_sac/impedence_sac/aseets/urdf/ur_description/urdf/ur5.urdf"
        self.robot_model= pin.buildModelFromUrdf(self.ur5_urdf_path)
        #初始化控制律
        self.impedence_alpha = torch.zeros(self.num_envs, 6,device=self.device)
        #初始化关节力矩
        self.torque = torch.zeros(self.num_envs, self.robot_model.nq, device=self.device)
        # resolve the joints over which the action term is applied
        self._joint_ids, self._joint_names = self.robot_asset.find_joints(self.cfg.joint_names)
        self._endtool_id,self._endtool_name=self.robot_asset.find_bodies([cfg.end_tool_name])
        self._num_joints = len(self._joint_ids)
        self._num_force = len(self._endtool_id)
        # log the resolved joint names for debugging
        carb.log_info(
            f"Resolved joint names for the action term {self.__class__.__name__}:"
            f" {self._joint_names} [{self._joint_ids}]"
        )

        # Avoid indexing across all joints for efficiency
        if self._num_joints == self.robot_asset.num_joints:
            self._joint_ids = slice(None)

        # create tensors for raw and processed actions
        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self.raw_actions)

        # parse scale
        if isinstance(cfg.scale, (float, int)):
            self._scale = float(cfg.scale)
        elif isinstance(cfg.scale, dict):
            self._scale = torch.ones(self.num_envs, self.action_dim, device=self.device)
            # resolve the dictionary config
            index_list, _, value_list = string_utils.resolve_matching_names_values(self.cfg.scale, self._joint_names)
            self._scale[:, index_list] = torch.tensor(value_list, device=self.device)
        else:
            raise ValueError(f"Unsupported scale type: {type(cfg.scale)}. Supported types are float and dict.")
        # parse offset
        if isinstance(cfg.offset, (float, int)):
            self._offset = float(cfg.offset)
        elif isinstance(cfg.offset, dict):
            self._offset = torch.zeros_like(self._raw_actions)
            # resolve the dictionary config
            index_list, _, value_list = string_utils.resolve_matching_names_values(self.cfg.offset, self._joint_names)
            self._offset[:, index_list] = torch.tensor(value_list, device=self.device)
        else:
            raise ValueError(f"Unsupported offset type: {type(cfg.offset)}. Supported types are float and dict.")
        #任务初始位姿（位置+四元数）、刚度、阻尼
        self.task_stiffness=torch.tensor(cfg.robot_stiffness, device=self.device).view(1, -1).repeat(self.num_envs, 1)
        self.task_damping=torch.tensor(cfg.robot_damping, device=self.device).view(1, -1).repeat(self.num_envs, 1)
        self.frame_id = self.robot_model.getFrameId("wrist_3_link")
        self.data = self.robot_model.createData()
        self.pos_err = torch.zeros((self.num_envs, 6), device=self.device)
        self.speed_err = torch.zeros((self.num_envs, 6), device=self.device)
        self.desried_force = torch.zeros(self.num_envs, 6,device=self.device)
        self.desried_force[:,2] = cfg.desried_force
        self.task_stiffness_init = torch.zeros((self.num_envs, 6), device=self.device)
        self.task_damping_init = torch.zeros((self.num_envs, 6), device=self.device)
        self.position_target = torch.zeros((self.num_envs, self._num_joints), device=self.device)
    """
    Properties.
    """

    @property
    def action_dim(self) -> int:
        return self._num_force

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    """
    Operations.
    """

    def process_actions(self, actions: torch.Tensor):
        # store the raw actions
        self._raw_actions[:] = actions.clamp(-100, 100)
        scaled_actions = self._raw_actions * self._scale + self._offset
        self._processed_actions[:] = scaled_actions[:]

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0


class Jointf2eAction(JointAction):
    #复现代码仅进行z方向力跟踪和x方向上固定轨迹

    cfg: impedence_action_cfg.Force2effortActionCfg
    """The configuration of the action term."""

    def __init__(self, cfg: impedence_action_cfg.Force2effortActionCfg, env: ManagerBasedEnv):
        # initialize the action term
        super().__init__(cfg, env)
        self.cfg=cfg
        self.env=env
        # use zero offset for relative position
        if cfg.use_zero_offset:
            self._offset = 0.0
        

    

    def apply_actions(self):
        #计算阻抗控制律
        #获取参考轨迹 
        end_pos_reference_b = torch.zeros((self.num_envs, 3), device=self.device)
        end_pos_reference_w = torch.zeros((self.num_envs, 7), device=self.device)
        end_pos_reference_b[:,0]=self.cfg.x_way_reference[0]+self.cfg.x_way_reference[2]*imp_cfg.training_action_dt/30
        end_pos_reference_b[:,2]=self.cfg.z_way_reference[0]+self.cfg.z_way_reference[2]*imp_cfg.training_action_dt/30
        end_pos_reference_b[:,1]=self.cfg.y_way_reference[0]+self.cfg.y_way_reference[2]*imp_cfg.training_action_dt/30
        end_pos_reference_w[:,3]= - 0.70710678
        end_pos_reference_w[:,4]= 0.70710678
        end_pos_reference_w[:,0:3],_=combine_frame_transforms(self.robot_asset.data.root_state_w[:, :3], self.robot_asset.data.root_state_w[:, 3:7], end_pos_reference_b)
        end_pos_curr = self.robot_asset.data.body_state_w[:, self._endtool_id, 0:7].squeeze(1)
        end_speed_curr = self.robot_asset.data.body_state_w[:, self._endtool_id, 7:13].squeeze(1)
        #四元数是旋转的双覆盖群，不同表现形式计算的旋转偏差符号相反
        #这样会导致结果发散
        #因此对当前状态下的四元数符号进行统一
        for i in range(self.num_envs):
            if end_pos_curr[i,3]>0:
                end_pos_curr[i,3:7] = - end_pos_curr[i,3:7]
                #且转角速度由四元数和角速度计算获得，所以也需要统一
                end_speed_curr[i,3:6] = - end_speed_curr[i,3:6]
        
        self.pos_err[:,0:3] = end_pos_reference_w[:,0:3] - end_pos_curr[:,0:3]
        self.pos_err[:,3:6] = 2.0*normalize(quat_mul(end_pos_reference_w[:,3:7], quat_conjugate(end_pos_curr[:,3:7])))[:,1:]
        
        end_speed_reference = torch.zeros((self.num_envs, 6), device=self.device)
        end_speed_reference[:,0]=self.cfg.x_way_reference[2]
        self.speed_err = end_speed_reference - end_speed_curr
        #这里需要注意一下速度的跟随
        self.speed_err[:,3:6] = 0
        #获取真实接触力
        contact_sensor = self.env.scene.sensors["contact_forces"]
        contact_force_value = contact_sensor.data.net_forces_w[:,:,].squeeze(1)
        contact_pose_value = contact_sensor.data.pos_w
        contact_sensor_pos = contact_sensor.data.contact_pos_w

        imp_cfg.training_action_dt = 1 + imp_cfg.training_action_dt
        #计算阻抗控制率
        # self.impedence_alpha[:,0] = self.task_stiffness[:, 0] * (end_pos_x_reference_w - end_pos_x_curr) - self.task_damping[:, 0] * (end_speed_x_reference - end_speed_x_curr)
        # self.impedence_alpha[:,2] = self.task_stiffness[:, 2] * (end_pos_z_reference_w - end_pos_z_curr) - self.task_damping[:, 2] * (end_speed_z_reference - end_speed_z_curr)
        self.impedence_alpha = self.task_stiffness * self.pos_err + self.task_damping * self.speed_err + self.desried_force#-contact_force_value)
        #将策略输出的前馈增加到阻抗控制率上
        # self.impedence_alpha[:,2] = self.impedence_alpha[:,2] + self.processed_actions.squeeze(1)
        imp_cfg.set_training_impedence_alpha(self.impedence_alpha[:,2].unsqueeze(1))
        # print("impedence_alpha:", self.impedence_alpha)
        #计算阻抗控制率对应的关节力矩
        joint_pos = self.robot_asset.data.joint_pos[:, self._joint_ids]
        # print("apply_actions: joint_pos:", joint_pos)
        joint_vel = self.robot_asset.data.joint_vel[:, self._joint_ids]
        # print("apply_actions: joint_vel:", joint_vel)
        for i in range(self.num_envs):
            single_robot_joint_pos = joint_pos[i, :].cpu().numpy()
            single_robot_joint_vel = joint_vel[i, :].cpu().numpy()
            #计算雅可比矩阵(并取位置部分雅可比)
            pin.forwardKinematics(self.robot_model, self.data, single_robot_joint_pos)
            #巨坑！！！！！！！！！！！！！！！！！！！！！！
            #Pinocchio 基于 Eigen 库，
            # 并且为了与 Featherstone 的算法高效兼容，
            # 它使用了一种特殊的空间向量内存布局：
            # 理论上的空间向量： γ = [vx, vy, vz, ωx, ωy, ωz] (先线速度v, 后角速度ω)
            # Pinocchio (Eigen) 的实际内存布局： [vx, vz, -vy, ωx, ωz, -ωy]
            # # 这种布局看似奇怪，但是为了让连续的两个空间向量在内存中交错存储，从而可以利用现代CPU的SIMD指令进行高效计算。这是一种以可读性换取计算性能的优化。
            J_std = pin.computeFrameJacobian(self.robot_model, self.data, single_robot_joint_pos, self.frame_id, pin.LOCAL)
            J = J_std.copy()
            J[0,:] = J_std[0,:]
            J[1,:] = J_std[2,:]
            J[2,:] = - J_std[1,:]
            J[3,:] = J_std[3,:]
            J[4,:] = J_std[5,:]
            J[5,:] = - J_std[4,:]
            #计算摩擦项
            friction_torque = np.diag([0.0]*self.robot_model.nv) @ single_robot_joint_vel
            #计算重力项
            gravity_torque = pin.rnea(self.robot_model, self.data, single_robot_joint_pos,v=np.zeros(self.robot_model.nv), a=np.zeros(self.robot_model.nv))
            #计算关节力矩
            total_torque = J.T.dot(self.impedence_alpha[i, :].cpu().numpy()) 
            # print("joint_pos:", joint_pos)
            end_state_curr = self.robot_asset.data.body_state_w[:, 6, 0:13].squeeze(1)
            print("end_state_curr:", end_state_curr)
            print("end_pos_reference_w:", end_pos_reference_w)
            print("joint_vel:", joint_vel)
            # print("total_torque:", total_torque)
            total_torque = total_torque + friction_torque + gravity_torque
            self.torque[i, :] = torch.from_numpy(total_torque).to(self.torque.device, dtype=self.torque.dtype)
            # damn!机械臂不采用力控。且力控不安全
            # 通过仿真设置的刚度和阻尼设置期望位置和速度
            # 速度采用当前速度，即偏差为0 
            self.position_target[i, :] = joint_pos[i, :] + self.torque[i,:] / self.task_stiffness[i, :]
            
            print("torque:", self.torque)
        print("pos_err:", self.pos_err)
        print("dt:", imp_cfg.training_action_dt)
        # print("end_speed_curr:", end_speed_curr)
        # print("alpha:", self.impedence_alpha)
        # print("ee_vel:", self.robot_asset.data.body_state_w[:, self._endtool_id, 7:13])
        
        self.robot_asset.write_joint_stiffness_to_sim(self.task_stiffness_init,self._joint_ids)
        self.robot_asset.write_joint_damping_to_sim(self.task_damping_init,self._joint_ids)
        self.robot_asset.set_joint_effort_target( self.torque,self._joint_ids)
        # self.robot_asset.set_joint_position_target(self.position_target,self._joint_ids)
        self.robot_asset.write_data_to_sim()
        