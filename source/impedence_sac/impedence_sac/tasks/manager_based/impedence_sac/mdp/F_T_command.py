from __future__ import annotations
import numpy as np
import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import combine_frame_transforms, compute_pose_error, quat_from_euler_xyz, quat_unique
from . import impedence_config as imp_cfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .F_T_command_cfg import ForceTrackCommandCfg


class ForceTrackCommand(CommandTerm):
    """Command generator that loads pose commands from a file."""

    cfg: ForceTrackCommandCfg

    def __init__(self, cfg: ForceTrackCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)

        self.robot: Articulation = env.scene[cfg.asset_name]
        self.sensor: Articulation = env.scene[cfg.sensor_name]
        self.body_idx = self.robot.find_bodies(cfg.body_name)[0][0]
        self.force_command = torch.zeros(self.num_envs, cfg.task_dim, device=self.device)
        self.task_force_measure = torch.zeros(self.num_envs, cfg.task_dim, device=self.device)
        self.pose_command_b = torch.zeros(self.num_envs, 7, device=self.device)  # (x, y, z, qw, qx, qy, qz)
        self.pose_command_w = torch.zeros_like(self.pose_command_b)
        self.metrics["force_error"] = torch.zeros(self.num_envs, device=self.device)

        imp_cfg.training_envnum = self.num_envs  #设置全局环境数
        imp_cfg.training_device = self.device  #设置全局设备
        # load commands from setting
        self.force_command = torch.tensor(cfg.force_value).repeat(self.num_envs, 1).to(self.device)
    def __str__(self) -> str:
        msg = "ForceTrackCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}\n"
        return msg
    
    @property
    def command(self) -> torch.Tensor:
        """The desired pose command. Shape is (num_envs, 7).

        The first three elements correspond to the position, followed by the quaternion orientation in (w, x, y, z).
        """
        return self.force_command
    
    def _update_metrics(self):
        #只获取任务空间的力测量值
        force_measure = self.sensor.data.net_forces_w[:, :, 2]
        # for i in range(self.cfg.task_dim):
        #     # 取任务空间方向向量
        #     force_vector = torch.tensor(self.cfg.force_direct[i], device=self.device).view(1, -1)
        #     force_vector = force_vector/torch.norm(force_vector, dim=-1, keepdim=True)  # 归一化
        #     task_force=(force_measure * force_vector).sum(dim=-1, keepdim=True)  # 计算任务方向力
        #     self.task_force_measure[:, i] = task_force.squeeze(-1)  # 存储任务方向力
        # force_error = self.force_command- self.task_force_measure
        force_error = self.force_command - force_measure
        self.metrics["force_error"] = torch.norm(force_error, dim=-1)

    def _resample_command(self, env_ids: Sequence[int]):
        # 从 pose_dataset 中随机采样 len(env_ids) 条
        # random_ids = torch.randint(0, self.pose_dataset.shape[0], (len(env_ids),), device=self.device)
        # poses = self.pose_dataset[random_ids]
        # print("poses:", poses)
        # 如果需要确保 quaternion 实部为正
        # if self.cfg.make_quat_unique:
        #     poses[:, 3:] = quat_unique(poses[:, 3:])
        # self.pose_command_b[env_ids] = poses
        pass
    
    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        # if debug_vis:
        #     if not hasattr(self, "goal_pose_visualizer"):
        #         self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
        #         self.current_pose_visualizer = VisualizationMarkers(self.cfg.current_pose_visualizer_cfg)
        #     self.goal_pose_visualizer.set_visibility(True)
        #     self.current_pose_visualizer.set_visibility(True)
        # else:
        #     if hasattr(self, "goal_pose_visualizer"):
        #         self.goal_pose_visualizer.set_visibility(False)
        #         self.current_pose_visualizer.set_visibility(False)
        pass

    def _debug_vis_callback(self, event):
        # if not self.robot.is_initialized:
        #     return
        # self.goal_pose_visualizer.visualize(self.pose_command_w[:, :3], self.pose_command_w[:, 3:])
        # body_link_state_w = self.robot.data.body_state_w[:, self.body_idx]
        # self.current_pose_visualizer.visualize(body_link_state_w[:, :3], body_link_state_w[:, 3:7])
        pass