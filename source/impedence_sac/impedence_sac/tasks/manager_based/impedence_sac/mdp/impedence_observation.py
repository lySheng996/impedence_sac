from __future__ import annotations

from dataclasses import MISSING
import torch
from typing import TYPE_CHECKING
import math

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers.manager_base import ManagerTermBase
from isaaclab.managers.manager_term_cfg import ObservationTermCfg
from isaaclab.sensors import Camera, Imu, RayCaster, RayCasterCamera, TiledCamera
from . import impedence_config as imp_cfg


if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

#观察者的创建会自动传入env  
def impedence_alpha_last(env: ManagerBasedEnv) -> torch.Tensor:
    #观测上一轮的控制律
    traning_impedence_alpha = imp_cfg.get_training_impedence_alpha()
    if traning_impedence_alpha is None:
        traning_impedence_alpha = torch.zeros(imp_cfg.training_envnum, imp_cfg.training_force_dim, device=imp_cfg.training_device)
    return traning_impedence_alpha


def end_pos_rel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    #观测末端相对位置
    object: RigidObject = env.scene[asset_cfg.name]
    end_body_ids = object.find_bodies(asset_cfg.body_names)[0][0]
    curr_end_pos_w = object.data.body_state_w[:, end_body_ids, 0:3]  # 获取末端位置
    curr_end_qua_w = object.data.body_state_w[:, end_body_ids, 3:7]  # 获取末端四元数
    base_pos_w = object.data.root_state_w[:, 0:3]  # 获取基座位置
    base_qua_w = object.data.root_state_w[:, 3:7]  # 获取基座四元数
    base_qua_w_inv = math_utils.quat_conjugate(base_qua_w)  # 计算末端四元数的逆
    base_pos_w_inv = math_utils.quat_apply(base_qua_w_inv, -base_pos_w)  # 计算基座位置的逆

    curr_end_pos_b , _= math_utils.combine_frame_transforms(base_pos_w_inv, base_qua_w_inv, curr_end_pos_w)
    # print("curr_end_pos_b:",curr_end_pos_b)
    return curr_end_pos_b

def force_err(env: ManagerBasedEnv, command_name: str = "force_target", sensor_name: str = "contact_forces") -> torch.Tensor:
    #获取期望力大小
    force_command = env.command_manager.get_command(command_name)
    #测量力传感真实数值(z方向)
    contact_sensor = env.scene.sensors[sensor_name]
    contact_force_value =torch.zeros_like(force_command)
    contact_force_value[:,0] = contact_sensor.data.net_forces_w[:,:,2].squeeze(1)
    print("contact_force_err:",force_command - contact_force_value)
    return force_command - contact_force_value
