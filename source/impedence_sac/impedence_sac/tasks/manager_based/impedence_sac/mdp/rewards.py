# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi
from . import impedence_config as imp_cfg



if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv




def force_target_reward(
        env: ManagerBasedRLEnv, 
        r_const: int,
        r_weight: list[float],
        command_name: str = "force_target", 
        sensor_name: str = "contact_forces"
        ) -> torch.Tensor:
    #计算力跟踪误差
    reward_const = torch.tensor([r_const], dtype=torch.float32,device=imp_cfg.training_device).repeat(imp_cfg.training_envnum, 1)
    reward_weight = torch.tensor(r_weight, dtype=torch.float32, device=imp_cfg.training_device).repeat(imp_cfg.training_envnum, 1)
    force_command = env.command_manager.get_command(command_name)
    contact_sensor = env.scene.sensors[sensor_name]
    contact_force_value =torch.zeros_like(force_command)
    contact_force_value[:,0] = contact_sensor.data.net_forces_w[:,:,2].squeeze(1)
    use_relative =True
    if use_relative:
        eps =  1e-6
        force_err = (force_command - contact_force_value) / (torch.abs(force_command) + eps)
    else:
        force_err = force_command - contact_force_value
    #计算奖励
    reward = reward_const - (force_err ** 2* reward_weight).sum(dim=1, keepdim=True)
    return reward.squeeze(-1)