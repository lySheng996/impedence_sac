import math
import torch
from dataclasses import MISSING

from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.markers.config import BLUE_ARROW_X_MARKER_CFG, FRAME_MARKER_CFG, GREEN_ARROW_X_MARKER_CFG
from isaaclab.utils import configclass

from .F_T_command import ForceTrackCommand

@configclass
class ForceTrackCommandCfg(CommandTermCfg):
    """Configuration for file-based pose command generator."""

    class_type: type = ForceTrackCommand  # 注意：后面类名要一致

    asset_name: str = MISSING
    """Name of the asset in the environment for which the commands are generated."""
    sensor_name: str = MISSING
    """Name of the sensor in the asset for which the commands are generated."""
    body_name: str = MISSING
    """Name of the body in the asset for which the commands are generated."""
    task_dim: int = MISSING
    "期望跟踪力的维度"
    force_direct:list[list[float]] = MISSING
    "期望力维度的方向,eg:[1, 0, 0]表示沿x轴正方向"
    force_value: list[float] = MISSING
    "期望力向量"
    force_epsilon: float = MISSING
    "期望力容错率"
    
