from dataclasses import MISSING

from isaaclab.controllers import DifferentialIKControllerCfg
from  isaaclab.managers.action_manager import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from . import impedence_action

##
# Joint actions.
##


@configclass
class JointActionCfg(ActionTermCfg):
    """Configuration for the base joint action term.

    See :class:`JointAction` for more details.
    """
    # asset_name: list[str] = MISSING
    joint_names: list[str] = MISSING
    """List of joint names or regex expressions that the action will be mapped to."""
    scale: float | dict[str, float] = 1.0
    """Scale factor for the action (float or dict of regex expressions). Defaults to 1.0."""
    offset: float | dict[str, float] = 0.0
    """Offset factor for the action (float or dict of regex expressions). Defaults to 0.0."""

@configclass
class Force2effortActionCfg(JointActionCfg):
    """Configuration for the joint position action term.

    See :class:`JointPositionAction` for more details.
    """

    class_type: type[ActionTerm] = impedence_action.Jointf2eAction

    use_zero_offset: bool = True
    sensor_name: str = MISSING
    "力传感器"
    end_tool_name: str = MISSING
    "工具名称"
    x_way_reference: list[list[float]]= MISSING
    "x方向参考轨迹(位置、速度)"
    y_way_reference: list[list[float]]= MISSING
    "y方向参考轨迹(位置、速度)"
    z_way_reference: list[list[float]]= MISSING
    "z方向参考轨迹(位置、速度)"
    robot_stiffness: list[float] = MISSING
    "机器人空间刚度"
    robot_damping: list[float] = MISSING
    "机器人空间阻尼"
    desried_force: float = MISSING
    # task_direct: list[list[float]] = MISSING
    # """任务方向向量"""