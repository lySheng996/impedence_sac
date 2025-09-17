from __future__ import annotations
import tempfile
import math
import numpy as np
import torch
import random
from typing import TYPE_CHECKING, Literal
from isaaclab.sim.schemas import schemas_cfg,RigidBodyPropertiesCfg, CollisionPropertiesCfg
import carb
import trimesh
from trimesh.path import polygons
import omni.physics.tensors.impl.api as physx
import omni.usd
from isaacsim.core.utils.extensions import enable_extension
import isaacsim.core.utils.prims as prim_utils
from pxr import Gf, Sdf, UsdGeom, Vt, UsdPhysics, PhysxSchema

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
import isaaclab.utils.math as math_utils
from isaaclab.actuators import ImplicitActuator
from isaaclab.assets import Articulation, DeformableObject, RigidObject
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.terrains import TerrainImporter
from . import impedence_config as imp_cfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.sim.spawners.spawner_cfg import  RigidObjectSpawnerCfg
from isaaclab.sim.converters import  MeshConverter,MeshConverterCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

def reset_endpos_by_offset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,##reset模式下必须传递的参数，不使用也要传递
    joint_value: dict[str, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset the robot joints with offsets around the default position and velocity by the given ranges.

    This function samples random values from the given ranges and biases the default joint positions and velocities
    by these values. The biased values are then set into the physics simulation.
    """
    # extract the used quantities (to enable type-hinting)
    imp_cfg.training_action_dt = 0
    sim: SimulationContext = env.sim
    asset: Articulation = env.scene[asset_cfg.name]
    joint_names = list(joint_value.keys())
    _joint_ids, _ = asset.find_joints(joint_names)
    #print("joint_pos_radom shape:", joint_pos_radom.shape)
    joint_pos_send = asset.data.default_joint_pos[:,_joint_ids].clone()
    # get default joint state
    for i, joint_name in enumerate(joint_names):
        if joint_name in joint_value:
            pos_value = joint_value[joint_name]
            joint_pos_send[:, i] = pos_value
    # clamp joint pos to limits
    stiffness_recover = joint_pos_send.clone()
    stiffness_recover[:] = 400.0
    damping_recover = stiffness_recover.clone()
    damping_recover[:] = 10.0
    joint_speed_zero = joint_pos_send.clone()
    joint_speed_zero[:] = 0.0
    asset.write_joint_stiffness_to_sim(stiffness_recover,_joint_ids)
    asset.write_joint_damping_to_sim(damping_recover,_joint_ids)
    asset.update(1/60)
    # asset.set_joint_velocity_target(joint_speed_zero,_joint_ids)
    # asset.set_joint_position_target(joint_pos_send,_joint_ids)
    # asset.write_data_to_sim()
    # for i in range(4):
    #     for j in range(30):
    #         sim.step()
    #     asset.update(1/6)
    #     joint_pos = asset.data.joint_pos[:, :]
    #     print("joint_pos:", joint_pos)
    # asset.update(1/6)
    asset.write_joint_position_to_sim(joint_pos_send,_joint_ids)
    asset.write_joint_velocity_to_sim(joint_speed_zero,_joint_ids)
    asset.update(1/6)
    
    # joint_effort_zero = joint_speed_zero.clone()
    # # stiffness_zero = joint_speed_zero.clone()
    # # damping_zero = joint_speed_zero.clone()
    # asset.set_joint_effort_target(joint_effort_zero,_joint_ids)
    # asset.write_data_to_sim()
    # sim.step()
    # asset.write_joint_stiffness_to_sim(stiffness_zero,_joint_ids)
    # asset.write_joint_damping_to_sim(damping_zero,_joint_ids)
    # asset.write_joint_velocity_to_sim(joint_speed_zero,_joint_ids)
    # asset.update(1)
    
    end_state_curr = asset.data.body_state_w[:, 6, 0:13].squeeze(1)
    print("end_state_curr:", end_state_curr)

def reset_env_by_radom(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,##reset模式下必须传递的参数，不使用也要传递
    init_workpiece_position: tuple[float, float, float] ,
    workpiece_range: dict[str, tuple[float, float]] ,
):
    
    #创建工件（被接触物体的mesh网格）
    #分5段产生工件截面曲线(截面建立在xy平面，之后再旋转)
    #构建除了曲线外，其余部分的端点
    curve_step = np.linspace(0,1,1000)
    workpiece_x = np.zeros_like(curve_step)
    workpiece_y = np.zeros_like(workpiece_x)
    workpiece_x[0] = workpiece_x[999] = init_workpiece_position[0]
    workpiece_x[998] =workpiece_range["x"][1]
    workpiece_x[1] = init_workpiece_position[0] + 0.09
    workpiece_y[0] = workpiece_y[1] = init_workpiece_position[2]
    workpiece_y[999] = workpiece_y[998] = workpiece_range["z"][0] -0.1
    #随机产生范围内的曲线
    #x方向的路径确定
    workpiece_x[2:998] = np.linspace(workpiece_range["x"][0]+0.1, workpiece_range["x"][1], 996)
    #y方向的路径随机选择为直线，正弦，多项式曲线
    curve_choose = np.random.randint(0, 3)
    if curve_choose == 0:  #直线
        workpiece_y[2:998] = np.linspace(init_workpiece_position[2], random.uniform(workpiece_range["z"][0],workpiece_range["z"][1]), 996) 
    elif curve_choose == 1:  #正弦曲线
        #随机产生正弦函数
        max_z = workpiece_range["z"][1]
        amplitude = random.uniform(0.05*(max_z-init_workpiece_position[2]), 0.5*(max_z-init_workpiece_position[2]))
        frequency = random.uniform(0.001,0.0005)
        #初始相位随机化
        theta_0 = random.uniform(0, 1/frequency)
        step = math.pi * frequency
        offset = init_workpiece_position[2] - math.sin(theta_0) * amplitude
        for i in range(2, 998):
            theta = theta_0 + step * (i - 2)
            workpiece_y[i] = offset + amplitude * math.sin(theta)  
 
    elif curve_choose == 2:  #3次多项式曲线
        a = random.uniform(-10,10)
        b = random.uniform(-10,10)
        c = random.uniform(-10,10)
        for i in range(2, 998):
            workpiece_y[i] = a * (i-2)**3 + b * (i-2)**2 + c * (i-2) + init_workpiece_position[2]
        #将曲线范围限制在z方向的范围内
        workpiece_y[2:998] = 0.2*(workpiece_y[2:998]-init_workpiece_position[2])/np.max(np.abs(workpiece_y[2:998]-init_workpiece_position[2])) + init_workpiece_position[2]
    
    #1.将workpiece_y和workpiece_x组合成工件的截面曲线
    workpiece_curve = np.column_stack((workpiece_x, -workpiece_y))
    if not np.array_equal(workpiece_curve[0], workpiece_curve[-1]):
        workpiece_curve = np.vstack((workpiece_curve, workpiece_curve[0]))
    # print("curve_choose:", curve_choose)
    # print("workpiece range:", workpiece_curve[996])

    # 2. 创建多边形并拉伸
    polygon = polygons.Polygon(workpiece_curve)
    extruded_mesh = trimesh.creation.extrude_polygon(polygon, height=workpiece_range["y"][1] - workpiece_range["y"][0] )
    rotation = trimesh.transformations.rotation_matrix(-math.pi / 2, [1, 0, 0])  # 绕X轴旋转-90度
    extruded_mesh.apply_transform(rotation)

    filename="/home/user/sly/impedence_sac/source/impedence_sac/impedence_sac/aseets/usd/temp_workpiece.obj"
    extruded_mesh.export(filename)

    for env_idx in range(env.scene.num_envs):
        prim_path = f"/World/envs/env_{env_idx}/Workpiece"
        # 先删除旧的 prim（如果有的话）
        if prim_utils.is_prim_path_valid(prim_path):
            prim_utils.delete_prim(prim_path)

        mesh_config = MeshConverterCfg(
            asset_path=filename,
            collision_approximation="convexHull",  # 可换 convexDecomposition
            collision_props=CollisionPropertiesCfg(collision_enabled=True),
        )
        mesh_converter = MeshConverter(mesh_config)
        # --- 3. 创建 MeshConverterCfg 并放入场景 ---
        stage = omni.usd.get_context().get_stage()
        prim_utils.create_prim(prim_path, usd_path=mesh_converter.usd_path)
        prim = stage.GetPrimAtPath(prim_path)
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(-0.05,init_workpiece_position[1], 0.0))
        