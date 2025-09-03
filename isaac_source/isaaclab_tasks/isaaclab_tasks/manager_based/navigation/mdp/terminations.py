from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers.command_manager import CommandTerm

"""
MDP terminations.
"""

def arrive(env: ManagerBasedRLEnv, threshold: float, command_name: str) -> torch.Tensor:
    """Reward position tracking with tanh kernel."""
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :2]
    distance = torch.norm(des_pos_b, dim=1)
    return ((distance <= 5.0).bool() * (env.episode_length_buf >= 10).bool()).bool()

def out_of_region(
    env: ManagerBasedRLEnv, threshold_l: float, threshold_h: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Terminate when the asset's root height is below the minimum height.

    Note:
        This is currently only supported for flat terrains, i.e. the minimum height is in the world frame.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject = env.scene[asset_cfg.name]
    robot_position = asset.data.root_pos_w[:, 0:2] - env.scene._default_env_origins[..., 0:2]
    out_of_region = (
        (robot_position[:, 0] < threshold_l)
        | (robot_position[:, 0] > threshold_h)
        | (robot_position[:, 1] < threshold_l)
        | (robot_position[:, 1] > threshold_h)
    ).bool()
    return out_of_region

"""
Contact sensor.
"""


def illegal_contact(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Terminate when the contact force on the sensor exceeds the force threshold."""
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    # check if any contact force exceeds the threshold
    return torch.any(
        torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold, dim=1
    )

# def is_point_in_polygon_batch(polygons, points):
#     # polygons: 形状为 (batch_size, num_vertices, 2)，表示每个多边形的顶点
#     # points: 形状为 (batch_size, num_points, 2)，表示要检测的点
#     batch_size = polygons.shape[0]
#     num_vertices = polygons.shape[1]
#     num_points = points.shape[1]

#     # 获取多边形的所有边
#     x1, y1 = polygons[:, :, 0], polygons[:, :, 1]
#     x2, y2 = torch.roll(x1, -1, dims=1), torch.roll(y1, -1, dims=1)  # 相邻顶点构成边

#     # 将每个点的坐标分别与多边形每条边进行比较
#     px, py = points[:, :, 0].unsqueeze(2), points[:, :, 1].unsqueeze(2)  # (batch_size, num_points, 1)

#     # 计算射线法的交点
#     # 条件1：点的y坐标要在边的y范围内
#     cond1 = (py > torch.minimum(y1.unsqueeze(1), y2.unsqueeze(1))) & (py <= torch.maximum(y1.unsqueeze(1), y2.unsqueeze(1)))

#     # 条件2：根据多边形的边计算x轴交点位置，要求点的x坐标小于交点的x坐标
#     intersection_x = x1.unsqueeze(1) + (py - y1.unsqueeze(1)) * (x2.unsqueeze(1) - x1.unsqueeze(1)) / (y2.unsqueeze(1) - y1.unsqueeze(1))
#     cond2 = px < intersection_x

#     # 根据两个条件判断交点个数
#     intersections = (cond1 & cond2).sum(dim=2)

#     # 如果交点个数为奇数，则点在多边形内部
#     is_inside = (intersections % 2 == 1)

#     return is_inside

def is_position_walkable(current_pos, walkable_regions_mask, mask_translate):
    """
    Check if the current positions are walkable using the walkable_regions_mask.

    Args:
        current_pos (torch.Tensor): Tensor of shape (num_envs, 1, 2), representing the positions to check.
        walkable_regions_mask (np.ndarray): 2D or 3D mask where walkable areas are marked (e.g., 255 for walkable).
        mask_translate (np.ndarray): Translation vector to align positions with the mask.

    Returns:
        torch.Tensor: Boolean tensor of shape (num_envs,) indicating whether each position is walkable.
    """
    # Convert current_pos to integer indices in the mask
    indices = (current_pos + mask_translate).floor().long()

    # Ensure indices are within bounds of the mask
    indices[..., 0] = indices[..., 0].clamp(0, walkable_regions_mask.shape[1] - 1)
    indices[..., 1] = indices[..., 1].clamp(0, walkable_regions_mask.shape[0] - 1)

    # Check if the positions are walkable
    walkable = []
    for i in range(indices.shape[0]):
        x, y = indices[i, 0, 0].item(), indices[i, 0, 1].item()
        walkable.append(walkable_regions_mask[y, x, 0] == 255)  # Check if the mask value is 255 (walkable)

    return torch.tensor(walkable, dtype=torch.bool, device=current_pos.device)

def out_of_walkable_region(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Penalize terminated episodes that don't correspond to episodic timeouts."""
    current_pos = env.scene['robot'].data.root_state_w[:, :2].reshape(-1, 1, 2) - env.scene._default_env_origins[..., :2].reshape(-1, 1, 2)
    
    
    walkable_regions_mask = env.scene.walkable_regions_mask  # Assume this is a 2D NumPy array
    mask_translate = torch.from_numpy(env.scene.mask_translate).to('cuda')  # Translation vector for alignment

    # Check if positions are walkable
    is_walkable = is_position_walkable(current_pos, walkable_regions_mask, mask_translate)

    # itersection = is_point_in_polygon_batch(env.scene.polylines_of_all_walkable_regions[..., :2].reshape(current_pos.shape[0], -1, 2) - env.scene._default_env_origins[..., :2].reshape(-1, 1, 2), current_pos)
    # env.scene.on_walkable_region = itersection
    return (1 - is_walkable.float()).bool().reshape(-1)