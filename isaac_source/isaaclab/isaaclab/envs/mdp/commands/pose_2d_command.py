# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sub-module containing command generators for the 2D-pose for locomotion tasks."""

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.terrains import TerrainImporter
from isaaclab.utils.math import quat_from_euler_xyz, quat_rotate_inverse, wrap_to_pi, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .commands_cfg import TerrainBasedPose2dCommandCfg, UniformPose2dCommandCfg


import omni
# from isaacsim.asset.gen.omap import _omap
import cv2
import pytest
import numpy as np

class UniformPose2dCommand(CommandTerm):
    """Command generator that generates pose commands containing a 3-D position and heading.

    The command generator samples uniform 2D positions around the environment origin. It sets
    the height of the position command to the default root height of the robot. The heading
    command is either set to point towards the target or is sampled uniformly.
    This can be configured through the :attr:`Pose2dCommandCfg.simple_heading` parameter in
    the configuration.
    """

    cfg: UniformPose2dCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: UniformPose2dCommandCfg, env: ManagerBasedEnv):
        """Initialize the command generator class.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        # initialize the base class
        super().__init__(cfg, env)

        # obtain the robot and terrain assets
        # -- robot
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.count = 0

        # crete buffers to store the command
        # -- commands: (x, y, z, heading)
        self.pos_command_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.heading_command_w = torch.zeros(self.num_envs, device=self.device)
        self.pos_command_b = torch.zeros_like(self.pos_command_w)
        self.heading_command_b = torch.zeros_like(self.heading_command_w)
        self.temp_target_vec = torch.zeros_like(self.pos_command_w)
        self.relative_movement = torch.zeros_like(self.pos_command_w)
        self.distance_between_frame = torch.zeros_like(self.pos_command_w)
        # -- metrics
        self.metrics["error_pos"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["error_heading"] = torch.zeros(self.num_envs, device=self.device)
            

    def __str__(self) -> str:
        msg = "PositionCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tResampling time range: {self.cfg.resampling_time_range}"
        return msg

    """
    Properties
    """

    @property
    def command(self) -> torch.Tensor:
        """The desired 2D-pose in base frame. Shape is (num_envs, 4)."""
        if hasattr(self, 'relative_movement'):
            return torch.cat([self.pos_command_b, self.heading_command_b.unsqueeze(1), self.relative_movement, self.distance_between_frame[:, 0:1]], dim=1)
        else:
            return torch.cat([self.pos_command_b, self.heading_command_b.unsqueeze(1), torch.zeros_like(self.pos_command_b), self.distance_between_frame[:, 0:1]], dim=1)

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        # logs data
        self.metrics["error_pos_2d"] = torch.norm(self.pos_command_w[:, :2] - self.robot.data.root_pos_w[:, :2], dim=1)
        self.metrics["error_heading"] = torch.abs(wrap_to_pi(self.heading_command_w - self.robot.data.heading_w))

    def _resample_command(self, env_ids: Sequence[int]):
        self.pos_command_w[env_ids] = self._env.scene.env_origins[env_ids]
        # offset the position command by the current root position
        
        
        #0826 debug
        engine = self._env.scene.engine
        N = 10
        self.count = (1 + self.count) % N
        
        # engine.reset()
        
        # from metaurban.engine.engine_utils import set_global_random_seed
        # # set_global_random_seed((self.count + engine.gets_start_index(engine.global_config)) % engine.global_config['num_scenarios'])
        # engine.seed(self.count)
        # engine.map_manager.reset()
        # engine.human_manager.reset()
        
        
        mask = engine.walkable_regions_mask
        start_end_regions_mask = engine.start_end_regions_mask
        mask_translate = engine.mask_translate
        from metaurban.policy.get_planning import get_planning
        #start_points, end_points = random_start_and_end_points(mask[:, :, 0], mask_translate, 1, starts_init=[(start_x + mask_translate[0], start_y + mask_translate[1])])
        
        
        # walkable_regions = engine.human_manager._get_walkable_regions(engine.map_manager.current_map)
        # start_points, end_points = engine.human_manager.random_start_and_end_points(walkable_regions[:, :, 0], 1)
        # start_points, end_points = [self._env.scene.start_points[self.count]], [self._env.scene.end_points[self.count]]
        
        # random_start_and_end_points(start_end_regions_mask[:, :, 0], mask_translate, 1)
        # print(f'[INFO] Planning is started: {start_points} -> {end_points}')
        # time_length_lists, nexts_list, speed_list, earliest_stop_pos_list = get_planning(
        #         [start_points],
                
        #         [engine.human_manager._get_walkable_regions(engine.map_manager.current_map)],
                
        #         [end_points],
                
        #         [len(start_points)],
                
        #         1
        # )
        # nexts_list = np.array(nexts_list[0]).transpose(1, 0, 2)
        # position_list = np.array(nexts_list).reshape(-1, 2)
        
        position_list = self._env.scene.nexts_list[self.count]
        
        position_list = np.array(position_list).reshape(-1, 2)
        position_list[..., 0] -= mask_translate[0]
        position_list[..., 1] -= mask_translate[1]
        
        print(f'[INFO] Position: {position_list[0]} -> {position_list[-1]}')
        
        position_list = torch.from_numpy(position_list).reshape(-1, 2).to(self.device)
        position_list_arrive_time = torch.where(torch.linalg.norm(position_list - position_list[-1], dim=1) < 1.0)[0].min()
        position_list = position_list[:position_list_arrive_time]
        heading_list = torch.arctan2(position_list[1:, 1] - position_list[:-1, 1], position_list[1:, 0] - position_list[:-1, 0]).to(self.device)
        from scipy.signal import savgol_filter
        
        # 2. 平滑 position
        pos_np = position_list.cpu().numpy()
        pos_x = pos_np[:, 0]
        pos_y = pos_np[:, 1]

        pos_x_smooth = savgol_filter(pos_x, window_length=11, polyorder=3)
        pos_y_smooth = savgol_filter(pos_y, window_length=11, polyorder=3)
        position_list_smooth = np.stack([pos_x_smooth, pos_y_smooth], axis=1)

        # 3. 计算 heading 并平滑
        heading = np.arctan2(
            position_list_smooth[1:, 1] - position_list_smooth[:-1, 1],
            position_list_smooth[1:, 0] - position_list_smooth[:-1, 0]
        )

        heading_sin = np.sin(heading)
        heading_cos = np.cos(heading)
        heading_sin_smooth = savgol_filter(heading_sin, window_length=11, polyorder=3)
        heading_cos_smooth = savgol_filter(heading_cos, window_length=11, polyorder=3)
        heading_smooth = np.arctan2(heading_sin_smooth, heading_cos_smooth)
    
        # 4. 删除相邻距离 < 0.05 的点
        mask = [True]  # 保留第一个点
        for i in range(1, len(position_list_smooth)):
            dist = np.linalg.norm(position_list_smooth[i] - position_list_smooth[i - 1])
            if dist >= 0.05:
                mask.append(True)
            else:
                # 计算 heading 差（注意角度归一化到 [-pi, pi]）
                if i - 1 < len(heading_smooth):
                    delta_heading = heading_smooth[i - 1] - heading_smooth[i - 2] if i - 2 >= 0 else 0
                    delta_heading = (delta_heading + np.pi) % (2 * np.pi) - np.pi  # wrap 到 [-pi, pi]
                    if abs(delta_heading) < np.deg2rad(15):  # 小于15度，允许小距离
                        mask.append(True)
                    else:
                        # 距离小 + 转角大，判定为原地转弯，剔除
                        mask.append(False)
                else:
                    mask.append(False)

        position_list_smooth = position_list_smooth[mask]
        heading_smooth = heading_smooth[mask[1:]]  # heading 少一个点

        # 5. 转成 tensor
        position_list = torch.from_numpy(position_list_smooth).to(self.device)
        heading_list = torch.from_numpy(heading_smooth).to(self.device)
        
        print('Start point:', position_list[0])
        print('Goal point:', position_list[-1])
        
        t = 0
        robot = self.robot
        djp = robot.data.default_joint_pos.clone()
        djv = robot.data.default_joint_vel.clone()
        robot.data.default_joint_pos = djp
        robot.data.default_joint_vel = djv
        robot.write_joint_state_to_sim(djp, djv)
        robot.write_root_velocity_to_sim(torch.zeros([1, 6]).float().to(self.device))
        robot_xyzw = self._env.scene.articulations["robot"]._data.root_state_w[..., 3:7]
        robot_xyzw[0, 0] = torch.cos(heading_list[t] / 2)
        robot_xyzw[0, -1] = torch.sin(heading_list[t] / 2)
        robot.write_root_pose_to_sim(torch.tensor([position_list[t, 0], position_list[t, 1], 1.45, robot_xyzw[0][0], robot_xyzw[0][1], robot_xyzw[0][2], robot_xyzw[0][3]]).reshape(1, 7).to(self.device))
        robot.write_data_to_sim()
        robot.reset()
        self._env.scene.reset()
        
        goal = position_list[-1]
        
        r = torch.empty(len(env_ids), device=self.device)
        self.pos_command_w[env_ids, 0] += goal[0]
        self.pos_command_w[env_ids, 1] += goal[1]
        self.pos_command_w[env_ids, 2] += self.robot.data.default_root_state[env_ids, 2]
        
        
        
        if self.cfg.simple_heading:
            # set heading command to point towards target
            target_vec = self.pos_command_w[env_ids] - self.robot.data.root_pos_w[env_ids]
            target_direction = torch.atan2(target_vec[:, 1], target_vec[:, 0])
            flipped_target_direction = wrap_to_pi(target_direction + torch.pi)

            # compute errors to find the closest direction to the current heading
            # this is done to avoid the discontinuity at the -pi/pi boundary
            curr_to_target = wrap_to_pi(target_direction - self.robot.data.heading_w[env_ids]).abs()
            curr_to_flipped_target = wrap_to_pi(flipped_target_direction - self.robot.data.heading_w[env_ids]).abs()

            # set the heading command to the closest direction
            self.heading_command_w[env_ids] = torch.where(
                curr_to_target < curr_to_flipped_target,
                target_direction,
                flipped_target_direction,
            )
        else:
            # random heading command
            self.heading_command_w[env_ids] = r.uniform_(*self.cfg.ranges.heading)
            
            
        if True:
            from metaurban.policy.get_planning import get_planning
            #start_points, end_points = random_start_and_end_points(mask[:, :, 0], mask_translate, 1, starts_init=[(start_x + mask_translate[0], start_y + mask_translate[1])])
            end_points, start_points = self.pos_command_w[:, :2].cpu().numpy(), self.robot.data.root_pos_w[:, :2].cpu().numpy()
            
            start_points = [tuple(p) for p in start_points]
            end_points = [tuple(p) for p in end_points]
            
            # start_points = [(start_x + mask_translate[0], start_y + mask_translate[1])]
            print(f'[INFO] Planning is started: {start_points} -> {end_points}')
        else:
            nexts_list = self._env.scene.position_list
        
        ###debug 0826
        # time_length_lists, nexts_list, speed_list, earliest_stop_pos_list = get_planning(
        #         [engine.human_manager.start_points],
                
        #         [engine.human_manager._get_walkable_regions(engine.map_manager.current_map)],
                
        #         [engine.human_manager.end_points],
                
        #         [len(engine.human_manager.start_points)],
                
        #         1
        #     )

        
        #debug 0826 now
        trans1 = torch.as_tensor(self._env.scene.position_list.reshape(-1, 2), device=self.device)
        trans2 = torch.ones((trans1.shape[0], 1), device=trans1.device) * 2.5
        translations = torch.cat([trans1, trans2], dim=1)
        self.goal_pose_visualizer.visualize(
            # translations=torch.cat([self.pos_command_w[:, :2], torch.ones_like(self.pos_command_w[:, 2:3]) * 2.5], dim=1),
            # orientations=quat_from_euler_xyz(
            #     torch.zeros_like(self.heading_command_w),
            #     torch.zeros_like(self.heading_command_w),
            #     self.heading_command_w,
            # ),
            translations=translations
        )

    def _update_command(self):
        """Re-target the position command to the current root state."""
        target_vec = self.pos_command_w - self.robot.data.root_pos_w[:, :3]
        self.pos_command_b[:] = quat_rotate_inverse(yaw_quat(self.robot.data.root_quat_w), target_vec)
        self.heading_command_b[:] = wrap_to_pi(self.heading_command_w - self.robot.data.heading_w)
        if not hasattr(self, 'temp_target_vec'):
            self.temp_target_vec = target_vec.clone()
            self.relative_movement = torch.zeros_like(self.temp_target_vec)
        else:
            self.distance_between_frame[:, 0] = torch.norm(self.temp_target_vec[:, :2], dim=1) - torch.norm(target_vec, dim=1) # distance in prev - distance in current > 0 is better
            self.relative_movement = -(target_vec - self.temp_target_vec)
            self.temp_target_vec = target_vec.clone()

    def _set_debug_vis_impl(self, debug_vis: bool):
        # create markers if necessary for the first tome
        if debug_vis:
            if not hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer = VisualizationMarkers(self.cfg.goal_pose_visualizer_cfg)
            # set their visibility to true
            self.goal_pose_visualizer.set_visibility(True)
        else:
            if hasattr(self, "goal_pose_visualizer"):
                self.goal_pose_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        # update the box marker
        
        return
        
        if False:
            from metaurban.policy.get_planning import get_planning
            #start_points, end_points = random_start_and_end_points(mask[:, :, 0], mask_translate, 1, starts_init=[(start_x + mask_translate[0], start_y + mask_translate[1])])
            start_points, end_points = self.pos_command_w[:, :2].cpu().numpy(), self.robot.data.root_pos_w[:, :2].cpu().numpy()
            
            start_points = [tuple(p) for p in start_points]
            end_points = [tuple(p) for p in end_points]
            
            # start_points, end_points = engine.human_manager.start_points, engine.human_manager.end_points
            engine = self._env.scene.logical_engine
            # start_points = [(start_x + mask_translate[0], start_y + mask_translate[1])]
            print(f'[INFO] Planning is started: {start_points} -> {end_points}')
            time_length_lists, nexts_list, speed_list, earliest_stop_pos_list = get_planning(
                [start_points],
                
                [engine.human_manager._get_walkable_regions(engine.map_manager.current_map)],
                
                [end_points],
                
                [len(start_points)],
                
                1
            )
            nexts_list = np.array(nexts_list[0]).reshape(-1, 2)
        else:
            nexts_list = self._env.scene.position_list
        
        trans1 = torch.as_tensor(nexts_list, device=self.device)
        trans2 = torch.ones((trans1.shape[0], 1), device=trans1.device) * 2.5
        translations = torch.cat([trans1, trans2], dim=1)
        self.goal_pose_visualizer.visualize(
            # translations=torch.cat([self.pos_command_w[:, :2], torch.ones_like(self.pos_command_w[:, 2:3]) * 2.5], dim=1),
            # orientations=quat_from_euler_xyz(
            #     torch.zeros_like(self.heading_command_w),
            #     torch.zeros_like(self.heading_command_w),
            #     self.heading_command_w,
            # ),
            translations=translations
        )


class TerrainBasedPose2dCommand(UniformPose2dCommand):
    """Command generator that generates pose commands based on the terrain.

    This command generator samples the position commands from the valid patches of the terrain.
    The heading commands are either set to point towards the target or are sampled uniformly.

    It expects the terrain to have a valid flat patches under the key 'target'.
    """

    cfg: TerrainBasedPose2dCommandCfg
    """Configuration for the command generator."""

    def __init__(self, cfg: TerrainBasedPose2dCommandCfg, env: ManagerBasedEnv):
        # initialize the base class
        super().__init__(cfg, env)

        # obtain the terrain asset
        self.terrain: TerrainImporter = env.scene["terrain"]

        # obtain the valid targets from the terrain
        if "target" not in self.terrain.flat_patches:
            raise RuntimeError(
                "The terrain-based command generator requires a valid flat patch under 'target' in the terrain."
                f" Found: {list(self.terrain.flat_patches.keys())}"
            )
        # valid targets: (terrain_level, terrain_type, num_patches, 3)
        self.valid_targets: torch.Tensor = self.terrain.flat_patches["target"]

    def _resample_command(self, env_ids: Sequence[int]):
        # sample new position targets from the terrain
        ids = torch.randint(0, self.valid_targets.shape[2], size=(len(env_ids),), device=self.device)
        self.pos_command_w[env_ids] = self.valid_targets[
            self.terrain.terrain_levels[env_ids], self.terrain.terrain_types[env_ids], ids
        ]
        # offset the position command by the current root height
        self.pos_command_w[env_ids, 2] += self.robot.data.default_root_state[env_ids, 2]

        if self.cfg.simple_heading:
            # set heading command to point towards target
            target_vec = self.pos_command_w[env_ids] - self.robot.data.root_pos_w[env_ids]
            target_direction = torch.atan2(target_vec[:, 1], target_vec[:, 0])
            flipped_target_direction = wrap_to_pi(target_direction + torch.pi)

            # compute errors to find the closest direction to the current heading
            # this is done to avoid the discontinuity at the -pi/pi boundary
            curr_to_target = wrap_to_pi(target_direction - self.robot.data.heading_w[env_ids]).abs()
            curr_to_flipped_target = wrap_to_pi(flipped_target_direction - self.robot.data.heading_w[env_ids]).abs()

            # set the heading command to the closest direction
            self.heading_command_w[env_ids] = torch.where(
                curr_to_target < curr_to_flipped_target,
                target_direction,
                flipped_target_direction,
            )
        else:
            # random heading command
            r = torch.empty(len(env_ids), device=self.device)
            self.heading_command_w[env_ids] = r.uniform_(*self.cfg.ranges.heading)
