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
        
        engine = self._env.scene.engine
        N = 10
        self.count = (1 + self.count) % N
        
        
        #debug 0827
        
        mask = engine.walkable_regions_mask
        start_end_regions_mask = engine.start_end_regions_mask
        mask_translate = engine.mask_translate
        from metaurban.policy.get_planning import get_planning
        from urbansim.scene.utils import random_start_and_end_points
        
        # start_points, end_points = random_start_and_end_points(start_end_regions_mask[:, :, 0], mask_translate, len(env_ids))
        # time_length_lists, nexts_list, speed_list, earliest_stop_pos_list = get_planning(
        #         [start_points],
        #         [engine.human_manager._get_walkable_regions(engine.map_manager.current_map)],
        #         [end_points],
        #         [len(start_points)],
        #         1
        #     )
        # position_list = np.array(nexts_list[0]).transpose(1, 0, 2)
        
        # num_pts = min(position_list.shape[1], 200)
        # position_list = position_list[:, :num_pts, :]
        
        position_list = self._env.scene.nexts_list[(env_ids.cpu().numpy() + self.count) % N]
        num_pts = min(position_list.shape[1], 150)
        position_list = position_list[:, :num_pts, :]
        
        position_list = np.array(position_list)
        position_list[..., 0] -= mask_translate[0]
        position_list[..., 1] -= mask_translate[1]
        
        print(f'[INFO] Position: {position_list[0]} -> {position_list[-1]}')
        
        position_list = torch.from_numpy(position_list).to(self.device)
        heading_list = torch.arctan2(position_list[:, 1:, 1] - position_list[:, :-1, 1], position_list[:, 1:, 0] - position_list[:, :-1, 0]).to(self.device)
        
        print('Start point:', position_list[0])
        print('Goal point:', position_list[-1])
        
        t = (env_ids.cpu().numpy() + self.count) % N
        robot = self.robot
        djp = robot.data.default_joint_pos.clone()
        djv = robot.data.default_joint_vel.clone()
        robot.data.default_joint_pos = djp
        robot.data.default_joint_vel = djv
        robot.write_joint_state_to_sim(djp, djv)
        robot.write_root_velocity_to_sim(torch.zeros([1, 6]).float().to(self.device))
        robot_xyzw = self._env.scene.articulations["robot"]._data.root_state_w[env_ids, 3:7]
        robot_xyzw[:, 0] = torch.cos(heading_list[:, 0] / 2)
        robot_xyzw[:, -1] = torch.sin(heading_list[:, 0] / 2)
        
        print(position_list[:, 0, 0])
        
        num_envs = len(env_ids)
        
        from isaaclab.assets import Articulation, DeformableObject, RigidObject
        asset: RigidObject | Articulation = self._env.scene['robot']
        root_states = asset.data.default_root_state[env_ids].clone()

        
        root_pose = torch.zeros((num_envs, 7), device=self.device)
        root_pose[:, 0] = position_list[:, 0, 0]  # x
        root_pose[:, 1] = position_list[:, 0, 1]  # y
        root_pose[:, 2] = 0.6                    # z (or use your robot's default height)
        root_pose[:, 3:7] = robot_xyzw            # quaternion (qw, qx, qy, qz)
        
        root_pose[:, 0:3] += root_states[:, 0:3] + self._env.scene.env_origins[env_ids][:, 0:3]
        
        robot.write_root_pose_to_sim(root_pose, env_ids=env_ids)
        robot.write_data_to_sim()
        robot.reset()
        self._env.scene.reset()
        goal = position_list[:, -1] 
        goal[:, 0:2] += root_states[:, 0:2]
        
        r = torch.empty(len(env_ids), device=self.device)
        self.pos_command_w[env_ids, 0] += goal[:, 0]
        self.pos_command_w[env_ids, 1] += goal[:, 1]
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
        
        
        position_list = self._env.scene.nexts_list[(np.arange(self.num_envs, dtype=int) + self.count) % N, :, :]
        root_states = asset.data.default_root_state[:].clone().cpu().numpy()
        
        A = np.asarray(root_states[:, 0:2])
        B = np.asarray(self._env.scene.env_origins[:, 0:2].cpu().numpy())
        # print(A.shape, B.shape)
        # print(position_list.shape)  # should be (num_envs, 200, 2
        
        # print(A[:, np.newaxis, :] + B[:, np.newaxis, :])
        position_list += A[:, np.newaxis, :] + B[:, np.newaxis, :]
        
        
        position_list = np.array(position_list).reshape(-1, 2)
        position_list[..., 0] -= mask_translate[0]
        position_list[..., 1] -= mask_translate[1]
        
        
        trans1 = torch.from_numpy(position_list.reshape(-1, 2)).to(self.device)
        trans2 = torch.ones((trans1.shape[0], 1), device=trans1.device) * 1.7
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
        
        # self.goal_pose_visualizer.visualize(
        #     translations=torch.cat([self.pos_command_w[:, :2], torch.ones_like(self.pos_command_w[:, 2:3]) * 2.5], dim=1),
        #     orientations=quat_from_euler_xyz(
        #         torch.zeros_like(self.heading_command_w),
        #         torch.zeros_like(self.heading_command_w),
        #         self.heading_command_w,
        #     ),
        # )

    def _update_command(self):
        """Re-target the position command to the current root state."""
        target_vec = self.pos_command_w - self.robot.data.root_pos_w[:, :3]
        self.pos_command_b[:] = quat_rotate_inverse(yaw_quat(self.robot.data.root_quat_w), target_vec)
        # self.heading_command_b[:] = wrap_to_pi(self.heading_command_w - self.robot.data.heading_w)
        
        target_direction = torch.atan2(target_vec[:, 1], target_vec[:, 0])
        self.heading_command_b[:] = target_direction - self.robot.data.heading_w[:]
        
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
