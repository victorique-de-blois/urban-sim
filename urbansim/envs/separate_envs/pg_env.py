# Copyright (c) 2022-2025, The UrbanSim Project Developers.
# Author: Honglin He
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import logging
import time
import gymnasium as gym
import numpy as np
from collections import defaultdict
from typing import Union, Dict, AnyStr, Optional, Tuple, Callable, Any
import copy

# launch omniverse
import argparse
from omni.isaac.kit import SimulationApp
import builtins
from collections.abc import Sequence
from dataclasses import MISSING
import torch

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser("Welcome to URBAN-SIM Environments!")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument("--use_async", action="store_true", default=False, help="Run simulation in async mode.")
parser.add_argument("--save_images", action="store_true", default=False, help="Whether to save images during the simulation.")
parser.add_argument(
    "--color_scheme",
    type=str,
    default="none",
    choices=["height", "random", "none"],
    help="Color scheme to use for the terrain generation.",
)
parser.add_argument(
    "--use_curriculum",
    action="store_true",
    default=False,
    help="Whether to use the curriculum for the terrain generation.",
)
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
parser.add_argument(
    "--show_flat_patches",
    action="store_true",
    default=False,
    help="Whether to show the flat patches computed during the terrain generation.",
)
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument('--robot_type', type=str, default='COCO', help='Type of the robot.')
parser.add_argument("--save_dir", type=str,  default='runs')
parser.add_argument("--prefix_name", type=str,  default='demo')
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--env", type=str, default=None, help="Configuration file for the environment.")
AppLauncher.add_app_launcher_args(parser)
from urbansim import cli_args
cli_args.add_rsl_rl_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
config = {"headless": args_cli.headless, 'enable_cameras':args_cli.enable_cameras}
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from isaaclab.utils.configclass import configclass
from isaaclab.envs.manager_based_rl_env_cfg import ManagerBasedRLEnvCfg
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sensors import CameraCfg, TiledCameraCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.assets import RigidObject, RigidObjectCfg

from urbansim.scene.urban_scene_cfg import UrbanSceneCfg
from urbansim.envs.abstract_env import AbstractEnv
from urbansim.primitives.navigation.pg_env_cfg import SceneCfg, ObservationsCfg, RewardsCfg, TerminationsCfg, CommandsCfg, EventCfg, CurriculumCfg
from urbansim.primitives.robot.coco import COCO_CFG, COCOVelocityActionsCfg, COCONavModifyEnv

COCO_CFG.init_state.pos = (1.0, 1.0, 0.5)

"""
Define the Environment
"""
@configclass
class ViewerCfg:
    """Configuration of the scene viewport camera."""
    eye: tuple[float, float, float] = (-50, -75, 15)

    lookat: tuple[float, float, float] = (120, 100, -5)

    cam_prim_path: str = "/OmniverseKit_Persp"

    resolution: tuple[int, int] = (1920, 1080)

    origin_type: str = "world"

    env_index: int = 0

    asset_name: str | None = None
    
@configclass
class BaseEnvCfg(ManagerBasedRLEnvCfg):
    if args_cli.use_async:
        print("Using async mode for the environment.")
        scene = SceneCfg(scenario_generation_method = "async procedural generation", 
                        #  pg_config=pg_config,
                         num_envs=args_cli.num_envs, env_spacing=181.0)
    else:
        print("Using sync mode for the environment.")
        scene = SceneCfg(scenario_generation_method = "sync procedural generation", 
                        #  pg_config=pg_config,
                         num_envs=args_cli.num_envs, env_spacing=181.0)
    
    viewer = ViewerCfg()
    
    observations = ObservationsCfg()
    actions = COCOVelocityActionsCfg()
    
    rewards = RewardsCfg()
    
    terminations = TerminationsCfg()
    
    commands = CommandsCfg()
    events = EventCfg()
    curriculum = CurriculumCfg()
    
    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 10
        self.episode_length_s = 20
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = 4
        self.sim.disable_contact_processing = True
        
        if hasattr(self.scene, 'height_scanner'):
            if self.scene.height_scanner is not None:
                self.scene.height_scanner.update_period = self.decimation * self.sim.dt
        if hasattr(self.scene, 'contact_forces'):
            if self.scene.contact_forces is not None:
                self.scene.contact_forces.update_period = self.sim.dt
                
        self.scene.robot = COCO_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        if hasattr(self.scene, 'height_scanner'):
            self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base"

        # modify env
        COCONavModifyEnv(self)
    
"""
register env
"""
import gymnasium as gym
gym.register(
    id=f"UrbanSim-Base",
    entry_point="urbansim.envs:AbstractEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": BaseEnvCfg,
        "rsl_rl_cfg_entry_point": None,
    },
)


def main():
    env = gym.make("UrbanSim-Base", cfg=BaseEnvCfg(), render_mode='rgb_array')
    env.reset()
    if args_cli.save_images:
        root_dir = './log_images'
        import os
        from isaacsim.sensors.camera import Camera
        os.makedirs(root_dir, exist_ok=True)
        cam_prim_path = "/OmniverseKit_Persp"
        camera = Camera(prim_path=cam_prim_path, resolution=(1920, 1080))
        camera.initialize()
        

    
    
    import cv2
    import pickle
    import os

    import isaaclab.utils.math as math_utils
    import scipy

    def global_to_robot_frame(robot_position, root_poses_xyzw, ref_trajectory):
        quat = root_poses_xyzw  # [x, y, z, w]
        rotation = torch.tensor(scipy.spatial.transform.Rotation.from_quat(quat.cpu().numpy()).as_matrix()).cuda()  # 3x3 矩阵
        R = rotation[:2, :2] 

        rel_positions = ref_trajectory - robot_position  # [10, 2]

        local_ref = torch.matmul(rel_positions, R.T)  # 逆变换

        return local_ref

    if True:
        position_list = torch.from_numpy(env.unwrapped.scene.position_list).reshape(-1, 2).to(env.unwrapped.device)
        position_list_arrive_time = torch.where(torch.linalg.norm(position_list - position_list[-1], dim=1) < 1.0)[0].min()
        position_list = position_list[:position_list_arrive_time]
        heading_list = torch.arctan2(position_list[1:, 1] - position_list[:-1, 1], position_list[1:, 0] - position_list[:-1, 0]).to(env.unwrapped.device)
        from scipy.signal import savgol_filter
        
        position_list = torch.from_numpy(env.unwrapped.scene.position_list).reshape(-1, 2).to(env.unwrapped.device)
        position_list_arrive_time = torch.where(torch.linalg.norm(position_list - position_list[-1], dim=1) < 1.0)[0].min()
        position_list = position_list[:position_list_arrive_time]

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
        position_list = torch.from_numpy(position_list_smooth).to(env.unwrapped.device)
        heading_list = torch.from_numpy(heading_smooth).to(env.unwrapped.device)
        
        print('Start point:', position_list[0])
        print('Goal point:', position_list[-1])

    # if len(position_list) < 200:
    #     return
    
    last_match_idx = 0
    min_lookahead = 2
    # assert args_cli.num_envs == 1
    robot = env.unwrapped.scene[f'robot']
    djp = robot.data.default_joint_pos.clone()
    djv = robot.data.default_joint_vel.clone()
    sampling_interval = 50
    continuous_frames = 10
    future_trajectory_num = 30
    
    start_collect_data = False
    collect_frames = 0
    collected_data_pair = 0
    img_1_seq = []
    img_2_seq = []
    img_3_seq = []
    semantic_1_seq = []
    semantic_2_seq = []
    semantic_3_seq = []
    depth_1_seq = []
    depth_2_seq = []
    depth_3_seq = []
    past_trajectory = []
    goal_point_relative = None
    future_trajectory = []
    
    for t in range(1000000):
        action = env.action_space.sample()
        action = torch.from_numpy(action).float().to(env.device)
        obs, reward, terminated, truncated, info = env.step(action)
        if t % 200 == 0:
                
                env.reset()
                
                # robot = env.unwrapped.scene[f'robot']
                # robot.data.default_joint_pos = djp
                # robot.data.default_joint_vel = djv
                # robot.write_joint_state_to_sim(djp, djv)
                # robot.write_root_velocity_to_sim(torch.zeros([1, 6]).float().to(env.unwrapped.device))
                # robot_xyzw = env.unwrapped.scene.articulations["robot"]._data.root_state_w[..., 3:7]
                # robot_xyzw[0, 0] = torch.cos(heading_list[t] / 2)
                # robot_xyzw[0, -1] = torch.sin(heading_list[t] / 2)
                # if args_cli.robot_type != 'G1':
                #     robot.write_root_pose_to_sim(torch.tensor([position_list[t, 0], position_list[t, 1], 2.45, robot_xyzw[0][0], robot_xyzw[0][1], robot_xyzw[0][2], robot_xyzw[0][3]]).reshape(1, 7).to(env.unwrapped.device))
                # else:
                #     robot.write_root_pose_to_sim(torch.tensor([position_list[t, 0], position_list[t, 1], 3.0, robot_xyzw[0][0], robot_xyzw[0][1], robot_xyzw[0][2], robot_xyzw[0][3]]).reshape(1, 7).to(env.unwrapped.device))
                # robot.write_data_to_sim()
                # robot.reset()
                # env.unwrapped.scene.reset()
    
    
    for t in range(1000000):
        if t > len(position_list) - 50:
            break
        
        t = t % len(position_list)
        robot = env.unwrapped.scene[f'robot']
        robot.data.default_joint_pos = djp
        robot.data.default_joint_vel = djv
        robot.write_joint_state_to_sim(djp, djv)
        robot.write_root_velocity_to_sim(torch.zeros([1, 6]).float().to(env.unwrapped.device))
        robot_xyzw = env.unwrapped.scene.articulations["robot"]._data.root_state_w[..., 3:7]
        robot_xyzw[0, 0] = torch.cos(heading_list[t] / 2)
        robot_xyzw[0, -1] = torch.sin(heading_list[t] / 2)
        if args_cli.robot_type != 'G1':
            robot.write_root_pose_to_sim(torch.tensor([position_list[t, 0], position_list[t, 1], 2.45, robot_xyzw[0][0], robot_xyzw[0][1], robot_xyzw[0][2], robot_xyzw[0][3]]).reshape(1, 7).to(env.unwrapped.device))
        else:
            robot.write_root_pose_to_sim(torch.tensor([position_list[t, 0], position_list[t, 1], 3.0, robot_xyzw[0][0], robot_xyzw[0][1], robot_xyzw[0][2], robot_xyzw[0][3]]).reshape(1, 7).to(env.unwrapped.device))
        robot.write_data_to_sim()
        robot.reset()
        env.unwrapped.scene.reset()
        
        if args_cli.robot_type == 'COCO':
            env.step(torch.zeros([1, 2]).to(env.unwrapped.device))
        else:
            env.step(torch.zeros([1, 3]).to(env.unwrapped.device))
        if t >= len(position_list) - 50:
            break
        if collected_data_pair >= 1000:
            break
    
        if t > 0 and t % sampling_interval == 0:
            start_collect_data = True
        
        # if t > 0 and t % sampling_interval == 0:
        #     start_collect_data = True
        
        if start_collect_data:
            if collect_frames == 0:
                os.makedirs(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}', exist_ok=True)
                # pickle.dump(config_dict, open(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/config.pkl', 'wb'))
                
            # robot = env.unwrapped.scene[f'robot']
            # robot.data.default_joint_pos = djp
            # robot.data.default_joint_vel = djv
            # robot.write_joint_state_to_sim(djp, djv)
            # robot.write_root_velocity_to_sim(torch.zeros([1, 6]).float().to(env.unwrapped.device))
            # robot_xyzw = env.unwrapped.scene.articulations["robot"]._data.root_state_w[..., 3:7]
            # robot_xyzw[0, 0] = torch.cos(heading_list[t] / 2)
            # robot_xyzw[0, -1] = torch.sin(heading_list[t] / 2)
            # robot.write_root_pose_to_sim(torch.tensor([position_list[t, 0], position_list[t, 1], 2.45, robot_xyzw[0][0], robot_xyzw[0][1], robot_xyzw[0][2], robot_xyzw[0][3]]).reshape(1, 7).to(env.unwrapped.device))
            # robot.write_data_to_sim()
            # robot.reset()
            # env.unwrapped.scene.reset()
            # if args_cli.robot_type == 'COCO':
            #     env.step(torch.zeros([1, 2]).to(env.unwrapped.device))
            # else:
            #     env.step(torch.zeros([1, 3]).to(env.unwrapped.device))
            if len(past_trajectory) <= continuous_frames:
                past_trajectory.append(position_list[t])
            h = 480
            w = 640        
            rgb = env.unwrapped.scene.sensors['camera']._data.output['rgb'][0].cpu().numpy().reshape(h, w, 3)
            depth = env.unwrapped.scene.sensors['camera']._data.output['distance_to_image_plane'][0].cpu().numpy().reshape(h, w)
            semantic = env.unwrapped.scene.sensors['camera']._data.output['rgba'][0].cpu().numpy().reshape(h, w, 4)
            # info = env.unwrapped.scene.sensors['camera']._data.info[0]['rgba']
            cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_1_{collect_frames:03d}_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_1_{collect_frames:03d}_semantic.png', semantic)
            np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_1_{collect_frames:03d}_depth.npy', depth)
            # pickle.dump(info, open(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_1_{collect_frames:03d}_semantic_info.pkl', 'wb'))
            
            # rgb = env.unwrapped.scene.sensors['camera2']._data.output['rgb'][0].cpu().numpy().reshape(h, w, 3)
            # depth = env.unwrapped.scene.sensors['camera2']._data.output['distance_to_image_plane'][0].cpu().numpy().reshape(h, w)
            # semantic = env.unwrapped.scene.sensors['camera2']._data.output['rgba'][0].cpu().numpy().reshape(h, w, 4)
            # # info = env.unwrapped.scene.sensors['camera2']._data.info[0]['rgba']
            # cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_2_{collect_frames:03d}_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            # cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_2_{collect_frames:03d}_semantic.png', semantic)
            # np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_2_{collect_frames:03d}_depth.npy', depth)
            # # pickle.dump(info, open(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_2_{collect_frames:03d}_semantic_info.pkl', 'wb'))
            
            # rgb = env.unwrapped.scene.sensors['camera3']._data.output['rgb'][0].cpu().numpy().reshape(h, w, 3)
            # depth = env.unwrapped.scene.sensors['camera3']._data.output['distance_to_image_plane'][0].cpu().numpy().reshape(h, w)
            # semantic = env.unwrapped.scene.sensors['camera3']._data.output['rgba'][0].cpu().numpy().reshape(h, w, 4)
            # # info = env.unwrapped.scene.sensors['camera3']._data.info[0]['rgba']
            # cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_3_{collect_frames:03d}_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            # cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_3_{collect_frames:03d}_semantic.png', semantic)
            # np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_3_{collect_frames:03d}_depth.npy', depth)
            # # pickle.dump(info, open(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_3_{collect_frames:03d}_semantic_info.pkl', 'wb'))
            
            collect_frames += 1
            
        else:
            continue
        
        if collect_frames == continuous_frames:
            # print(args_cli.camera_1, env.unwrapped.scene.sensors['camera']._data.pos_w - env.unwrapped.scene.env_origins.reshape(-1, 3) )
            # save data
            final_goal_position = position_list[-1]
            random_goal_position = position_list[min(t + 1 + np.random.choice([i + future_trajectory_num for i in range(30)]), len(position_list) - 1)]
            future_trajectory = position_list[t + 1:t + 1 + future_trajectory_num]
            root_poses_xyzw = env.unwrapped.scene.articulations["robot"]._data.root_state_w[..., 3:7]
            root_poses_xyzw = math_utils.convert_quat(root_poses_xyzw, to="xyzw").reshape(-1, 4)
            robot_position = env.unwrapped.scene.articulations["robot"]._data.root_state_w[..., :3] - env.unwrapped.scene.env_origins.reshape(-1, 3)
            robot_position = robot_position[..., :2]
            local_ref_trajectory = global_to_robot_frame(robot_position, root_poses_xyzw, future_trajectory).permute(1, 0, 2).reshape(future_trajectory_num, -1)[..., :2].cpu().numpy()
            # print('Local ref trajectory:', local_ref_trajectory, local_ref_trajectory.shape)
            goal_point_relative = global_to_robot_frame(robot_position, root_poses_xyzw, final_goal_position.reshape(1, 2)).permute(1, 0, 2).reshape(1, -1)[..., :2].cpu().numpy()
            random_goal_point_relative = global_to_robot_frame(robot_position, root_poses_xyzw, random_goal_position.reshape(1, 2)).permute(1, 0, 2).reshape(1, -1)[..., :2].cpu().numpy()
            # print('Goal point relative:', goal_point_relative, goal_point_relative.shape)
            # print('Random goal point relative:', random_goal_point_relative, random_goal_point_relative.shape)
            past_trajectory_relative = global_to_robot_frame(robot_position, root_poses_xyzw, torch.stack(past_trajectory)).permute(1, 0, 2).reshape(continuous_frames, -1)[..., :2].cpu().numpy()
            # print('Past trajectory relative:', past_trajectory_relative, past_trajectory_relative.shape)
            np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/local_ref_trajectory.npy', local_ref_trajectory)
            np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/goal_point_relative.npy', goal_point_relative)  
            np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/random_goal_point_relative.npy', random_goal_point_relative)
            np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/past_trajectory_relative.npy', past_trajectory_relative)
                   
            # reset parameters
            start_collect_data = False
            collect_frames = 0
            collected_data_pair += 1
            img_1_seq = []
            img_2_seq = []
            img_3_seq = []
            semantic_1_seq = []
            semantic_2_seq = []
            semantic_3_seq = []
            depth_1_seq = []
            depth_2_seq = []
            depth_3_seq = []
            past_trajectory = []
            goal_point_relative = None
            future_trajectory = []
        
    # if args_cli.save_images:
    #     root_dir = './log_images'
    #     import os
    #     from isaacsim.sensors.camera import Camera
    #     os.makedirs(root_dir, exist_ok=True)
    #     cam_prim_path = "/OmniverseKit_Persp"
    #     camera = Camera(prim_path=cam_prim_path, resolution=(1920, 1080))
    #     camera.initialize()
        
    # for t in range(1000000):
    #     action = env.action_space.sample()
    #     action = torch.from_numpy(action).float().to(env.device)
    #     obs, reward, terminated, truncated, info = env.step(action)
    #     if args_cli.save_images:
    #         import cv2
    #         rgb_image = camera.get_rgba()
    #         cv2.imwrite(f"{root_dir}/rgb_{t:04d}.png", rgb_image[:, :, :3][..., ::-1])
    #         if t == 200:
    #             print(f"Saved images to {root_dir}")
    #             env.close()
    #             break
    
if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
    