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
parser = argparse.ArgumentParser("Welcome to Orbit: Omniverse Robotics Environments!")
# parser.add_argument("--headless", action="store_true", default=False, help="Force display off at all times.")
parser.add_argument("--num_envs", type=int, default=3, help="Number of environments to spawn.")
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
parser.add_argument(
    "--light_index",
    type=int,
    default=None,
)
parser.add_argument(
    "--light_intensity",
    type=float,
    default=None,
)
parser.add_argument(
    "--random_re_texturing", action="store_true", default=False
)
parser.add_argument(
    "--random_re_instance", action="store_true", default=False
)
parser.add_argument("--task", type=str, default='Isaac-Navigation-Flat-COCO-v0', help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")

parser.add_argument("--camera_1", type=float, nargs="+", default=[10.0, 400.0, 30.0, 0.1, 0.5], help="Camera 1 parameters.")
parser.add_argument("--camera_2", type=float, nargs="+", default=[20.0, 500.0, 40.0, 0.3, 0.5], help="Camera 2 parameters.")
parser.add_argument("--camera_3", type=float, nargs="+", default=[0.0, 0.00245, 0.0, 0.0, 0.0, 0.0], help="Camera 2 parameters.")
parser.add_argument('--robot_type', type=str, default='COCO', help='Type of the robot.')
parser.add_argument("--prefix_name", type=str)
parser.add_argument("--save_dir", type=str)
parser.add_argument("--pg_road_type", type=str)
parser.add_argument("--object_density", type=float)
parser.add_argument("--random_seed", type=int)
parser.add_argument("--instance_seed", type=int)
# parser.add_argument("--enable_cameras", action="store_true", default=False, help="cameras")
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
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, NVIDIA_NUCLEUS_DIR, check_file_path, read_file
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip

from urbansim.scene.urban_scene_cfg import UrbanSceneCfg
from urbansim.envs.abstract_env import AbstractEnv
from urbansim.primitives.navigation.pg_env_cfg import ObservationsCfg, RewardsCfg, TerminationsCfg, CommandsCfg, EventCfg, CurriculumCfg
# from urbansim.primitives.robot.robot_cfgs import GO2_MAP_CFG, GO2MapActionsCfg, GO2MapModifyEnv
# from urbansim.primitives.robot.robot_cfgs import COCO_CFG, COCOMapActionsCfg, COCOMapModifyEnv
# from urbansim.primitives.robot.robot_cfgs import G1_MAP_CFG, G1MapActionsCfg, G1MapModifyEnv


from urbansim.primitives.robot.coco import COCO_CFG, COCOVelocityActionsCfg, COCONavModifyEnv

if args_cli.robot_type == 'COCO':
    ROBOT_CFG = COCO_CFG
    MAP_ACTIONS_CFG = COCOVelocityActionsCfg
    MODIFY_ENV = COCONavModifyEnv
# elif args_cli.robot_type == 'G1':
#     ROBOT_CFG = G1_MAP_CFG
#     MAP_ACTIONS_CFG = G1MapActionsCfg
#     MODIFY_ENV = G1MapModifyEnv
# elif args_cli.robot_type == 'GO2':
#     ROBOT_CFG = GO2_MAP_CFG
#     MAP_ACTIONS_CFG = GO2MapActionsCfg
#     MODIFY_ENV = GO2MapModifyEnv
else:
    raise ValueError(f"Unknown robot type: {args_cli.robot_type}")
from typing import Literal
@configclass
class ViewerCfg:
    """Configuration of the scene viewport camera."""
    eye: tuple[float, float, float] = (5, 0, 5.5) 

    lookat: tuple[float, float, float] = (100, -10, 0) #(60.0, 50.0, 0.0) # (30.0, 25.0, 0.0) (5.0, 5.0, 0.0) (60.0, 50.0, 0.0) (135.0, 10.0, 0.0)

    cam_prim_path: str = "/OmniverseKit_Persp"

    resolution: tuple[int, int] = (1920, 1080)

    origin_type: Literal["world", "env", "asset_root"] = "world"

    env_index: int = 0

    asset_name: str | None = None

material_path = '/bigdata/honglin/vMaterials_2/'
mdl_files = []
import os
os.makedirs('./' + args_cli.save_dir, exist_ok=True)
print('Save directory:', args_cli.save_dir)
for dirpath, _, filenames in os.walk(material_path):
    for file in filenames:
        if file.endswith(".mdl"):
            mdl_files.append(os.path.join(dirpath, file))

focal_length_for_camera_1 = np.random.choice([5.0, 7.0, 10.0]) + np.random.uniform(-0.5, 0.5)
focus_distance_for_camera_1 = np.random.choice([100.0, 150.0, 200.0, 250.0]) + np.random.uniform(-30.0, 30.0)
horizon_for_camera_1 = np.random.choice([20.0, 30.0, 25.0, 15.0, 10.0]) + np.random.uniform(-3.0, 3.0)
height_for_camera_1 = np.random.choice([0.1, 0.2, 0.3, 0.4]) + np.random.uniform(-0.1, 0.1)
before_for_camera_1 = np.random.choice([0.4 , 0.5, 0.6]) + np.random.uniform(-0.1, 0.1)

focal_length_for_camera_2 = np.random.choice([12.0, 15.0, 20.0]) + np.random.uniform(-0.5, 0.5)
focus_distance_for_camera_2 = np.random.choice([300.0, 350.0, 450.0, 500.0]) + np.random.uniform(-30.0, 30.0)
horizon_for_camera_2 = np.random.choice([35.0, 40.0, 45.0, 50.0]) + np.random.uniform(-3.0, 3.0)
height_for_camera_2 = np.random.choice([0.05, 0.15, 0.25, 0.35, 0.5]) + np.random.uniform(-0.1, 0.1)
before_for_camera_2 = np.random.choice([0.4 , 0.5, 0.6]) + np.random.uniform(-0.1, 0.1)

if args_cli.robot_type == 'G1':
    args_cli.camera_1[3] += 0.3
    args_cli.camera_2[3] += 0.3

focal_length_for_camera_1 = args_cli.camera_1[0]
focus_distance_for_camera_1 = args_cli.camera_1[1]
horizon_for_camera_1 = args_cli.camera_1[2]
height_for_camera_1 = args_cli.camera_1[3]
before_for_camera_1 = args_cli.camera_1[4]

focal_length_for_camera_2 = args_cli.camera_2[0]
focus_distance_for_camera_2 = args_cli.camera_2[1]
horizon_for_camera_2 = args_cli.camera_2[2]
height_for_camera_2 = args_cli.camera_2[3]
before_for_camera_2 = args_cli.camera_2[4]

print('Camera 1 parameters:', focal_length_for_camera_1, focus_distance_for_camera_1, horizon_for_camera_1, height_for_camera_1, before_for_camera_1)
print('Camera 2 parameters:', focal_length_for_camera_2, focus_distance_for_camera_2, horizon_for_camera_2, height_for_camera_2, before_for_camera_2)

fisheye_polynomial_a = args_cli.camera_3[0]
fisheye_polynomial_b = args_cli.camera_3[1]
fisheye_polynomial_c = args_cli.camera_3[2]
fisheye_polynomial_d = args_cli.camera_3[3]
fisheye_polynomial_e = args_cli.camera_3[4]
fisheye_polynomial_f = args_cli.camera_3[5]
print('Fisheye camera parameters:', fisheye_polynomial_a, fisheye_polynomial_b, fisheye_polynomial_c, fisheye_polynomial_d, fisheye_polynomial_e, fisheye_polynomial_f)
'''
(base) honglin@bolei-gpu02:~/bigdata/Assets/Assets$ ls Isaac/4.5/NVIDIA/Assets/Skies/Night/
kloppenheim_02_4k.hdr  moonlit_golf_4k.hdr
(base) honglin@bolei-gpu02:~/bigdata/Assets/Assets$ ls Isaac/4.5/NVIDIA/Assets/Skies/Cloudy/
abandoned_parking_4k.hdr  champagne_castle_1_4k.hdr  evening_road_01_4k.hdr  kloofendal_48d_partly_cloudy_4k.hdr  lakeside_4k.hdr  sunflowers_4k.hdr  table_mountain_1_4k.hdr
(base) honglin@bolei-gpu02:~/bigdata/Assets/Assets$ ls Isaac/4.5/NVIDIA/Assets/Skies/Evening/
evening_road_01_4k.hdr
(base) honglin@bolei-gpu02:~/bigdata/Assets/Assets$ ls Isaac/4.5/NVIDIA/Assets/Skies/Dynamic/
Cirrus.usd  ClearSky.usd  CloudySky.usd  CumulusHeavy.usd  CumulusLight.usd  NightSky.usd  Overcast.usd
(base) honglin@bolei-gpu02:~/bigdata/Assets/Assets$ ls Isaac/4.5/NVIDIA/Assets/Skies/Storm/
approaching_storm_4k.hdr
'''
light = np.random.choice(
    [
        'Night/kloppenheim_02_4k.hdr',
        'Night/moonlit_golf_4k.hdr',
        'Cloudy/abandoned_parking_4k.hdr',
        'Cloudy/champagne_castle_1_4k.hdr',
        'Cloudy/evening_road_01_4k.hdr',
        'Cloudy/kloofendal_48d_partly_cloudy_4k.hdr',
        'Cloudy/lakeside_4k.hdr',
        'Cloudy/sunflowers_4k.hdr',
        'Cloudy/table_mountain_1_4k.hdr',
        'Evening/evening_road_01_4k.hdr',
        'Dynamic/Cirrus.usd',
        'Dynamic/ClearSky.usd',
        'Dynamic/CloudySky.usd',
        'Dynamic/CumulusHeavy.usd',
        'Dynamic/CumulusLight.usd',
        'Dynamic/NightSky.usd',
        'Dynamic/Overcast.usd',
        'Storm/approaching_storm_4k.hdr',
    ]
)
light_intensity = np.random.uniform(500.0, 1000.0)
if args_cli.light_index is not None:
    light = [
        'Night/kloppenheim_02_4k.hdr',
        'Night/moonlit_golf_4k.hdr',
        'Cloudy/abandoned_parking_4k.hdr',
        'Cloudy/champagne_castle_1_4k.hdr',
        'Cloudy/evening_road_01_4k.hdr',
        'Cloudy/kloofendal_48d_partly_cloudy_4k.hdr',
        'Cloudy/lakeside_4k.hdr',
        'Cloudy/sunflowers_4k.hdr',
        'Cloudy/table_mountain_1_4k.hdr',
        'Evening/evening_road_01_4k.hdr',
        'Dynamic/Cirrus.usd',
        'Dynamic/ClearSky.usd',
        'Dynamic/CloudySky.usd',
        'Dynamic/CumulusHeavy.usd',
        'Dynamic/CumulusLight.usd',
        'Dynamic/NightSky.usd',
        'Dynamic/Overcast.usd',
        'Storm/approaching_storm_4k.hdr',
    ][args_cli.light_index]
if args_cli.light_intensity is not None:
    light_intensity = args_cli.light_intensity
print('Light parameters:', light, light_intensity)

pg_configuration = dict(
    map=args_cli.pg_road_type,
    crswalk_density=1,
    object_density=args_cli.object_density,
    random_lane_num=True,
    random_lane_width=True,
    debug=False,
    log_level=0,
    reset_seed=args_cli.random_seed,
    num_scenarios=100,
    random_re_texturing=args_cli.random_re_texturing,
    random_re_instance=args_cli.random_re_instance,
    instance_seed=args_cli.instance_seed,
)
"""
Define the Urban Scene
"""
h = 720
w = 1280
@configclass
class BaseUrbanSceneCfg(UrbanSceneCfg):
    # scenario type
    scenario_generation_method: str = "sync procedural generation"
    
    # procedural generation config
    pg_config: dict = pg_configuration
    
    # robot
    robot: ArticulationCfg = MISSING
    
    # terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        terrain_generator=None,
        max_init_terrain_level=5,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    
    terrain_gen_cfg = ROUGH_TERRAINS_CFG.replace(curriculum=False, color_scheme='none')
    
    procedural_generation_lane_terrain_importer_cfg = TerrainImporterCfg(
        prim_path="/World/Lane",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        visual_material=None,
        #visual_material=visual_material_cfg
    )
    procedural_generation_whiteline_terrain_importer_cfg = TerrainImporterCfg(
        prim_path="/World/WhiteLine",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        #visual_material=visual_material_cfg
    )
    procedural_generation_yellowline_terrain_importer_cfg = TerrainImporterCfg(
        prim_path="/World/YellowLine",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        #visual_material=visual_material_cfg
    )
    lane_whiteline_visual_material_cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 1.0, 1.0))
    lane_whiteline_visual_material_cfg.func('/World/Looks/LaneWhiteLineSurfaceMaterial', lane_whiteline_visual_material_cfg)
    lane_yellowline_visual_material_cfg = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.7843137254901961, 0.0))
    lane_yellowline_visual_material_cfg.func('/World/Looks/LaneYellowLineSurfaceMaterial', lane_yellowline_visual_material_cfg)
    
    # # sidewalk related terrain importer
    procedural_generation_near_road_importer_cfg = TerrainImporterCfg(
        prim_path="/World/NearRoad",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        visual_material=None
    )
    procedural_generation_near_buffer_importer_cfg = TerrainImporterCfg(
        prim_path="/World/NearBuffer",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        visual_material=None
    )
    procedural_generation_sidewalk_importer_cfg = TerrainImporterCfg(
        prim_path="/World/Sidewalk",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        visual_material=None
    )
    procedural_generation_farfrom_buffer_importer_cfg = TerrainImporterCfg(
        prim_path="/World/FarFromBuffer",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        visual_material=None
    )
    procedural_generation_farfrom_road_importer_cfg = TerrainImporterCfg(
        prim_path="/World/FarFromRoad",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        visual_material=None
    )
    procedural_generation_house_region_importer_cfg = TerrainImporterCfg(
        prim_path="/World/HouseRegion",
        max_init_terrain_level=None,
        terrain_type="plane",
        terrain_generator=terrain_gen_cfg,
        debug_vis=False,
        visual_material=None
    )
    
    lane_material_cfg = sim_utils.MdlFileCfg(mdl_path=f'{material_path}/Concrete/Mortar.mdl', project_uvw=True, texture_scale=1000)
    lane_material_cfg.func('/World/Looks/LaneMaterial', lane_material_cfg)
    sidewalk_material_cfg = sim_utils.MdlFileCfg(mdl_path=f'{material_path}/Ground/Paving_Stones.mdl', project_uvw=True, texture_scale=1000)
    sidewalk_material_cfg.func('/World/Looks/SidewalkMaterial', sidewalk_material_cfg)
    sidewalk_n_material_cfg = sim_utils.MdlFileCfg(mdl_path=f'{material_path}/Ground/Cobblestone_Big_and_Loose.mdl', project_uvw=True, texture_scale=1000)
    sidewalk_n_material_cfg.func('/World/Looks/SidewalkNMaterial', sidewalk_n_material_cfg)
    sidewalk_nb_material_cfg = sim_utils.MdlFileCfg(mdl_path=f'{material_path}/Ground/Cobblestone_Medieval.mdl', project_uvw=True, texture_scale=1000)
    sidewalk_nb_material_cfg.func('/World/Looks/SidewalkNBMaterial', sidewalk_nb_material_cfg)
    sidewalk_f_material_cfg = sim_utils.MdlFileCfg(mdl_path=f'{material_path}/Ground/Rough_Gravel.mdl', project_uvw=True, texture_scale=1000)
    sidewalk_f_material_cfg.func('/World/Looks/SidewalkFMaterial', sidewalk_f_material_cfg)
    sidewalk_fb_material_cfg = sim_utils.MdlFileCfg(mdl_path=f'{material_path}/Ground/Mulch.mdl', project_uvw=True, texture_scale=1000)
    sidewalk_fb_material_cfg.func('/World/Looks/SidewalkFBMaterial', sidewalk_fb_material_cfg)
    sidewalk_h_material_cfg = sim_utils.MdlFileCfg(mdl_path=f'{material_path}/Concrete/Concrete_Formed.mdl', project_uvw=True, texture_scale=1000)
    sidewalk_h_material_cfg.func('/World/Looks/SidewalkHMaterial', sidewalk_h_material_cfg)
    
    if args_cli.random_re_texturing:
        for i in range(20):
            mdl_chosen = np.random.choice(mdl_files)
            material_cfg = sim_utils.MdlFileCfg(mdl_path=mdl_chosen, project_uvw=True, texture_scale=1000)
            material_cfg.func(f'/World/Looks/Random_{i:02d}', material_cfg)
    
    # sensor
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # cameras
    camera = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/front_cam",
        update_period=0.1,
        height=h,
        width=w,
        data_types=['rgb', 'distance_to_camera', 'semantic_segmentation'],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length_for_camera_1, focus_distance=focus_distance_for_camera_1, horizontal_aperture=horizon_for_camera_1, clipping_range=(0.1, 1.0e5)
        ),
        offset=CameraCfg.OffsetCfg(pos=(before_for_camera_1, 0.0, height_for_camera_1), rot=(0.5, -0.5, 0.5, -0.5), convention="ros"),
        colorize_semantic_segmentation=True
    )
    camera2 = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/front_cam_medium",
        update_period=0.1,
        height=h,
        width=w,
        data_types=['rgb', 'distance_to_camera', 'semantic_segmentation'],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=focal_length_for_camera_2, focus_distance=focus_distance_for_camera_2, horizontal_aperture=horizon_for_camera_2, clipping_range=(0.1, 1.0e5)
        ),
        offset=CameraCfg.OffsetCfg(pos=(before_for_camera_2, 0.0, height_for_camera_2), rot=(0.5, -0.5, 0.5, -0.5), convention="ros"),
        colorize_semantic_segmentation=True
    )
    camera3 = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/fisheye_cam",
        update_period=0.1,
        height=h,
        width=w,
        data_types=['rgb', 'distance_to_camera', 'semantic_segmentation'],
        spawn=sim_utils.FisheyeCameraCfg(
            focal_length=focal_length_for_camera_1, focus_distance=focus_distance_for_camera_1, 
            horizontal_aperture=horizon_for_camera_1, clipping_range=(0.1, 1.0e5),
            fisheye_polynomial_a=fisheye_polynomial_a, fisheye_polynomial_b=fisheye_polynomial_b, fisheye_polynomial_c=fisheye_polynomial_c,
            fisheye_polynomial_d=fisheye_polynomial_d, fisheye_polynomial_e=fisheye_polynomial_e, fisheye_polynomial_f=fisheye_polynomial_f
        ),
        offset=CameraCfg.OffsetCfg(pos=(before_for_camera_1, 0.0, height_for_camera_1), rot=(0.5, -0.5, 0.5, -0.5), convention="ros"),
        colorize_semantic_segmentation=True
    )
    
    # height scanner
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        attach_yaw_only=True,
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=True,
        mesh_prim_paths=[f"/World/ground"],
    )
    
    # lights
    # sky_light = AssetBaseCfg(
    #     prim_path="/World/skyLight",
    #     spawn=sim_utils.DomeLightCfg(
    #         #intensity=750.0,
    #         texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
    #         intensity=500.0,
    #         #color=(0.75, 0.75, 0.75),
    #         # visible_in_primary_ray=False,
    #     ),
    # )
    
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=light_intensity,
            texture_file=f"{NVIDIA_NUCLEUS_DIR}/Assets/Skies/{light}",
            # visible_in_primary_ray=False,
        ),
    )

"""
Define the Environment
"""
@configclass
class BaseEnvCfg(ManagerBasedRLEnvCfg):
    scene = BaseUrbanSceneCfg(num_envs=args_cli.num_envs, env_spacing=400.0)
    
    observations = ObservationsCfg()
    actions = MAP_ACTIONS_CFG()
    
    rewards = RewardsCfg()
    
    terminations = TerminationsCfg()
    
    commands = CommandsCfg()
    events = EventCfg()
    curriculum = CurriculumCfg()
    
    viewer = ViewerCfg()
    
    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 10
        self.episode_length_s = 200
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
                
        self.scene.robot = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        if hasattr(self.scene, 'height_scanner'):
            self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base"

        # modify env
        MODIFY_ENV(self)
    
    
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
import isaaclab.utils.math as math_utils
import scipy
def global_to_robot_frame(robot_position, root_poses_xyzw, ref_trajectory):
    quat = root_poses_xyzw  # [x, y, z, w]
    rotation = torch.tensor(scipy.spatial.transform.Rotation.from_quat(quat.cpu().numpy()).as_matrix()).cuda()  # 3x3 矩阵
    R = rotation[:2, :2] 

    rel_positions = ref_trajectory - robot_position  # [10, 2]

    local_ref = torch.matmul(rel_positions, R.T)  # 逆变换

    return local_ref

MAX_V = 2.0 # m/s
MAX_W = 10.0 # rad/s
RATE = 10 # Hz
DT = 1/RATE
RATE = 10
EPS = 1e-8
def clip_angle(angle):
    return np.mod(angle + np.pi, 2 * np.pi) - np.pi
def pd_controller(waypoint: np.ndarray):
	"""PD controller for the robot"""
	assert len(waypoint) == 2 or len(waypoint) == 4, "waypoint must be a 2D or 4D vector"
	if len(waypoint) == 2:
		dx, dy = waypoint
	else:
		dx, dy, hx, hy = waypoint
	# this controller only uses the predicted heading if dx and dy near zero
	if len(waypoint) == 4 and np.abs(dx) < EPS and np.abs(dy) < EPS:
		v = 0
		w = clip_angle(np.arctan2(hy, hx)) / DT		
	elif np.abs(dx) < EPS:
		v =  0
		w = np.sign(dy) * np.pi/(2*DT)
	else:
		v = dx / DT
		w = np.arctan(dy/dx) / DT
	v = np.clip(v, 0, MAX_V)
	w = np.clip(w, -MAX_W, MAX_W)
 
	return v, w
def compute_vx_vy(v, w, root_poses_xyzw):
    x, y, z, w_ = root_poses_xyzw  # 四元数 xyzw

    # 计算当前机器人朝向 θ (yaw)
    theta = np.arctan2(2 * (x * w_ + y * z), 1 - 2 * (y**2 + z**2)) * 0.0

    if np.abs(w) < EPS:
        # 近似为直线运动
        vx = v * np.cos(theta)
        vy = v * np.sin(theta)
    else:
        # 计算机器人旋转半径 R
        R = v / w  # 旋转半径
        dtheta = w * DT  # 在 DT 时间内旋转的角度

        # 计算机器人在小时间步长内的新方向
        new_theta = theta + dtheta

        # 计算 vx, vy（用新方向）
        vx = v * np.cos(new_theta)
        vy = v * np.sin(new_theta)

    return vx, vy

import cv2
import pickle
def main():
    # config_dict
    config_dict = {
        'robot_type': args_cli.robot_type,
        'camera_1_parameters': args_cli.camera_1,
        'camera_2_parameters': args_cli.camera_2,
        'camera_3_parameters': args_cli.camera_3,
        'light_parameters': [light, light_intensity],
        'random_re_texturing': args_cli.random_re_texturing,
        'random_re_instance': args_cli.random_re_instance,
        'pg_config': pg_configuration
    }
    
    env = gym.make("UrbanSim-Base", cfg=BaseEnvCfg(), render_mode='rgb_array')
    env.reset()
    try:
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
    except:
        return
    if len(position_list) < 200:
        return
    
    last_match_idx = 0
    min_lookahead = 2
    assert args_cli.num_envs == 1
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
        if collected_data_pair >= 10:
            break
    
        if t > 0 and t % sampling_interval == 0:
            start_collect_data = True
        
        # if t > 0 and t % sampling_interval == 0:
        #     start_collect_data = True
        
        if start_collect_data:
            if collect_frames == 0:
                os.makedirs(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}', exist_ok=True)
                pickle.dump(config_dict, open(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/config.pkl', 'wb'))
                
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
                
            rgb = env.unwrapped.scene.sensors['camera']._data.output['rgb'][0].cpu().numpy().reshape(h, w, 3)
            depth = env.unwrapped.scene.sensors['camera']._data.output['distance_to_camera'][0].cpu().numpy().reshape(h, w)
            semantic = env.unwrapped.scene.sensors['camera']._data.output['semantic_segmentation'][0].cpu().numpy().reshape(h, w, 4)
            info = env.unwrapped.scene.sensors['camera']._data.info[0]['semantic_segmentation']
            cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_1_{collect_frames:03d}_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_1_{collect_frames:03d}_semantic.png', semantic)
            np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_1_{collect_frames:03d}_depth.npy', depth)
            pickle.dump(info, open(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_1_{collect_frames:03d}_semantic_info.pkl', 'wb'))
            
            rgb = env.unwrapped.scene.sensors['camera2']._data.output['rgb'][0].cpu().numpy().reshape(h, w, 3)
            depth = env.unwrapped.scene.sensors['camera2']._data.output['distance_to_camera'][0].cpu().numpy().reshape(h, w)
            semantic = env.unwrapped.scene.sensors['camera2']._data.output['semantic_segmentation'][0].cpu().numpy().reshape(h, w, 4)
            info = env.unwrapped.scene.sensors['camera2']._data.info[0]['semantic_segmentation']
            cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_2_{collect_frames:03d}_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_2_{collect_frames:03d}_semantic.png', semantic)
            np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_2_{collect_frames:03d}_depth.npy', depth)
            pickle.dump(info, open(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_2_{collect_frames:03d}_semantic_info.pkl', 'wb'))
            
            rgb = env.unwrapped.scene.sensors['camera3']._data.output['rgb'][0].cpu().numpy().reshape(h, w, 3)
            depth = env.unwrapped.scene.sensors['camera3']._data.output['distance_to_camera'][0].cpu().numpy().reshape(h, w)
            semantic = env.unwrapped.scene.sensors['camera3']._data.output['semantic_segmentation'][0].cpu().numpy().reshape(h, w, 4)
            info = env.unwrapped.scene.sensors['camera3']._data.info[0]['semantic_segmentation']
            cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_3_{collect_frames:03d}_rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_3_{collect_frames:03d}_semantic.png', semantic)
            np.save(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_3_{collect_frames:03d}_depth.npy', depth)
            pickle.dump(info, open(f'./{args_cli.save_dir}/{args_cli.prefix_name}_seg_{collected_data_pair:03d}/cam_3_{collect_frames:03d}_semantic_info.pkl', 'wb'))
            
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
        
        # robot_position = env.unwrapped.scene.articulations["robot"]._data.root_state_w[..., :3] - env.unwrapped.scene.env_origins.reshape(-1, 3)
        # robot_pos_2d = robot_position[..., :2]
        # distances = torch.linalg.norm(position_list - robot_pos_2d, dim=1)
        # match_idx = torch.argmin(distances)
        # match_idx = match_idx.cpu().numpy()
        # if match_idx >= len(position_list) - 10:
        #     break
        # match_idx = max(match_idx, last_match_idx)
        # match_idx = min(match_idx + min_lookahead, len(position_list) - 10)
        # last_match_idx = match_idx
        
        # ref_trajectory = position_list[match_idx:match_idx+10] # 10, 2
        # robot_position = robot_pos_2d # Num_env, 2
        # root_poses_xyzw = env.unwrapped.scene.articulations["robot"]._data.root_state_w[..., 3:7]
        # root_poses_xyzw = math_utils.convert_quat(root_poses_xyzw, to="xyzw").reshape(-1, 4)
        # local_ref_trajectory = global_to_robot_frame(robot_position, root_poses_xyzw, ref_trajectory).permute(1, 0, 2).reshape(10, -1)[..., :2]
        # v, w = pd_controller(local_ref_trajectory[5].cpu().numpy())
        # vx, vy = compute_vx_vy(v, w, root_poses_xyzw[0].cpu().numpy())
        # # print(match_idx, local_ref_trajectory, ref_trajectory, robot_position)

        # action = np.array([vx, vy, 0.0])
        # action = torch.from_numpy(action).float().to(env.device).reshape(args_cli.num_envs, 3)

        # obs, reward, terminated, truncated, info = env.step(action)
        
        # semantic = env.unwrapped.scene.sensors['camera']._data.output['semantic_segmentation'][0].cpu().numpy()
        # info = env.unwrapped.scene.sensors['camera']._data.info[0]['semantic_segmentation']

if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
    

