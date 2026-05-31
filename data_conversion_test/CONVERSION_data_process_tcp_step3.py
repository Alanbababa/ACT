# 
import sys
import os
import h5py
import re

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
sys.path.append(ROOT_DIR)
os.chdir(ROOT_DIR)

# 
import json
import pathlib
import click
import zarr
import pickle
import numpy as np
import cv2
import av
import multiprocessing
import concurrent.futures
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from collections import defaultdict
from umi.common.cv_util import (
    parse_fisheye_intrinsics,
    FisheyeRectConverter,
    get_image_transform, 
    draw_predefined_mask,
    inpaint_tag,
    get_mirror_crop_slices
)
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs, JpegXl
register_codecs()


def find_image_paths(fh):
    """
    自动检测HDF5文件中的图像路径
    返回: (image_paths_dict, is_bimanual)
    image_paths_dict: {'camera0_rgb': path0, 'camera1_rgb': path1} 或 {'camera0_rgb': path0}
    """
    image_paths = {}
    # 检查新格式（双臂）
    if 'robot_0' in fh and 'robot_1' in fh:
        if 'robot_0/observations/images/front' in fh:
            image_paths['camera0_rgb'] = 'robot_0/observations/images/front'
        else:
            raise KeyError("双臂数据格式中找不到 robot_0/observations/images/front")
        if 'robot_1/observations/images/front' in fh:
            image_paths['camera1_rgb'] = 'robot_1/observations/images/front'
        else:
            raise KeyError("双臂数据格式中找不到 robot_1/observations/images/front")
        return image_paths, True
    # 检查新格式（单臂）
    elif 'robot_0' in fh:
        if 'robot_0/observations/images/front' in fh:
            image_paths['camera0_rgb'] = 'robot_0/observations/images/front'
        else:
            raise KeyError("单臂数据格式中找不到 robot_0/observations/images/front")
        return image_paths, False
    # 检查旧格式
    elif 'observations/images/front' in fh:
        image_paths['camera0_rgb'] = 'observations/images/front'
        return image_paths, False
    # 如果都找不到，尝试其他可能的路径
    elif 'observations/images' in fh:
        images_grp = fh['observations/images']
        if 'front' in images_grp:
            image_paths['camera0_rgb'] = 'observations/images/front'
            return image_paths, False
        elif 'camera0_rgb' in images_grp:
            image_paths['camera0_rgb'] = 'observations/images/camera0_rgb'
            return image_paths, False
    
    # 如果都找不到，提供详细的错误信息
    available_keys = list(fh.keys())
    if 'observations' in fh:
        obs_keys = list(fh['observations'].keys())
        if 'images' in fh['observations']:
            img_keys = list(fh['observations/images'].keys())
            raise KeyError(f"无法找到图像数据。\n根目录键: {available_keys}\nobservations键: {obs_keys}\nimages键: {img_keys}")
    raise KeyError(f"无法找到图像数据。可用的根目录键: {available_keys}")

def process_file_images(file_path, out_res_, camera_name=None):
    """Read images from HDF5 file and resize to out_res_. Returns a numpy array of resized images."""
    with h5py.File(file_path, 'r') as fh:
        image_paths, is_bimanual = find_image_paths(fh)
        
        # 如果指定了camera_name，只处理该相机
        if camera_name and camera_name in image_paths:
            img_path = image_paths[camera_name]
            img_ds = fh[img_path]
            n = img_ds.shape[0]
            resized = np.empty((n,) + out_res_ + (3,), dtype=np.uint8)
            for i in range(n):
                resized[i] = cv2.resize(img_ds[i], dsize=(out_res_[1], out_res_[0]), interpolation=cv2.INTER_AREA)
            return resized
        # 否则处理所有相机（返回字典）
        else:
            result = {}
            for cam_name, img_path in image_paths.items():
                img_ds = fh[img_path]
                n = img_ds.shape[0]
                resized = np.empty((n,) + out_res_ + (3,), dtype=np.uint8)
                for i in range(n):
                    resized[i] = cv2.resize(img_ds[i], dsize=(out_res_[1], out_res_[0]), interpolation=cv2.INTER_AREA)
                result[cam_name] = resized
            return result
import matplotlib.pyplot as plt
import argparse


# 
# @click.command()
# @click.argument('input', nargs=-1)
# @click.option('-o', '--output', required=True, help='Zarr path')
# @click.option('-or', '--out_res', type=str, default='224,224')
# @click.option('-of', '--out_fov', type=float, default=None)
# @click.option('-cl', '--compression_level', type=int, default=99)
# @click.option('-nm', '--no_mirror', is_flag=True, default=False, help="Disable mirror observation by masking them out")
# @click.option('-ms', '--mirror_swap', is_flag=True, default=False)
# @click.option('-n', '--num_workers', type=int, default=None)
def main():
    # 硬编码默认值（用于单独运行脚本时无需输入参数）
    default_input_dir = '/home/ubuntu/DP/universal_manipulation_interface_latest_copy_fromGCY_cra/OneStar_Infra_Data_Conversion/data_processed/DP_relative_hdf5_step1'
    default_output = '/home/ubuntu/DP/universal_manipulation_interface_latest_copy_fromGCY_cra/OneStar_Infra_Data_Conversion/data_processed/DP_relative_hdf5_step2/dataset.zarr.zip'
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=str, default=default_input_dir, help='输入目录路径')
    args = parser.parse_args()
    
    directory = args.input_dir
    input = [directory]
    output = os.path.join(directory, 'dataset.zarr.zip')
    
    print(f"Input directory: {directory}")
    print(f"Output file: {output}")
    # directory = '/mnt/hwfile/optimal/fastumi_data_10w/single_dataset/13-2_1_0408/hdf5_step1'
    # input = ['/mnt/hwfile/optimal/fastumi_data_10w/single_dataset/13-2_1_0408/hdf5_step1']
    # output = '/mnt/hwfile/optimal/fastumi_data_10w/single_dataset/13-2_1_0408/hdf5_step1/dataset.zarr.zip'
    out_res = '224,224'
    out_fov = None
    compression_level = 99
    no_mirror = False
    mirror_swap = False
    num_workers = 28


# def main():
#     input = ['data']
#     output = 'data/test.zarr.zip'
#     out_res = '224,224'
#     out_fov = None
#     compression_level = 99
#     no_mirror = False
#     mirror_swap = False
#     num_workers = None
    # print(f"Input: {input}")
    # exit()

    # if os.path.isfile(output):
    #     if click.confirm(f'Output file {output} exists! Overwrite?', abort=True):
    #         pass
        
    out_res = tuple(int(x) for x in out_res.split(','))

    if num_workers is None:
        num_workers = multiprocessing.cpu_count()
    cv2.setNumThreads(1)
            
    # fisheye_converter = None
    # if out_fov is not None:
    #     intr_path = pathlib.Path(os.path.expanduser(ipath)).absolute().joinpath(
    #         'calibration',
    #         'gopro_intrinsics_2_7k.json'
    #     )
    #     opencv_intr_dict = parse_fisheye_intrinsics(json.load(intr_path.open('r')))
    #     fisheye_converter = FisheyeRectConverter(
    #         **opencv_intr_dict,
    #         out_size=out_res,
    #         out_fov=out_fov
    #     )
        
    out_replay_buffer = ReplayBuffer.create_empty_zarr(
        storage=zarr.MemoryStore())
    
    # dump lowdim data to replay buffer
    # generate argumnet for videos
    n_grippers = None
    n_cameras = None
    buffer_start = 0
    all_videos = set()
    vid_args = list()
    total_episodes = 0
    for ipath in input:
        ipath = pathlib.Path(os.path.expanduser(ipath)).absolute()
        # demos_path = ipath.joinpath('demos')
        plan_path = ipath.joinpath('dataset.pkl')

        print(f"Processing {ipath.name}...")
        if not plan_path.is_file():
            print(f"Skipping {ipath.name}: no dataset.pkl found at {plan_path}")
            continue
        
        plan = pickle.load(plan_path.open('rb'))
        print(f"Found {len(plan)} episodes in {ipath.name}")
        
        videos_dict = defaultdict(list)
        for plan_episode in plan:
            total_episodes += 1
            grippers = plan_episode['grippers']
            
            # check that all episodes have the same number of grippers 
            if n_grippers is None:
                n_grippers = len(grippers)
            else:
                assert n_grippers == len(grippers)
                
            # cameras = plan_episode['cameras']
            # if n_cameras is None:
            #     n_cameras = len(cameras)
            # else:
            #     assert n_cameras == len(cameras)
                
            episode_data = dict()
            for gripper_id, gripper in enumerate(grippers):
                 
                eef_pose = gripper['tcp_pose']
                eef_pos = eef_pose[...,:3]
                eef_rot = eef_pose[...,3:]
                gripper_widths = gripper['gripper_width']
                demo_start_pose = np.empty_like(eef_pose)
                demo_start_pose[:] = gripper['demo_start_pose']
                demo_end_pose = np.empty_like(eef_pose)
                demo_end_pose[:] = gripper['demo_end_pose']
                
                robot_name = f'robot{gripper_id}'
                episode_data[robot_name + '_eef_pos'] = eef_pos.astype(np.float32)
                episode_data[robot_name + '_eef_rot_axis_angle'] = eef_rot.astype(np.float32)
                episode_data[robot_name + '_gripper_width'] = np.expand_dims(gripper_widths, axis=-1).astype(np.float32)
                episode_data[robot_name + '_demo_start_pose'] = demo_start_pose
                episode_data[robot_name + '_demo_end_pose'] = demo_end_pose
                
                # 读取相对位姿数据（如果存在）
                if gripper_id == 0 and 'T_left_to_right_9d' in gripper:
                    episode_data[robot_name + '_T_left_to_right_9d'] = gripper['T_left_to_right_9d'].astype(np.float32)
                elif gripper_id == 1 and 'T_right_to_left_9d' in gripper:
                    episode_data[robot_name + '_T_right_to_left_9d'] = gripper['T_right_to_left_9d'].astype(np.float32)
            
            out_replay_buffer.add_episode(data=episode_data, compressors=None)

    print(f"Processed {total_episodes} episodes in total!")
    print(f"Replay buffer has {out_replay_buffer.n_episodes} episodes and {out_replay_buffer['robot0_eef_pos'].shape[0]} total timesteps")

    resize_tf = get_image_transform(
            in_res=(1280, 1280),
            out_res=out_res
        )
    
    # dump images
    img_compressor = JpegXl(level=compression_level, numthreads=1)
    
    # 首先检查第一个文件，确定有多少个相机
    files = [f for f in os.listdir(directory) if f.endswith('.hdf5')]
    if not files:
        raise ValueError(f"No HDF5 files found in {directory}")
    
    print(f"Found {len(files)} HDF5 files to process")
    
    # 检查第一个文件以确定相机数量
    first_file = os.path.join(directory, sorted(files, key=lambda f: int(re.search(r'episode_(\d+)', f).group(1)))[0])
    print(f"Checking first file: {os.path.basename(first_file)}")
    with h5py.File(first_file, 'r') as fh:
        image_paths, is_bimanual = find_image_paths(fh)
    
    # 创建所有需要的相机数据集
    camera_names = sorted(image_paths.keys())  # ['camera0_rgb', 'camera1_rgb'] 或 ['camera0_rgb']
    print(f"Detected {len(camera_names)} camera(s): {camera_names}")
    print(f"Creating image datasets for {len(camera_names)} camera(s)...")
    for cam_name in camera_names:
        _ = out_replay_buffer.data.require_dataset(
            name=cam_name,
            shape=(out_replay_buffer['robot0_eef_pos'].shape[0],) + out_res + (3,),
            chunks=(1,) + out_res + (3,),
            compressor=img_compressor,
            dtype=np.uint8
        )

    # ---- Parallel processing of HDF5 files: compute per-file offsets first ----
    files = [f for f in os.listdir(directory) if f.endswith('.hdf5')]
    files.sort(key=lambda f: int(re.search(r'episode_(\d+)', f).group(1)))

    print(f"Computing frame counts for {len(files)} files...")
    # compute frame counts and start offsets for each file (sequential, light IO)
    file_counts = []
    file_starts = []
    total_frames = 0
    for filename in files:
        input_file = os.path.join(directory, filename)
        with h5py.File(input_file, 'r') as fh:
            image_paths, _ = find_image_paths(fh)
            # 使用第一个相机的帧数作为参考
            first_cam_path = image_paths[camera_names[0]]
            n = fh[first_cam_path].shape[0]
        file_counts.append(n)
        file_starts.append(total_frames)
        total_frames += n

    # sanity check vs replay buffer length
    expected = out_replay_buffer['robot0_eef_pos'].shape[0]
    if total_frames != expected:
        print(f"Warning: total frames from files ({total_frames}) != expected ({expected})")
    else:
        print(f"Total frames match: {total_frames} frames")

    # 为每个相机创建图像数组引用
    img_arrays = {cam_name: out_replay_buffer.data[cam_name] for cam_name in camera_names}

    # ---- worker functions are defined at module level for multiprocessing ----

    # process files in parallel and write results into the zarr dataset from main process
    print(f"Starting parallel image processing with {num_workers} workers...")
    max_workers = num_workers
    futures = {}
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for filename, start in zip(files, file_starts):
            input_file = os.path.join(directory, filename)
            futures[executor.submit(process_file_images, input_file, out_res)] = (start, filename)

        for fut in tqdm(as_completed(futures), total=len(futures), desc='Resizing files'):
            start, filename = futures[fut]
            try:
                resized_dict = fut.result()
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                raise
            # 将每个相机的图像写入对应的数组
            for cam_name, resized in resized_dict.items():
                end = start + resized.shape[0]
                img_arrays[cam_name][start:end] = resized



    # dump to disk
    print(f"Saving ReplayBuffer to {output}")
    with zarr.ZipStore(output, mode='w') as zip_store:
        out_replay_buffer.save_to_store(
            store=zip_store
        )
    # print(f"Done! {len(all_videos)} videos used in total!")

# 
if __name__ == "__main__":
    main()
