import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R
import os
import cv2
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import argparse


# dual arm
# xarm
ROBOT_CONFIGS = {
    'robot_0': {
        'base_x': 0.250,
        'base_y': -0.200,
        'base_z': 0.145,
        'base_euler_deg': [180, -90, 0] 
    },
    'robot_1': {
        # 请根据您的实际硬件修改此处数值，此处默认保持与 robot_0 逻辑一致
        'base_x': 0.250,
        'base_y': 0.200,
        'base_z': 0.145,
        'base_euler_deg': [180, -90, 0]
    }
}
MAX_GRIPPER = 88.0

# startouch
# ROBOT_CONFIGS = {
#     'robot_0': {
#         'base_x': 0.300,
#         'base_y': 0.040,
#         'base_z': 0.160,
#         # 注意这里是 degree，不是 rad
#         'base_euler_deg': [0, 0, 0],
#     },
#     'robot_1': {
#         'base_x': 0.300,
#         'base_y': -0.040,
#         'base_z': 0.160,
#         # 注意这里是 degree，不是 rad
#         'base_euler_deg': [0, 0, 0],
#     }
# }
# MAX_GRIPPER = 84.0


# single arm
# xarm
# ROBOT_CONFIGS = {
#     'robot_0': {
#         'base_x': 0.250,
#         'base_y': 0.200,
#         'base_z': 0.145,
#         'base_euler_deg': [180, -90, 0] 
#     }
# }
# MAX_GRIPPER = 88.0

# startouch
# ROBOT_CONFIGS = {
#     'robot_0': {
#         'base_x': 0.300,
#         'base_y': 0.000,
#         'base_z': 0.160,
#         # 注意这里是 degree，不是 rad
#         'base_euler_deg': [0, 0, 0],
#     }
# }
# MAX_GRIPPER = 84.0

def transform_to_base_quat(x, y, z, qx, qy, qz, qw, T_base_to_local):
    """
    计算局部坐标系在基座坐标系下的位姿（四元数输入）
    """
    rotation_local = R.from_quat([qx, qy, qz, qw]).as_matrix()
    T_local = np.eye(4)
    T_local[:3, :3] = rotation_local
    T_local[:3, 3] = [x, y, z]

    # 旋转矩阵相乘
    T_base_r = np.dot(T_local[:3, :3], T_base_to_local[:3, :3])

    # 位移相加 (基座原点 + 局部偏移)
    x_base, y_base, z_base = T_base_to_local[:3, 3] + T_local[:3, 3]
    
    rotation_base = R.from_matrix(T_base_r)
    roll_base, pitch_base, yaw_base = rotation_base.as_euler('xyz', degrees=False)
    qx_base, qy_base, qz_base, qw_base = rotation_base.as_quat()
    
    return x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base, roll_base, pitch_base, yaw_base


def transform_to_base_rpy(x, y, z, roll, pitch, yaw, T_base_to_local):
    """
    计算局部坐标系在基座坐标系下的位姿（欧拉角 roll,pitch,yaw 弧度输入，同 'xyz' 内旋约定）
    """
    rotation_local = R.from_euler('xyz', [roll, pitch, yaw], degrees=False).as_matrix()
    T_local = np.eye(4)
    T_local[:3, :3] = rotation_local
    T_local[:3, 3] = [x, y, z]

    T_base_r = np.dot(T_local[:3, :3], T_base_to_local[:3, :3])
    x_base, y_base, z_base = T_base_to_local[:3, 3] + T_local[:3, 3]

    rotation_base = R.from_matrix(T_base_r)
    roll_base, pitch_base, yaw_base = rotation_base.as_euler('xyz', degrees=False)
    return x_base, y_base, z_base, roll_base, pitch_base, yaw_base

def process_arm_group(f_in, f_out, robot_name, is_single_arm=False, input_pose_format='auto'):
    """
    处理单臂或双臂数据中的一个手臂组

    参数:
        f_in: 输入HDF5文件对象
        f_out: 输出HDF5文件对象
        robot_name: 机器人名称 ('robot_0' 或 'robot_1')，单臂时使用 'robot_0'
        is_single_arm: 是否为单臂数据格式
        input_pose_format: 'auto' | 'quat' | 'rpy'。'auto' 时根据 qpos 列数推断：8 列为四元数，7 列为 rpy
    """
    # 1. 准备路径（根据单臂/双臂格式选择）
    if is_single_arm:
        input_qpos_path = 'observations/qpos'
        input_img_path = 'observations/images/front'
    else:
        input_qpos_path = f'{robot_name}/observations/qpos'
        input_img_path = f'{robot_name}/observations/images/front'
    
    # 检查输入是否存在
    if input_qpos_path not in f_in:
        return  # 跳过不存在的手臂

    qpos_data = f_in[input_qpos_path][:]
    ncols = qpos_data.shape[1]
    # 推断姿态格式：8 列为 xyz+quat+gripper，7 列为 xyz+rpy+gripper
    if input_pose_format == 'auto':
        use_rpy = (ncols == 7)
    else:
        use_rpy = (input_pose_format == 'rpy')
    if use_rpy and ncols != 7:
        raise ValueError(f"input_pose_format=rpy 要求 qpos 为 7 列 (xyz+rpy+gripper)，当前为 {ncols} 列")
    if not use_rpy and ncols != 8:
        raise ValueError(f"input_pose_format=quat 要求 qpos 为 8 列 (xyz+quat+gripper)，当前为 {ncols} 列")

    # 2. 获取该手臂的基座变换矩阵
    cfg = ROBOT_CONFIGS.get(robot_name, ROBOT_CONFIGS['robot_0'])
    base_roll, base_pitch, base_yaw = np.deg2rad(cfg['base_euler_deg'])
    rotation_base_to_local = R.from_euler('xyz', [base_roll, base_pitch, base_yaw]).as_matrix()
    T_base_to_local = np.eye(4)
    T_base_to_local[:3, :3] = rotation_base_to_local
    T_base_to_local[:3, 3] = [cfg['base_x'], cfg['base_y'], cfg['base_z']]

    if use_rpy:
        # RPY 格式：前 6 维 xyz+roll,pitch,yaw，第 7 维 gripper
        normalized_qpos = np.copy(qpos_data[:, 0:6])
        for i in range(normalized_qpos.shape[0]):
            x, y, z, roll, pitch, yaw = normalized_qpos[i, 0:6]
            x_base, y_base, z_base, roll_base, pitch_base, yaw_base = transform_to_base_rpy(
                x, y, z, roll, pitch, yaw, T_base_to_local
            )
            normalized_qpos[i, 0:6] = [x_base, y_base, z_base, roll_base, pitch_base, yaw_base]
        gripper_open_width = qpos_data[:, 6].astype(np.float32)
    else:
        # 四元数格式：前 7 维 xyz+qx,qy,qz,qw，第 8 维 gripper
        normalized_qpos = np.copy(qpos_data[:, 0:7])
        for i in range(normalized_qpos.shape[0]):
            x, y, z, qx, qy, qz, qw = normalized_qpos[i, 0:7]
            x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base, _, _, _ = transform_to_base_quat(
                x, y, z, qx, qy, qz, qw, T_base_to_local
            )
            normalized_qpos[i, 0:7] = [x_base, y_base, z_base, qx_base, qy_base, qz_base, qw_base]
        gripper_open_width = qpos_data[:, 7].astype(np.float32)

    # 夹爪归一化
    gripper_open_width = np.clip(gripper_open_width, 0.0, MAX_GRIPPER)
    gripper_width = (gripper_open_width / MAX_GRIPPER).reshape(-1, 1)

    # 组合数据
    normalized_qpos_with_gripper = np.concatenate((normalized_qpos, gripper_width), axis=1)
    normalized_action_with_gripper = np.copy(normalized_qpos_with_gripper)

    # 7. 写入 Output HDF5 结构
    # 单臂数据保持单臂格式（根目录下），双臂数据保持双臂格式（robot_0/robot_1）
    if is_single_arm:
        # 单臂：直接写入根目录
        f_out.create_dataset('action', data=normalized_action_with_gripper)
        obs_grp = f_out.create_group('observations')
        obs_grp.create_dataset('qpos', data=normalized_qpos_with_gripper)
        
        # 写入 Images (如果存在)
        if input_img_path in f_in:
            img_grp = obs_grp.create_group('images')
            src_img_dataset = f_in[input_img_path]
            max_timesteps = src_img_dataset.shape[0]
            cam_hight, cam_width = src_img_dataset.shape[1], src_img_dataset.shape[2]
            img_grp.create_dataset(
                'front',
                (max_timesteps, cam_hight, cam_width, 3),
                dtype='uint8',
                chunks=(1, cam_hight, cam_width, 3),
                compression='gzip',
                compression_opts=4
            )
            img_grp['front'][:] = src_img_dataset[:]
    else:
        # 双臂：写入 robot_0 或 robot_1 组
        if robot_name not in f_out:
            robot_group = f_out.create_group(robot_name)
        else:
            robot_group = f_out[robot_name]

        # 写入 Action
        robot_group.create_dataset('action', data=normalized_action_with_gripper)
        
        # 写入 Observations
        observations_group = robot_group.create_group('observations')
        observations_group.create_dataset('qpos', data=normalized_qpos_with_gripper)

        # 写入 Images (如果存在)
        if input_img_path in f_in:
            images_group = observations_group.create_group('images')
            
            src_img_dataset = f_in[input_img_path]
            max_timesteps = src_img_dataset.shape[0]
            cam_hight, cam_width = src_img_dataset.shape[1], src_img_dataset.shape[2]

            images_group.create_dataset(
                'front',
                (max_timesteps, cam_hight, cam_width, 3),
                dtype='uint8',
                chunks=(1, cam_hight, cam_width, 3),
                compression='gzip',
                compression_opts=4
            )
            images_group['front'][:] = src_img_dataset[:]

        # 写入相对位姿数据 (如果存在，仅双臂数据)
        if robot_name == 'robot_0':
            rel_pose_path = f'{robot_name}/observations/T_left_to_right_9d'
            if rel_pose_path in f_in:
                rel_pose_data = f_in[rel_pose_path][:]
                observations_group.create_dataset('T_left_to_right_9d', data=rel_pose_data)
        elif robot_name == 'robot_1':
            rel_pose_path = f'{robot_name}/observations/T_right_to_left_9d'
            if rel_pose_path in f_in:
                rel_pose_data = f_in[rel_pose_path][:]
                observations_group.create_dataset('T_right_to_left_9d', data=rel_pose_data)

def normalize_and_save_hdf5(args):
    input_file, output_file, input_pose_format = args

    try:
        with h5py.File(input_file, 'r') as f_in, h5py.File(output_file, 'w') as f_out:
            # 1. 复制根目录属性 (例如 sim=False)
            for key, value in f_in.attrs.items():
                f_out.attrs[key] = value

            # 2. 检测数据格式（单臂还是双臂）
            is_dual_arm = 'robot_0' in f_in and 'robot_1' in f_in
            is_single_arm = 'observations' in f_in and 'observations/qpos' in f_in and 'robot_0' not in f_in

            if is_dual_arm:
                process_arm_group(f_in, f_out, 'robot_0', is_single_arm=False, input_pose_format=input_pose_format)
                process_arm_group(f_in, f_out, 'robot_1', is_single_arm=False, input_pose_format=input_pose_format)
            elif is_single_arm:
                process_arm_group(f_in, f_out, 'robot_0', is_single_arm=True, input_pose_format=input_pose_format)
            else:
                print(f"Warning: Unknown data format in {input_file}, skipping...")

        # print(f"Normalized data saved to: {output_file}")
    except Exception as e:
        print(f"Error processing {input_file}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize HDF5 trajectory data (Single/Dual Arm).")
    parser.add_argument('--input_dir', type=str, help="Path to input directory.")
    parser.add_argument('--output_dir', type=str, help="Path to output directory.")
    parser.add_argument('--input_pose_format', type=str, choices=['auto', 'quat', 'rpy'], default='auto',
                        help="输入 HDF5 中 qpos/action 的姿态格式：auto=按列数推断(8列四元数/7列rpy)，quat=四元数(xyz+qx,qy,qz,qw)，rpy=欧拉角(xyz+roll,pitch,yaw 弧度)")
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    input_pose_format = args.input_pose_format

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    file_list = [filename for filename in os.listdir(input_dir) if filename.endswith('.hdf5')]

    args_list = []
    for filename in file_list:
        input_file = os.path.join(input_dir, filename)
        output_file = os.path.join(output_dir, filename)
        args_list.append((input_file, output_file, input_pose_format))

    print("开始并行处理 (支持单臂和双臂数据)...")
    num_processes = cpu_count()

    with Pool(num_processes) as pool:
        list(tqdm(pool.imap_unordered(normalize_and_save_hdf5, args_list),
                  total=len(args_list),
                  desc="Processing files"))

    print("所有文件处理完成。")