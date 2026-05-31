import pickle
import copy
import numpy as np
from scipy.spatial.transform import Rotation
import h5py
import os
import argparse

# 硬编码默认值（用于单独运行脚本时无需输入参数）
default_input_folder = '/home/ubuntu/DP/universal_manipulation_interface_latest_copy_fromGCY_cra/OneStar_Infra_Data_Conversion/data_processed/DP_relative_hdf5_step1'  
default_output_file_path = '/home/ubuntu/DP/universal_manipulation_interface_latest_copy_fromGCY_cra/OneStar_Infra_Data_Conversion/data_processed/DP_relative_hdf5_step2/dataset.pkl'
# input_folder = '/mnt/hwfile/optimal/fastumi_data_10w/single_dataset/13-2_1_0408/hdf5_step1'  # 替换为您 HDF5 文件所在的文件夹路径

pkl_file = []

def mat_to_pos_rot(mat):
    pos = (mat[...,:3,3].T / mat[...,3,3].T).T
    rot = Rotation.from_matrix(mat[...,:3,:3])
    return pos, rot
def pos_rot_to_pose(pos, rot):
    shape = pos.shape[:-1]
    pose = np.zeros(shape+(6,), dtype=pos.dtype)
    pose[...,:3] = pos
    pose[...,3:] = rot.as_rotvec()
    return pose
def mat_to_pose(mat):
    print(mat.shape)
    print(type(mat))
    # exit()
    return pos_rot_to_pose(*mat_to_pos_rot(mat))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-folder', type=str, default=default_input_folder, help='输入文件夹路径')
    args = parser.parse_args()

    input_folder = args.input_folder
    output_file_path = os.path.join(input_folder, 'dataset.pkl')

    # 加载原始 pkl 文件
    # output_file_path = '/mnt/hwfile/optimal/fastumi_data_10w/single_dataset/13-2_1_0408/hdf5_step1/dataset.pkl'  # 替换为您希望保存的 pkl 文件路径

    # 获取文件夹中所有 HDF5 文件，并按照文件名中的数字顺序排序
    hdf5_files = sorted(
        [f for f in os.listdir(input_folder) if f.endswith('.hdf5')],
        key=lambda x: int(''.join(filter(str.isdigit, x)))  # 提取文件名中的数字并排序
    )

    for index, hdf5_file in enumerate(hdf5_files):
        hdf5_path = os.path.join(input_folder, hdf5_file)

        with h5py.File(hdf5_path, 'r') as f:
            # 检测是单臂还是双臂数据
            is_dual_arm = 'robot_0' in f and 'robot_1' in f
            
            if is_dual_arm:
                # 双臂数据：处理 robot_0 和 robot_1
                grippers_list = []
                for robot_name in ['robot_0', 'robot_1']:
                    if robot_name not in f:
                        continue
                    action_path = f'{robot_name}/action'
                    if action_path not in f:
                        continue
                    
                    action_data = f[action_path]
                    pos = np.array(action_data[:,:3])
                    rot_quat_xyzw = np.array(action_data[:, 3:7])
                    gripper_width = np.array(action_data[:, 7])

                    rot = Rotation.from_quat(rot_quat_xyzw)
                    pose = np.zeros((pos.shape[0], 4, 4), dtype=np.float32)
                    pose[:,3,3] = 1
                    pose[:,:3,3] = pos
                    pose[:,:3,:3] = rot.as_matrix()
                    pose = mat_to_pose(pose)

                    demo_start_pose = pose[0]
                    demo_end_pose = pose[-1]

                    grippers_dict = {
                        'tcp_pose': np.array(pose),
                        'gripper_width': np.array(gripper_width),
                        'demo_start_pose': np.array(demo_start_pose),
                        'demo_end_pose': np.array(demo_end_pose)
                    }
                    
                    # 读取相对位姿数据（如果存在）
                    if robot_name == 'robot_0':
                        rel_pose_path = f'{robot_name}/observations/T_left_to_right_9d'
                        if rel_pose_path in f:
                            grippers_dict['T_left_to_right_9d'] = np.array(f[rel_pose_path][:])
                    elif robot_name == 'robot_1':
                        rel_pose_path = f'{robot_name}/observations/T_right_to_left_9d'
                        if rel_pose_path in f:
                            grippers_dict['T_right_to_left_9d'] = np.array(f[rel_pose_path][:])
                    
                    grippers_list.append(grippers_dict)
                
                data_dict = {
                    'grippers': grippers_list
                }
                pkl_file.append(data_dict)
            else:
                # 单臂数据：原有逻辑
                action_data = f['action']
                pos = np.array(action_data[:,:3])
                rot_quat_xyzw = np.array(action_data[:, 3:7])
                gripper_width = np.array(action_data[:, 7])

                rot = Rotation.from_quat(rot_quat_xyzw)
                pose = np.zeros((pos.shape[0], 4, 4), dtype=np.float32)
                pose[:,3,3] = 1
                pose[:,:3,3] = pos
                pose[:,:3,:3] = rot.as_matrix()
                pose = mat_to_pose(pose)

                demo_start_pose = pose[0]
                demo_end_pose = pose[-1]

                grippers_dict = {
                    'tcp_pose': np.array(pose),
                    'gripper_width': np.array(gripper_width),
                    'demo_start_pose': np.array(demo_start_pose),
                    'demo_end_pose': np.array(demo_end_pose)
                }

                data_dict = {
                    'grippers': [grippers_dict]
                }
                pkl_file.append(data_dict)

    # 保存最终的pkl文件
    with open(output_file_path, 'wb') as output_file:
        pickle.dump(pkl_file, output_file)

    print(f"New dataset saved to: {output_file_path}")
