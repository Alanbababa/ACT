# python inference_dual_arm.py --task H003_387data --episode_id 0 --chunk_size 50 --ckpt_name policy_last.ckpt --plot_dir /home/lumos/OneStar_Infra_ACT_liuxiaohang/inference_plot
from config.config import DUAL_ARM_TASK_CONFIG, DUAL_ARM_POLICY_CONFIG, DUAL_ARM_TRAIN_CONFIG
import os
import sys
import cv2
import torch
import pickle
import argparse
import time
from datetime import date
import datetime
from multiprocessing import Process, Array, Lock, Value, Event
import multiprocessing
import numpy as np
from model.utils import *
from matplotlib import pyplot as plt
# import pyrealsense2 as rs
from scipy.spatial.transform import Rotation as R
from xarm.wrapper import XArmAPI


# parse the task name via command line
parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='K001_0305_1')
parser.add_argument('--robot0_ip', type=str, default='192.168.1.217', help='IP address of robot_0')
parser.add_argument('--robot1_ip', type=str, default='192.168.1.240', help='IP address of robot_1')
parser.add_argument('--camera0_port', type=int, default=0, help='Camera port for robot_0')
parser.add_argument('--camera1_port', type=int, default=2, help='Camera port for robot_1')
args = parser.parse_args()
task = args.task

# 双臂推理：使用双臂专用配置，与训练 checkpoint（num_queries/state_dim/action_dim）一致，否则 load_state_dict 会 shape 不匹配
cfg = DUAL_ARM_TASK_CONFIG.copy()
policy_config = DUAL_ARM_POLICY_CONFIG.copy()
train_cfg = DUAL_ARM_TRAIN_CONFIG
device = os.environ['DEVICE']
camera_names = cfg['camera_names']
num_queries = policy_config['num_queries']
 
print(f'Using camera names: {camera_names}')
print(f'State dim: {cfg["state_dim"]}, Action dim: {cfg["action_dim"]}, Num queries: {policy_config["num_queries"]}')

IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
RESIZE_IMAGE_TARGET = (IMAGE_HEIGHT, IMAGE_WIDTH)
FRAME_SIZE = IMAGE_HEIGHT * IMAGE_WIDTH * 3  # 每个相机一帧的字节数

num_action_steps = 20
skip_action_steps = 3

def resize_frame_to_target(frame, target_size=RESIZE_IMAGE_TARGET):
    """将图片从原始尺寸缩放到目标尺寸 (默认 IMAGE_HEIGHT x IMAGE_WIDTH)，使用 INTER_AREA 下采样（与 raw2hdf5.py 一致）。"""
    return cv2.resize(frame, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)


# ---------- 与训练数据 enhance_hdf5_images.py 一致的图像增强（推理时在 224x224 后应用） ----------
def _apply_clahe(img, clip_limit=2.0, tile_size=8):
    """对比度增强：CLAHE。三通道时在 LAB 的 L 通道做再转回。"""
    if img.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _apply_gamma(img, gamma=1.2):
    """暗部细节增强：Gamma 校正。"""
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, table)


def _apply_unsharp_mask(img, sigma=1.0, strength=1.5):
    """边界锐化：Unsharp Mask。"""
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def enhance_image_224(
    img_rgb,
    use_clahe=True,
    use_gamma=True,
    use_sharpen=True,
    clahe_clip_limit=2.0,
    clahe_tile_size=8,
    gamma=1.2,
    sharpen_sigma=1.0,
    sharpen_strength=1.5,
):
    """
    对已裁成 224x224 的 RGB 图像做与训练数据相同的增强（Gamma -> CLAHE -> Unsharp），返回 RGB。
    """
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    if use_gamma:
        out = _apply_gamma(out, gamma)
    if use_clahe:
        out = _apply_clahe(out, clip_limit=clahe_clip_limit, tile_size=clahe_tile_size)
    if use_sharpen:
        out = _apply_unsharp_mask(out, sigma=sharpen_sigma, strength=sharpen_strength)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def camera_capture_process(cam_port, shared_buffer, buffer_lock, ready_event, stop_event):
    """
    相机采集进程：只保留最新一帧，持续写入共享缓冲区。
    shared_buffer: multiprocessing.Array，长度为 FRAME_SIZE
    """
    cam = cv2.VideoCapture(cam_port)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1280)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cam.set(cv2.CAP_PROP_FPS, 100)
    
    # Warm-up
    for _ in range(100):
        cam.grab()
        cam.grab()
        _, _ = cam.retrieve()
    
    ready_event.set()
    
    buf = np.ctypeslib.as_array(shared_buffer.get_obj(), shape=(FRAME_SIZE,))
    while not stop_event.is_set():
        cam.grab()
        cam.grab()
        _, frame = cam.retrieve()
        frame = resize_frame_to_target(frame)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        with buffer_lock:
            buf[:] = frame.ravel()
    
    cam.release()


def get_current_state(arm_left, arm_right):
    _, pose_0 = arm_left.get_position(is_radian=False)
    _, pose_1 = arm_right.get_position(is_radian=False)
    arm_left.robotiq_get_status()
    arm_right.robotiq_get_status()
    gripper_0 = arm_left.robotiq_status["gPO"]
    gripper_1 = arm_right.robotiq_status["gPO"]
    return pose_0, pose_1, gripper_0, gripper_1


def get_latest_frames(shared_buf_0, shared_buf_1, lock_0, lock_1):
    """从共享缓冲区读取两个相机的最新帧（无延迟，总是最新）"""
    with lock_0:
        image_0 = np.ctypeslib.as_array(shared_buf_0.get_obj(), shape=(FRAME_SIZE,)).copy().reshape(IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    with lock_1:
        image_1 = np.ctypeslib.as_array(shared_buf_1.get_obj(), shape=(FRAME_SIZE,)).copy().reshape(IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    return image_0, image_1


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)
    
    # ========== 1. 初始化双臂机械臂 ==========
    arm_left = XArmAPI(args.robot0_ip)
    time.sleep(0.5)
    arm_left.set_mode(0)
    arm_left.set_state(0)
    arm_left.motion_enable(enable=True)
    arm_right = XArmAPI(args.robot1_ip)
    time.sleep(0.5)
    arm_right.set_mode(0)
    arm_right.set_state(0)
    arm_right.motion_enable(enable=True)
    
    # ========== 2. 机械臂 go home ==========
    print("机械臂 go home...")
    arm_left.set_position(*[250, -200, 145, 180, -90, 0])
    arm_right.set_position(*[250, 200, 145, 180, -90, 0])
    arm_left.robotiq_set_position(0)
    arm_right.robotiq_set_position(0)
    time.sleep(0.5)
    print("机械臂 go home 完成.")

    # ========== 3. 加载 policy ==========
    ckpt_path = os.path.join(train_cfg['checkpoint_dir'], task, train_cfg['eval_ckpt_name'])
    print(f'Loaded: {ckpt_path}')
    policy = make_policy(policy_config['policy_class'], policy_config)
    loading_status = policy.load_state_dict(torch.load(ckpt_path, map_location=torch.device(device)))
    print(loading_status)
    policy.to(device)
    policy.eval()
    stats_path = os.path.join(train_cfg['checkpoint_dir'], task, f'dataset_stats.pkl')
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)

    pre_process = lambda s_qpos: (s_qpos - stats['qpos_mean']) / stats['qpos_std']
    post_process = lambda a: a * stats['action_std'] + stats['action_mean']

    # ========== 4. 创建共享缓冲区并启动相机进程 ==========
    shared_buf_0 = Array('B', FRAME_SIZE)
    shared_buf_1 = Array('B', FRAME_SIZE)
    lock_0 = Lock()
    lock_1 = Lock()
    ready_0 = Event()
    ready_1 = Event()
    stop_event = Event()
    
    print(f"启动相机进程 0 (端口 {args.camera0_port})...")
    proc_0 = Process(target=camera_capture_process, args=(args.camera0_port, shared_buf_0, lock_0, ready_0, stop_event))
    proc_0.start()
    
    print(f"启动相机进程 1 (端口 {args.camera1_port})...")
    proc_1 = Process(target=camera_capture_process, args=(args.camera1_port, shared_buf_1, lock_1, ready_1, stop_event))
    proc_1.start()
    
    # 等待相机初始化 + Warm-up 完成
    ready_0.wait()
    ready_1.wait()
    print("相机初始化 + Warm-up 完成.")
    
    # 相机进程启动后等待 3 秒再开始推理
    print("等待 3 秒后开始推理...")
    time.sleep(3)
    
    # 保存首帧用于调试（与推理时一致：224x224 + 增强）
    image_0, image_1 = get_latest_frames(shared_buf_0, shared_buf_1, lock_0, lock_1)
    # image_0 = enhance_image_224(image_0)
    # image_1 = enhance_image_224(image_1)
    cv2.imwrite("cam_0.png", cv2.cvtColor(image_0, cv2.COLOR_RGB2BGR))
    cv2.imwrite("cam_1.png", cv2.cvtColor(image_1, cv2.COLOR_RGB2BGR))
    
    print('#'*50)
    print("READY TO START DUAL ARM!")
    print('#'*50)

    n_rollouts = 1
    extra_time = 1500

    for i in range(n_rollouts):
        if policy_config['temporal_agg']:
            all_time_actions = torch.zeros([cfg['episode_len']+extra_time, cfg['episode_len']+num_queries+extra_time, cfg['state_dim']]).to(device)
      
        with torch.inference_mode():
            for t in range(cfg['episode_len'] + extra_time): 
                # 获取双臂状态
                pose_0, pose_1, gripper_0, gripper_1 = get_current_state(arm_left, arm_right)

                x_0, y_0, z_0, roll_0, pitch_0, yaw_0 = pose_0
                roll_0_rad = np.radians(roll_0)
                pitch_0_rad = np.radians(pitch_0)
                yaw_0_rad = np.radians(yaw_0)
                gripper_open_width_0 = 1 - gripper_0 / 255.0
                qpos_0 = [x_0/1000.0, y_0/1000.0, z_0/1000.0, roll_0_rad, pitch_0_rad, yaw_0_rad, gripper_open_width_0]
                print(f"【position】 Robot_0: [{pose_0[0]:.4f}, {pose_0[1]:.4f}, {pose_0[2]:.4f}, {pose_0[3]:.4f}, {pose_0[4]:.4f}, {pose_0[5]:.4f}, {qpos_0[6]:.4f}]")

                x_1, y_1, z_1, roll_1, pitch_1, yaw_1 = pose_1
                roll_1_rad = np.radians(roll_1)
                pitch_1_rad = np.radians(pitch_1)
                yaw_1_rad = np.radians(yaw_1)
                gripper_open_width_1 = 1 - gripper_1 / 255.0
                qpos_1 = [x_1/1000.0, y_1/1000.0, z_1/1000.0, roll_1_rad, pitch_1_rad, yaw_1_rad, gripper_open_width_1]
                print(f"【position】 Robot_1: [{pose_1[0]:.4f}, {pose_1[1]:.4f}, {pose_1[2]:.4f}, {pose_1[3]:.4f}, {pose_1[4]:.4f}, {pose_1[5]:.4f}, {qpos_1[6]:.4f}]")

                qpos_dual = qpos_0 + qpos_1  # 14维 (7+7)
                qpos_numpy = np.array(qpos_dual)
                qpos_norm = pre_process(qpos_numpy)
                qpos_tensor = torch.from_numpy(qpos_norm).float().unsqueeze(0).to(device)

                # 从相机进程获取最新图像帧（无延迟），裁切已在相机进程内完成为 224x224
                image_0, image_1 = get_latest_frames(shared_buf_0, shared_buf_1, lock_0, lock_1)
                # 与训练数据一致：224x224 后做 CLAHE+Gamma+Unsharp 增强
                # image_0 = enhance_image_224(image_0)
                # image_1 = enhance_image_224(image_1)
                cv2.imshow('Robot_0 Camera', cv2.cvtColor(image_0, cv2.COLOR_RGB2BGR))
                cv2.imshow('Robot_1 Camera', cv2.cvtColor(image_1, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)
                
                imgs_np = np.stack([image_0, image_1], axis=0)
                imgs_np = np.transpose(imgs_np, (0, 3, 1, 2))
                imgs_np = imgs_np.astype(np.float32) / 255.0  # [0,255] -> [0,1] float，policy 的 normalize 需要 float
                curr_image = torch.from_numpy(imgs_np).unsqueeze(0).to(device)

                # 推理
                if policy_config['temporal_agg']:
                    if t % 1 == 0:
                        print("推理", t)
                        all_actions = policy(qpos_tensor, curr_image) 
                        all_time_actions[[t], t:t+num_queries] = all_actions
                    actions_for_curr_step = all_time_actions[:, t]
                    actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
                    actions_for_curr_step = actions_for_curr_step[actions_populated]
                    k = 0.26 # 0.001-0.1 no difference
                    exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
                    exp_weights = exp_weights / exp_weights.sum()
                    exp_weights = torch.from_numpy(exp_weights.astype(np.float32)).to(device).unsqueeze(dim=1)
                    raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
                else:
                    if t % num_action_steps == 0:
                        all_actions = policy(qpos_tensor, curr_image) 
                    raw_action = all_actions[:, t % num_action_steps]
                    
                # post-process actions
                raw_action = raw_action.squeeze(0).cpu().numpy()
                action = post_process(raw_action)  # 14维 (7+7, xyz+rpy+gripper)

                # 处理robot_0的action（xyz+rpy+gripper, 7维）
                action_0 = action[:7]
                rpy_0_deg = np.degrees(action_0[3:6])  # rpy rad -> deg
                a_0 = int((1-action_0[6]) * 255)
                a_0 = np.clip(a_0, 0, 255)
                goal_pose_0 = [action_0[0] * 1000, action_0[1] * 1000, action_0[2] * 1000, rpy_0_deg[0], rpy_0_deg[1], rpy_0_deg[2]]
                goal_pose_str_0 = ', '.join([f'{x:.3f}' for x in goal_pose_0])
                print(f"【action step {t}】 Robot_0: [{goal_pose_str_0}], gripper: {a_0}")

                # 处理robot_1的action（xyz+rpy+gripper, 7维）
                action_1 = action[7:]
                rpy_1_deg = np.degrees(action_1[3:6])  # rpy rad -> deg
                a_1 = int((1-action_1[6]) * 255)
                a_1 = np.clip(a_1, 0, 255)
                goal_pose_1 = [action_1[0] * 1000, action_1[1] * 1000, action_1[2] * 1000, rpy_1_deg[0], rpy_1_deg[1], rpy_1_deg[2]]
                goal_pose_str_1 = ', '.join([f'{x:.3f}' for x in goal_pose_1])
                print(f"【action step {t}】 Robot_1: [{goal_pose_str_1}], gripper: {a_1}")
                print('#'*50)

                # 执行动作  
                if t % num_action_steps > skip_action_steps:
                    # time.sleep(1000)
                    arm_left.set_position(goal_pose_0[0], goal_pose_0[1], goal_pose_0[2], goal_pose_0[3], goal_pose_0[4], goal_pose_0[5], wait = False, motion_type = 0)
                    arm_right.set_position(goal_pose_1[0], goal_pose_1[1], goal_pose_1[2], goal_pose_1[3], goal_pose_1[4], goal_pose_1[5], wait = False, motion_type = 0)
                    arm_left.robotiq_set_position(a_0, wait = True, wait_motion = True)
                    arm_right.robotiq_set_position(a_1, wait = True, wait_motion = True)

                    time.sleep(1/3)

    # 停止相机进程
    stop_event.set()
    proc_0.join(timeout=2)
    proc_1.join(timeout=2)
    if proc_0.is_alive():
        proc_0.terminate()
    if proc_1.is_alive():
        proc_1.terminate()
    
    print('#'*50)
    print("STOP!")
    print('#'*50)
