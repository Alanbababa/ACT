# python rollout_Xarm_tcp_pro_single_arm.py --task K001_single_arm --robot_ip 192.168.1.217 --camera_port 0 --ckpt_name policy_last.ckpt
from config.config import SINGLE_ARM_TASK_CONFIG, SINGLE_ARM_POLICY_CONFIG, SINGLE_ARM_TRAIN_CONFIG
import os
import cv2
import torch
import pickle
import argparse
import time
from multiprocessing import Process, Array, Lock, Event
import multiprocessing
import numpy as np
from model.utils import make_policy
from xarm.wrapper import XArmAPI


parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default='K001_single_arm')
parser.add_argument('--robot_ip', type=str, default='192.168.1.217', help='单臂 xArm IP address')
parser.add_argument('--camera_port', type=int, default=0, help='Camera port')
parser.add_argument('--ckpt_name', type=str, default=None, help='checkpoint 文件名，默认使用 SINGLE_ARM_TRAIN_CONFIG["eval_ckpt_name"]')
parser.add_argument('--home_pose', type=str, default='250,-200,145,180,-90,0', help='回零位姿: x,y,z,roll,pitch,yaw，单位 mm/deg')
parser.add_argument('--num_action_steps', type=int, default=20)
parser.add_argument('--skip_action_steps', type=int, default=3)
parser.add_argument('--extra_time', type=int, default=1500)
args = parser.parse_args()
task = args.task

cfg = SINGLE_ARM_TASK_CONFIG.copy()
policy_config = SINGLE_ARM_POLICY_CONFIG.copy()
train_cfg = SINGLE_ARM_TRAIN_CONFIG
device = os.environ['DEVICE']
camera_names = cfg['camera_names']
num_queries = policy_config['num_queries']

print(f'Using camera names: {camera_names}')
print(f'State dim: {cfg["state_dim"]}, Action dim: {cfg["action_dim"]}, Num queries: {policy_config["num_queries"]}')

IMAGE_HEIGHT = cfg.get('cam_height', 224)
IMAGE_WIDTH = cfg.get('cam_width', 224)
RESIZE_IMAGE_TARGET = (IMAGE_HEIGHT, IMAGE_WIDTH)
FRAME_SIZE = IMAGE_HEIGHT * IMAGE_WIDTH * 3

num_action_steps = args.num_action_steps
skip_action_steps = args.skip_action_steps


def parse_home_pose(s):
    values = [float(x.strip()) for x in s.split(',')]
    if len(values) != 6:
        raise ValueError('--home_pose must contain 6 comma-separated values: x,y,z,roll,pitch,yaw')
    return values


def resize_frame_to_target(frame, target_size=RESIZE_IMAGE_TARGET):
    """将图片从原始尺寸缩放到目标尺寸，使用 INTER_AREA 下采样。"""
    return cv2.resize(frame, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)


def _apply_clahe(img, clip_limit=2.0, tile_size=8):
    if img.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        return clahe.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _apply_gamma(img, gamma=1.2):
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, table)


def _apply_unsharp_mask(img, sigma=1.0, strength=1.5):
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
    """对已裁成 224x224 的 RGB 图像做训练同款增强，返回 RGB。"""
    out = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    if use_gamma:
        out = _apply_gamma(out, gamma)
    if use_clahe:
        out = _apply_clahe(out, clip_limit=clahe_clip_limit, tile_size=clahe_tile_size)
    if use_sharpen:
        out = _apply_unsharp_mask(out, sigma=sharpen_sigma, strength=sharpen_strength)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def camera_capture_process(cam_port, shared_buffer, buffer_lock, ready_event, stop_event):
    """相机采集进程：只保留最新一帧，持续写入共享缓冲区。"""
    cam = cv2.VideoCapture(cam_port)
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1280)
    cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cam.set(cv2.CAP_PROP_FPS, 100)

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


def get_current_state(arm):
    _, pose = arm.get_position(is_radian=False)
    arm.robotiq_get_status()
    gripper = arm.robotiq_status["gPO"]
    return pose, gripper


def get_latest_frame(shared_buf, lock):
    with lock:
        image = np.ctypeslib.as_array(shared_buf.get_obj(), shape=(FRAME_SIZE,)).copy().reshape(IMAGE_HEIGHT, IMAGE_WIDTH, 3)
    return image


if __name__ == "__main__":
    multiprocessing.set_start_method('spawn', force=True)

    # ========== 1. 初始化单臂机械臂 ==========
    arm = XArmAPI(args.robot_ip)
    time.sleep(0.5)
    arm.set_mode(0)
    arm.set_state(0)
    arm.motion_enable(enable=True)

    # ========== 2. 机械臂 go home ==========
    home_pose = parse_home_pose(args.home_pose)
    print("机械臂 go home...")
    arm.set_position(*home_pose)
    arm.robotiq_set_position(0)
    time.sleep(0.5)
    print("机械臂 go home 完成.")

    # ========== 3. 加载 policy ==========
    ckpt_name = args.ckpt_name or train_cfg['eval_ckpt_name']
    ckpt_path = os.path.join(train_cfg['checkpoint_dir'], task, ckpt_name)
    print(f'Loaded: {ckpt_path}')
    policy = make_policy(policy_config['policy_class'], policy_config)
    loading_status = policy.load_state_dict(torch.load(ckpt_path, map_location=torch.device(device)))
    print(loading_status)
    policy.to(device)
    policy.eval()
    stats_path = os.path.join(train_cfg['checkpoint_dir'], task, 'dataset_stats.pkl')
    with open(stats_path, 'rb') as f:
        stats = pickle.load(f)

    pre_process = lambda s_qpos: (s_qpos - stats['qpos_mean']) / stats['qpos_std']
    post_process = lambda a: a * stats['action_std'] + stats['action_mean']

    # ========== 4. 创建共享缓冲区并启动相机进程 ==========
    shared_buf = Array('B', FRAME_SIZE)
    lock = Lock()
    ready = Event()
    stop_event = Event()

    print(f"启动相机进程 (端口 {args.camera_port})...")
    proc = Process(target=camera_capture_process, args=(args.camera_port, shared_buf, lock, ready, stop_event))
    proc.start()

    ready.wait()
    print("相机初始化 + Warm-up 完成.")

    print("等待 3 秒后开始推理...")
    time.sleep(3)

    image = get_latest_frame(shared_buf, lock)
    # 如训练数据已用增强，可取消下一行注释保持一致。
    # image = enhance_image_224(image)
    cv2.imwrite("cam_single.png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

    print('#' * 50)
    print("READY TO START SINGLE ARM!")
    print('#' * 50)

    n_rollouts = 1
    extra_time = args.extra_time

    for i in range(n_rollouts):
        if policy_config['temporal_agg']:
            all_time_actions = torch.zeros([cfg['episode_len'] + extra_time, cfg['episode_len'] + num_queries + extra_time, cfg['action_dim']]).to(device)

        with torch.inference_mode():
            for t in range(cfg['episode_len'] + extra_time):
                pose, gripper = get_current_state(arm)

                x, y, z, roll, pitch, yaw = pose
                roll_rad = np.radians(roll)
                pitch_rad = np.radians(pitch)
                yaw_rad = np.radians(yaw)
                gripper_open_width = 1 - gripper / 255.0
                qpos = [x / 1000.0, y / 1000.0, z / 1000.0, roll_rad, pitch_rad, yaw_rad, gripper_open_width]
                print(f"【position】 Robot: [{pose[0]:.4f}, {pose[1]:.4f}, {pose[2]:.4f}, {pose[3]:.4f}, {pose[4]:.4f}, {pose[5]:.4f}, {qpos[6]:.4f}]")

                qpos_numpy = np.array(qpos)
                qpos_norm = pre_process(qpos_numpy)
                qpos_tensor = torch.from_numpy(qpos_norm).float().unsqueeze(0).to(device)

                image = get_latest_frame(shared_buf, lock)
                # image = enhance_image_224(image)
                cv2.imshow('Single Arm Camera', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                cv2.waitKey(1)

                imgs_np = np.expand_dims(image, axis=0)
                imgs_np = np.transpose(imgs_np, (0, 3, 1, 2))
                imgs_np = imgs_np.astype(np.float32) / 255.0
                curr_image = torch.from_numpy(imgs_np).unsqueeze(0).to(device)

                # 推理
                if policy_config['temporal_agg']:
                    if t % 1 == 0:
                        print("推理", t)
                        all_actions = policy(qpos_tensor, curr_image)
                        all_time_actions[[t], t:t + num_queries] = all_actions
                    actions_for_curr_step = all_time_actions[:, t]
                    actions_populated = torch.all(actions_for_curr_step != 0, axis=1)
                    actions_for_curr_step = actions_for_curr_step[actions_populated]
                    k = 0.26
                    exp_weights = np.exp(-k * np.arange(len(actions_for_curr_step)))
                    exp_weights = exp_weights / exp_weights.sum()
                    exp_weights = torch.from_numpy(exp_weights.astype(np.float32)).to(device).unsqueeze(dim=1)
                    raw_action = (actions_for_curr_step * exp_weights).sum(dim=0, keepdim=True)
                else:
                    if t % num_action_steps == 0:
                        all_actions = policy(qpos_tensor, curr_image)
                    raw_action = all_actions[:, t % num_action_steps]

                raw_action = raw_action.squeeze(0).cpu().numpy()
                action = post_process(raw_action)

                rpy_deg = np.degrees(action[3:6])
                gripper_cmd = int((1 - action[6]) * 255)
                gripper_cmd = np.clip(gripper_cmd, 0, 255)
                goal_pose = [action[0] * 1000, action[1] * 1000, action[2] * 1000, rpy_deg[0], rpy_deg[1], rpy_deg[2]]
                goal_pose_str = ', '.join([f'{x:.3f}' for x in goal_pose])
                print(f"【action step {t}】 Robot: [{goal_pose_str}], gripper: {gripper_cmd}")
                print('#' * 50)

                if t % num_action_steps > skip_action_steps:
                    arm.set_position(goal_pose[0], goal_pose[1], goal_pose[2], goal_pose[3], goal_pose[4], goal_pose[5], wait=False, motion_type=0)
                    arm.robotiq_set_position(gripper_cmd, wait=True, wait_motion=True)
                    time.sleep(1 / 3)

    stop_event.set()
    proc.join(timeout=2)
    if proc.is_alive():
        proc.terminate()

    print('#' * 50)
    print("STOP!")
    print('#' * 50)
