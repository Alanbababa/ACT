#!/usr/bin/env python3
# ACT dual-arm rollout for Startouch.
# ACT action/state convention per arm: xyz + rpy(rad) + gripper_open, positions in meters.
#
# Example:
#   STARTOUCH_SDK_PATH=/Users/alanliu/openpi_depth/startouch_sdk/interface_py \
#   python rollout_startouch_tcp_pro_dual_arm.py --task K001_dual --left_can can0 --right_can can1
from config.config import DUAL_ARM_TASK_CONFIG, DUAL_ARM_POLICY_CONFIG, DUAL_ARM_TRAIN_CONFIG

import argparse
import os
import pickle
import sys
import time

import cv2
import numpy as np
import torch

from model.utils import make_policy


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DETR_PATH = os.path.join(CURRENT_DIR, 'detr')
sys.path.append(DETR_PATH)

STARTOUCH_SDK_PATH = os.environ.get(
    'STARTOUCH_SDK_PATH',
    '/Users/alanliu/openpi_depth/startouch_sdk/interface_py',
)
if STARTOUCH_SDK_PATH and os.path.isdir(STARTOUCH_SDK_PATH):
    sys.path.insert(0, STARTOUCH_SDK_PATH)

from startouchclass import SingleArm
from tcp_compensation import (
    flange_position_to_tcp,
    parse_tool_offset_xyz,
    tcp_position_to_flange,
)


CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 1280
CAMERA_FPS = 100


def parse_pose_rad(s):
    values = [float(x.strip()) for x in s.split(',')]
    if len(values) != 6:
        raise ValueError('pose must contain 6 comma-separated values: x,y,z,roll,pitch,yaw')
    return values[:3], values[3:6]


def init_yu12_camera(dev, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, fps=CAMERA_FPS):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open /dev/video{dev}')
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'YU12'))
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    fcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fcc = ''.join([chr((fcc_int >> (8 * i)) & 0xFF) for i in range(4)])
    print(f'FOURCC from driver /dev/video{dev}: {fcc}')
    return cap


def grab_rgb_latest(cap, width=CAMERA_WIDTH, height=CAMERA_HEIGHT, flush_n=4):
    for _ in range(flush_n):
        cap.grab()
    ok, raw = cap.read()
    if not ok:
        raise RuntimeError('Camera read failed')
    yuv = np.ascontiguousarray(raw).reshape(height * 3 // 2, width)
    bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_frame_to_target(frame, target_size):
    return cv2.resize(frame, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)


def open_dual_cameras(left_dev, right_dev, share_camera):
    left_cam = init_yu12_camera(left_dev)
    if share_camera or left_dev == right_dev:
        print('[INFO] Reusing left camera as robot_1 image input.')
        return left_cam, left_cam
    return left_cam, init_yu12_camera(right_dev)


def grab_dual_images(left_cam, right_cam, resize_target):
    left_img = grab_rgb_latest(left_cam)
    if right_cam is left_cam:
        right_img = left_img.copy()
    else:
        right_img = grab_rgb_latest(right_cam)
    left_img = resize_frame_to_target(left_img, resize_target)
    right_img = resize_frame_to_target(right_img, resize_target)
    return left_img, right_img


def get_arm_state(arm, tcp_offset, label, tcp_debug=False):
    pos_flange, quat_wxyz = arm.get_ee_pose_quat()
    pos_tcp = flange_position_to_tcp(pos_flange, quat_wxyz, tcp_offset)
    cur_pos, cur_euler = arm.get_ee_pose_euler()
    gripper_open = float(np.clip(arm.get_gripper_position(), 0.0, 1.0))

    if tcp_debug:
        print(
            f'[TCP DEBUG][obs][{label}] flange -> TCP | '
            f'{np.asarray(pos_flange).round(4).tolist()} -> '
            f'{np.asarray(pos_tcp).round(4).tolist()} | '
            f'offset={tcp_offset.tolist()}'
        )

    qpos = np.array([*pos_tcp, *cur_euler, gripper_open], dtype=np.float32)
    return qpos, np.asarray(cur_pos, dtype=np.float64), np.asarray(cur_euler, dtype=np.float64)


def action7_to_startouch_command(action7, tcp_offset, label, tcp_debug=False):
    action7 = np.asarray(action7, dtype=np.float64)
    target_tcp = action7[:3]
    target_euler_rad = action7[3:6]
    gripper_open = float(np.clip(action7[6], 0.0, 1.0))
    target_flange = tcp_position_to_flange(
        target_tcp.tolist(),
        target_euler_rad.tolist(),
        tcp_offset,
    )
    if tcp_debug:
        print(
            f'[TCP DEBUG][cmd][{label}] TCP -> flange | '
            f'{np.asarray(target_tcp).round(4).tolist()} -> '
            f'{np.asarray(target_flange).round(4).tolist()}'
        )
    return np.asarray(target_flange, dtype=np.float64), target_euler_rad, gripper_open


def reset_dual_to_init(left_arm, right_arm, left_init_pos, left_init_euler, right_init_pos, right_init_euler):
    left_arm.set_end_effector_pose_euler(pos=left_init_pos, euler=left_init_euler, tf=2)
    right_arm.set_end_effector_pose_euler(pos=right_init_pos, euler=right_init_euler, tf=2)
    left_arm.setGripperPosition(1.0)
    right_arm.setGripperPosition(1.0)


def interp_and_move_dual(
    left_arm,
    right_arm,
    left_start_pos,
    left_start_euler,
    right_start_pos,
    right_start_euler,
    left_target_pos,
    left_target_euler,
    right_target_pos,
    right_target_euler,
    left_gripper,
    right_gripper,
    step_size,
    dt,
):
    lps = np.asarray(left_start_pos, dtype=np.float64)
    lpe = np.asarray(left_target_pos, dtype=np.float64)
    les = np.asarray(left_start_euler, dtype=np.float64)
    lee = np.asarray(left_target_euler, dtype=np.float64)

    rps = np.asarray(right_start_pos, dtype=np.float64)
    rpe = np.asarray(right_target_pos, dtype=np.float64)
    res = np.asarray(right_start_euler, dtype=np.float64)
    ree = np.asarray(right_target_euler, dtype=np.float64)

    dist = max(np.linalg.norm(lpe - lps), np.linalg.norm(rpe - rps))
    steps = max(int(np.ceil(dist / max(step_size, 1e-6))), 1)
    ts = np.linspace(0.0, 1.0, steps + 1)

    left_pos_arr = np.linspace(lps, lpe, steps + 1)
    right_pos_arr = np.linspace(rps, rpe, steps + 1)
    left_euler_arr = np.outer(1.0 - ts, les) + np.outer(ts, lee)
    right_euler_arr = np.outer(1.0 - ts, res) + np.outer(ts, ree)

    for i in range(steps + 1):
        left_arm.set_end_effector_pose_euler_raw(
            pos=left_pos_arr[i].tolist(),
            euler=left_euler_arr[i].tolist(),
        )
        right_arm.set_end_effector_pose_euler_raw(
            pos=right_pos_arr[i].tolist(),
            euler=right_euler_arr[i].tolist(),
        )
        time.sleep(dt)

    left_arm.setGripperPosition(float(left_gripper))
    right_arm.setGripperPosition(float(right_gripper))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='K001_startouch_dual')
    parser.add_argument('--left_can', type=str, default='can0', help='Left Startouch CAN interface')
    parser.add_argument('--right_can', type=str, default='can1', help='Right Startouch CAN interface')
    parser.add_argument('--left_camera_dev', type=int, default=0, help='Left camera device index')
    parser.add_argument('--right_camera_dev', type=int, default=2, help='Right camera device index')
    parser.add_argument('--share_camera', action='store_true', help='Use left camera image for robot_1 too')
    parser.add_argument('--ckpt_name', type=str, default=None, help='Checkpoint name; defaults to config eval_ckpt_name')
    parser.add_argument('--left_init_pose', type=str, default='0.3,0.04,0.16,0.0,0.0,0.0',
                        help='Left initial pose: x,y,z,roll,pitch,yaw, xyz in meters, rpy in radians')
    parser.add_argument('--right_init_pose', type=str, default='0.3,-0.04,0.16,0.0,0.0,0.0',
                        help='Right initial pose: x,y,z,roll,pitch,yaw, xyz in meters, rpy in radians')
    parser.add_argument('--tcp_offset', type=str, default=None, help='Shared TCP offset for both arms')
    parser.add_argument('--left_tcp_offset', type=str, default=None, help='Left TCP offset, meters')
    parser.add_argument('--right_tcp_offset', type=str, default=None, help='Right TCP offset, meters')
    parser.add_argument('--tcp_debug', action='store_true')
    parser.add_argument('--num_action_steps', type=int, default=20)
    parser.add_argument('--skip_action_steps', type=int, default=3)
    parser.add_argument('--extra_time', type=int, default=1500)
    parser.add_argument('--dt', type=float, default=0.025, help='Sleep time for each interpolation step')
    parser.add_argument('--interp_step_size', type=float, default=0.0025, help='Max translation step in meters')
    parser.add_argument('--wait_for_enter', action='store_true', help='Wait for Enter before rollout')
    parser.add_argument('--no_display', action='store_true', help='Disable camera preview')
    args = parser.parse_args()

    task = args.task
    cfg = DUAL_ARM_TASK_CONFIG.copy()
    policy_config = DUAL_ARM_POLICY_CONFIG.copy()
    train_cfg = DUAL_ARM_TRAIN_CONFIG
    device = os.environ['DEVICE']
    num_queries = policy_config['num_queries']

    image_height = cfg.get('cam_height', 224)
    image_width = cfg.get('cam_width', 224)
    resize_target = (image_height, image_width)

    print(f'Using camera names: {policy_config["camera_names"]}')
    print(f'State dim: {cfg["state_dim"]}, Action dim: {cfg["action_dim"]}, Num queries: {num_queries}')

    shared_tcp_offset = args.tcp_offset if args.tcp_offset is not None else '0.0,0.0,0.0'
    left_tcp_offset = parse_tool_offset_xyz(args.left_tcp_offset or shared_tcp_offset)
    right_tcp_offset = parse_tool_offset_xyz(args.right_tcp_offset or shared_tcp_offset)
    if np.any(left_tcp_offset != 0.0) or np.any(right_tcp_offset != 0.0):
        print(f'[INFO] TCP offset L={left_tcp_offset.tolist()} R={right_tcp_offset.tolist()}')

    left_arm = None
    right_arm = None
    left_cam = None
    right_cam = None
    try:
        left_init_pos, left_init_euler = parse_pose_rad(args.left_init_pose)
        right_init_pos, right_init_euler = parse_pose_rad(args.right_init_pose)

        print(f'[INFO] Connecting left Startouch arm on {args.left_can}')
        left_arm = SingleArm(can_interface_=args.left_can)
        print(f'[INFO] Connecting right Startouch arm on {args.right_can}')
        right_arm = SingleArm(can_interface_=args.right_can)
        time.sleep(2)

        print(f'[INFO] Moving left arm to init pose: {args.left_init_pose}')
        print(f'[INFO] Moving right arm to init pose: {args.right_init_pose}')
        reset_dual_to_init(
            left_arm,
            right_arm,
            left_init_pos,
            left_init_euler,
            right_init_pos,
            right_init_euler,
        )
        print('[INFO] Init poses reached.')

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

        left_cam, right_cam = open_dual_cameras(
            args.left_camera_dev,
            args.right_camera_dev,
            args.share_camera,
        )
        for _ in range(60):
            _ = left_cam.read()
            if right_cam is not left_cam:
                _ = right_cam.read()
        print('[INFO] Cameras warm-up done.')

        if args.wait_for_enter:
            input('Press Enter to start rollout...')
        else:
            print('[INFO] Waiting 3 seconds before rollout...')
            time.sleep(3)

        left_img, right_img = grab_dual_images(left_cam, right_cam, resize_target)
        cv2.imwrite('cam_startouch_0.png', cv2.cvtColor(left_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite('cam_startouch_1.png', cv2.cvtColor(right_img, cv2.COLOR_RGB2BGR))

        print('#' * 50)
        print('READY TO START STARTOUCH DUAL ARM!')
        print('#' * 50)

        for _ in range(1):
            if policy_config['temporal_agg']:
                all_time_actions = torch.zeros(
                    [cfg['episode_len'] + args.extra_time, cfg['episode_len'] + num_queries + args.extra_time, cfg['action_dim']]
                ).to(device)

            with torch.inference_mode():
                for t in range(cfg['episode_len'] + args.extra_time):
                    qpos_0, cur_pos_0, cur_euler_0 = get_arm_state(
                        left_arm,
                        left_tcp_offset,
                        label='L',
                        tcp_debug=args.tcp_debug,
                    )
                    qpos_1, cur_pos_1, cur_euler_1 = get_arm_state(
                        right_arm,
                        right_tcp_offset,
                        label='R',
                        tcp_debug=args.tcp_debug,
                    )

                    print(
                        '【position】 Robot_0: '
                        f'[{qpos_0[0]:.4f}, {qpos_0[1]:.4f}, {qpos_0[2]:.4f}, '
                        f'{qpos_0[3]:.4f}, {qpos_0[4]:.4f}, {qpos_0[5]:.4f}, {qpos_0[6]:.4f}]'
                    )
                    print(
                        '【position】 Robot_1: '
                        f'[{qpos_1[0]:.4f}, {qpos_1[1]:.4f}, {qpos_1[2]:.4f}, '
                        f'{qpos_1[3]:.4f}, {qpos_1[4]:.4f}, {qpos_1[5]:.4f}, {qpos_1[6]:.4f}]'
                    )

                    qpos_dual = np.concatenate([qpos_0, qpos_1], axis=0).astype(np.float32)
                    qpos_norm = pre_process(qpos_dual)
                    qpos_tensor = torch.from_numpy(qpos_norm).float().unsqueeze(0).to(device)

                    left_img, right_img = grab_dual_images(left_cam, right_cam, resize_target)
                    if not args.no_display:
                        preview = np.hstack([
                            cv2.cvtColor(left_img, cv2.COLOR_RGB2BGR),
                            cv2.cvtColor(right_img, cv2.COLOR_RGB2BGR),
                        ])
                        cv2.imshow('Startouch Dual Cameras', preview)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord('q'), ord('Q')):
                            raise KeyboardInterrupt('User quit from camera window')

                    imgs_np = np.stack([left_img, right_img], axis=0)
                    imgs_np = np.transpose(imgs_np, (0, 3, 1, 2))
                    imgs_np = imgs_np.astype(np.float32) / 255.0
                    curr_image = torch.from_numpy(imgs_np).unsqueeze(0).to(device)

                    if policy_config['temporal_agg']:
                        print('inference', t)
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
                        if t % args.num_action_steps == 0:
                            all_actions = policy(qpos_tensor, curr_image)
                        raw_action = all_actions[:, t % args.num_action_steps]

                    raw_action = raw_action.squeeze(0).cpu().numpy()
                    action = post_process(raw_action)

                    action_0 = action[:7]
                    action_1 = action[7:14]
                    target_pos_0, target_euler_0, gripper_0 = action7_to_startouch_command(
                        action_0,
                        left_tcp_offset,
                        label='L',
                        tcp_debug=args.tcp_debug,
                    )
                    target_pos_1, target_euler_1, gripper_1 = action7_to_startouch_command(
                        action_1,
                        right_tcp_offset,
                        label='R',
                        tcp_debug=args.tcp_debug,
                    )

                    print(
                        f'【action step {t}】 Robot_0 TCP: '
                        f'[{action_0[0]:.4f}, {action_0[1]:.4f}, {action_0[2]:.4f}, '
                        f'{action_0[3]:.4f}, {action_0[4]:.4f}, {action_0[5]:.4f}], '
                        f'gripper: {gripper_0:.4f}'
                    )
                    print(
                        f'【action step {t}】 Robot_1 TCP: '
                        f'[{action_1[0]:.4f}, {action_1[1]:.4f}, {action_1[2]:.4f}, '
                        f'{action_1[3]:.4f}, {action_1[4]:.4f}, {action_1[5]:.4f}], '
                        f'gripper: {gripper_1:.4f}'
                    )
                    print('#' * 50)

                    if t % args.num_action_steps > args.skip_action_steps:
                        interp_and_move_dual(
                            left_arm,
                            right_arm,
                            cur_pos_0,
                            cur_euler_0,
                            cur_pos_1,
                            cur_euler_1,
                            target_pos_0,
                            target_euler_0,
                            target_pos_1,
                            target_euler_1,
                            gripper_0,
                            gripper_1,
                            step_size=args.interp_step_size,
                            dt=args.dt,
                        )

    finally:
        if left_cam is not None:
            left_cam.release()
        if right_cam is not None and right_cam is not left_cam:
            right_cam.release()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        if left_arm is not None:
            left_arm.cleanup()
        if right_arm is not None:
            right_arm.cleanup()
        print('[INFO] STOP.')


if __name__ == '__main__':
    main()
