#!/usr/bin/env python3
# ACT single-arm rollout for Startouch.
# ACT action/state convention: xyz + rpy(rad) + gripper_open, all positions in meters.
#
# Example:
#   STARTOUCH_SDK_PATH=/Users/alanliu/openpi_depth/startouch_sdk/interface_py \
#   python rollout_startouch_tcp_pro_single_arm.py --task K001_single_arm --can can0 --camera_dev 0
from config.config import SINGLE_ARM_TASK_CONFIG, SINGLE_ARM_POLICY_CONFIG, SINGLE_ARM_TRAIN_CONFIG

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


def get_current_state(arm, tcp_offset, tcp_debug=False):
    pos_flange, quat_wxyz = arm.get_ee_pose_quat()
    pos_tcp = flange_position_to_tcp(pos_flange, quat_wxyz, tcp_offset)
    cur_pos, cur_euler = arm.get_ee_pose_euler()
    gripper_open = float(np.clip(arm.get_gripper_position(), 0.0, 1.0))

    if tcp_debug:
        print(
            '[TCP DEBUG][obs] flange -> TCP | '
            f'{np.asarray(pos_flange).round(4).tolist()} -> '
            f'{np.asarray(pos_tcp).round(4).tolist()} | '
            f'offset={tcp_offset.tolist()}'
        )

    qpos = np.array([*pos_tcp, *cur_euler, gripper_open], dtype=np.float32)
    return qpos, np.asarray(cur_pos, dtype=np.float64), np.asarray(cur_euler, dtype=np.float64)


def action_to_startouch_command(action, tcp_offset, tcp_debug=False):
    action = np.asarray(action, dtype=np.float64)
    target_tcp = action[:3]
    target_euler_rad = action[3:6]
    gripper_open = float(np.clip(action[6], 0.0, 1.0))
    target_flange = tcp_position_to_flange(
        target_tcp.tolist(),
        target_euler_rad.tolist(),
        tcp_offset,
    )
    if tcp_debug:
        print(
            '[TCP DEBUG][cmd] TCP -> flange | '
            f'{np.asarray(target_tcp).round(4).tolist()} -> '
            f'{np.asarray(target_flange).round(4).tolist()}'
        )
    return np.asarray(target_flange, dtype=np.float64), target_euler_rad, gripper_open


def interp_and_move_single(arm, start_pos, start_euler, target_pos, target_euler, gripper_open, step_size, dt):
    ps = np.asarray(start_pos, dtype=np.float64)
    pe = np.asarray(target_pos, dtype=np.float64)
    es = np.asarray(start_euler, dtype=np.float64)
    ee = np.asarray(target_euler, dtype=np.float64)
    dist = np.linalg.norm(pe - ps)
    steps = max(int(np.ceil(dist / max(step_size, 1e-6))), 1)

    ts = np.linspace(0.0, 1.0, steps + 1)
    pos_arr = np.linspace(ps, pe, steps + 1)
    euler_arr = np.outer(1.0 - ts, es) + np.outer(ts, ee)

    for i in range(steps + 1):
        arm.set_end_effector_pose_euler_raw(
            pos=pos_arr[i].tolist(),
            euler=euler_arr[i].tolist(),
        )
        time.sleep(dt)
    arm.setGripperPosition(float(gripper_open))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=str, default='K001_single_arm')
    parser.add_argument('--can', type=str, default='can0', help='Startouch CAN interface')
    parser.add_argument('--camera_dev', type=int, default=0, help='Camera device index, e.g. /dev/video0')
    parser.add_argument('--ckpt_name', type=str, default=None, help='Checkpoint name; defaults to config eval_ckpt_name')
    parser.add_argument('--init_pose', type=str, default='0.3,0.0,0.16,0.0,0.0,0.0',
                        help='Initial pose: x,y,z,roll,pitch,yaw, xyz in meters, rpy in radians')
    parser.add_argument('--tcp_offset', type=str, default='0.0,0.0,0.0',
                        help='Tool offset from flange origin to TCP in flange frame, meters')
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
    cfg = SINGLE_ARM_TASK_CONFIG.copy()
    policy_config = SINGLE_ARM_POLICY_CONFIG.copy()
    train_cfg = SINGLE_ARM_TRAIN_CONFIG
    device = os.environ['DEVICE']
    num_queries = policy_config['num_queries']

    image_height = cfg.get('cam_height', 224)
    image_width = cfg.get('cam_width', 224)
    resize_target = (image_height, image_width)

    print(f'Using camera names: {cfg["camera_names"]}')
    print(f'State dim: {cfg["state_dim"]}, Action dim: {cfg["action_dim"]}, Num queries: {num_queries}')

    tcp_offset = parse_tool_offset_xyz(args.tcp_offset)
    if np.any(tcp_offset != 0.0):
        print(f'[INFO] TCP offset: {tcp_offset.tolist()}')

    arm = None
    cam = None
    try:
        init_pos, init_euler = parse_pose_rad(args.init_pose)

        print(f'[INFO] Connecting Startouch arm on {args.can}')
        arm = SingleArm(can_interface_=args.can)
        time.sleep(2)

        print(f'[INFO] Moving to init pose: {args.init_pose}')
        arm.set_end_effector_pose_euler(pos=init_pos, euler=init_euler, tf=1)
        arm.setGripperPosition(1.0)
        print('[INFO] Init pose reached.')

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

        cam = init_yu12_camera(args.camera_dev)
        for _ in range(60):
            _ = cam.read()
        print('[INFO] Camera warm-up done.')

        if args.wait_for_enter:
            input('Press Enter to start rollout...')
        else:
            print('[INFO] Waiting 3 seconds before rollout...')
            time.sleep(3)

        image = grab_rgb_latest(cam)
        image = resize_frame_to_target(image, resize_target)
        cv2.imwrite('cam_startouch_single.png', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        print('#' * 50)
        print('READY TO START STARTOUCH SINGLE ARM!')
        print('#' * 50)

        for _ in range(1):
            if policy_config['temporal_agg']:
                all_time_actions = torch.zeros(
                    [cfg['episode_len'] + args.extra_time, cfg['episode_len'] + num_queries + args.extra_time, cfg['action_dim']]
                ).to(device)

            with torch.inference_mode():
                for t in range(cfg['episode_len'] + args.extra_time):
                    qpos, cur_flange_pos, cur_euler = get_current_state(arm, tcp_offset, args.tcp_debug)
                    print(
                        '【position】 Startouch: '
                        f'[{qpos[0]:.4f}, {qpos[1]:.4f}, {qpos[2]:.4f}, '
                        f'{qpos[3]:.4f}, {qpos[4]:.4f}, {qpos[5]:.4f}, {qpos[6]:.4f}]'
                    )

                    qpos_norm = pre_process(qpos)
                    qpos_tensor = torch.from_numpy(qpos_norm).float().unsqueeze(0).to(device)

                    image = grab_rgb_latest(cam)
                    image = resize_frame_to_target(image, resize_target)
                    if not args.no_display:
                        cv2.imshow('Startouch Single Camera', cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord('q'), ord('Q')):
                            raise KeyboardInterrupt('User quit from camera window')

                    imgs_np = np.expand_dims(image, axis=0)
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
                    target_flange, target_euler, gripper_open = action_to_startouch_command(
                        action,
                        tcp_offset,
                        args.tcp_debug,
                    )

                    print(
                        f'【action step {t}】 Startouch TCP: '
                        f'[{action[0]:.4f}, {action[1]:.4f}, {action[2]:.4f}, '
                        f'{action[3]:.4f}, {action[4]:.4f}, {action[5]:.4f}], '
                        f'gripper: {gripper_open:.4f}'
                    )
                    print('#' * 50)

                    if t % args.num_action_steps > args.skip_action_steps:
                        interp_and_move_single(
                            arm,
                            cur_flange_pos,
                            cur_euler,
                            target_flange,
                            target_euler,
                            gripper_open,
                            step_size=args.interp_step_size,
                            dt=args.dt,
                        )

    finally:
        if cam is not None:
            cam.release()
        if not args.no_display:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        if arm is not None:
            arm.cleanup()
        print('[INFO] STOP.')


if __name__ == '__main__':
    main()
