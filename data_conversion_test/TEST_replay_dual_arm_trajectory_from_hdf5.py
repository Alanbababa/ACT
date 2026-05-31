#!/usr/bin/env python3
"""
双臂轨迹复现（HDF5 数据源）：从 HDF5 文件读取 robot_0/action、robot_1/action，
转换为 xarm TCP 位姿（xyz 毫米 + 欧拉角）及夹爪控制，仿照 replay_dual_arm_trajectory.py 进行复现。

HDF5 数据格式：
  /robot_0/action          Dataset {N, 7}  # [x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad, gripper_0_1]
  /robot_1/action          Dataset {N, 7}
  /robot_0/observations/qpos Dataset {N, 7}
  /robot_1/observations/qpos Dataset {N, 7}
"""
import argparse
import glob
import os
import time
import h5py
import numpy as np
import cv2
from xarm.wrapper import XArmAPI


def action_7_to_pose_and_gripper(action_7):
    """
    将单臂 7 维 action [x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad, gripper] 转为 xarm 位姿与夹爪控制。
    - x,y,z 米 -> 毫米
    - roll,pitch,yaw 弧度 -> 度
    - gripper 0~1 (1=开) -> robotiq 0~255 (0=开, 255=闭): a = int((1-gripper)*255)
    返回: [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg], gripper_0_255
    """
    x, y, z = float(action_7[0]), float(action_7[1]), float(action_7[2])
    roll_rad, pitch_rad, yaw_rad = float(action_7[3]), float(action_7[4]), float(action_7[5])
    gripper_01 = float(action_7[6])
    x_mm = x * 1000.0
    y_mm = y * 1000.0
    z_mm = z * 1000.0
    roll_deg = np.degrees(roll_rad)
    pitch_deg = np.degrees(pitch_rad)
    yaw_deg = np.degrees(yaw_rad)
    gripper_255 = int(np.clip((1.0 - gripper_01) * 255.0, 0, 255))
    return [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg], gripper_255


def load_actions_from_hdf5(hdf5_path, use_qpos=False):
    """
    从 HDF5 加载双臂 action（或 qpos）。
    use_qpos: 若 True 则用 observations/qpos 代替 action（用于无 action 的数据集）。
    返回: (actions_0 (N,7), actions_1 (N,7)), N 为步数
    """
    if not os.path.isfile(hdf5_path):
        raise FileNotFoundError(f'HDF5 文件不存在: {hdf5_path}')
    with h5py.File(hdf5_path, 'r') as f:
        if use_qpos:
            a0 = np.array(f['/robot_0/observations/qpos'])
            a1 = np.array(f['/robot_1/observations/qpos'])
        else:
            a0 = np.array(f['/robot_0/action'])
            a1 = np.array(f['/robot_1/action'])
    return a0, a1


def main():
    parser = argparse.ArgumentParser(description='双臂轨迹复现（HDF5 数据源）')
    parser.add_argument('--robot0_ip', type=str, default='192.168.1.217', help='左臂 IP')
    parser.add_argument('--robot1_ip', type=str, default='192.168.1.240', help='右臂 IP')
    parser.add_argument('--hdf5', type=str,
                        default='/home/lumos/Data/K001/ACT/hdf5_step1_224_rgb_rpy_newP2/episode_000700.hdf5',
                        help='HDF5 文件路径或包含 HDF5 文件的目录')
    parser.add_argument('--use_qpos', action='store_true',
                        help='使用 observations/qpos 代替 action 作为轨迹（无 action 时用）')
    parser.add_argument('--dt', type=float, default=0.00, help='每步间隔(秒)')
    parser.add_argument('--no_gripper', action='store_true', help='不发送夹爪指令')
    parser.add_argument('--dry_run', action='store_true', help='只打印位姿，不连机器人')
    parser.add_argument('--max_steps', type=int, default=None,
                        help='最大复现步数，默认全部')
    parser.add_argument('--step_interval', type=int, default=10,
                        help='每隔多少帧执行一次（默认1，即每帧都执行）')
    parser.add_argument('--show_images', action='store_true',
                        help='同时显示 HDF5 中的双臂图像')
    parser.add_argument('--image_scale', type=float, default=1.0,
                        help='图像显示缩放比例（默认1.0）')
    args = parser.parse_args()

    # 收集要执行的 HDF5 文件列表
    hdf5_path = args.hdf5
    if os.path.isdir(hdf5_path):
        hdf5_files = sorted(glob.glob(os.path.join(hdf5_path, '*.hdf5')))
        if not hdf5_files:
            print(f'目录中未找到 .hdf5 文件: {hdf5_path}')
            return
        print(f'目录模式: 找到 {len(hdf5_files)} 个 HDF5 文件')
    else:
        hdf5_files = [hdf5_path]

    # dry_run 模式：只打印，不连机器人
    if args.dry_run:
        for file_idx, hdf5_file in enumerate(hdf5_files):
            print(f'\n===== [{file_idx+1}/{len(hdf5_files)}] {os.path.basename(hdf5_file)} =====')
            actions_0, actions_1 = load_actions_from_hdf5(hdf5_file, use_qpos=args.use_qpos)
            n_total = min(len(actions_0), len(actions_1))
            if args.max_steps is not None:
                n_total = min(n_total, args.max_steps)
            frame_indices = list(range(0, n_total, args.step_interval))
            n_steps = len(frame_indices)
            print(f'总帧数: {n_total}, 间隔: {args.step_interval}, 实际执行步数: {n_steps}')
            for i in range(min(5, n_steps)):
                pose_l, gl = action_7_to_pose_and_gripper(actions_0[frame_indices[i]])
                pose_r, gr = action_7_to_pose_and_gripper(actions_1[frame_indices[i]])
                print(f'Step {i} (frame {frame_indices[i]}) Left: {pose_l}, gripper={gl}')
                print(f'Step {i} (frame {frame_indices[i]}) Right: {pose_r}, gripper={gr}')
            print('... (dry_run 仅打印前 5 步)')
        return

    # 连接双臂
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

    if args.show_images:
        win_name = 'Dual-Arm Replay (Q: quit)'
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    user_quit = False
    for file_idx, hdf5_file in enumerate(hdf5_files):
        if user_quit:
            break

        print(f'\n===== [{file_idx+1}/{len(hdf5_files)}] {os.path.basename(hdf5_file)} =====')

        # 每个文件开始前回到初始位姿
        arm_left.set_position(*[250, -200, 145, 180, -90, 0], wait=False)
        arm_right.set_position(*[250, 200, 145, 180, -90, 0], wait=False)
        arm_left.robotiq_set_position(0, wait=False, wait_motion=True)
        arm_right.robotiq_set_position(0, wait=False, wait_motion=True)
        time.sleep(1)

        # 加载数据
        actions_0, actions_1 = load_actions_from_hdf5(hdf5_file, use_qpos=args.use_qpos)
        n_total = min(len(actions_0), len(actions_1))
        if args.max_steps is not None:
            n_total = min(n_total, args.max_steps)
        frame_indices = list(range(0, n_total, args.step_interval))
        n_steps = len(frame_indices)
        print(f'总帧数: {n_total}, 间隔: {args.step_interval}, 实际执行步数: {n_steps}')
        print(f'数据源: {"qpos" if args.use_qpos else "action"}')

        # 转换位姿
        poses_left = []
        poses_right = []
        grippers_left = []
        grippers_right = []
        for idx in frame_indices:
            pose_l, gl = action_7_to_pose_and_gripper(actions_0[idx])
            pose_r, gr = action_7_to_pose_and_gripper(actions_1[idx])
            poses_left.append(pose_l)
            poses_right.append(pose_r)
            grippers_left.append(gl)
            grippers_right.append(gr)

        # 加载图像
        frames_left = None
        frames_right = None
        show_img = args.show_images
        if show_img:
            with h5py.File(hdf5_file, 'r') as f:
                path0 = 'robot_0/observations/images/front'
                path1 = 'robot_1/observations/images/front'
                if path0 in f and path1 in f:
                    frames_left = f[path0][:]
                    frames_right = f[path1][:]
                else:
                    show_img = False

        # 执行轨迹
        print('开始复现轨迹...')
        for i in range(n_steps):
            fi = frame_indices[i]
            pl = poses_left[i]
            pr = poses_right[i]
            print(f'[{i+1}/{n_steps}] frame={fi}  '
                  f'L: [{pl[0]:.1f}, {pl[1]:.1f}, {pl[2]:.1f}, {pl[3]:.1f}, {pl[4]:.1f}, {pl[5]:.1f}] grip={grippers_left[i]}  '
                  f'R: [{pr[0]:.1f}, {pr[1]:.1f}, {pr[2]:.1f}, {pr[3]:.1f}, {pr[4]:.1f}, {pr[5]:.1f}] grip={grippers_right[i]}')

            # 先显示对应帧的图像，再发送机器人指令
            if show_img and fi < len(frames_left) and fi < len(frames_right):
                img0 = cv2.cvtColor(frames_left[fi], cv2.COLOR_RGB2BGR)
                img1 = cv2.cvtColor(frames_right[fi], cv2.COLOR_RGB2BGR)
                if args.image_scale != 1.0:
                    img0 = cv2.resize(img0, None, fx=args.image_scale, fy=args.image_scale)
                    img1 = cv2.resize(img1, None, fx=args.image_scale, fy=args.image_scale)
                for img, title in [(img0, 'robot_0'), (img1, 'robot_1')]:
                    cv2.putText(img, f'{title} | {fi+1}/{n_total}',
                                (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                combined = np.hstack([img0, img1])
                cv2.imshow(win_name, combined)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    print('用户中断复现。')
                    user_quit = True
                    break

            arm_left.set_position(*[pl[0], pl[1], pl[2], pl[3], pl[4], pl[5]], wait=False)
            arm_right.set_position(*[pr[0], pr[1], pr[2], pr[3], pr[4], pr[5]], wait=False)
            if not args.no_gripper:
                arm_left.robotiq_set_position(grippers_left[i], wait=False, wait_motion=True)
                arm_right.robotiq_set_position(grippers_right[i], wait=False, wait_motion=True)

            time.sleep(args.dt)

        print(f'{os.path.basename(hdf5_file)} 轨迹复现结束。')

    if args.show_images:
        cv2.destroyAllWindows()
    print('全部复现完成。')


if __name__ == '__main__':
    main()
