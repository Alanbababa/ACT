#!/usr/bin/env python3
"""
双臂轨迹复现（TXT 数据源，xArm 版本）
==================================

本脚本用于从原始采集数据的 TXT 文件读取双臂末端位姿与夹爪数据，
按原始时间轴回放到两台 xArm。

支持两种输入方式：
1) 推荐：传入双臂 session 根目录，脚本自动寻找 left_hand_* / right_hand_*。
2) 手动：分别传入 --left_traj / --right_traj 以及可选夹爪文件。

原始双臂目录通常形如：

session_xxxxxx/
├── left_hand_xxx/
│   ├── Merged_Trajectory/merged_trajectory.txt
│   └── Clamp_Data/clamp_data_tum.txt
└── right_hand_xxx/
    ├── Merged_Trajectory/merged_trajectory.txt
    └── Clamp_Data/clamp_data_tum.txt

merged_trajectory.txt 每行 8 列：
  timestamp  x_m  y_m  z_m  qx  qy  qz  qw

clamp_data_tum.txt 每行 2 列：
  timestamp  clamp_value
"""

import argparse
import os
import time

import numpy as np
from scipy.spatial.transform import Rotation
from xarm.wrapper import XArmAPI


def find_arm_dir(session_path, prefix):
    if not os.path.isdir(session_path):
        raise FileNotFoundError(f"session 目录不存在: {session_path}")
    matches = sorted(
        os.path.join(session_path, name)
        for name in os.listdir(session_path)
        if name.startswith(prefix) and os.path.isdir(os.path.join(session_path, name))
    )
    if not matches:
        raise FileNotFoundError(f"未在 {session_path} 下找到 {prefix}* 目录")
    return matches[0]


def resolve_dual_paths(args):
    left_traj = args.left_traj
    right_traj = args.right_traj
    left_clamp = args.left_clamp
    right_clamp = args.right_clamp

    if args.session:
        left_dir = find_arm_dir(args.session, "left_hand")
        right_dir = find_arm_dir(args.session, "right_hand")
        left_traj = left_traj or os.path.join(
            left_dir, "Merged_Trajectory", "merged_trajectory.txt"
        )
        right_traj = right_traj or os.path.join(
            right_dir, "Merged_Trajectory", "merged_trajectory.txt"
        )
        left_clamp = left_clamp or os.path.join(
            left_dir, "Clamp_Data", "clamp_data_tum.txt"
        )
        right_clamp = right_clamp or os.path.join(
            right_dir, "Clamp_Data", "clamp_data_tum.txt"
        )

    if not left_traj or not right_traj:
        raise ValueError("请传入 --session，或同时传入 --left_traj 和 --right_traj")

    return left_traj, right_traj, left_clamp, right_clamp


def load_trajectory(txt_path):
    """
    加载 merged_trajectory.txt。
    返回: timestamps (N,), poses (N, 7) = [x_m, y_m, z_m, qx, qy, qz, qw]
    """
    if not os.path.isfile(txt_path):
        raise FileNotFoundError(f"轨迹文件不存在: {txt_path}")
    data = np.loadtxt(txt_path)
    data = np.atleast_2d(data)
    if data.shape[1] < 8:
        raise ValueError(f"轨迹文件至少需要 8 列: {txt_path}")
    data = data[:, :8]
    order = np.argsort(data[:, 0])
    data = data[order]
    return data[:, 0], data[:, 1:]


def load_clamp(clamp_path):
    """
    加载 clamp_data_tum.txt。
    返回: timestamps (M,), values (M,)
    """
    if not clamp_path or not os.path.isfile(clamp_path):
        return None, None
    data = np.loadtxt(clamp_path)
    data = np.atleast_2d(data)
    if data.shape[1] < 2:
        raise ValueError(f"夹爪文件至少需要 2 列: {clamp_path}")
    data = data[:, :2]
    order = np.argsort(data[:, 0])
    data = data[order]
    return data[:, 0], data[:, 1]


def interpolate_clamp(query_ts, clamp_ts, clamp_vals):
    """将夹爪时间序列插值到指定时间戳上。"""
    return np.interp(query_ts, clamp_ts, clamp_vals)


def nearest_indices(source_ts, query_ts):
    """返回 source_ts 中最接近每个 query_ts 的下标。"""
    source_ts = np.asarray(source_ts, dtype=float)
    query_ts = np.asarray(query_ts, dtype=float)
    idx = np.searchsorted(source_ts, query_ts, side="left")
    idx = np.clip(idx, 0, len(source_ts) - 1)
    prev_idx = np.clip(idx - 1, 0, len(source_ts) - 1)
    use_prev = np.abs(source_ts[prev_idx] - query_ts) <= np.abs(source_ts[idx] - query_ts)
    return np.where(use_prev, prev_idx, idx)


def build_T_base(base_x, base_y, base_z, base_roll_deg, base_pitch_deg, base_yaw_deg):
    """
    构建基座变换矩阵 T_base，与 CONVERSION 脚本逻辑一致。
    xyz 单位米，rpy 单位度。
    """
    rot = Rotation.from_euler(
        "xyz",
        [base_roll_deg, base_pitch_deg, base_yaw_deg],
        degrees=True,
    ).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = [base_x, base_y, base_z]
    return T


def transform_to_base_quat(x, y, z, qx, qy, qz, qw, T_base):
    """
    将局部传感器坐标系位姿变换到机器人基座坐标系。
    与 CONVERSION_data_process_tcp_step1.py 的 transform_to_base_quat 一致：
      位置: p_base = base_origin + p_local
      旋转: R_base = R_local @ R_base_frame
    """
    R_local = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    R_base_frame = T_base[:3, :3]
    base_origin = T_base[:3, 3]

    R_base = R_local @ R_base_frame
    x_base, y_base, z_base = base_origin + np.array([x, y, z])
    roll, pitch, yaw = Rotation.from_matrix(R_base).as_euler("xyz", degrees=False)
    return x_base, y_base, z_base, roll, pitch, yaw


def pose7_to_xarm(pose7, T_base):
    """
    pose7: [x_m, y_m, z_m, qx, qy, qz, qw]
    返回 xArm 笛卡尔指令:
    [x_mm, y_mm, z_mm, roll_deg, pitch_deg, yaw_deg]
    """
    x, y, z, qx, qy, qz, qw = pose7
    x_b, y_b, z_b, roll_r, pitch_r, yaw_r = transform_to_base_quat(
        x, y, z, qx, qy, qz, qw, T_base
    )
    return [
        x_b * 1000.0,
        y_b * 1000.0,
        z_b * 1000.0,
        np.degrees(roll_r),
        np.degrees(pitch_r),
        np.degrees(yaw_r),
    ]


def clamp_to_robotiq(clamp_val, open_val, closed_val):
    """
    将传感器夹爪值映射到 Robotiq 0~255（0=开，255=闭）。
    open_val  : 传感器读数对应完全打开
    closed_val: 传感器读数对应完全闭合
    """
    ratio = (clamp_val - open_val) / (closed_val - open_val + 1e-9)
    ratio = float(np.clip(ratio, 0.0, 1.0))
    return int(ratio * 255)


def setup_xarm(ip):
    arm = XArmAPI(ip)
    time.sleep(0.5)
    arm.motion_enable(enable=True)
    arm.set_mode(0)
    arm.set_state(0)
    return arm


def main():
    parser = argparse.ArgumentParser(
        description="双臂轨迹复现（xArm + raw TXT）"
    )
    parser.add_argument("--robot0_ip", type=str, default="192.168.1.217",
                        help="左臂 / robot_0 的 xArm IP")
    parser.add_argument("--robot1_ip", type=str, default="192.168.1.240",
                        help="右臂 / robot_1 的 xArm IP")
    parser.add_argument("--session", type=str, default=None,
                        help="双臂原始 session 目录，包含 left_hand_* 和 right_hand_*")
    parser.add_argument("--left_traj", type=str, default=None,
                        help="左臂 merged_trajectory.txt 路径")
    parser.add_argument("--right_traj", type=str, default=None,
                        help="右臂 merged_trajectory.txt 路径")
    parser.add_argument("--left_clamp", type=str, default=None,
                        help="左臂 clamp_data_tum.txt 路径")
    parser.add_argument("--right_clamp", type=str, default=None,
                        help="右臂 clamp_data_tum.txt 路径")

    parser.add_argument("--left_base_pose", type=float, nargs=6,
                        default=[0.250, -0.200, 0.145, 180.0, -90.0, 0.0],
                        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
                        help="左臂 Home/基座位姿，xyz 米，rpy 度")
    parser.add_argument("--right_base_pose", type=float, nargs=6,
                        default=[0.250, 0.200, 0.145, 180.0, -90.0, 0.0],
                        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
                        help="右臂 Home/基座位姿，xyz 米，rpy 度")

    parser.add_argument("--gripper_open_val", type=float, default=86.0,
                        help="传感器值对应夹爪完全打开")
    parser.add_argument("--gripper_closed_val", type=float, default=0.0,
                        help="传感器值对应夹爪完全闭合")
    parser.add_argument("--dt", type=float, default=0.001,
                        help="调度落后时的最小间隔秒数")
    parser.add_argument("--step_interval", type=int, default=1,
                        help="每隔多少帧执行一次")
    parser.add_argument("--speed_rate", type=float, default=2.0,
                        help="回放倍速，1.0 为原速，>1 更快")
    parser.add_argument("--log_interval", type=int, default=20,
                        help="每隔多少步打印一次日志")
    parser.add_argument("--gripper_interval", type=int, default=10,
                        help="每隔多少步至少发送一次夹爪命令")
    parser.add_argument("--gripper_deadband", type=int, default=2,
                        help="夹爪命令死区")
    parser.add_argument("--no_gripper", action="store_true",
                        help="不发送夹爪指令")
    parser.add_argument("--dry_run", action="store_true",
                        help="只打印位姿，不连接机器人")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="最大复现步数，默认全部")
    args = parser.parse_args()

    left_traj, right_traj, left_clamp, right_clamp = resolve_dual_paths(args)

    lx, ly, lz, lr, lp, lyaw = args.left_base_pose
    rx, ry, rz, rr, rp, ryaw = args.right_base_pose
    left_home_pose = [lx * 1000, ly * 1000, lz * 1000, lr, lp, lyaw]
    right_home_pose = [rx * 1000, ry * 1000, rz * 1000, rr, rp, ryaw]
    T_left = build_T_base(lx, ly, lz, lr, lp, lyaw)
    T_right = build_T_base(rx, ry, rz, rr, rp, ryaw)

    print(f"左臂 Home/基座: {left_home_pose}")
    print(f"右臂 Home/基座: {right_home_pose}")

    print(f"加载左臂轨迹: {left_traj}")
    left_ts, left_poses = load_trajectory(left_traj)
    print(f"  左臂 {len(left_ts)} 帧，时间范围 [{left_ts[0]:.3f}, {left_ts[-1]:.3f}]")

    print(f"加载右臂轨迹: {right_traj}")
    right_ts, right_poses = load_trajectory(right_traj)
    print(f"  右臂 {len(right_ts)} 帧，时间范围 [{right_ts[0]:.3f}, {right_ts[-1]:.3f}]")

    use_left_gripper = not args.no_gripper
    use_right_gripper = not args.no_gripper
    left_clamp_interp = None
    right_clamp_interp = None

    if use_left_gripper:
        left_clamp_ts, left_clamp_vals = load_clamp(left_clamp)
        if left_clamp_ts is None:
            print("未找到左臂夹爪文件，跳过左臂夹爪控制。")
            use_left_gripper = False
        else:
            print(
                f"加载左臂夹爪: {left_clamp}，共 {len(left_clamp_ts)} 帧，"
                f"值域 [{left_clamp_vals.min():.2f}, {left_clamp_vals.max():.2f}]"
            )

    if use_right_gripper:
        right_clamp_ts, right_clamp_vals = load_clamp(right_clamp)
        if right_clamp_ts is None:
            print("未找到右臂夹爪文件，跳过右臂夹爪控制。")
            use_right_gripper = False
        else:
            print(
                f"加载右臂夹爪: {right_clamp}，共 {len(right_clamp_ts)} 帧，"
                f"值域 [{right_clamp_vals.min():.2f}, {right_clamp_vals.max():.2f}]"
            )

    n_total = len(left_ts)
    if args.max_steps is not None:
        n_total = min(n_total, args.max_steps)
    frame_indices = np.arange(0, n_total, max(args.step_interval, 1), dtype=int)
    master_ts = left_ts[frame_indices]
    right_indices = nearest_indices(right_ts, master_ts)
    n_steps = len(frame_indices)
    print(f"实际执行步数: {n_steps}（以左臂时间戳为 master，间隔 {args.step_interval}）")

    if use_left_gripper:
        left_clamp_interp = interpolate_clamp(master_ts, left_clamp_ts, left_clamp_vals)
    if use_right_gripper:
        right_clamp_interp = interpolate_clamp(master_ts, right_clamp_ts, right_clamp_vals)

    left_cmd_poses = []
    right_cmd_poses = []
    left_grips = []
    right_grips = []
    for i, left_idx in enumerate(frame_indices):
        right_idx = right_indices[i]
        left_cmd_poses.append(pose7_to_xarm(left_poses[left_idx], T_left))
        right_cmd_poses.append(pose7_to_xarm(right_poses[right_idx], T_right))
        if use_left_gripper:
            left_grips.append(
                clamp_to_robotiq(
                    left_clamp_interp[i],
                    args.gripper_open_val,
                    args.gripper_closed_val,
                )
            )
        else:
            left_grips.append(None)
        if use_right_gripper:
            right_grips.append(
                clamp_to_robotiq(
                    right_clamp_interp[i],
                    args.gripper_open_val,
                    args.gripper_closed_val,
                )
            )
        else:
            right_grips.append(None)

    if args.dry_run:
        print("\n[dry_run] 打印前 10 步：")
        for i in range(min(10, n_steps)):
            li = frame_indices[i]
            ri = right_indices[i]
            pl = left_cmd_poses[i]
            pr = right_cmd_poses[i]
            print(
                f"  Step {i:4d} L_frame={li:5d} R_frame={ri:5d} ts={master_ts[i]:.3f} "
                f"L_pos=[{pl[0]:7.2f},{pl[1]:7.2f},{pl[2]:7.2f}] "
                f"L_rpy=[{pl[3]:7.2f},{pl[4]:7.2f},{pl[5]:7.2f}] L_grip={left_grips[i]} | "
                f"R_pos=[{pr[0]:7.2f},{pr[1]:7.2f},{pr[2]:7.2f}] "
                f"R_rpy=[{pr[3]:7.2f},{pr[4]:7.2f},{pr[5]:7.2f}] R_grip={right_grips[i]}"
            )
        print("... (dry_run 完成)")
        return

    print(f"\n连接左臂: {args.robot0_ip}")
    arm_left = setup_xarm(args.robot0_ip)
    print(f"连接右臂: {args.robot1_ip}")
    arm_right = setup_xarm(args.robot1_ip)

    try:
        print(f"左臂回 Home: {left_home_pose}")
        arm_left.set_position(*left_home_pose, wait=False)
        print(f"右臂回 Home: {right_home_pose}")
        arm_right.set_position(*right_home_pose, wait=False)
        if use_left_gripper:
            arm_left.robotiq_set_position(0, wait=False)
        if use_right_gripper:
            arm_right.robotiq_set_position(0, wait=False)
        time.sleep(1.0)

        arm_left.set_mode(1)
        arm_right.set_mode(1)
        arm_left.set_state(0)
        arm_right.set_state(0)
        time.sleep(0.1)

        print("开始复现双臂轨迹...")
        replay_ts = (master_ts - master_ts[0]) / max(args.speed_rate, 1e-6)
        start_time = time.time()
        last_left_gripper = None
        last_right_gripper = None

        for i in range(n_steps):
            target_t = replay_ts[i]
            now_t = time.time() - start_time
            wait_t = target_t - now_t
            if wait_t > 0:
                time.sleep(wait_t)
            elif args.dt > 0:
                time.sleep(args.dt)

            pl = left_cmd_poses[i]
            pr = right_cmd_poses[i]
            gl = left_grips[i]
            gr = right_grips[i]
            if i % max(args.log_interval, 1) == 0 or i == n_steps - 1:
                print(
                    f"  [{i+1:4d}/{n_steps}] "
                    f"L=[{pl[0]:7.2f},{pl[1]:7.2f},{pl[2]:7.2f},"
                    f"{pl[3]:7.2f},{pl[4]:7.2f},{pl[5]:7.2f}] grip={gl} | "
                    f"R=[{pr[0]:7.2f},{pr[1]:7.2f},{pr[2]:7.2f},"
                    f"{pr[3]:7.2f},{pr[4]:7.2f},{pr[5]:7.2f}] grip={gr}"
                )

            arm_left.set_servo_cartesian(pl, is_radian=False)
            arm_right.set_servo_cartesian(pr, is_radian=False)

            if use_left_gripper and gl is not None:
                need_send = (
                    last_left_gripper is None
                    or abs(gl - last_left_gripper) >= args.gripper_deadband
                    or i % max(args.gripper_interval, 1) == 0
                )
                if need_send:
                    arm_left.robotiq_set_position(gl, wait=False)
                    last_left_gripper = gl

            if use_right_gripper and gr is not None:
                need_send = (
                    last_right_gripper is None
                    or abs(gr - last_right_gripper) >= args.gripper_deadband
                    or i % max(args.gripper_interval, 1) == 0
                )
                if need_send:
                    arm_right.robotiq_set_position(gr, wait=False)
                    last_right_gripper = gr

        print("双臂轨迹复现完成。")

    finally:
        arm_left.set_mode(0)
        arm_right.set_mode(0)
        arm_left.set_state(0)
        arm_right.set_state(0)
        print(f"左臂回 Home: {left_home_pose}")
        arm_left.set_position(*left_home_pose, wait=False)
        print(f"右臂回 Home: {right_home_pose}")
        arm_right.set_position(*right_home_pose, wait=False)
        if use_left_gripper:
            arm_left.robotiq_set_position(0, wait=False)
        if use_right_gripper:
            arm_right.robotiq_set_position(0, wait=False)
        time.sleep(1.0)


if __name__ == "__main__":
    main()
