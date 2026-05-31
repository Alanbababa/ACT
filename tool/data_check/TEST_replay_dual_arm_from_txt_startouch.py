#!/usr/bin/env python3
"""
双臂轨迹复现（TXT 数据源，Startouch 版本）
======================================

本脚本用于从原始采集数据的 TXT 文件读取双臂末端位姿与夹爪数据，
按原始时间轴回放到两台 Startouch 机械臂。

控制接口：
- 位姿：SingleArm.set_end_effector_pose_euler_raw
- 夹爪：SingleArm.setGripperPosition_raw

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
import importlib
import os
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STARTOUCH_INTERFACE_DIR = "/Users/alanliu/openpi_depth/startouch_sdk/interface_py"


def import_single_arm(sdk_path=None):
    candidates = [
        sdk_path,
        os.environ.get("STARTOUCH_SDK_PATH"),
        os.path.join(SCRIPT_DIR, "startouch-v1", "interface_py"),
        DEFAULT_STARTOUCH_INTERFACE_DIR,
    ]
    for path in candidates:
        if path and os.path.isdir(path) and path not in sys.path:
            sys.path.append(path)
    try:
        module = importlib.import_module("startouchclass")
    except ImportError as exc:
        raise ImportError(
            "无法导入 startouchclass。请设置环境变量 STARTOUCH_SDK_PATH，"
            "或通过 --startouch_sdk_path 指向 startouch_sdk/interface_py。"
        ) from exc
    return module.SingleArm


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
    p_base = base_origin + np.array([x, y, z], dtype=float)
    q_base_xyzw = Rotation.from_matrix(R_base).as_quat()
    return p_base, q_base_xyzw


def pose7_to_startouch(pose7, T_base):
    """
    pose7: [x_m, y_m, z_m, qx, qy, qz, qw]
    返回 Startouch _raw 接口所需的 (pos_xyz_m, euler_rpy_rad)。
    """
    x, y, z, qx, qy, qz, qw = pose7
    p_base, q_base_xyzw = transform_to_base_quat(x, y, z, qx, qy, qz, qw, T_base)
    euler_rpy = Rotation.from_quat(q_base_xyzw).as_euler("xyz", degrees=False)
    return p_base.tolist(), euler_rpy.tolist()


def clamp_to_startouch(clamp_val):
    """
    将传感器夹爪值映射到 Startouch 夹爪透传值 [0, 1]。
    约定：0=闭合，1=打开。
    """
    return float(np.clip(clamp_val, 0.0, 1.0))


def main():
    parser = argparse.ArgumentParser(
        description="双臂轨迹复现（Startouch + raw TXT）"
    )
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
    parser.add_argument("--left_can_interface", type=str, default="can0",
                        help="左臂 Startouch CAN 接口")
    parser.add_argument("--right_can_interface", type=str, default="can1",
                        help="右臂 Startouch CAN 接口")
    parser.add_argument("--enable_fd", action="store_true",
                        help="启用 CAN FD")
    parser.add_argument("--startouch_sdk_path", type=str, default=None,
                        help="startouch_sdk/interface_py 路径")

    parser.add_argument("--left_base_pose", type=float, nargs=6,
                        default=[0.3, -0.2, 0.16, 0.0, 0.0, 0.0],
                        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
                        help="左臂 Home/基座位姿，xyz 米，rpy 度")
    parser.add_argument("--right_base_pose", type=float, nargs=6,
                        default=[0.3, 0.2, 0.16, 0.0, 0.0, 0.0],
                        metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
                        help="右臂 Home/基座位姿，xyz 米，rpy 度")

    parser.add_argument("--dt", type=float, default=0.0,
                        help="调度落后时的最小间隔秒数")
    parser.add_argument("--step_interval", type=int, default=2,
                        help="每隔多少帧执行一次")
    parser.add_argument("--speed_rate", type=float, default=2.0,
                        help="回放倍速，1.0 为原速，>1 更快")
    parser.add_argument("--log_interval", type=int, default=20,
                        help="每隔多少步打印一次日志")
    parser.add_argument("--gripper_interval", type=int, default=10,
                        help="每隔多少步至少发送一次夹爪命令")
    parser.add_argument("--gripper_deadband", type=float, default=0.02,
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
    left_home_pos = [lx, ly, lz]
    right_home_pos = [rx, ry, rz]
    left_home_euler = np.radians([lr, lp, lyaw]).tolist()
    right_home_euler = np.radians([rr, rp, ryaw]).tolist()
    T_left = build_T_base(lx, ly, lz, lr, lp, lyaw)
    T_right = build_T_base(rx, ry, rz, rr, rp, ryaw)

    print(f"左臂 base_pose: pos={left_home_pos}, rpy_deg={[lr, lp, lyaw]}")
    print(f"右臂 base_pose: pos={right_home_pos}, rpy_deg={[rr, rp, ryaw]}")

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
        left_cmd_poses.append(pose7_to_startouch(left_poses[left_idx], T_left))
        right_cmd_poses.append(pose7_to_startouch(right_poses[right_idx], T_right))
        left_grips.append(clamp_to_startouch(left_clamp_interp[i]) if use_left_gripper else None)
        right_grips.append(clamp_to_startouch(right_clamp_interp[i]) if use_right_gripper else None)

    if args.dry_run:
        print("\n[dry_run] 打印前 10 步：")
        for i in range(min(10, n_steps)):
            li = frame_indices[i]
            ri = right_indices[i]
            l_pos, l_euler = left_cmd_poses[i]
            r_pos, r_euler = right_cmd_poses[i]
            print(
                f"  Step {i:4d} L_frame={li:5d} R_frame={ri:5d} ts={master_ts[i]:.3f} "
                f"L_pos=[{l_pos[0]:.4f},{l_pos[1]:.4f},{l_pos[2]:.4f}] "
                f"L_rpy=[{l_euler[0]:.5f},{l_euler[1]:.5f},{l_euler[2]:.5f}] "
                f"L_grip={left_grips[i]} | "
                f"R_pos=[{r_pos[0]:.4f},{r_pos[1]:.4f},{r_pos[2]:.4f}] "
                f"R_rpy=[{r_euler[0]:.5f},{r_euler[1]:.5f},{r_euler[2]:.5f}] "
                f"R_grip={right_grips[i]}"
            )
        print("... (dry_run 完成)")
        return

    SingleArm = import_single_arm(args.startouch_sdk_path)
    print(
        f"\n连接 Startouch 双臂: "
        f"left={args.left_can_interface}, right={args.right_can_interface}, "
        f"enable_fd={args.enable_fd}"
    )
    left_arm = None
    right_arm = None
    try:
        left_arm = SingleArm(
            can_interface_=args.left_can_interface,
            enable_fd_=args.enable_fd,
            gripper=use_left_gripper,
        )
        right_arm = SingleArm(
            can_interface_=args.right_can_interface,
            enable_fd_=args.enable_fd,
            gripper=use_right_gripper,
        )
        time.sleep(0.2)

        print(f"左臂回初始位姿: pos={left_home_pos}, rpy_rad={[round(v, 6) for v in left_home_euler]}")
        left_arm.set_end_effector_pose_euler(pos=left_home_pos, euler=left_home_euler, tf=1.0)
        print(f"右臂回初始位姿: pos={right_home_pos}, rpy_rad={[round(v, 6) for v in right_home_euler]}")
        right_arm.set_end_effector_pose_euler(pos=right_home_pos, euler=right_home_euler, tf=1.0)
        if use_left_gripper:
            left_arm.setGripperPosition_raw(1.0)
        if use_right_gripper:
            right_arm.setGripperPosition_raw(1.0)
        time.sleep(3.2)

        print("开始复现双臂轨迹（_raw 透传模式）...")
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

            l_pos, l_euler = left_cmd_poses[i]
            r_pos, r_euler = right_cmd_poses[i]
            gl = left_grips[i]
            gr = right_grips[i]
            if i % max(args.log_interval, 1) == 0 or i == n_steps - 1:
                print(
                    f"  [{i+1:4d}/{n_steps}] "
                    f"L_pos=[{l_pos[0]:.4f},{l_pos[1]:.4f},{l_pos[2]:.4f}] "
                    f"L_rpy=[{l_euler[0]:.5f},{l_euler[1]:.5f},{l_euler[2]:.5f}] "
                    f"L_grip={gl} | "
                    f"R_pos=[{r_pos[0]:.4f},{r_pos[1]:.4f},{r_pos[2]:.4f}] "
                    f"R_rpy=[{r_euler[0]:.5f},{r_euler[1]:.5f},{r_euler[2]:.5f}] "
                    f"R_grip={gr}"
                )

            left_arm.set_end_effector_pose_euler_raw(pos=l_pos, euler=l_euler)
            right_arm.set_end_effector_pose_euler_raw(pos=r_pos, euler=r_euler)

            if use_left_gripper and gl is not None:
                need_send = (
                    last_left_gripper is None
                    or abs(gl - last_left_gripper) >= args.gripper_deadband
                    or i % max(args.gripper_interval, 1) == 0
                )
                if need_send:
                    left_arm.setGripperPosition_raw(gl)
                    last_left_gripper = gl

            if use_right_gripper and gr is not None:
                need_send = (
                    last_right_gripper is None
                    or abs(gr - last_right_gripper) >= args.gripper_deadband
                    or i % max(args.gripper_interval, 1) == 0
                )
                if need_send:
                    right_arm.setGripperPosition_raw(gr)
                    last_right_gripper = gr

        print("双臂轨迹复现完成。")

    finally:
        if left_arm is not None:
            try:
                print("左臂返回初始位姿...")
                left_arm.set_end_effector_pose_euler(
                    pos=left_home_pos,
                    euler=left_home_euler,
                    tf=1.0,
                )
            finally:
                left_arm.cleanup()
        if right_arm is not None:
            try:
                print("右臂返回初始位姿...")
                right_arm.set_end_effector_pose_euler(
                    pos=right_home_pos,
                    euler=right_home_euler,
                    tf=1.0,
                )
            finally:
                right_arm.cleanup()


if __name__ == "__main__":
    main()
