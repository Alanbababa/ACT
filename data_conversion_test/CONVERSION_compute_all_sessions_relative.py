#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量计算所有session的右手相对于左手的相对变换
基于 single_session_data_collector_buffered.py 中的逻辑
"""

import json
import os
import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm
from collections import defaultdict

# 从 single_session_data_collector_buffered.py 复制的辅助函数
def quaternion_to_matrix(q):
    """四元数转旋转矩阵 q: [qx, qy, qz, qw]"""
    return Rotation.from_quat(q).as_matrix()

def matrix_to_transform(R_mat, t):
    """构造4x4变换矩阵"""
    T = np.eye(4)
    T[:3, :3] = R_mat
    T[:3, 3] = t
    return T

def compute_relative_transform_matrices(pos_left, quat_left, pos_right, quat_right):
    """
    计算左设备到右设备的相对变换
    T_left_to_right = inv(T_left) @ T_right
    
    返回: T_rel (4, 4) 相对变换矩阵
    """
    R_left = quaternion_to_matrix(quat_left)
    R_right = quaternion_to_matrix(quat_right)
    T_left = matrix_to_transform(R_left, pos_left)
    T_right = matrix_to_transform(R_right, pos_right)
    T_rel = np.linalg.inv(T_left) @ T_right
    return T_rel

def load_merged_trajectory(merged_path):
    """加载merged_trajectory.txt (TUM格式)"""
    data = []
    if not os.path.exists(merged_path):
        return None
    
    with open(merged_path, 'r') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split()
            if len(parts) >= 8:
                timestamp = float(parts[0])
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                qx, qy, qz, qw = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
                data.append([timestamp, x, y, z, qx, qy, qz, qw])
    
    if len(data) == 0:
        return None
    
    data = np.array(data)
    return data[:, 0], data[:, 1:4], data[:, 4:8]

def align_timestamps(ts_left, ts_right, threshold=0.01):
    """对齐左右设备时间戳"""
    indices_left = []
    indices_right = []
    j = 0
    for i, t_left in enumerate(ts_left):
        while j < len(ts_right) - 1 and abs(ts_right[j + 1] - t_left) < abs(ts_right[j] - t_left):
            j += 1
        if abs(ts_right[j] - t_left) <= threshold:
            indices_left.append(i)
            indices_right.append(j)
    return np.array(indices_left), np.array(indices_right)

def find_device_dirs(session_path):
    """在session目录下查找左右手设备目录"""
    left_dir = None
    right_dir = None
    
    if not os.path.exists(session_path):
        return None, None
    
    # 查找包含 left 或 right 的设备目录
    for item in os.listdir(session_path):
        item_path = os.path.join(session_path, item)
        if os.path.isdir(item_path):
            item_lower = item.lower()
            if 'left' in item_lower or 'device_0' in item_lower:
                left_dir = item_path
            elif 'right' in item_lower or 'device_1' in item_lower:
                right_dir = item_path
    
    # 如果没找到，尝试按字母顺序（第一个是left，第二个是right）
    if left_dir is None or right_dir is None:
        device_dirs = [os.path.join(session_path, d) 
                      for d in os.listdir(session_path) 
                      if os.path.isdir(os.path.join(session_path, d)) and 'device' in d.lower()]
        device_dirs.sort()
        if len(device_dirs) >= 2:
            left_dir = device_dirs[0]
            right_dir = device_dirs[1]
    
    return left_dir, right_dir

def compute_session_relative_transform(session_path, fixed_offset):
    """
    计算单个session的右手相对于左手的相对变换
    
    参数:
        session_path: session目录路径
        fixed_offset: 固定偏移 [x, y, z]（左手相对右手的偏移，单位：米）
    
    返回:
        success: bool, 是否成功
        stats: dict, 统计信息
    """
    # 查找左右手设备目录
    left_dir, right_dir = find_device_dirs(session_path)
    
    if left_dir is None or right_dir is None:
        return False, {"error": "无法找到左右手设备目录"}
    
    # 查找merged数据文件
    left_merged_path = os.path.join(left_dir, "Merged_Trajectory", "merged_trajectory.txt")
    right_merged_path = os.path.join(right_dir, "Merged_Trajectory", "merged_trajectory.txt")
    
    # 如果merged不存在，尝试使用slam_processed
    if not os.path.exists(left_merged_path):
        left_merged_path = os.path.join(left_dir, "SLAM_Poses", "slam_processed.txt")
    if not os.path.exists(right_merged_path):
        right_merged_path = os.path.join(right_dir, "SLAM_Poses", "slam_processed.txt")
    
    if not os.path.exists(left_merged_path) or not os.path.exists(right_merged_path):
        return False, {"error": f"merged数据不完整: left={os.path.exists(left_merged_path)}, right={os.path.exists(right_merged_path)}"}
    
    # 加载数据
    ts_left, pos_left_slam, quat_left = load_merged_trajectory(left_merged_path)
    ts_right, pos_right_slam, quat_right = load_merged_trajectory(right_merged_path)
    
    if ts_left is None or ts_right is None:
        return False, {"error": "数据加载失败"}
    
    # 应用固定偏移：右手在左手左侧50cm，所以左手相对右手的偏移是 [0.5, 0, 0]
    # 左手在世界坐标系中的位置 = 左手SLAM位置 + 固定偏移
    fixed_offset = np.array(fixed_offset)
    pos_left_world = pos_left_slam + fixed_offset
    pos_right_world = pos_right_slam  # 右手位置直接使用SLAM（假设右手起始点为原点）
    
    # 对齐时间戳
    idx_left, idx_right = align_timestamps(ts_left, ts_right)
    
    if len(idx_left) == 0:
        return False, {"error": "没有匹配的时间戳"}
    
    # 计算相对变换（左手相对于右手、右手相对于左手）
    n_frames = len(idx_left)
    # 左手到右手
    translations_l2r = np.zeros((n_frames, 3))  # 左手到右手的平移
    quaternions_l2r = np.zeros((n_frames, 4))   # 左手到右手的旋转（四元数）
    # 右手到左手
    translations_r2l = np.zeros((n_frames, 3))  # 右手到左手的平移
    quaternions_r2l = np.zeros((n_frames, 4))   # 右手到左手的旋转（四元数）
    rotation_matrices_r2l = []                  # 右手到左手的旋转矩阵（可选，用于调试或后处理）
    
    for i in range(n_frames):
        # 计算左手到右手的变换 T_left_to_right
        T_l2r = compute_relative_transform_matrices(
            pos_left_world[idx_left[i]], quat_left[idx_left[i]],
            pos_right_world[idx_right[i]], quat_right[idx_right[i]]
        )
        translations_l2r[i] = T_l2r[:3, 3]
        R_l2r = T_l2r[:3, :3]
        rot_l2r = Rotation.from_matrix(R_l2r)
        quaternions_l2r[i] = rot_l2r.as_quat()
        
        # 右手到左手是逆变换 T_right_to_left = inv(T_left_to_right)
        T_r2l = np.linalg.inv(T_l2r)
        translations_r2l[i] = T_r2l[:3, 3]
        R_r2l = T_r2l[:3, :3]
        rot_r2l = Rotation.from_matrix(R_r2l)
        quaternions_r2l[i] = rot_r2l.as_quat()
        rotation_matrices_r2l.append(R_r2l)
    
    # 1) 保存 TXT：路径与 Vive 计算的相对位姿命名保持一致
    #    直接保存在 session 根目录下：
    #    - relative_transforms_left_to_right.txt
    #    - relative_transforms_right_to_left.txt
    txt_path_l2r = os.path.join(session_path, "relative_transforms_left_to_right.txt")
    txt_path_r2l = os.path.join(session_path, "relative_transforms_right_to_left.txt")
    
    # 左设备到右设备（T_left_to_right）
    with open(txt_path_l2r, 'w') as f:
        f.write("# 双臂相对变换数据 (基于 merged 轨迹 + 固定偏移)\n")
        f.write("# 左设备到右设备的相对变换 (T_left_to_right)\n")
        f.write(f"# 数据点数: {n_frames}\n")
        f.write(f"# 固定偏移（左手相对右手）: {fixed_offset.tolist()}\n")
        f.write("# 格式: timestamp tx ty tz qx qy qz qw\n")
        for i in range(n_frames):
            f.write(f"{ts_left[idx_left[i]]:.9f} ")
            f.write(f"{translations_l2r[i, 0]:.6f} {translations_l2r[i, 1]:.6f} {translations_l2r[i, 2]:.6f} ")
            f.write(f"{quaternions_l2r[i, 0]:.6f} {quaternions_l2r[i, 1]:.6f} {quaternions_l2r[i, 2]:.6f} {quaternions_l2r[i, 3]:.6f}\n")
    
    # 右设备到左设备（T_right_to_left）
    with open(txt_path_r2l, 'w') as f:
        f.write("# 双臂相对变换数据 (基于 merged 轨迹 + 固定偏移)\n")
        f.write("# 右设备到左设备的相对变换 (T_right_to_left)\n")
        f.write(f"# 数据点数: {n_frames}\n")
        f.write(f"# 固定偏移（左手相对右手）: {fixed_offset.tolist()}\n")
        f.write("# 格式: timestamp tx ty tz qx qy qz qw\n")
        for i in range(n_frames):
            f.write(f"{ts_left[idx_left[i]]:.9f} ")
            f.write(f"{translations_r2l[i, 0]:.6f} {translations_r2l[i, 1]:.6f} {translations_r2l[i, 2]:.6f} ")
            f.write(f"{quaternions_r2l[i, 0]:.6f} {quaternions_r2l[i, 1]:.6f} {quaternions_r2l[i, 2]:.6f} {quaternions_r2l[i, 3]:.6f}\n")
    
    # 统计信息
    stats = {
        "n_frames": n_frames,
        "translation_range": {
            "x": [float(translations_r2l[:, 0].min()), float(translations_r2l[:, 0].max())],
            "y": [float(translations_r2l[:, 1].min()), float(translations_r2l[:, 1].max())],
            "z": [float(translations_r2l[:, 2].min()), float(translations_r2l[:, 2].max())]
        },
        "translation_mean": {
            "x": float(translations_r2l[:, 0].mean()),
            "y": float(translations_r2l[:, 1].mean()),
            "z": float(translations_r2l[:, 2].mean())
        },
        "translation_std": {
            "x": float(translations_r2l[:, 0].std()),
            "y": float(translations_r2l[:, 1].std()),
            "z": float(translations_r2l[:, 2].std())
        },
        "output_files": {
            "txt_left_to_right": txt_path_l2r,
            "txt_right_to_left": txt_path_r2l
        }
    }
    
    return True, stats

def discover_sessions_under_data(root_dir: str):
    """在 data 根目录下递归查找所有 session 目录"""
    sessions = []
    if not os.path.exists(root_dir):
        return sessions
    for dirpath, dirnames, _ in os.walk(root_dir):
        base = os.path.basename(dirpath)
        if base.startswith("session"):
            # 认为这是一个有效 session
            sessions.append({
                "session_name": base,
                "session_path": dirpath,
            })
    return sessions


def main():
    """主函数：处理所有session"""
    import argparse
    
    parser = argparse.ArgumentParser(description='批量计算所有session的右手相对于左手的相对变换')
    parser.add_argument('--json_file', type=str, default=None,
                       help='可选：包含session列表的JSON文件路径（例如 data/passed_sessions_both_hands.json）')
    parser.add_argument('--data_root', type=str, default='data',
                       help='当未提供 json_file 时，从该根目录下自动发现所有 session（默认 data）')
    parser.add_argument('--task_id', type=str, default=None,
                       help='仅在使用 json_file 时生效：按 task_id 过滤 (e.g., 20251231O001)')
    args = parser.parse_args()
    
    # 优先使用 JSON 文件；否则自动从 data_root 扫描所有 session
    sessions = []
    original_count = 0
    using_json = args.json_file is not None

    if using_json:
        json_path = args.json_file
        if not os.path.exists(json_path):
            print(f"[ERROR] 找不到 JSON 文件 {json_path}")
            return
        with open(json_path, 'r') as f:
            data = json.load(f)
        sessions = data.get('passed_sessions', [])
        original_count = len(sessions)
        # 如果指定了task_id，过滤sessions
        if args.task_id:
            sessions = [s for s in sessions if s.get('task_id') == args.task_id]
            print(f"找到 {len(sessions)} 个session (task_id={args.task_id})，从 {original_count} 个session中筛选")
            if len(sessions) == 0:
                print(f"[WARNING] 没有找到 task_id={args.task_id} 的session")
                return
        else:
            print(f"找到 {len(sessions)} 个session（使用 JSON 文件，处理所有session）")
    else:
        # 自动从 data_root 查找所有 session
        sessions = discover_sessions_under_data(args.data_root)
        original_count = len(sessions)
        print(f"在 {args.data_root} 下自动发现 {len(sessions)} 个 session（不使用 JSON 列表）")
        if len(sessions) == 0:
            print(f"[WARNING] 在 {args.data_root} 下没有找到任何 session 目录（形如 session_xxx）")
            return
    
    # 固定偏移计算说明：
    # 坐标系：x轴朝前，y轴朝左，z轴朝上（右手坐标系）
    # 用户描述："左手在右手左侧50cm处"
    # 
    # 在右手坐标系中，y轴朝左，所以：
    # - "左侧"是y轴正方向（因为y轴本身就是朝左的）
    # - 如果左手在右手左侧50cm，那么：左手位置 = 右手位置 + [0, 0.5, 0]
    # 
    # 代码中 fixed_relative_pos 是"左手相对右手的偏移"
    # 所以固定偏移应该是 [0, 0.5, 0]
    # 
    # 验证：
    # - pos_left_world = pos_left_slam + [0, 0.5, 0]
    # - 如果右手SLAM在原点，左手世界位置就是 [0, 0.5, 0]
    # - 这意味着左手在右手左侧（y轴正方向）0.5m ✓
    fixed_offset = [0, 0.5, 0]  # 左手相对右手的偏移（y轴正方向，单位：米）
    
    # 处理每个session（结果保存在各自的session目录下）
    results = []
    success_count = 0
    fail_count = 0
    
    for session_info in tqdm(sessions, desc="处理sessions"):
        session_path = session_info.get('session_path')
        session_name = session_info.get('session_name', 'unknown')
        
        if not session_path or not os.path.exists(session_path):
            results.append({
                "session_name": session_name,
                "session_path": session_path,
                "success": False,
                "error": "路径不存在"
            })
            fail_count += 1
            continue
        
        # 计算相对变换（结果保存在session目录下）
        success, stats = compute_session_relative_transform(
            session_path, 
            fixed_offset
        )
        
        if success:
            results.append({
                "session_name": session_name,
                "session_path": session_path,
                "success": True,
                "stats": stats
            })
            success_count += 1
        else:
            results.append({
                "session_name": session_name,
                "session_path": session_path,
                "success": False,
                "error": stats.get("error", "未知错误")
            })
            fail_count += 1
    
    # 保存汇总结果（保存在当前目录）
    summary = {
        "total_sessions": len(sessions),
        "success_count": success_count,
        "fail_count": fail_count,
        "fixed_offset": fixed_offset,
        "task_id": args.task_id if args.task_id else None,  # 记录过滤的task_id
        "results": results
    }
    
    # 如果指定了task_id，在文件名中包含task_id
    if using_json and args.task_id:
        summary_filename = f"relative_transforms_summary_{args.task_id}.json"
    else:
        summary_filename = "relative_transforms_summary.json"
    
    summary_path = os.path.join("data", summary_filename)
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "="*60)
    print("处理完成！")
    print("="*60)
    print(f"总session数: {len(sessions)}")
    if args.task_id:
        print(f"Task ID: {args.task_id}")
    print(f"成功: {success_count}")
    print(f"失败: {fail_count}")
    print(f"\n汇总结果已保存到: {summary_path}")
    print(f"各session的相对变换数据保存在各自的session目录下的 relative_transforms/ 文件夹中")
    print("="*60)
    
    # 打印失败session
    if fail_count > 0:
        print("\n失败的sessions:")
        for r in results:
            if not r['success']:
                print(f"  - {r['session_name']}: {r.get('error', '未知错误')}")

if __name__ == '__main__':
    main()

