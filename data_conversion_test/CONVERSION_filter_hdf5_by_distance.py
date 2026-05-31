#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按首帧 & 末帧距离筛选 HDF5 数据，将满足条件的文件复制到目标目录。

筛选条件（AND 关系）：
  首帧 Robot0 距 ref0 <= first_thresh
  首帧 Robot1 距 ref1 <= first_thresh
  末帧 Robot0 距 ref0_last <= last_thresh
  末帧 Robot1 距 ref1_last <= last_thresh

用法示例:
  python CONVERSION_filter_hdf5_by_distance.py \
    --hdf5_dir /root/Users/liuxiaohang/Data/K001/ACT/hdf5_output_224_rgb_rpy_newP2 \
    --output_dir /root/Users/liuxiaohang/Data/K001/ACT/hdf5_output_224_rgb_rpy_newP2_filtered \
    --range 259-773 \
    --ref0      250 -200 145 \
    --ref1      250  200 145 \
    --ref0_last 250 -200 145 \
    --ref1_last 250  200 145 \
    --first_thresh 10 \
    --last_thresh  50 \
    --rename_seq \
    --dry_run

  # 只筛首帧（不限末帧）:
    --last_thresh 999999

  # 试运行（不复制，只打印结果）:
    --dry_run
"""

import argparse
import glob
import os
import shutil
import h5py
import numpy as np


# ---------- 距离计算 ----------

def load_frame_xyz(hdf5_path, frame_idx, use_qpos=False):
    """读取指定帧的双臂 xyz（米 -> 毫米）。frame_idx=0 首帧，-1 末帧。"""
    with h5py.File(hdf5_path, 'r') as f:
        key = 'observations/qpos' if use_qpos else 'action'
        xyz_0 = f[f'robot_0/{key}'][frame_idx, :3] * 1000.0
        xyz_1 = f[f'robot_1/{key}'][frame_idx, :3] * 1000.0
    return xyz_0, xyz_1


def check_file(path, ref0_first, ref1_first, ref0_last, ref1_last,
               first_thresh, last_thresh, use_qpos):
    """
    返回 (pass, info_dict)。
    pass=True 表示首帧和末帧距离均满足阈值。
    """
    xyz0_f, xyz1_f = load_frame_xyz(path, 0,  use_qpos)
    xyz0_l, xyz1_l = load_frame_xyz(path, -1, use_qpos)

    d0_f = float(np.linalg.norm(xyz0_f - ref0_first))
    d1_f = float(np.linalg.norm(xyz1_f - ref1_first))
    d0_l = float(np.linalg.norm(xyz0_l - ref0_last))
    d1_l = float(np.linalg.norm(xyz1_l - ref1_last))

    ok = d0_f <= first_thresh and d1_f <= first_thresh \
        and d0_l <= last_thresh and d1_l <= last_thresh

    return ok, {
        'xyz0_f': xyz0_f, 'xyz1_f': xyz1_f,
        'xyz0_l': xyz0_l, 'xyz1_l': xyz1_l,
        'd0_f': d0_f, 'd1_f': d1_f,
        'd0_l': d0_l, 'd1_l': d1_l,
    }


# ---------- 主逻辑 ----------

def main():
    parser = argparse.ArgumentParser(description='按首/末帧距离筛选 HDF5 文件并复制到目标目录')
    parser.add_argument('--hdf5_dir', type=str, required=True,
                        help='HDF5 源文件目录')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='筛选后文件的目标目录')
    parser.add_argument('--range', type=str, default='0-9',
                        help='episode 范围，如 0-258（含两端）')

    # 首帧参考位置
    parser.add_argument('--ref0', type=float, nargs=3, default=[250, -200, 145],
                        metavar=('X', 'Y', 'Z'), help='首帧 Robot0 参考位置 (mm)')
    parser.add_argument('--ref1', type=float, nargs=3, default=[250,  200, 145],
                        metavar=('X', 'Y', 'Z'), help='首帧 Robot1 参考位置 (mm)')
    # 末帧参考位置（默认与首帧相同）
    parser.add_argument('--ref0_last', type=float, nargs=3, default=None,
                        metavar=('X', 'Y', 'Z'),
                        help='末帧 Robot0 参考位置 (mm)，默认与 --ref0 相同')
    parser.add_argument('--ref1_last', type=float, nargs=3, default=None,
                        metavar=('X', 'Y', 'Z'),
                        help='末帧 Robot1 参考位置 (mm)，默认与 --ref1 相同')

    # 距离阈值
    parser.add_argument('--first_thresh', type=float, default=30.0,
                        help='首帧距离阈值 (mm)，默认 30')
    parser.add_argument('--last_thresh', type=float, default=30.0,
                        help='末帧距离阈值 (mm)，默认 30')

    parser.add_argument('--use_qpos', action='store_true',
                        help='使用 observations/qpos 代替 action')
    parser.add_argument('--dry_run', action='store_true',
                        help='试运行：只打印结果，不实际复制文件')
    parser.add_argument('--rename_seq', action='store_true',
                        help='复制时将文件重命名为连续编号（episode_000000.hdf5 起）')
    args = parser.parse_args()

    start, end = map(int, args.range.split('-'))
    ref0_first = np.array(args.ref0)
    ref1_first = np.array(args.ref1)
    ref0_last  = np.array(args.ref0_last) if args.ref0_last is not None else ref0_first.copy()
    ref1_last  = np.array(args.ref1_last) if args.ref1_last is not None else ref1_first.copy()

    # 收集文件
    all_files = sorted(glob.glob(os.path.join(args.hdf5_dir, '*.hdf5')))
    selected = [
        f for f in all_files
        if start <= int(os.path.basename(f).split('_')[-1].split('.')[0]) <= end
    ]
    if not selected:
        print(f'[ERROR] 范围 {start}-{end} 内未找到 HDF5 文件，目录: {args.hdf5_dir}')
        return

    print(f'共找到 {len(selected)} 个文件，范围 {start}-{end}')
    print(f'首帧  Robot0 参考: {ref0_first.tolist()} mm  阈值: {args.first_thresh} mm')
    print(f'首帧  Robot1 参考: {ref1_first.tolist()} mm  阈值: {args.first_thresh} mm')
    print(f'末帧  Robot0 参考: {ref0_last.tolist()} mm  阈值: {args.last_thresh} mm')
    print(f'末帧  Robot1 参考: {ref1_last.tolist()} mm  阈值: {args.last_thresh} mm')
    print(f'数据字段: {"qpos" if args.use_qpos else "action"}')
    if args.dry_run:
        print('[DRY RUN] 不会实际复制文件')
    print('=' * 80)

    passed = []
    failed = []
    errors = []

    for path in selected:
        ep_id = int(os.path.basename(path).split('_')[-1].split('.')[0])
        try:
            ok, info = check_file(
                path, ref0_first, ref1_first, ref0_last, ref1_last,
                args.first_thresh, args.last_thresh, args.use_qpos
            )
            row = (ep_id, path, info)
            if ok:
                passed.append(row)
            else:
                failed.append(row)
        except Exception as e:
            errors.append((ep_id, str(e)))

    # 打印通过的
    print(f'\n[PASS] {len(passed)} 个文件满足条件:')
    for ep_id, path, info in passed:
        print(
            f'  episode_{ep_id:06d} | '
            f'首帧 R0:{info["d0_f"]:6.1f}mm R1:{info["d1_f"]:6.1f}mm | '
            f'末帧 R0:{info["d0_l"]:6.1f}mm R1:{info["d1_l"]:6.1f}mm'
        )

    # 打印未通过的
    print(f'\n[FAIL] {len(failed)} 个文件不满足条件:')
    for ep_id, path, info in failed:
        reasons = []
        if info['d0_f'] > args.first_thresh:
            reasons.append(f'首帧R0={info["d0_f"]:.1f}mm')
        if info['d1_f'] > args.first_thresh:
            reasons.append(f'首帧R1={info["d1_f"]:.1f}mm')
        if info['d0_l'] > args.last_thresh:
            reasons.append(f'末帧R0={info["d0_l"]:.1f}mm')
        if info['d1_l'] > args.last_thresh:
            reasons.append(f'末帧R1={info["d1_l"]:.1f}mm')
        print(f'  episode_{ep_id:06d} | 超阈值: {", ".join(reasons)}')

    if errors:
        print(f'\n[ERROR] {len(errors)} 个文件读取失败:')
        for ep_id, msg in errors:
            print(f'  episode_{ep_id:06d}: {msg}')

    print('=' * 80)
    print(f'通过率: {len(passed)}/{len(selected)}')

    # 复制
    if not passed:
        print('无文件需要复制。')
        return

    if args.dry_run:
        print('[DRY RUN] 跳过复制。')
        return

    os.makedirs(args.output_dir, exist_ok=True)
    print(f'\n开始复制到: {args.output_dir}')
    for new_idx, (ep_id, src_path, _) in enumerate(passed):
        if args.rename_seq:
            dst_name = f'episode_{new_idx:06d}.hdf5'
        else:
            dst_name = os.path.basename(src_path)
        dst_path = os.path.join(args.output_dir, dst_name)
        shutil.copy2(src_path, dst_path)
        print(f'  复制: {os.path.basename(src_path)} -> {dst_name}')

    print(f'\n完成！共复制 {len(passed)} 个文件到 {args.output_dir}')


if __name__ == '__main__':
    main()
