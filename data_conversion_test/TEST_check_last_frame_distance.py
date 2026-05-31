#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查 HDF5 数据集中指定范围 episode 末帧位置与参考位置的距离。

用法示例:
  python TEST_check_last_frame_distance.py \
    --hdf5_dir /home/lumos/Data/K001/ACT/hdf5_step1_224_rgb_rpy_newP2 \
    --range 0-9 \
    --ref0 250 -200 145 \
    --ref1 250 200 145

  # 按偏差从大到小排序:
  python TEST_check_last_frame_distance.py --hdf5_dir /home/lumos/Data/K001/ACT/hdf5_step1_224_rgb_rpy_newP2 --range 0-258 --sort_by_dist

  # 使用 qpos 而非 action:
  python TEST_check_last_frame_distance.py --hdf5_dir /path/to/dir --range 0-9 --use_qpos
"""

import argparse
import glob
import os
import h5py
import numpy as np


def load_last_frame_xyz(hdf5_path, use_qpos=False):
    """读取末帧双臂 xyz（米转毫米）"""
    with h5py.File(hdf5_path, 'r') as f:
        key = 'observations/qpos' if use_qpos else 'action'
        xyz_0 = f[f'robot_0/{key}'][-1, :3] * 1000.0  # m -> mm
        xyz_1 = f[f'robot_1/{key}'][-1, :3] * 1000.0
    return xyz_0, xyz_1


def main():
    parser = argparse.ArgumentParser(description='检查 HDF5 末帧与参考位置的距离')
    parser.add_argument('--hdf5_dir', type=str,
                        default='/home/lumos/Data/K001/ACT/hdf5_step1_224_rgb_rpy_newP2',
                        help='HDF5 文件目录')
    parser.add_argument('--range', type=str, default='0-9',
                        help='episode 范围，如 0-9（含两端）')
    parser.add_argument('--ref0', type=float, nargs=3, default=[250, -200, 145],
                        metavar=('X', 'Y', 'Z'),
                        help='Robot 0 参考位置 (mm)，默认 250 -200 145')
    parser.add_argument('--ref1', type=float, nargs=3, default=[250, 200, 145],
                        metavar=('X', 'Y', 'Z'),
                        help='Robot 1 参考位置 (mm)，默认 250 200 145')
    parser.add_argument('--use_qpos', action='store_true',
                        help='使用 observations/qpos 代替 action')
    parser.add_argument('--sort_by_dist', action='store_true',
                        help='按最大距离从大到小排序输出')
    args = parser.parse_args()

    start, end = map(int, args.range.split('-'))
    ref0 = np.array(args.ref0)
    ref1 = np.array(args.ref1)

    all_files = sorted(glob.glob(os.path.join(args.hdf5_dir, '*.hdf5')))
    selected = [
        f for f in all_files
        if start <= int(os.path.basename(f).split('_')[-1].split('.')[0]) <= end
    ]

    if not selected:
        print(f'[ERROR] 范围 {start}-{end} 内未找到 HDF5 文件，目录: {args.hdf5_dir}')
        return

    print(f'共找到 {len(selected)} 个文件，范围 {start}-{end}')
    print(f'Robot 0 参考位置: {ref0.tolist()} mm')
    print(f'Robot 1 参考位置: {ref1.tolist()} mm')
    key_label = 'qpos' if args.use_qpos else 'action'
    print(f'数据字段: {key_label}（末帧）')
    print('=' * 70)

    rows = []
    errors = []
    for path in selected:
        ep_id = int(os.path.basename(path).split('_')[-1].split('.')[0])
        try:
            xyz0, xyz1 = load_last_frame_xyz(path, use_qpos=args.use_qpos)
            dist0 = float(np.linalg.norm(xyz0 - ref0))
            dist1 = float(np.linalg.norm(xyz1 - ref1))
            rows.append((ep_id, xyz0, xyz1, dist0, dist1))
        except Exception as e:
            errors.append((ep_id, str(e)))

    if args.sort_by_dist:
        rows.sort(key=lambda r: max(r[3], r[4]), reverse=True)

    dists0 = [r[3] for r in rows]
    dists1 = [r[4] for r in rows]

    for ep_id, xyz0, xyz1, dist0, dist1 in rows:
        flag = '  *** 偏差较大' if dist0 > 50 or dist1 > 50 else ''
        print(
            f'episode_{ep_id:06d} | '
            f'R0: [{xyz0[0]:7.2f}, {xyz0[1]:7.2f}, {xyz0[2]:7.2f}] dist={dist0:6.2f} mm | '
            f'R1: [{xyz1[0]:7.2f}, {xyz1[1]:7.2f}, {xyz1[2]:7.2f}] dist={dist1:6.2f} mm'
            f'{flag}'
        )

    if errors:
        print()
        print(f'[WARN] {len(errors)} 个文件读取失败:')
        for ep_id, msg in errors:
            print(f'  episode_{ep_id:06d}: {msg}')

    if rows:
        print('=' * 70)
        print(f'Robot 0  均值={np.mean(dists0):.2f} mm  最大={np.max(dists0):.2f} mm  最小={np.min(dists0):.2f} mm  std={np.std(dists0):.2f} mm')
        print(f'Robot 1  均值={np.mean(dists1):.2f} mm  最大={np.max(dists1):.2f} mm  最小={np.min(dists1):.2f} mm  std={np.std(dists1):.2f} mm')

        for thresh in [10, 30, 50]:
            n0 = sum(1 for d in dists0 if d > thresh)
            n1 = sum(1 for d in dists1 if d > thresh)
            if n0 or n1:
                print(f'  距离 > {thresh} mm:  Robot0 {n0} 个,  Robot1 {n1} 个')


if __name__ == '__main__':
    main()
