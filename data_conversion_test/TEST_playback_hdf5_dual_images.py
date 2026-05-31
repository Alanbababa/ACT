#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HDF5 双臂图像视频回放

读取 HDF5 中的双设备（robot_0 / robot_1）图像数据，并排显示回放。

用法:
  python playback_hdf5_dual_images.py <hdf5文件或目录> [选项]
  python playback_hdf5_dual_images.py episode_000000.hdf5 --fps 20
  python playback_hdf5_dual_images.py /path/to/hdf5_dir --fps 30 --loop
"""

import os
import argparse
import h5py
import cv2
import numpy as np
from pathlib import Path


def find_dual_image_paths(f: h5py.File):
    """
    查找双臂格式的图像路径。
    返回: (robot_0_path, robot_1_path) 或 (None, None)
    """
    r0 = "robot_0/observations/images/front"
    r1 = "robot_1/observations/images/front"
    if r0 in f and r1 in f:
        return r0, r1
    return None, None


def load_frames(f: h5py.File, path0: str, path1: str, is_rgb: bool = True):
    """加载两路图像到内存，返回 (frames_0, frames_1)"""
    d0 = f[path0][:]
    d1 = f[path1][:]
    T = min(len(d0), len(d1))
    return d0[:T], d1[:T], is_rgb


def to_bgr(img: np.ndarray, is_rgb: bool) -> np.ndarray:
    """转为 BGR 供 cv2 显示"""
    if is_rgb:
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return img


def playback(
    frames_0: np.ndarray,
    frames_1: np.ndarray,
    is_rgb: bool = True,
    fps: int = 20,
    scale: float = 1.0,
    titles: tuple = ("robot_0 (left)", "robot_1 (right)"),
):
    """
    回放双路图像。
    scale: 显示缩放比例，1.0 为原尺寸
    """
    T = len(frames_0)
    if T == 0:
        print("无有效帧")
        return

    delay_ms = int(1000 / fps) if fps > 0 else 0
    paused = False
    t = 0

    win_name = "HDF5 Dual-Image Playback (Space: pause, Q: quit, ←/→: prev/next)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    while True:
        img0 = to_bgr(frames_0[t], is_rgb)
        img1 = to_bgr(frames_1[t], is_rgb)

        if scale != 1.0:
            img0 = cv2.resize(img0, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            img1 = cv2.resize(img1, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

        # 添加帧号与设备标签
        for img, title in [(img0, titles[0]), (img1, titles[1])]:
            cv2.putText(
                img, f"{title} | {t+1}/{T}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
            )

        combined = np.hstack([img0, img1])
        cv2.imshow(win_name, combined)

        if paused:
            key = cv2.waitKey(0) & 0xFF
        else:
            key = cv2.waitKey(delay_ms) & 0xFF

        if key == ord("q") or key == 27:  # q or ESC
            break
        elif key == ord(" "):  # Space: pause
            paused = not paused
        elif key == 81 or key == 2:  # Left arrow
            t = max(0, t - 1)
            paused = True
        elif key == 83 or key == 3:  # Right arrow
            t = min(T - 1, t + 1)
            paused = True
        elif key == ord("r"):  # Reset to start
            t = 0
        elif key == ord("e"):  # End
            t = T - 1
            paused = True
        else:
            if not paused:
                if t >= T - 1:
                    break  # 播完当前文件，退出以便切换到下一个
                t = t + 1

    cv2.destroyAllWindows()


def run_file(file_path: str, fps: int = 20, scale: float = 1.0, is_rgb: bool = True):
    """处理单个 HDF5 文件"""
    with h5py.File(file_path, "r") as f:
        path0, path1 = find_dual_image_paths(f)
        if path0 is None or path1 is None:
            print(f"[跳过] {file_path}: 非双臂图像格式")
            return
        frames_0, frames_1, _ = load_frames(f, path0, path1, is_rgb)
        print(f"[回放] {os.path.basename(file_path)} | 帧数: {len(frames_0)}")
        playback(frames_0, frames_1, is_rgb=is_rgb, fps=fps, scale=scale)


def main():
    parser = argparse.ArgumentParser(
        description="回放 HDF5 双臂图像视频（robot_0 / robot_1 并排显示）"
    )
    parser.add_argument("input", help="HDF5 文件或目录")
    parser.add_argument("--fps", type=int, default=20, help="回放帧率（默认 20）")
    parser.add_argument("--scale", type=float, default=1.0, help="显示缩放比例（默认 1.0）")
    parser.add_argument("--bgr", action="store_true", help="图像为 BGR 格式（默认按 RGB）")
    parser.add_argument("--loop", action="store_true", help="循环播放多个文件（目录模式）")
    parser.add_argument("--index", type=int, default=0, help="目录模式下起始文件索引（默认 0）")
    args = parser.parse_args()

    input_path = args.input
    is_rgb = not args.bgr

    if os.path.isfile(input_path):
        run_file(input_path, fps=args.fps, scale=args.scale, is_rgb=is_rgb)
        return

    # 目录模式
    files = sorted(Path(input_path).rglob("*.hdf5"))
    if not files:
        print(f"[ERROR] 未在 {input_path} 下找到 .hdf5 文件")
        return

    idx = max(0, min(args.index, len(files) - 1))
    while True:
        run_file(str(files[idx]), fps=args.fps, scale=args.scale, is_rgb=is_rgb)
        if not args.loop:
            break
        idx = (idx + 1) % len(files)
        print(f"\n下一个: {files[idx].name} (按 Q 退出回放后继续)")


if __name__ == "__main__":
    main()
