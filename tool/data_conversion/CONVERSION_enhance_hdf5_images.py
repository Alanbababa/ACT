#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HDF5 图像增强脚本

针对目标抓取物体与桌面背景颜色接近的问题，使用 cv2 对图像进行：
1. 对比度增强（CLAHE - 限制对比度自适应直方图均衡化）
2. 暗部细节增强（Gamma 校正）
3. 边界锐化（Unsharp Mask）

支持双臂格式（robot_0/robot_1）和单臂格式，自动检测并处理所有 images/* 数据集。

支持通过 --ranges 指定要选择的 episode 范围，输出按顺序编号的 episode_000000.hdf5、episode_000001.hdf5...（每个选中 episode 输出 original 和 enhanced 各一份，交替编号，同一目录）。

用法:
  python enhance_hdf5_images.py --input /path/to/hdf5_dir --output /path/to/output_dir [选项]
  python enhance_hdf5_images.py --input /path/to/single.hdf5 --output /path/to/output.hdf5 [选项]
  # 指定 episode 范围，输出 original + enhanced，按顺序编号
  python enhance_hdf5_images.py -i /path/to/hdf5_dir -o /path/to/output_dir --ranges 0,29 100,129 300,329 500,529 774,848
"""

import os
import argparse
import h5py
import cv2
import numpy as np
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


# ----------------- 图像增强函数 -----------------

def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """
    对比度增强：CLAHE（限制对比度自适应直方图均衡化）
    在局部区域均衡化，避免整体过曝，适合物体与背景颜色接近的场景。
    """
    if img.ndim == 2:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
        return clahe.apply(img)
    # BGR/RGB 三通道：在 LAB 空间的 L 通道做 CLAHE，再转回
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def apply_gamma(img: np.ndarray, gamma: float = 1.2) -> np.ndarray:
    """
    暗部细节增强：Gamma 校正
    gamma < 1 提亮暗部，gamma > 1 压暗亮部。常用 1.0~1.5 提亮暗部。
    """
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, table)


def apply_unsharp_mask(img: np.ndarray, sigma: float = 1.0, strength: float = 1.5) -> np.ndarray:
    """
    边界锐化：Unsharp Mask
    sigma: 高斯模糊半径，越小锐化越细
    strength: 锐化强度
    """
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def enhance_image(
    img: np.ndarray,
    use_clahe: bool = True,
    use_gamma: bool = True,
    use_sharpen: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_size: int = 8,
    gamma: float = 1.2,
    sharpen_sigma: float = 1.0,
    sharpen_strength: float = 1.5,
    is_rgb: bool = False,
) -> np.ndarray:
    """
    对单帧图像应用增强流水线。
    is_rgb: 若为 True，输入为 RGB，内部会转 BGR 再转回 RGB。
    """
    out = img.copy()
    if is_rgb:
        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    if use_gamma:
        out = apply_gamma(out, gamma)
    if use_clahe:
        out = apply_clahe(out, clip_limit=clahe_clip_limit, tile_size=clahe_tile_size)
    if use_sharpen:
        out = apply_unsharp_mask(out, sigma=sharpen_sigma, strength=sharpen_strength)

    if is_rgb:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
    return out


def find_image_datasets(group, prefix=""):
    """递归查找 HDF5 中所有图像数据集（4 维 T,H,W,C）"""
    paths = []
    for key in group.keys():
        path = f"{prefix}/{key}" if prefix else key
        obj = group[key]
        if isinstance(obj, h5py.Dataset):
            if obj.ndim == 4 and obj.shape[-1] in (3, 4):
                paths.append(path)
        elif isinstance(obj, h5py.Group):
            paths.extend(find_image_datasets(obj, path))
    return paths


def _ensure_group(f, path):
    """确保路径上的组存在"""
    if not path or path == "/":
        return
    parts = [p for p in path.split("/") if p]
    current = f
    for p in parts:
        if p not in current:
            current = current.create_group(p)
        else:
            current = current[p]


def _get_group(f, path):
    """获取路径对应的组"""
    if not path or path == "/":
        return f
    parts = [p for p in path.split("/") if p]
    current = f
    for p in parts:
        current = current[p]
    return current


def copy_hdf5_original(input_path: str, output_path: str) -> None:
    """
    将 HDF5 原样复制到新路径（无增强）。
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with h5py.File(input_path, "r") as fin:
        with h5py.File(output_path, "w", rdcc_nbytes=2 * 1024 ** 2) as fout:
            for k, v in fin.attrs.items():
                fout.attrs[k] = v

            def copy_item(parent_path, name, obj):
                full_path = f"{parent_path}/{name}" if parent_path else name
                if isinstance(obj, h5py.Dataset):
                    grp_path = "/".join(full_path.split("/")[:-1])
                    dset_name = full_path.split("/")[-1]
                    _ensure_group(fout, grp_path)
                    grp = _get_group(fout, grp_path) if grp_path else fout
                    data = obj[:]
                    kwargs = {"data": data, "dtype": obj.dtype}
                    if obj.chunks is not None:
                        kwargs["chunks"] = obj.chunks
                    if obj.compression is not None:
                        kwargs["compression"] = obj.compression
                        if obj.compression_opts is not None:
                            kwargs["compression_opts"] = obj.compression_opts
                    grp.create_dataset(dset_name, **kwargs)
                else:
                    for k, v in obj.items():
                        copy_item(full_path, k, v)

            for key in fin.keys():
                copy_item("", key, fin[key])


def process_hdf5_file(
    input_path: str,
    output_path: str,
    use_clahe: bool = True,
    use_gamma: bool = True,
    use_sharpen: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_size: int = 8,
    gamma: float = 1.2,
    sharpen_sigma: float = 1.0,
    sharpen_strength: float = 1.5,
    is_rgb: bool = True,
) -> None:
    """
    读取 HDF5，增强所有图像数据集，写入新 HDF5。
    非图像数据原样复制。
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    with h5py.File(input_path, "r") as fin:
        image_paths = find_image_datasets(fin)
        if not image_paths:
            raise ValueError(f"未找到图像数据集，支持的格式: observations/images/* 或 robot_*/observations/images/*")

    with h5py.File(input_path, "r") as fin:
        with h5py.File(output_path, "w", rdcc_nbytes=2 * 1024 ** 2) as fout:
            for k, v in fin.attrs.items():
                fout.attrs[k] = v

            def process_item(parent_path, name, obj):
                full_path = f"{parent_path}/{name}" if parent_path else name
                if isinstance(obj, h5py.Dataset):
                    grp_path = "/".join(full_path.split("/")[:-1])
                    dset_name = full_path.split("/")[-1]
                    _ensure_group(fout, grp_path)
                    if full_path in image_paths:
                        data = obj[:]
                        T, H, W, C = data.shape
                        enhanced = np.empty_like(data)
                        for t in range(T):
                            enhanced[t] = enhance_image(
                                data[t],
                                use_clahe=use_clahe,
                                use_gamma=use_gamma,
                                use_sharpen=use_sharpen,
                                clahe_clip_limit=clahe_clip_limit,
                                clahe_tile_size=clahe_tile_size,
                                gamma=gamma,
                                sharpen_sigma=sharpen_sigma,
                                sharpen_strength=sharpen_strength,
                                is_rgb=is_rgb,
                            )
                        grp = _get_group(fout, grp_path) if grp_path else fout
                        # 关键：chunks=(1,H,W,C) 使训练时按帧读取只需解压单帧，避免默认大 chunk 导致 5x 训练变慢
                        grp.create_dataset(
                            dset_name,
                            data=enhanced,
                            chunks=(1, H, W, C),
                            compression="gzip",
                            compression_opts=4,
                        )
                    else:
                        grp = _get_group(fout, grp_path) if grp_path else fout
                        grp.create_dataset(dset_name, data=obj[:], dtype=obj.dtype)
                else:
                    for k, v in obj.items():
                        process_item(full_path, k, v)

            for key in fin.keys():
                process_item("", key, fin[key])


def _process_one(args):
    """单文件处理，供多进程并行调用（需为模块级函数以支持 pickle）"""
    inp, out, kwargs = args
    process_hdf5_file(inp, out, **kwargs)
    return out


def _process_one_original(args):
    """单文件原样复制，供多进程并行调用"""
    inp, out = args
    copy_hdf5_original(inp, out)
    return out


def parse_ranges(ranges_str_list):
    """
    解析 --ranges 参数，如 ["0,29", "100,129", "300,329"]。
    返回: set of int，包含所有要选择的 episode 索引（含首尾，左闭右闭）。
    """
    indices = set()
    for s in ranges_str_list:
        s = s.strip()
        if not s:
            continue
        parts = s.replace("，", ",").split(",")
        if len(parts) != 2:
            raise ValueError(f"范围格式错误，应为 'start,end'：{s}")
        try:
            start, end = int(parts[0].strip()), int(parts[1].strip())
        except ValueError:
            raise ValueError(f"范围必须为整数：{s}")
        if start > end:
            start, end = end, start
        indices.update(range(start, end + 1))
    return indices


def main():
    parser = argparse.ArgumentParser(
        description="对 HDF5 中的图像进行对比度、暗部、锐化增强，适用于物体与背景颜色接近的场景"
    )
    parser.add_argument("--input", "-i", required=True, help="输入 HDF5 文件或目录")
    parser.add_argument("--output", "-o", required=True, help="输出 HDF5 文件或目录")
    parser.add_argument("--no_clahe", action="store_true", help="禁用 CLAHE 对比度增强")
    parser.add_argument("--no_gamma", action="store_true", help="禁用 Gamma 暗部增强")
    parser.add_argument("--no_sharpen", action="store_true", help="禁用 Unsharp 锐化")
    parser.add_argument("--clahe_clip", type=float, default=2.0, help="CLAHE clipLimit (默认 2.0)")
    parser.add_argument("--clahe_tile", type=int, default=8, help="CLAHE tileGridSize (默认 8)")
    parser.add_argument("--gamma", type=float, default=1.2, help="Gamma 值，>1 提亮暗部 (默认 1.2)")
    parser.add_argument("--sharpen_sigma", type=float, default=1.0, help="锐化高斯 sigma (默认 1.0)")
    parser.add_argument("--sharpen_strength", type=float, default=1.5, help="锐化强度 (默认 1.5)")
    parser.add_argument("--bgr", action="store_true", help="图像为 BGR 格式（默认按 RGB 处理）")
    parser.add_argument("--num_workers", "-j", type=int, default=None,
                        help="并行进程数（默认：CPU 核心数）")
    parser.add_argument("--ranges", "-r", nargs="+", default=None,
                        help="指定要选择的 episode 索引范围，格式为 start,end（多个用空格分隔）。"
                             "例如: --ranges 0,29 100,129 300,329 500,529 774,848。"
                             "指定后输出按顺序编号的 episode_000000.hdf5、episode_000001.hdf5...（每个选中 episode 输出 original 和 enhanced 各一份，交替编号）。")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output
    num_workers = args.num_workers or os.cpu_count() or 4
    use_ranges = args.ranges is not None and len(args.ranges) > 0

    if use_ranges:
        try:
            selected_indices = parse_ranges(args.ranges)
        except ValueError as e:
            print(f"[ERROR] --ranges 解析失败: {e}")
            return
        if not selected_indices:
            print("[ERROR] --ranges 未解析出任何有效索引")
            return
        print(f"[INFO] 已选择 {len(selected_indices)} 个 episode 索引: {sorted(selected_indices)[:20]}{'...' if len(selected_indices) > 20 else ''}")

    if os.path.isfile(input_path):
        if use_ranges:
            print("[WARN] --ranges 对单文件输入无效，将处理整个文件并输出 original + enhanced")
        out_base = os.path.dirname(output_path) if output_path.endswith(".hdf5") else output_path
        os.makedirs(out_base, exist_ok=True)
        files_original = [(input_path, os.path.join(out_base, "episode_000000.hdf5"))]
        files_enhanced = [(input_path, os.path.join(out_base, "episode_000001.hdf5"))]
    else:
        hdf5_files = sorted(Path(input_path).rglob("*.hdf5"))
        if not hdf5_files:
            print(f"[ERROR] 未在 {input_path} 下找到 .hdf5 文件")
            return

        if use_ranges:
            # 按 episode 编号筛选：episode_000000 -> 0, episode_001000 -> 1000, ...
            def episode_number(p):
                name = p.stem
                if name.startswith("episode_"):
                    try:
                        return int(name.split("_")[-1])
                    except ValueError:
                        return -1
                return -1

            filtered = sorted([f for f in hdf5_files if episode_number(f) in selected_indices],
                             key=episode_number)
            if not filtered:
                nums = [episode_number(f) for f in hdf5_files[:5]]
                print(f"[ERROR] 范围内无匹配的 episode，当前共 {len(hdf5_files)} 个文件")
                print(f"        示例 episode 编号: {nums}...")
                return
            os.makedirs(output_path, exist_ok=True)
            # 按顺序编号：每个选中 episode 输出 original 和 enhanced 各一份，episode_000000, episode_000001, ...
            files_original = [
                (str(f), os.path.join(output_path, f"episode_{i * 2:06d}.hdf5"))
                for i, f in enumerate(filtered)
            ]
            files_enhanced = [
                (str(f), os.path.join(output_path, f"episode_{i * 2 + 1:06d}.hdf5"))
                for i, f in enumerate(filtered)
            ]
            print(f"[INFO] 从 {len(hdf5_files)} 个文件中筛选出 {len(filtered)} 个，将输出 {len(filtered) * 2} 个文件（按顺序编号，original 与 enhanced 交替）")
        else:
            os.makedirs(output_path, exist_ok=True)
            files_original = []  # 未指定 ranges 时不输出 original
            files_enhanced = [
                (str(f), os.path.join(output_path, os.path.relpath(f, input_path)))
                for f in hdf5_files
            ]

    kwargs = {
        "use_clahe": not args.no_clahe,
        "use_gamma": not args.no_gamma,
        "use_sharpen": not args.no_sharpen,
        "clahe_clip_limit": args.clahe_clip,
        "clahe_tile_size": args.clahe_tile,
        "gamma": args.gamma,
        "sharpen_sigma": args.sharpen_sigma,
        "sharpen_strength": args.sharpen_strength,
        "is_rgb": not args.bgr,
    }

    # 1. 输出 original（仅当指定了 ranges 或单文件时）
    if files_original:
        os.makedirs(os.path.dirname(files_original[0][1]) or ".", exist_ok=True)
        tasks_orig = [(inp, out) for inp, out in files_original]
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(_process_one_original, t): t for t in tasks_orig}
            for future in tqdm(as_completed(futures), total=len(futures), desc="复制原始数据", unit="文件"):
                _, out = futures[future]
                try:
                    future.result()
                except Exception as e:
                    tqdm.write(f"[错误] {out}: {e}")

    # 2. 输出 enhanced
    tasks_enh = [(inp, out, kwargs) for inp, out in files_enhanced]
    for inp, out in files_enhanced:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_process_one, t): t for t in tasks_enh}
        for future in tqdm(as_completed(futures), total=len(futures), desc="增强图像数据", unit="文件"):
            inp, out, _ = futures[future]
            try:
                future.result()
            except Exception as e:
                tqdm.write(f"[错误] {out}: {e}")

    print("全部完成。")


if __name__ == "__main__":
    main()
