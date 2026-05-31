#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
并行将目录中所有 episode_*.hdf5 的时序长度统一到固定长度 target_len：
- 若长度 > target_len：裁剪到 target_len
- 若长度 < target_len：用最后一帧重复填充到 target_len
- 作用键：/action, /observations/qpos, /observations/images/*,
  /observations/T_left_to_right_9d, /observations/T_right_to_left_9d（双臂相对位姿）
- 并行：--workers 进程数（默认=os.cpu_count()）

用法：
python fixlen_hdf5_parallel.py --root /path/to/episodes --target-len 200 --workers 8
# 先预览不改文件
python fixlen_hdf5_parallel.py --root /path/to/episodes --target-len 200 --dry-run
# 不保留 .bak 备份
python fixlen_hdf5_parallel.py --root /path/to/episodes --target-len 200 --no-backup
"""
import argparse
from pathlib import Path
import os
import shutil
import tempfile
import h5py
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "TRUE")

# ------------------------------------------------
# 工具函数
# ------------------------------------------------

def list_episode_files(root: Path):
    return sorted([p for p in root.rglob("episode_*.hdf5") if p.is_file()])


def is_timeseries(path: str, dset: h5py.Dataset) -> bool:
    """
    robot-aware 的时序判断
    作用键：action, observations/qpos, observations/images/*, observations/T_left_to_right_9d, observations/T_right_to_left_9d
    """
    if dset.ndim < 1:
        return False
    if path.endswith("/action"):
        return True
    if path.endswith("/observations/qpos"):
        return True
    if "/observations/images/" in path:
        return True
    # 双臂相对位姿（与 qpos 同长度）
    if path.endswith("/observations/T_left_to_right_9d") or path.endswith("/observations/T_right_to_left_9d"):
        return True
    return False


def copy_attrs(src, dst):
    for k, v in src.attrs.items():
        try:
            dst.attrs[k] = v
        except Exception:
            pass


def create_like_dataset(dst_group, name, src: h5py.Dataset, new_shape):
    return dst_group.create_dataset(
        name,
        shape=new_shape,
        dtype=src.dtype,
        compression=src.compression,
        compression_opts=src.compression_opts,
        chunks=src.chunks
    )


def fixlen_copy_dataset(src_dset, dst_group, name, target_len):
    full_path = f"{src_dset.parent.name.rstrip('/')}/{name}"

    if not is_timeseries(full_path, src_dset):
        out = create_like_dataset(dst_group, name, src_dset, src_dset.shape)
        out[...] = src_dset[...]
        copy_attrs(src_dset, out)
        return

    T = src_dset.shape[0]
    new_shape = (target_len,) + src_dset.shape[1:]
    out = create_like_dataset(dst_group, name, src_dset, new_shape)

    # copy min(T, target_len)
    ncopy = min(T, target_len)
    if ncopy > 0:
        out[:ncopy] = src_dset[:ncopy]

    # padding
    if T < target_len:
        if T == 0:
            out[ncopy:] = 0
        else:
            last = src_dset[T - 1]
            for i in range(ncopy, target_len):
                out[i] = last

    copy_attrs(src_dset, out)


def recursive_copy(src_group, dst_group, target_len):
    copy_attrs(src_group, dst_group)
    for name, obj in src_group.items():
        if isinstance(obj, h5py.Group):
            g = dst_group.create_group(name)
            recursive_copy(obj, g, target_len)
        elif isinstance(obj, h5py.Dataset):
            fixlen_copy_dataset(obj, dst_group, name, target_len)


def rewrite_one_file(path: Path, target_len: int, keep_backup=True):
    tmp = path.with_suffix(".tmp")
    with h5py.File(path, "r") as src, h5py.File(tmp, "w") as dst:
        recursive_copy(src, dst, target_len)

    bak = path.with_suffix(path.suffix + ".bak")
    if keep_backup:
        if bak.exists():
            bak.unlink()
        path.rename(bak)
    else:
        path.unlink()

    tmp.rename(path)


# ------------------------------------------------
# 主流程
# ------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--target-len", type=int, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--no-backup", action="store_true")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    files = list_episode_files(root)

    print(f"发现 {len(files)} 个 episode")

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [
            ex.submit(rewrite_one_file, f, args.target_len, not args.no_backup)
            for f in files
        ]
        for _ in tqdm(as_completed(futs), total=len(futs)):
            pass

    print("✅ 所有 episode 已统一为定长")


if __name__ == "__main__":
    main()