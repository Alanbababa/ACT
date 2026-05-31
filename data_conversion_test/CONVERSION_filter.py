#!/usr/bin/env python3
"""
数据包过滤：多数据包来源，按 output/baseline0_evaluation_summary.csv 分包。
- 将 CSV 第一列 session_path 与各来源的绝对路径（含日期子目录）拼接后解析。
- 仅拷贝目标任务序列号（如 H003）的 PASS 数据到目标目录；
  其他任务或目标任务的 FAIL 仅命令行输出，不拷贝。
"""

import csv
import os
import shutil
import argparse
from typing import Optional, Tuple


def _resolve_session_path(source_abs: str, session_path_rel: str) -> Tuple[Optional[str], Optional[str]]:
    """
    在源目录下解析 session_path。CSV 中的 session_path 相对于「日期」子目录。
    先尝试 source_abs/session_path，再尝试 source_abs/<日期子目录>/session_path。
    跳过 output 子目录。
    返回 (绝对路径, 日期子目录名或 None)。
    """
    # 先尝试直接在 source 下
    direct = os.path.join(source_abs, session_path_rel)
    if os.path.isdir(direct):
        return os.path.abspath(direct), None

    if not os.path.isdir(source_abs):
        return None, None

    for name in os.listdir(source_abs):
        if name == "output":
            continue
        sub = os.path.join(source_abs, name)
        if not os.path.isdir(sub):
            continue
        cand = os.path.join(sub, session_path_rel)
        if os.path.isdir(cand):
            return os.path.abspath(cand), name
    return None, None


def _task_name_from_path(session_path: str) -> Optional[str]:
    """从 session_path 中提取 task 名称（如 task_20251231H003_guo）。"""
    parts = session_path.replace("\\", "/").split("/")
    for p in parts:
        if p.startswith("task_"):
            return p
    return None


def split_data_packages_by_status(
    csv_path: str,
    source_dir: str,
    pass_dir: str,
    *,
    status_column: str = "baseline0",
    task_suffix: str,
    csv_filename: str = "baseline0_evaluation_summary.csv",
):
    """
    处理单个 CSV：解析 session_path（拼接绝对路径），仅拷贝目标任务 PASS，其余仅打印。
    """
    source_abs = os.path.abspath(os.path.expanduser(source_dir))
    os.makedirs(pass_dir, exist_ok=True)

    pass_count = 0
    skipped_other = 0
    skipped_fail = 0
    error_count = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            session_path_rel = (row.get("session_path") or "").strip()
            status = (row.get(status_column) or "").strip().upper()

            if not session_path_rel:
                print(f"[跳过] 空 session_path")
                error_count += 1
                continue

            session_path_abs, date_subdir = _resolve_session_path(source_abs, session_path_rel)
            if session_path_abs is None:
                print(f"[跳过] 未找到路径: {session_path_rel} (来源: {source_abs})")
                error_count += 1
                continue

            task_name = _task_name_from_path(session_path_rel)
            if not task_name:
                print(f"[跳过] 无法提取任务名: {session_path_rel}")
                error_count += 1
                continue

            # 非目标任务：只打印，不拷贝
            if task_suffix not in task_name:
                skipped_other += 1
                print(f"[跳过-其他任务] {session_path_rel} | task={task_name} | {status}")
                continue

            # 目标任务但 FAIL：只打印，不拷贝
            if status != "PASS":
                skipped_fail += 1
                print(f"[跳过-FAIL] {session_path_rel} | task={task_name} | {status}")
                continue

            # 目标任务且 PASS：拷贝到 pass_dir
            if not os.path.isdir(session_path_abs):
                print(f"[跳过] 路径非目录: {session_path_abs}")
                error_count += 1
                continue

            # 保持结构：日期子目录 + session_path，便于区分多来源、多日期
            if date_subdir:
                rel_for_dest = os.path.join(date_subdir, session_path_rel).replace("\\", "/")
            else:
                rel_for_dest = session_path_rel

            dest_path = os.path.join(pass_dir, rel_for_dest)
            dest_parent = os.path.dirname(dest_path)
            os.makedirs(dest_parent, exist_ok=True)

            if os.path.exists(dest_path):
                print(f"[跳过] 目标已存在: {dest_path}")
                error_count += 1
                continue

            try:
                shutil.copytree(session_path_abs, dest_path)
                print(f"[拷贝-PASS] {session_path_rel} -> {dest_path}")
                pass_count += 1
            except Exception as e:
                print(f"[错误] {session_path_abs}: {e}")
                error_count += 1

    return pass_count, skipped_other, skipped_fail, error_count


def main():
    ap = argparse.ArgumentParser(
        description="多数据包来源过滤：仅拷贝目标任务的 PASS 数据，其余仅命令行输出。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python filter_new.py --source-dirs ~/Data/0113-0120 ~/Data/other \\
      --task-suffix H003 --pass-dir ~/Data/H003/pass_packages

  python filter_new.py --source-dirs ~/Data/0113-0120 \\
      --task-suffix H003 --pass-dir ~/Data/H003/pass_packages \\
      --status-column baseline0 --csv-filename baseline0_evaluation_summary.csv
        """,
    )
    ap.add_argument("--source-dirs", type=str, nargs="+", required=True,
                    help="源数据目录列表，每个下含 output/ 与 baseline0_evaluation_summary.csv")
    ap.add_argument("--task-suffix", type=str, required=True,
                    help="目标任务序号，如 H003")
    ap.add_argument("--pass-dir", type=str, required=True,
                    help="PASS 数据输出目录")
    ap.add_argument("--status-column", type=str, default="baseline0",
                    help="CSV 状态列名（默认 baseline0）")
    ap.add_argument("--csv-filename", type=str, default="baseline0_evaluation_summary.csv",
                    help="CSV 文件名（默认 baseline0_evaluation_summary.csv）")
    args = ap.parse_args()

    source_dirs = [os.path.expanduser(d) for d in args.source_dirs]
    pass_dir = os.path.abspath(os.path.expanduser(args.pass_dir))

    for d in source_dirs:
        if not os.path.isdir(d):
            print(f"错误: 源目录不存在: {d}")
            raise SystemExit(1)

    # 每个来源一个 output/<csv>
    total_pass = 0
    total_other = 0
    total_fail = 0
    total_err = 0

    for src in source_dirs:
        output_dir = os.path.join(src, "output")
        csv_path = os.path.join(output_dir, args.csv_filename)
        if not os.path.isfile(csv_path):
            print(f"警告: 未找到 {args.csv_filename} 于 {output_dir}，跳过来源 {src}")
            continue
        print("=" * 60)
        print(f"处理来源: {src}")
        print(f"CSV: {csv_path}")
        print("=" * 60)
        p, o, f, e = split_data_packages_by_status(
            csv_path,
            src,
            pass_dir,
            status_column=args.status_column,
            task_suffix=args.task_suffix,
            csv_filename=args.csv_filename,
        )
        total_pass += p
        total_other += o
        total_fail += f
        total_err += e

    print()
    print("=" * 60)
    print("汇总")
    print("=" * 60)
    print(f"拷贝 PASS: {total_pass} -> {pass_dir}")
    print(f"跳过-其他任务: {total_other}")
    print(f"跳过-FAIL: {total_fail}")
    print(f"错误/跳过: {total_err}")


if __name__ == "__main__":
    main()
