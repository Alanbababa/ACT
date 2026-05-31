#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
双臂 HDF5 action 轨迹 3D 可视化

从 HDF5 目录中读取指定范围的 episode 文件，将左右臂的 action (xyz) 轨迹
绘制到两个 3D 子图中，轨迹颜色按时间步渐变。

用法:
  python TEST_plot_hdf5_dual_arm_trajectories.py --hdf5_dir /home/lumos/Data/K001/ACT/hdf5_step1_224_rgb_rpy_newP2 --range 0-258 --animate --tail_sec 0.5
"""

import argparse
import glob
import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def load_action_xyz(hdf5_path, use_qpos=False):
    """加载单个 HDF5 文件的双臂 xyz (米)，返回 (xyz_0, xyz_1)，shape (N, 3)"""
    with h5py.File(hdf5_path, 'r') as f:
        key = 'observations/qpos' if use_qpos else 'action'
        a0 = f[f'robot_0/{key}'][:, :3]
        a1 = f[f'robot_1/{key}'][:, :3]
    return a0, a1


def make_gradient_line_3d(xyz, cmap_name='viridis'):
    """
    创建按时间渐变颜色的 3D 线段集合。
    xyz: (N, 3)
    返回 Line3DCollection
    """
    points = xyz.reshape(-1, 1, 3)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)  # (N-1, 2, 3)
    t = np.linspace(0, 1, len(segments))
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(t)
    lc = Line3DCollection(segments, colors=colors, linewidth=1.5)
    return lc


def main():
    parser = argparse.ArgumentParser(description='双臂 HDF5 action 轨迹 3D 可视化')
    parser.add_argument('--hdf5_dir', type=str,
                        default='/home/lumos/lxt/H001_processed',
                        help='HDF5 文件目录')
    parser.add_argument('--range', type=str, default='164-200',
                        help='episode 范围，如 23-59（含两端）')
    parser.add_argument('--use_qpos', action='store_true',
                        help='使用 observations/qpos 代替 action')
    parser.add_argument('--cmap', type=str, default='viridis',
                        help='颜色映射名称（默认 viridis）')
    parser.add_argument('--save', type=str, default=None,
                        help='保存图片路径（不指定则弹窗显示）')
    parser.add_argument('--animate', action='store_true',
                        help='动态播放所有轨迹（同时逐帧绘制）')
    parser.add_argument('--anim_interval', type=int, default=30,
                        help='动画帧间隔毫秒（默认30）')
    parser.add_argument('--tail_sec', type=float, default=1.0,
                        help='轨迹尾迹保留时长（秒），默认 1.0；设为 0 则显示全部历史')
    args = parser.parse_args()

    # 解析范围
    start, end = map(int, args.range.split('-'))

    # 收集文件
    all_files = sorted(glob.glob(os.path.join(args.hdf5_dir, '*.hdf5')))
    if not all_files:
        print(f'目录中未找到 .hdf5 文件: {args.hdf5_dir}')
        return

    selected = [f for f in all_files if start <= int(os.path.basename(f).split('_')[-1].split('.')[0]) <= end]
    if not selected:
        print(f'范围 {start}-{end} 内未找到 HDF5 文件')
        return
    selected_names = [os.path.basename(f) for f in selected]
    print(f'选中 {len(selected)} 个文件: {os.path.basename(selected[0])} ~ {os.path.basename(selected[-1])}')

    # 加载所有轨迹数据
    all_left = []   # list of (N, 3) in mm
    all_right = []
    for hdf5_file in selected:
        xyz_0, xyz_1 = load_action_xyz(hdf5_file, use_qpos=args.use_qpos)
        all_left.append(xyz_0 * 1000)
        all_right.append(xyz_1 * 1000)

    # 计算全局坐标范围
    all_pts_left = np.concatenate(all_left, axis=0)
    all_pts_right = np.concatenate(all_right, axis=0)
    margin = 10
    max_frames = max(max(len(t) for t in all_left), max(len(t) for t in all_right))

    def setup_ax(ax, title, all_pts):
        ax.set_title(title, pad=15)
        ax.set_xlabel('X (mm) - front')
        ax.set_ylabel('Y (mm) - left')
        ax.set_zlabel('Z (mm) - up')
        ax.set_xlim(all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin)
        ax.set_ylim(all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin)
        ax.set_zlim(all_pts[:, 2].min() - margin, all_pts[:, 2].max() + margin)
        # elev=25 俯视, azim=-150: X正轴朝前(远离观察者), Y正轴朝左, Z正轴朝上
        ax.view_init(elev=25, azim=-150)
        # 标记双臂初始位置及局部坐标轴
        axis_len = 40  # mm
        for pos, c, label in [([250, -200, 145], 'blue', 'L_init'),
                               ([250, 200, 145], 'orange', 'R_init')]:
            px, py, pz = pos
            ax.scatter([px], [py], [pz], color=c, s=80, marker='*', zorder=10)
            ax.text(px, py, pz, f' {label}', color=c, fontsize=7)
            for vec, vc, vl in [([1,0,0], 'red', 'X'), ([0,1,0], 'green', 'Y'), ([0,0,1], 'blue', 'Z')]:
                ax.quiver(px, py, pz, vec[0]*axis_len, vec[1]*axis_len, vec[2]*axis_len,
                          color=vc, arrow_length_ratio=0.15, linewidth=1.5)
                ax.text(px + vec[0]*axis_len*1.15, py + vec[1]*axis_len*1.15, pz + vec[2]*axis_len*1.15,
                        vl, color=vc, fontsize=7, fontweight='bold')

    # 创建图
    fig = plt.figure(figsize=(22, 14))
    ax_left = fig.add_subplot(121, projection='3d')
    ax_right = fig.add_subplot(122, projection='3d')
    n_ep = len(selected)
    setup_ax(ax_left, f'Robot 0 (Left Arm) - {n_ep} episodes', all_pts_left)
    setup_ax(ax_right, f'Robot 1 (Right Arm) - {n_ep} episodes', all_pts_right)

    # colorbar
    sm = plt.cm.ScalarMappable(cmap=args.cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar_ax = fig.add_axes([0.3, 0.04, 0.4, 0.02])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
    cbar.set_label('Time (start -> end)')

    hover_text = fig.text(0.5, 0.010,
                          'Hover one trajectory to highlight both arms and show filename',
                          ha='center', fontsize=10,
                          bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.8))
    pick_registry = {ax_left: [], ax_right: []}
    hover_overlay = {
        ax_left: ax_left.plot([], [], [], color='crimson', linewidth=3.0, alpha=0.95)[0],
        ax_right: ax_right.plot([], [], [], color='crimson', linewidth=3.0, alpha=0.95)[0]
    }

    def clear_hover_overlay():
        hover_overlay[ax_left].set_data([], [])
        hover_overlay[ax_left].set_3d_properties([])
        hover_overlay[ax_right].set_data([], [])
        hover_overlay[ax_right].set_3d_properties([])

    def show_hover_episode(ep_idx):
        left_traj = pick_registry[ax_left][ep_idx]['traj']
        right_traj = pick_registry[ax_right][ep_idx]['traj']
        hover_overlay[ax_left].set_data(left_traj[:, 0], left_traj[:, 1])
        hover_overlay[ax_left].set_3d_properties(left_traj[:, 2])
        hover_overlay[ax_right].set_data(right_traj[:, 0], right_traj[:, 1])
        hover_overlay[ax_right].set_3d_properties(right_traj[:, 2])

    def on_hover(event):
        if event.inaxes not in [ax_left, ax_right]:
            clear_hover_overlay()
            fig.canvas.draw_idle()
            return
        ax = event.inaxes
        arm_key = 'left' if ax is ax_left else 'right'
        hit_idx = None
        for i, rec in enumerate(pick_registry[ax]):
            artist = rec['pick_artist']
            contains, _ = artist.contains(event)
            if contains:
                hit_idx = i
                break
        if hit_idx is not None:
            show_hover_episode(hit_idx)
            side_name = 'L' if arm_key == 'left' else 'R'
            hover_text.set_text(f'{side_name} arm hover -> linked both: #{hit_idx}  {selected_names[hit_idx]}')
            fig.canvas.draw_idle()
        else:
            clear_hover_overlay()
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect('motion_notify_event', on_hover)

    # 鼠标滚轮缩放
    def on_scroll(event):
        if event.inaxes not in [ax_left, ax_right]:
            return
        ax = event.inaxes
        scale = 0.9 if event.button == 'up' else 1.1
        for get_lim, set_lim in [(ax.get_xlim, ax.set_xlim),
                                  (ax.get_ylim, ax.set_ylim),
                                  (ax.get_zlim, ax.set_zlim)]:
            lo, hi = get_lim()
            c = (lo + hi) / 2
            set_lim(c + (lo - c) * scale, c + (hi - c) * scale)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect('scroll_event', on_scroll)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.08, wspace=0.05)

    if args.animate:
        # 动画模式：只显示最近 1 秒内的轨迹（滑动窗口）+ 当前位置圆点
        cmap = plt.get_cmap(args.cmap)
        # 尾迹帧数：tail_sec=0 表示保留全部历史，否则换算为帧数
        if args.tail_sec <= 0:
            tail_frames = None  # 无限制
        else:
            tail_frames = max(1, int(args.tail_sec * 1000 / args.anim_interval))
        lines_left  = [ax_left.plot([], [], [], linewidth=1.5)[0] for _ in range(n_ep)]
        lines_right = [ax_right.plot([], [], [], linewidth=1.5)[0] for _ in range(n_ep)]
        dots_left   = [ax_left.plot([], [], [], 'o', markersize=4)[0] for _ in range(n_ep)]
        dots_right  = [ax_right.plot([], [], [], 'o', markersize=4)[0] for _ in range(n_ep)]
        frame_text  = fig.text(0.5, 0.95, '', ha='center', fontsize=12)

        for i in range(n_ep):
            lines_left[i].set_picker(6)
            lines_right[i].set_picker(6)
            pick_registry[ax_left].append({'pick_artist': lines_left[i], 'traj': all_left[i]})
            pick_registry[ax_right].append({'pick_artist': lines_right[i], 'traj': all_right[i]})

        anim_state = {'paused': False, 'current_frame': 0}

        def draw_frame(frame):
            anim_state['current_frame'] = frame
            t_norm = frame / max(max_frames - 1, 1)
            color  = cmap(t_norm)
            for i in range(n_ep):
                for traj, line, dot in [(all_left[i],  lines_left[i],  dots_left[i]),
                                        (all_right[i], lines_right[i], dots_right[i])]:
                    end   = min(frame + 1, len(traj))
                    start_w = 0 if tail_frames is None else max(0, end - tail_frames)
                    seg   = traj[start_w:end]
                    if len(seg) > 1:
                        line.set_data(seg[:, 0], seg[:, 1])
                        line.set_3d_properties(seg[:, 2])
                        line.set_color(color)
                    else:
                        line.set_data([], [])
                        line.set_3d_properties([])
                    if end > 0:
                        dot.set_data([traj[end - 1, 0]], [traj[end - 1, 1]])
                        dot.set_3d_properties([traj[end - 1, 2]])
                        dot.set_color(color)
            status = ' [PAUSED]' if anim_state['paused'] else ''
            tail_info = 'all history' if tail_frames is None else f'tail={args.tail_sec}s ({tail_frames}f)'
            frame_text.set_text(
                f'Frame {frame}/{max_frames - 1}{status}  [{tail_info}]  (Space: pause, Left/Right: step)'
            )
            return lines_left + lines_right + dots_left + dots_right + [frame_text]

        def update(frame):
            if anim_state['paused']:
                return draw_frame(anim_state['current_frame'])
            return draw_frame(frame)

        def on_key(event):
            step = 5  # 左右键每次跳跃帧数
            if event.key == ' ':
                anim_state['paused'] = not anim_state['paused']
                if anim_state['paused']:
                    draw_frame(anim_state['current_frame'])
                    fig.canvas.draw_idle()
            elif event.key == 'right' and anim_state['paused']:
                f = min(anim_state['current_frame'] + step, max_frames - 1)
                draw_frame(f)
                fig.canvas.draw_idle()
            elif event.key == 'left' and anim_state['paused']:
                f = max(anim_state['current_frame'] - step, 0)
                draw_frame(f)
                fig.canvas.draw_idle()

        fig.canvas.mpl_connect('key_press_event', on_key)

        def update_no_repeat(frame):
            result = update(frame)
            if frame == max_frames - 1:
                anim.event_source.stop()
                anim_state['paused'] = True
            return result

        anim = animation.FuncAnimation(fig, update_no_repeat, frames=max_frames,
                                       interval=args.anim_interval, blit=False, repeat=False)
        if args.save:
            anim.save(args.save, writer='pillow', fps=int(1000 / args.anim_interval))
            print(f'已保存动画: {args.save}')
        else:
            plt.show()
    else:
        # 静态模式：一次性绘制所有轨迹
        for i in range(n_ep):
            ax_left.add_collection3d(make_gradient_line_3d(all_left[i], cmap_name=args.cmap))
            ax_right.add_collection3d(make_gradient_line_3d(all_right[i], cmap_name=args.cmap))

            # 叠加一条极低透明度的可拾取线，用于悬浮定位 episode 文件名
            pick_left, = ax_left.plot(all_left[i][:, 0], all_left[i][:, 1], all_left[i][:, 2],
                                      color=(0, 0, 0, 0.001), linewidth=6, picker=6)
            pick_right, = ax_right.plot(all_right[i][:, 0], all_right[i][:, 1], all_right[i][:, 2],
                                        color=(0, 0, 0, 0.001), linewidth=6, picker=6)
            pick_registry[ax_left].append({'pick_artist': pick_left, 'traj': all_left[i]})
            pick_registry[ax_right].append({'pick_artist': pick_right, 'traj': all_right[i]})

        if args.save:
            fig.savefig(args.save, dpi=150, bbox_inches='tight')
            print(f'已保存: {args.save}')
        else:
            plt.show()


if __name__ == '__main__':
    main()
