# ACT 数据检查脚本说明

这个目录包含 ACT HDF5 数据的检查、可视化和轨迹复现脚本。检查和可视化脚本主要面向双臂 HDF5 格式：

```text
episode_000000.hdf5
├── robot_0
│   ├── action
│   └── observations
│       ├── qpos
│       └── images
│           └── front
└── robot_1
    ├── action
    └── observations
        ├── qpos
        └── images
            └── front
```

其中 `action` / `observations/qpos` 通常是 7 维：

```text
x, y, z, roll, pitch, yaw, gripper
```

单位约定：

```text
x/y/z       HDF5 内为米，脚本显示或计算距离时通常转成毫米
rpy         弧度
gripper     0~1，1 表示打开
```

## 脚本总览

```text
TEST_playback_hdf5_dual_images.py              # 双臂 HDF5 图像并排回放
TEST_plot_hdf5_dual_arm_trajectories.py        # 双臂 action/qpos 轨迹 3D 可视化
TEST_check_first_frame_distance.py             # 检查首帧位置与参考点距离
TEST_check_last_frame_distance.py              # 检查末帧位置与参考点距离
TEST_replay_dual_arm_trajectory_from_hdf5.py   # 从 HDF5 复现双臂轨迹，可 dry-run
TEST_replay_single_arm_from_txt_xarm.py        # 从原始 TXT 复现单臂轨迹，xArm 版本
TEST_replay_single_arm_from_txt_startouch.py   # 从原始 TXT 复现单臂轨迹，Startouch 版本
TEST_replay_dual_arm_from_txt_xarm.py          # 从原始 TXT 复现双臂轨迹，xArm 版本
TEST_replay_dual_arm_from_txt_startouch.py     # 从原始 TXT 复现双臂轨迹，Startouch 版本
```

建议检查顺序：

```text
1. 图像回放，确认颜色、视角、帧序正常
2. 首帧/末帧距离检查，确认起点/终点是否异常
3. 3D 轨迹可视化，确认轨迹空间分布和离群 episode
4. dry-run 轨迹复现，确认动作转换数值合理
5. 真机复现，仅在安全确认后执行
```

## 1. 双臂图像回放

脚本：

```text
TEST_playback_hdf5_dual_images.py
```

作用：读取双臂 HDF5 中的两路图像：

```text
robot_0/observations/images/front
robot_1/observations/images/front
```

并排显示，用于检查：

- 图像是否正常写入。
- RGB/BGR 颜色是否正确。
- 左右相机是否对应正确。
- 帧数是否一致。
- 图像增强后是否过曝、偏色或过锐。

### 单文件回放

```bash
python tool/data_check/TEST_playback_hdf5_dual_images.py \
  /path/to/hdf5_dir/episode_000000.hdf5 \
  --fps 20 \
  --scale 1.0
```

### 目录模式

```bash
python tool/data_check/TEST_playback_hdf5_dual_images.py \
  /path/to/hdf5_dir \
  --fps 20 \
  --index 0
```

循环播放目录内文件：

```bash
python tool/data_check/TEST_playback_hdf5_dual_images.py \
  /path/to/hdf5_dir \
  --fps 20 \
  --loop
```

### 参数说明

```text
input       HDF5 文件或目录
--fps       回放帧率，默认 20
--scale     显示缩放比例，默认 1.0
--bgr       HDF5 中图像为 BGR 时打开；默认按 RGB 显示
--loop      目录模式下循环播放
--index     目录模式下起始文件索引
```

### 窗口快捷键

```text
Space       暂停/继续
Left        上一帧
Right       下一帧
r           回到开头
e           跳到末尾
q / Esc     退出当前文件
```

注意：

- 如果颜色明显反了，试试加 `--bgr`。
- 这个脚本只识别双臂分组格式；单臂根目录格式不会播放。

## 2. 双臂 3D 轨迹可视化

脚本：

```text
TEST_plot_hdf5_dual_arm_trajectories.py
```

作用：读取指定 episode 范围内的双臂 `action` 或 `qpos`，绘制左右臂 xyz 轨迹。轨迹会从米转为毫米显示。

适合检查：

- 是否存在明显飞点或离群轨迹。
- 左右臂轨迹是否在预期工作空间内。
- 坐标变换后初始点是否聚集在预期位置。
- 裁剪/补帧后轨迹末端是否异常。

### 静态轨迹图

```bash
python tool/data_check/TEST_plot_hdf5_dual_arm_trajectories.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258
```

保存图片：

```bash
python tool/data_check/TEST_plot_hdf5_dual_arm_trajectories.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258 \
  --save /path/to/trajectory_check.png
```

### 使用 qpos 而不是 action

```bash
python tool/data_check/TEST_plot_hdf5_dual_arm_trajectories.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258 \
  --use_qpos
```

### 动画模式

```bash
python tool/data_check/TEST_plot_hdf5_dual_arm_trajectories.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258 \
  --animate \
  --anim_interval 30 \
  --tail_sec 1.0
```

保存动画：

```bash
python tool/data_check/TEST_plot_hdf5_dual_arm_trajectories.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258 \
  --animate \
  --save /path/to/trajectory.gif
```

### 参数说明

```text
--hdf5_dir        HDF5 文件目录
--range           episode 范围，例如 0-258，含两端
--use_qpos        使用 observations/qpos，而不是 action
--cmap            颜色映射，默认 viridis
--save            保存图片或动画路径；不指定则弹窗显示
--animate         动态播放轨迹
--anim_interval   动画帧间隔，单位 ms
--tail_sec        动画尾迹时长；0 表示保留全部历史
```

### 交互说明

静态模式：

- 鼠标悬停轨迹时，会高亮同一 episode 的左右臂轨迹并显示文件名。
- 鼠标滚轮可以缩放当前 3D 子图。

动画模式：

```text
Space       暂停/继续
Left        暂停状态下后退若干帧
Right       暂停状态下前进若干帧
```

注意：

- 图中默认标记了 xArm 双臂初始位置 `[250,-200,145]` 和 `[250,200,145]`，单位 mm。如果换成 startouch 或其他硬件，需要自行调整脚本里的初始标记。
- 这个脚本当前只支持双臂分组格式。

## 3. 首帧距离检查

脚本：

```text
TEST_check_first_frame_distance.py
```

作用：检查指定 episode 范围内，首帧 robot_0 / robot_1 的 xyz 与参考位置的欧氏距离。

适合检查：

- episode 起始位姿是否一致。
- 是否有采集前未回 home 的数据。
- 坐标变换后起点是否落在预期参考点附近。

### 示例

```bash
python tool/data_check/TEST_check_first_frame_distance.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258 \
  --ref0 250 -200 145 \
  --ref1 250 200 145 \
  --sort_by_dist
```

使用 `qpos` 而不是 `action`：

```bash
python tool/data_check/TEST_check_first_frame_distance.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258 \
  --ref0 250 -200 145 \
  --ref1 250 200 145 \
  --use_qpos \
  --sort_by_dist
```

### 参数说明

```text
--hdf5_dir       HDF5 文件目录
--range          episode 范围，例如 0-258，含两端
--ref0           robot_0 首帧参考位置，单位 mm
--ref1           robot_1 首帧参考位置，单位 mm
--use_qpos       使用 observations/qpos，而不是 action
--sort_by_dist   按最大距离从大到小排序
```

输出内容：

```text
episode id
robot_0 首帧 xyz 和距离
robot_1 首帧 xyz 和距离
均值 / 最大 / 最小 / 标准差
超过 10 / 30 / 50 mm 的 episode 数
```

注意：

- HDF5 中 xyz 是米，脚本内部会乘以 `1000` 转成毫米。
- 默认参考点是 xArm 双臂位置。如果是 startouch 或其他机械臂，请用实际参考点替换。
- 当前脚本只读取双臂分组格式。

## 4. 末帧距离检查

脚本：

```text
TEST_check_last_frame_distance.py
```

作用：检查指定 episode 范围内，末帧 robot_0 / robot_1 的 xyz 与参考位置的距离。

适合检查：

- 任务结束位置是否稳定。
- 裁剪到固定长度后末帧是否重复到了异常位置。
- 是否有执行失败或提前停止的数据。

### 示例

```bash
python tool/data_check/TEST_check_last_frame_distance.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258 \
  --ref0 250 -200 145 \
  --ref1 250 200 145 \
  --sort_by_dist
```

使用 `qpos`：

```bash
python tool/data_check/TEST_check_last_frame_distance.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-258 \
  --ref0 250 -200 145 \
  --ref1 250 200 145 \
  --use_qpos \
  --sort_by_dist
```

### 参数说明

```text
--hdf5_dir       HDF5 文件目录
--range          episode 范围，例如 0-258，含两端
--ref0           robot_0 末帧参考位置，单位 mm
--ref1           robot_1 末帧参考位置，单位 mm
--use_qpos       使用 observations/qpos，而不是 action
--sort_by_dist   按最大距离从大到小排序
```

注意：

- 和首帧检查一样，脚本内部将米转为毫米。
- 如果希望同时按首帧和末帧筛选数据，可使用数据转换目录中的 `CONVERSION_filter_hdf5_by_distance.py`。

## 5. 双臂轨迹复现

脚本：

```text
TEST_replay_dual_arm_trajectory_from_hdf5.py
```

作用：从 HDF5 中读取双臂 `action` 或 `qpos`，转换为 xArm TCP 位姿和 Robotiq 夹爪命令，按帧发送给双臂。也支持 `--dry_run` 只打印动作，不连接真机。

读取路径：

```text
robot_0/action
robot_1/action
```

或使用：

```text
robot_0/observations/qpos
robot_1/observations/qpos
```

动作转换：

```text
x/y/z:    米 -> 毫米
rpy:      弧度 -> 度
gripper:  0~1 -> Robotiq 0~255, int((1 - gripper) * 255)
```

### 强烈建议先 dry-run

```bash
python tool/data_check/TEST_replay_dual_arm_trajectory_from_hdf5.py \
  --hdf5 /path/to/hdf5_dir/episode_000000.hdf5 \
  --dry_run \
  --step_interval 10 \
  --max_steps 100
```

目录 dry-run：

```bash
python tool/data_check/TEST_replay_dual_arm_trajectory_from_hdf5.py \
  --hdf5 /path/to/hdf5_dir \
  --dry_run \
  --step_interval 10 \
  --max_steps 100
```

### 显示图像并 dry-run 不支持

`--dry_run` 模式只打印前几步动作，不进入图像显示/真机执行流程。如果要边复现边显示图像，需要去掉 `--dry_run`，并确认真机安全。

### 真机复现

```bash
python tool/data_check/TEST_replay_dual_arm_trajectory_from_hdf5.py \
  --robot0_ip 192.168.1.217 \
  --robot1_ip 192.168.1.240 \
  --hdf5 /path/to/hdf5_dir/episode_000000.hdf5 \
  --step_interval 10 \
  --dt 0.02 \
  --show_images
```

使用 `qpos` 复现：

```bash
python tool/data_check/TEST_replay_dual_arm_trajectory_from_hdf5.py \
  --robot0_ip 192.168.1.217 \
  --robot1_ip 192.168.1.240 \
  --hdf5 /path/to/hdf5_dir/episode_000000.hdf5 \
  --use_qpos \
  --step_interval 10
```

不发送夹爪命令：

```bash
python tool/data_check/TEST_replay_dual_arm_trajectory_from_hdf5.py \
  --robot0_ip 192.168.1.217 \
  --robot1_ip 192.168.1.240 \
  --hdf5 /path/to/hdf5_dir/episode_000000.hdf5 \
  --no_gripper
```

### 参数说明

```text
--robot0_ip       左臂 IP
--robot1_ip       右臂 IP
--hdf5            HDF5 文件或目录
--use_qpos        使用 observations/qpos，而不是 action
--dt              每步发送间隔，单位秒
--no_gripper      不发送夹爪命令
--dry_run         只打印动作，不连接机器人
--max_steps       最大复现帧数
--step_interval   每隔多少帧执行一次
--show_images     复现时同步显示 HDF5 中的双臂图像
--image_scale     图像显示缩放比例
```

### 安全注意事项

真机复现会直接控制双臂运动，请务必先确认：

- 已经用 `--dry_run` 检查动作数值。
- 起始姿态和 HDF5 首帧接近。
- 轨迹没有明显飞点或超出工作空间。
- `step_interval` 不要一开始设太小，建议先用 10 或更大。
- `dt` 可以先设大一点，低速验证。
- 急停可用，机械臂周围无人和障碍物。
- 当前脚本是 xArm/Robotiq 版本，不适用于 Startouch。

## 6. 原始 TXT 轨迹复现

以下四个脚本不读取 HDF5，而是直接读取原始数据中的：

```text
Merged_Trajectory/merged_trajectory.txt
Clamp_Data/clamp_data_tum.txt
```

`merged_trajectory.txt` 每行 8 列：

```text
timestamp  x_m  y_m  z_m  qx  qy  qz  qw
```

`clamp_data_tum.txt` 每行 2 列：

```text
timestamp  clamp_value
```

坐标变换逻辑与 `CONVERSION_data_process_tcp_step1.py` 保持一致：

```text
p_base = base_origin + p_local
R_base = R_local @ R_base_frame
```

其中 `base_pose` / `left_base_pose` / `right_base_pose` 都是：

```text
x y z roll pitch yaw
```

`xyz` 单位为米，`rpy` 单位为度。

### 6.1 单臂 xArm 原始 TXT replay

脚本：

```text
TEST_replay_single_arm_from_txt_xarm.py
```

作用：读取单臂 `merged_trajectory.txt`，转换为 xArm TCP 位姿：

```text
位置：m -> mm
姿态：quat -> rpy(deg)
夹爪：传感器值 -> Robotiq 0~255
```

先 dry-run：

```bash
python tool/data_check/TEST_replay_single_arm_from_txt_xarm.py \
  --traj /path/to/session/Merged_Trajectory/merged_trajectory.txt \
  --clamp /path/to/session/Clamp_Data/clamp_data_tum.txt \
  --base_pose 0.47 0.0 0.145 180 -90 0 \
  --dry_run \
  --max_steps 100
```

真机复现：

```bash
python tool/data_check/TEST_replay_single_arm_from_txt_xarm.py \
  --robot_ip 192.168.1.238 \
  --traj /path/to/session/Merged_Trajectory/merged_trajectory.txt \
  --clamp /path/to/session/Clamp_Data/clamp_data_tum.txt \
  --base_pose 0.47 0.0 0.145 180 -90 0 \
  --step_interval 1 \
  --speed_rate 1.0
```

常用参数：

```text
--robot_ip              xArm IP 地址
--traj                  merged_trajectory.txt 路径
--clamp                 clamp_data_tum.txt 路径，不存在时跳过夹爪
--base_pose             单臂基座/回 Home 位姿
--gripper_open_val      原始传感器值对应完全打开
--gripper_closed_val    原始传感器值对应完全闭合
--step_interval         抽帧间隔
--speed_rate            回放倍速
--dry_run               只打印，不连接真机
```

### 6.2 单臂 Startouch 原始 TXT replay

脚本：

```text
TEST_replay_single_arm_from_txt_startouch.py
```

作用：读取单臂 `merged_trajectory.txt`，转换为 Startouch `_raw` 控制接口需要的：

```text
pos:   [x, y, z]，单位米
euler: [roll, pitch, yaw]，单位弧度
grip:  0~1，0=闭合，1=打开
```

运行前需要保证 `startouchclass` 可导入，例如：

```bash
export PYTHONPATH=/Users/alanliu/openpi_depth/startouch_sdk/interface_py:$PYTHONPATH
```

先 dry-run：

```bash
python tool/data_check/TEST_replay_single_arm_from_txt_startouch.py \
  --traj /path/to/session/Merged_Trajectory/merged_trajectory.txt \
  --clamp /path/to/session/Clamp_Data/clamp_data_tum.txt \
  --base_pose 0.3 0.0 0.16 0 0 0 \
  --dry_run \
  --max_steps 100
```

真机复现：

```bash
python tool/data_check/TEST_replay_single_arm_from_txt_startouch.py \
  --can_interface can0 \
  --traj /path/to/session/Merged_Trajectory/merged_trajectory.txt \
  --clamp /path/to/session/Clamp_Data/clamp_data_tum.txt \
  --base_pose 0.3 0.0 0.16 0 0 0 \
  --step_interval 2 \
  --speed_rate 1.0
```

常用参数：

```text
--can_interface         Startouch CAN 接口
--enable_fd             启用 CAN FD
--traj                  merged_trajectory.txt 路径
--clamp                 clamp_data_tum.txt 路径，不存在时跳过夹爪
--base_pose             单臂基座/回初始位姿
--step_interval         抽帧间隔
--speed_rate            回放倍速
--dry_run               只打印，不连接真机
```

### 6.3 双臂 xArm 原始 TXT replay

脚本：

```text
TEST_replay_dual_arm_from_txt_xarm.py
```

作用：读取原始双臂 session 下的左右臂 TXT 数据，以左臂时间戳为 master，将右臂轨迹和左右夹爪按时间戳对齐后同步发送给两台 xArm。

推荐直接传入 session 根目录：

```bash
python tool/data_check/TEST_replay_dual_arm_from_txt_xarm.py \
  --session /path/to/session_xxxxxx \
  --dry_run \
  --max_steps 100
```

也可以手动指定左右臂文件：

```bash
python tool/data_check/TEST_replay_dual_arm_from_txt_xarm.py \
  --left_traj /path/to/left_hand_xxx/Merged_Trajectory/merged_trajectory.txt \
  --right_traj /path/to/right_hand_xxx/Merged_Trajectory/merged_trajectory.txt \
  --left_clamp /path/to/left_hand_xxx/Clamp_Data/clamp_data_tum.txt \
  --right_clamp /path/to/right_hand_xxx/Clamp_Data/clamp_data_tum.txt \
  --dry_run
```

真机复现：

```bash
python tool/data_check/TEST_replay_dual_arm_from_txt_xarm.py \
  --robot0_ip 192.168.1.217 \
  --robot1_ip 192.168.1.240 \
  --session /path/to/session_xxxxxx \
  --left_base_pose 0.25 -0.2 0.145 180 -90 0 \
  --right_base_pose 0.25 0.2 0.145 180 -90 0 \
  --step_interval 1 \
  --speed_rate 1.0
```

常用参数：

```text
--session               原始双臂 session 根目录
--left_traj             左臂 merged_trajectory.txt，手动模式使用
--right_traj            右臂 merged_trajectory.txt，手动模式使用
--left_clamp            左臂 clamp_data_tum.txt
--right_clamp           右臂 clamp_data_tum.txt
--left_base_pose        左臂基座/回 Home 位姿
--right_base_pose       右臂基座/回 Home 位姿
--gripper_open_val      原始传感器值对应完全打开
--gripper_closed_val    原始传感器值对应完全闭合
--no_gripper            禁用左右夹爪控制
```

### 6.4 双臂 Startouch 原始 TXT replay

脚本：

```text
TEST_replay_dual_arm_from_txt_startouch.py
```

作用：读取原始双臂 session 下的左右臂 TXT 数据，以左臂时间戳为 master，将右臂轨迹和左右夹爪按时间戳对齐后同步发送给两台 Startouch。

先 dry-run：

```bash
python tool/data_check/TEST_replay_dual_arm_from_txt_startouch.py \
  --session /path/to/session_xxxxxx \
  --left_base_pose 0.3 -0.2 0.16 0 0 0 \
  --right_base_pose 0.3 0.2 0.16 0 0 0 \
  --dry_run \
  --max_steps 100
```

真机复现：

```bash
python tool/data_check/TEST_replay_dual_arm_from_txt_startouch.py \
  --left_can_interface can0 \
  --right_can_interface can1 \
  --startouch_sdk_path /Users/alanliu/openpi_depth/startouch_sdk/interface_py \
  --session /path/to/session_xxxxxx \
  --left_base_pose 0.3 -0.2 0.16 0 0 0 \
  --right_base_pose 0.3 0.2 0.16 0 0 0 \
  --step_interval 2 \
  --speed_rate 1.0
```

常用参数：

```text
--left_can_interface    左臂 CAN 接口
--right_can_interface   右臂 CAN 接口
--enable_fd             启用 CAN FD
--startouch_sdk_path    startouch_sdk/interface_py 路径
--session               原始双臂 session 根目录
--left_base_pose        左臂基座/回初始位姿
--right_base_pose       右臂基座/回初始位姿
--no_gripper            禁用左右夹爪控制
```

注意：

- 双臂 TXT replay 默认使用左臂时间戳作为 master，右臂用最近时间戳对齐。
- Startouch 双臂默认 `left_base_pose/right_base_pose` 只是参考值，实际使用前请按硬件标定修改。
- 所有真机 replay 都建议先 `--dry_run --max_steps 100`，确认 xyz/rpy/gripper 数值合理后再去掉 `--dry_run`。

## 常见检查组合

### 检查一批双臂数据是否适合训练

```bash
# 1. 看图像
python tool/data_check/TEST_playback_hdf5_dual_images.py /path/to/hdf5_dir --fps 20 --index 0

# 2. 看首帧起点偏差
python tool/data_check/TEST_check_first_frame_distance.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-999 \
  --ref0 250 -200 145 \
  --ref1 250 200 145 \
  --sort_by_dist

# 3. 看末帧偏差
python tool/data_check/TEST_check_last_frame_distance.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-999 \
  --ref0 250 -200 145 \
  --ref1 250 200 145 \
  --sort_by_dist

# 4. 看轨迹空间分布
python tool/data_check/TEST_plot_hdf5_dual_arm_trajectories.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-999 \
  --save /path/to/trajectory_check.png
```

### 检查 action 和 qpos 是否一致

分别运行轨迹图：

```bash
python tool/data_check/TEST_plot_hdf5_dual_arm_trajectories.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-100 \
  --save /path/to/action_traj.png

python tool/data_check/TEST_plot_hdf5_dual_arm_trajectories.py \
  --hdf5_dir /path/to/hdf5_dir \
  --range 0-100 \
  --use_qpos \
  --save /path/to/qpos_traj.png
```

如果使用过 `--align_next_state`，`action` 和 `qpos` 会错一帧，这是预期行为。

## 当前限制

- HDF5 检查/可视化脚本目前主要支持双臂分组 HDF5。
- 单臂根目录 HDF5 格式 `/action` 和 `/observations/qpos` 暂未在检查/可视化脚本中完整支持。
- HDF5 真机复现脚本目前是 xArm + Robotiq 版本；原始 TXT replay 已提供 xArm 和 Startouch 的单臂/双臂版本。
- 首帧/末帧距离脚本默认参考位置是 xArm 双臂 home 点，换硬件时需要手动传入参考位置。

## 故障排查

### 报 KeyError: robot_0/action

说明输入不是双臂分组格式，或者 HDF5 还没有经过正确转换。检查 HDF5 结构：

```bash
python - <<'PY'
import h5py
path = '/path/to/episode_000000.hdf5'
with h5py.File(path, 'r') as f:
    def visit(name, obj):
        print(name, getattr(obj, 'shape', ''))
    f.visititems(visit)
PY
```

### 图像颜色偏蓝/偏红

`TEST_playback_hdf5_dual_images.py` 默认按 RGB 显示。如果数据实际是 BGR，增加：

```bash
--bgr
```

### 距离全部差很多

常见原因：

- 参考点单位传错，脚本要求 `mm`。
- 数据还没经过 `CONVERSION_data_process_tcp_step1.py`，坐标系与参考点不一致。
- `ROBOT_CONFIGS` 中 base 配置不匹配真实硬件。
- 用了 `action`，但你想检查的是 `qpos`，需要加 `--use_qpos`。

### 轨迹图看起来很扁或比例怪

Matplotlib 3D 默认显示比例不一定等距。可以重点看数值范围和离群趋势，必要时保存图片后对照首末帧距离检查结果。

### 真机复现动作太快

先增大：

```text
--step_interval
--dt
```

例如：

```bash
--step_interval 20 --dt 0.05
```

确认安全后再逐步接近真实频率。
