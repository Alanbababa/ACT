# ACT 数据转换流程说明

这个目录包含 ACT 训练数据从原始采集包到可训练 HDF5 数据集的转换脚本。整体流程可以分为主流程和可选辅助流程。

推荐主流程：

```text
原始数据包
  -> CONVERSION_filter.py
  -> CONVERSION_raw2hdf5.py
  -> CONVERSION_fixlen_hdf5.py
  -> CONVERSION_data_process_tcp_step1.py
  -> ACT 训练目录
```

可选辅助流程：

```text
CONVERSION_compute_all_sessions_relative.py      # 双臂相对位姿，通常在 raw2hdf5 前运行
CONVERSION_filter_hdf5_by_distance.py            # 双臂 HDF5 首末帧距离筛选
CONVERSION_enhance_hdf5_images.py                # 图像增强，可单臂/双臂
```

## 数据格式约定

### 单臂 HDF5

`CONVERSION_raw2hdf5.py` 的单臂输出是根目录格式：

```text
episode_000000.hdf5
├── action                         # (T, 7) 或 (T, 8)
└── observations
    ├── qpos                       # (T, 7) 或 (T, 8)
    └── images
        └── front                  # (T, H, W, 3)
```

如果运行 `CONVERSION_raw2hdf5.py --quat_to_rpy`，`qpos/action` 为：

```text
xyz + rpy + clamp                  # 7 维
```

否则默认是：

```text
xyz + quat_xyzw + clamp            # 8 维
```

当前单臂 ACT 训练配置使用 7 维 `xyz+rpy+gripper`，因此建议单臂转换时使用 `--quat_to_rpy`。

### 双臂 HDF5

双臂输出按机械臂分组：

```text
episode_000000.hdf5
├── robot_0
│   ├── action
│   └── observations
│       ├── qpos
│       ├── images
│       │   └── front
│       └── T_left_to_right_9d      # 可选
└── robot_1
    ├── action
    └── observations
        ├── qpos
        ├── images
        │   └── front
        └── T_right_to_left_9d      # 可选
```

约定：

```text
robot_0 = left arm / left camera
robot_1 = right arm / right camera
```

## 推荐目录结构

可以按阶段保存输出，便于回溯：

```text
TaskRoot/
├── pass_packages/                  # filter 输出
├── hdf5_raw/                       # raw2hdf5 输出
├── hdf5_fixlen/                    # fixlen 输出，或原地改写
├── hdf5_tcp/                       # tcp step1 输出
├── hdf5_filtered/                  # 可选距离筛选输出
└── hdf5_enhanced/                  # 可选图像增强输出
```

## 1. 过滤 PASS 数据

脚本：

```text
CONVERSION_filter.py
```

作用：从一个或多个原始数据包来源中读取评估 CSV，只拷贝指定任务编号且状态为 `PASS` 的 session。

输入要求：

```text
source_dir/
├── output/
│   └── baseline0_evaluation_summary.csv
└── 日期或任务子目录/
    └── .../task_xxxH003_xxx/session_xxx
```

示例：

```bash
python tool/data_conversion/CONVERSION_filter.py \
  --source-dirs /path/to/source_a /path/to/source_b \
  --task-suffix H003 \
  --pass-dir /path/to/TaskRoot/pass_packages \
  --status-column baseline0 \
  --csv-filename baseline0_evaluation_summary.csv
```

输出：

```text
/path/to/TaskRoot/pass_packages/
└── .../task_xxxH003_xxx/session_xxx
```

说明：

- 只拷贝目标任务编号中状态为 `PASS` 的 session。
- 目标任务但 `FAIL` 的数据只打印，不拷贝。
- 非目标任务只打印，不拷贝。
- 输出会尽量保留来源中的相对目录结构，避免多来源数据重名。

## 2. 可选：生成双臂相对位姿

脚本：

```text
CONVERSION_compute_all_sessions_relative.py
```

作用：为双臂原始 session 计算左右设备之间的相对位姿，并写到 session 根目录下。`CONVERSION_raw2hdf5.py` 会读取这些 txt 文件并转成 HDF5 内的 9D 相对位姿。

通常运行时机：

```text
CONVERSION_filter.py 之后
CONVERSION_raw2hdf5.py 之前
```

输出文件：

```text
session_xxx/
├── relative_transforms_left_to_right.txt
└── relative_transforms_right_to_left.txt
```

示例：

```bash
python tool/data_conversion/CONVERSION_compute_all_sessions_relative.py \
  --data_root /path/to/TaskRoot/pass_packages
```

如果已有 JSON session 列表：

```bash
python tool/data_conversion/CONVERSION_compute_all_sessions_relative.py \
  --json_file /path/to/passed_sessions_both_hands.json \
  --task_id 20251231H003
```

注意：

- 该脚本只对双臂数据有意义。
- 当前脚本中固定偏移 `fixed_offset = [0, 0.5, 0]`，代表左手相对右手的偏移。不同硬件摆位需要按实际标定修改。
- `CONVERSION_raw2hdf5.py` 读取这些 txt 后，会把四元数相对姿态转换成 `translation(3) + rot6d(6)`，写入 `T_left_to_right_9d` / `T_right_to_left_9d`。

## 3. 原始数据转 HDF5

脚本：

```text
CONVERSION_raw2hdf5.py
```

作用：

- 递归扫描 `session*` 目录。
- 自动检测单臂或双臂 session。
- 按目标频率对齐轨迹、夹爪和视频帧。
- 写出 ACT 可读取的 HDF5。

### 单臂原始目录识别

只要 session 根目录下存在 `RGB_Images`，脚本会识别为单臂：

```text
session_xxx/
├── RGB_Images/
│   ├── video.mp4
│   └── timestamps.csv
├── Clamp_Data/
│   └── clamp.csv 或 clamp_data_tum.txt
└── Merged_Trajectory/
    └── merged_trajectory.csv 或 merged_trajectory.txt
```

### 双臂原始目录识别

session 下同时存在 `left_hand*` 和 `right_hand*` 子目录时识别为双臂：

```text
session_xxx/
├── left_hand_xxx/
│   ├── RGB_Images/
│   ├── Clamp_Data/
│   └── Merged_Trajectory/
└── right_hand_xxx/
    ├── RGB_Images/
    ├── Clamp_Data/
    └── Merged_Trajectory/
```

### 常用命令

单臂，输出 224 RGB，7 维 rpy：

```bash
python tool/data_conversion/CONVERSION_raw2hdf5.py \
  --task_root /path/to/TaskRoot/pass_packages \
  --output /path/to/TaskRoot/hdf5_raw \
  --frequency 20 \
  --traj_source merge \
  --resize_image \
  --resize_image_size 224 \
  --bgr_to_rgb \
  --quat_to_rpy \
  --num_workers 8
```

双臂，输出 224 RGB，7 维 rpy：

```bash
python tool/data_conversion/CONVERSION_raw2hdf5.py \
  --task_root /path/to/TaskRoot/pass_packages \
  --output /path/to/TaskRoot/hdf5_raw \
  --frequency 20 \
  --traj_source merge \
  --resize_image \
  --resize_image_size 224 \
  --bgr_to_rgb \
  --quat_to_rpy \
  --num_workers 8
```

主要参数：

```text
--task_root          原始 session 根目录，会递归扫描 session*
--output             HDF5 输出目录
--frequency          目标频率，支持 20/30/60
--camera_names       写入 HDF5 的相机名，默认 front
--traj_source        轨迹来源：merge/slam/vive，默认 merge
--resize_image       写入前缩放图像
--resize_image_size  缩放目标边长，默认 224
--bgr_to_rgb         OpenCV 读出 BGR 后转 RGB，训练/推理通常建议打开
--quat_to_rpy        将四元数转为 rpy，输出 7 维
--align_next_state   action[t] = qpos[t+1]
--num_workers        并行进程数
```

注意：

- 当前 ACT 单臂/双臂训练配置默认使用 `xyz+rpy+gripper`，建议始终加 `--quat_to_rpy`。
- OpenCV 读取视频默认是 BGR，如果训练和推理按 RGB 使用，建议加 `--bgr_to_rgb`。
- `--align_next_state` 的语义是让当前观测对应下一时刻动作。当前代码中双臂分支已处理该逻辑；单臂分支如要依赖该功能，请先确认代码是否已同步支持。
- 如果在 raw2hdf5 前运行过相对位姿生成脚本，双臂输出中会额外包含 `T_left_to_right_9d` / `T_right_to_left_9d`。

## 4. 统一每条 HDF5 的帧数

脚本：

```text
CONVERSION_fixlen_hdf5.py
```

作用：将每个 `episode_*.hdf5` 的所有时序数据统一为固定长度。

处理方式：

```text
长度 > target_len：裁剪到 target_len
长度 < target_len：重复最后一帧补齐
```

作用字段：

```text
action
observations/qpos
observations/images/*
observations/T_left_to_right_9d
observations/T_right_to_left_9d
```

示例：

```bash
python tool/data_conversion/CONVERSION_fixlen_hdf5.py \
  --root /path/to/TaskRoot/hdf5_raw \
  --target-len 310 \
  --workers 8
```

默认会原地改写，并保留 `.bak` 备份：

```text
episode_000000.hdf5
episode_000000.hdf5.bak
```

不保留备份：

```bash
python tool/data_conversion/CONVERSION_fixlen_hdf5.py \
  --root /path/to/TaskRoot/hdf5_raw \
  --target-len 310 \
  --workers 8 \
  --no-backup
```

注意：

- ACT 当前数据集加载逻辑要求 episode 长度一致，因此这一步是主流程必需步骤。
- `target_len` 要和训练配置中的 `episode_len` 保持一致，例如 `config/config.py` 里是 `310`，这里也应使用 `310`。
- 如果保留 `.bak`，训练脚本会跳过 `.bak` 文件。

## 5. 夹爪归一化和坐标变换

脚本：

```text
CONVERSION_data_process_tcp_step1.py
```

作用：

- 对 qpos/action 的位置姿态做坐标变换。
- 将夹爪原始值归一化。
- 单臂保持根目录格式，双臂保持 `robot_0/robot_1` 分组格式。
- `action` 默认由处理后的 `qpos` 复制生成。

### 顶部配置

脚本顶部的 `ROBOT_CONFIGS` 和 `MAX_GRIPPER` 需要按硬件修改。

双臂 xArm 示例：

```python
ROBOT_CONFIGS = {
    'robot_0': {
        'base_x': 0.250,
        'base_y': -0.200,
        'base_z': 0.145,
        'base_euler_deg': [180, -90, 0],
    },
    'robot_1': {
        'base_x': 0.250,
        'base_y': 0.200,
        'base_z': 0.145,
        'base_euler_deg': [180, -90, 0],
    }
}
MAX_GRIPPER = 88.0
```

单臂 startouch，如果原始 `xyzrpy = [0.3, 0, 0.16, 0, 0, 0]`，可写成：

```python
ROBOT_CONFIGS = {
    'robot_0': {
        'base_x': 0.300,
        'base_y': 0.000,
        'base_z': 0.160,
        'base_euler_deg': [0, 0, 0],
    }
}
MAX_GRIPPER = 1.0
```

说明：

- 单臂分支内部会以 `robot_0` 配置处理根目录单臂 HDF5。
- `base_euler_deg` 单位是度，不是弧度。
- `MAX_GRIPPER` 必须匹配原始 HDF5 的夹爪单位：
  - xArm/Robotiq 宽度如果是 `0~88`，用 `88.0`。
  - startouch 如果已经是 `0~1`，用 `1.0`。

### 命令示例

```bash
python tool/data_conversion/CONVERSION_data_process_tcp_step1.py \
  --input_dir /path/to/TaskRoot/hdf5_raw \
  --output_dir /path/to/TaskRoot/hdf5_tcp \
  --input_pose_format rpy
```

参数：

```text
--input_dir           输入 HDF5 目录
--output_dir          输出 HDF5 目录
--input_pose_format   auto/quat/rpy
```

建议：

- 如果 raw2hdf5 使用了 `--quat_to_rpy`，这里使用 `--input_pose_format rpy`。
- 如果 raw2hdf5 没有使用 `--quat_to_rpy`，这里使用 `--input_pose_format quat` 或 `auto`。
- 单臂输出结构仍为 `/action` 与 `/observations/...`。
- 双臂输出结构仍为 `/robot_0/...` 与 `/robot_1/...`。

## 6. 可选：按首末帧距离筛选 HDF5

脚本：

```text
CONVERSION_filter_hdf5_by_distance.py
```

作用：按首帧和末帧的机械臂末端位置距离参考点的距离筛选 episode。

当前脚本按双臂格式读取：

```text
robot_0/action 或 robot_0/observations/qpos
robot_1/action 或 robot_1/observations/qpos
```

因此当前版本主要适用于双臂数据。

示例：

```bash
python tool/data_conversion/CONVERSION_filter_hdf5_by_distance.py \
  --hdf5_dir /path/to/TaskRoot/hdf5_tcp \
  --output_dir /path/to/TaskRoot/hdf5_filtered \
  --range 0-999 \
  --ref0 250 -200 145 \
  --ref1 250 200 145 \
  --ref0_last 250 -200 145 \
  --ref1_last 250 200 145 \
  --first_thresh 30 \
  --last_thresh 50 \
  --rename_seq
```

试运行：

```bash
python tool/data_conversion/CONVERSION_filter_hdf5_by_distance.py \
  --hdf5_dir /path/to/TaskRoot/hdf5_tcp \
  --output_dir /path/to/TaskRoot/hdf5_filtered \
  --range 0-999 \
  --dry_run
```

参数说明：

```text
--ref0 / --ref1             首帧 robot_0 / robot_1 参考位置，单位 mm
--ref0_last / --ref1_last   末帧参考位置，单位 mm
--first_thresh              首帧距离阈值，单位 mm
--last_thresh               末帧距离阈值，单位 mm
--use_qpos                  使用 observations/qpos，而不是 action
--rename_seq                复制后从 episode_000000.hdf5 重新连续编号
--dry_run                   只打印筛选结果，不复制
```

注意：

- 这个脚本内部把 HDF5 中的米乘以 `1000` 转为毫米后比较。
- 如果在 `CONVERSION_data_process_tcp_step1.py` 后运行，参考点应使用坐标变换后的坐标系。
- 如果在 step1 前运行，参考点应使用 raw2hdf5 输出的原始坐标系。

## 7. 可选：图像增强

脚本：

```text
CONVERSION_enhance_hdf5_images.py
```

作用：增强 HDF5 中所有 4 维图像数据集，例如：

```text
observations/images/front
robot_0/observations/images/front
robot_1/observations/images/front
```

增强内容：

```text
Gamma 校正
CLAHE 对比度增强
Unsharp Mask 锐化
```

处理整个目录：

```bash
python tool/data_conversion/CONVERSION_enhance_hdf5_images.py \
  --input /path/to/TaskRoot/hdf5_tcp \
  --output /path/to/TaskRoot/hdf5_enhanced \
  --num_workers 8
```

只处理指定 episode 范围，并输出 original + enhanced 交替编号：

```bash
python tool/data_conversion/CONVERSION_enhance_hdf5_images.py \
  --input /path/to/TaskRoot/hdf5_tcp \
  --output /path/to/TaskRoot/hdf5_augmix \
  --ranges 0,29 100,129 300,329 \
  --num_workers 8
```

可调参数：

```text
--no_clahe
--no_gamma
--no_sharpen
--clahe_clip
--clahe_tile
--gamma
--sharpen_sigma
--sharpen_strength
--bgr
```

注意：

- 默认按 RGB 图像处理；如果 HDF5 中图像是 BGR，使用 `--bgr`。
- 如果训练数据使用了增强，真机推理时最好保持同样的图像预处理。现有 rollout 脚本中有对应的 `enhance_image_224` 逻辑，可按需要打开。
- 指定 `--ranges` 时，每个被选中的 episode 会输出两份：原始和增强，且重新连续编号。

## 一套完整命令示例

### 单臂 ACT 数据

```bash
# 1. 过滤 PASS
python tool/data_conversion/CONVERSION_filter.py \
  --source-dirs /path/to/raw_package \
  --task-suffix H003 \
  --pass-dir /path/to/TaskRoot/pass_packages

# 2. raw -> hdf5，单臂建议输出 rpy 7 维
python tool/data_conversion/CONVERSION_raw2hdf5.py \
  --task_root /path/to/TaskRoot/pass_packages \
  --output /path/to/TaskRoot/hdf5_raw \
  --frequency 20 \
  --traj_source merge \
  --resize_image \
  --resize_image_size 224 \
  --bgr_to_rgb \
  --quat_to_rpy \
  --num_workers 8

# 3. 统一长度
python tool/data_conversion/CONVERSION_fixlen_hdf5.py \
  --root /path/to/TaskRoot/hdf5_raw \
  --target-len 310 \
  --workers 8

# 4. 夹爪归一化 + 坐标变换
python tool/data_conversion/CONVERSION_data_process_tcp_step1.py \
  --input_dir /path/to/TaskRoot/hdf5_raw \
  --output_dir /path/to/TaskRoot/hdf5_tcp \
  --input_pose_format rpy
```

### 双臂 ACT 数据

```bash
# 1. 过滤 PASS
python tool/data_conversion/CONVERSION_filter.py \
  --source-dirs /path/to/raw_package \
  --task-suffix H003 \
  --pass-dir /path/to/TaskRoot/pass_packages

# 2. 可选：生成双臂相对位姿
python tool/data_conversion/CONVERSION_compute_all_sessions_relative.py \
  --data_root /path/to/TaskRoot/pass_packages

# 3. raw -> hdf5
python tool/data_conversion/CONVERSION_raw2hdf5.py \
  --task_root /path/to/TaskRoot/pass_packages \
  --output /path/to/TaskRoot/hdf5_raw \
  --frequency 20 \
  --traj_source merge \
  --resize_image \
  --resize_image_size 224 \
  --bgr_to_rgb \
  --quat_to_rpy \
  --num_workers 8

# 4. 统一长度
python tool/data_conversion/CONVERSION_fixlen_hdf5.py \
  --root /path/to/TaskRoot/hdf5_raw \
  --target-len 310 \
  --workers 8

# 5. 夹爪归一化 + 坐标变换
python tool/data_conversion/CONVERSION_data_process_tcp_step1.py \
  --input_dir /path/to/TaskRoot/hdf5_raw \
  --output_dir /path/to/TaskRoot/hdf5_tcp \
  --input_pose_format rpy

# 6. 可选：首末帧距离筛选
python tool/data_conversion/CONVERSION_filter_hdf5_by_distance.py \
  --hdf5_dir /path/to/TaskRoot/hdf5_tcp \
  --output_dir /path/to/TaskRoot/hdf5_filtered \
  --range 0-999 \
  --ref0 250 -200 145 \
  --ref1 250 200 145 \
  --first_thresh 30 \
  --last_thresh 50 \
  --rename_seq
```

## 常见问题

### 训练时报 state_dim/action_dim 不匹配

检查 raw2hdf5 是否使用了 `--quat_to_rpy`。

- 使用 `--quat_to_rpy`：`qpos/action` 是 7 维。
- 不使用：`qpos/action` 是 8 维。

当前 ACT 配置通常是 7 维。

### 夹爪维几乎全是 0

检查 `CONVERSION_data_process_tcp_step1.py` 顶部的 `MAX_GRIPPER`。

- 原始夹爪是 `0~88`：用 `88.0`。
- 原始夹爪已经是 `0~1`：用 `1.0`。

### 图像颜色不对

OpenCV 读取视频默认是 BGR。如果训练/推理按 RGB 使用，raw2hdf5 时加：

```bash
--bgr_to_rgb
```

如果已经写入的是 BGR，又要做图像增强，则增强脚本加：

```bash
--bgr
```

### 单臂为什么没有 robot_0 分组

这是当前 `CONVERSION_raw2hdf5.py` 的设计：单臂输出根目录格式，双臂输出 `robot_0/robot_1` 分组格式。单臂 ACT 训练代码也按根目录格式读取。

### 相对位姿没有写入 HDF5

确认在 raw2hdf5 前，session 根目录下已经存在：

```text
relative_transforms_left_to_right.txt
relative_transforms_right_to_left.txt
```

如果不存在，raw2hdf5 会跳过相对位姿字段。

### fixlen 后数据变多了 .bak

这是默认备份行为。训练脚本会跳过 `.bak`。如果不想保留备份，运行：

```bash
--no-backup
```

## 最终给训练代码的目录

训练配置中的 `dataset_dir` 应指向最后确认要训练的 HDF5 目录，例如：

```python
DATA_DIR = '/path/to/TaskRoot/hdf5_tcp'
```

或使用筛选/增强后的目录：

```python
DATA_DIR = '/path/to/TaskRoot/hdf5_filtered'
DATA_DIR = '/path/to/TaskRoot/hdf5_enhanced'
```

确保目录中只包含本次训练要用的 `.hdf5`，并且每条 episode 的长度、状态维度、图像尺寸与训练配置一致。
