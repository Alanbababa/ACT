# 数据转换流程使用说明

本文档描述了将原始数据转换为训练所需格式的完整流程。

## 执行顺序

数据转换流程按以下顺序执行：

1. `filter.py` - 数据包过滤（仅电信数据需要）
2. `compute_all_sessions_relative.py` - 计算双臂相对位姿（仅电信数据需要）
3. `raw2hdf5.py` - 原始数据转HDF5格式
4. `fixlen_hdf5.py` - 统一HDF5文件时序长度（仅ACT需要）
5. `data_process_tcp_dual_step1.py` - TCP数据归一化处理
6. `data_process_tcp_step2.py` - 转换为PKL格式（仅DP需要）
7. `data_process_tcp_step3.py` - 转换为ZARR格式（仅DP需要）

## 注意事项

- **前两步（filter.py 和 compute_all_sessions_relative.py）只在电信数据上使用**，后续规范的数据不需要分包和离线计算双臂相对位置
- **除了 step2 和 step3 是 DP 需要额外跑的**，其余的是 ACT 和 DP 都要跑的

---

## 1. filter.py - 数据包过滤

**用途**：多数据包来源过滤，按各来源的 `output/baseline0_evaluation_summary.csv` 分包。将 CSV 第一列 `session_path` 与各来源的绝对路径（含日期子目录）拼接后解析，**仅拷贝**目标任务序列号（如 H003）的 **PASS** 数据到目标目录；其他任务或目标任务的 FAIL 仅命令行输出，不拷贝。

**使用方法**：
```bash
python filter.py --source-dirs <源数据目录1> [源数据目录2 ...] --task-suffix <任务编号> --pass-dir <输出目录>
```

**参数说明**：
- `--source-dirs`：源数据目录列表（必需，可指定多个，用空格分隔）
  - 每个目录下应包含 `output/` 子目录，且其中放有 CSV 文件（默认：`baseline0_evaluation_summary.csv`）
  - 支持使用 `~` 表示用户目录
- `--task-suffix`：目标任务序号后缀（必需，如：`H001`, `H003`），用于匹配任务名（如 `task_20251231H003_guo` 中的 H003）
- `--pass-dir`：PASS 数据包输出目录（必需）
- `--status-column`：CSV 中状态列名（可选，默认：`baseline0`）
- `--csv-filename`：CSV 文件名（可选，默认：`baseline0_evaluation_summary.csv`）

**路径解析**（与代码一致）：
- CSV 中的 `session_path` 相对于「日期」子目录。
- 脚本先在源目录下尝试 `source_abs/session_path`，再在 `source_abs/<日期子目录>/session_path` 下查找（遍历源目录下的子目录时**跳过** `output`）。
- 解析到绝对路径后，再根据任务名与状态决定是否拷贝。

**示例**：
```bash
# 单个源数据目录
python filter.py \
    --source-dirs ~/Data/0113-0120 \
    --task-suffix H003 \
    --pass-dir ~/Data/H003/pass_packages

# 多个源数据目录（支持来自不同文件夹的源数据）
python filter.py \
    --source-dirs ~/Data/0113-0120 ~/Data/old_dianxing_data_dalete \
    --task-suffix H003 \
    --pass-dir ~/Data/H003/pass_packages

# 完整示例（指定所有参数）
python filter.py \
    --source-dirs ~/Data/0113-0120 ~/Data/old_dianxing_data_dalete \
    --task-suffix H003 \
    --pass-dir ~/Data/H003_new/pass_packages \
    --status-column baseline0 \
    --csv-filename baseline0_evaluation_summary.csv
```

**输出**：
- 在 `--pass-dir` 下仅写入**目标任务且状态为 PASS** 的数据包。
- 非目标任务、目标任务的 FAIL、未找到路径等仅打印到命令行（跳过-其他任务、跳过-FAIL、错误/跳过），不拷贝。
- 结束时打印汇总：拷贝 PASS 数、跳过-其他任务数、跳过-FAIL 数、错误/跳过数。

**说明**：
- **CSV 位置**：每个来源的 CSV 取自 `来源目录/output/<csv-filename>`，未找到则跳过该来源并给出警告。
- **任务过滤**：从 `session_path` 中解析任务名（如 `task_20251231H003_guo`），仅当任务名包含 `--task-suffix`（如 H003）且对应状态列为 `PASS` 时才拷贝。
- **保持目录结构**：拷贝时保留「日期子目录 + session_path」结构（若有日期子目录），便于区分多来源、多日期。

---

## 2. compute_all_sessions_relative.py - 计算双臂相对位姿

**用途**：批量计算所有session的右手相对于左手的相对变换，生成相对位姿文件。

**使用方法**：
```bash
python compute_all_sessions_relative.py [--data_root 数据根目录]
```

**参数说明**：
- `--data_root`：当未提供 `json_file` 时，从该根目录下自动发现所有session（默认：`data`）

**示例**：
```bash

# 从指定目录自动发现所有session
python compute_all_sessions_relative.py --data_root pass_packages
```

**输出**：
- 每个session目录下生成：
  - `relative_transforms_left_to_right.txt` - 左设备到右设备的相对变换
  - `relative_transforms_right_to_left.txt` - 右设备到左设备的相对变换
- 汇总结果保存在：`data/relative_transforms_summary.json`（或带task_id的文件名）

**说明**：
- 使用固定偏移 `[0, 0.5, 0]`（左手相对右手的偏移，单位：米）
- 基于 `Merged_Trajectory/merged_trajectory.txt` 或 `SLAM_Poses/slam_processed.txt` 计算
- 自动对齐左右设备的时间戳

---

## 3. raw2hdf5.py - 原始数据转HDF5格式

**用途**：递归扫描任务根目录下的所有session，自动检测单臂/双臂布局，将原始数据转换为HDF5格式。

**使用方法**：
```bash
python raw2hdf5.py --task_root <任务根目录> --output <输出目录> [其他选项]
```

**参数说明**：
- `--task_root`：任务根目录路径（必需），脚本会递归查找所有 `session_*` 文件夹
- `--output`：HDF5文件输出目录（必需）
- `--frequency`：目标对齐频率，可选值：`20`, `30`, `60`（默认：`20`）
- `--camera_names`：相机数据集名称，多个用逗号分隔（默认：`front`）
- `--traj_source`：轨迹数据源，可选值：`merge`, `slam`, `vive`（默认：`merge`）
- `--num_workers`：并行处理的工作进程数（默认：`8`）
- `--resize_image`：可选，启用后将图片从 1280×1280 缩放到 224×224 后写入 HDF5（节省存储空间或满足下游模型输入要求）
- `--resize_image_size`：可选，缩放目标尺寸（默认 224）
- `--bgr_to_rgb`：可选，启用后将原始 BGR 格式的 mp4 图像转换为 RGB 格式后写入 HDF5（OpenCV 读取视频默认返回 BGR）
- `--align_next_state`：可选，措帧：使 `action[t]=qpos[t+1]`，即下一时刻的 state 是当前时刻的 action（适用于闭环控制语义）
- `--quat_to_rpy`：可选，将 qpos/action 中的四元数 (qx,qy,qz,qw) 转为欧拉角 (roll,pitch,yaw 弧度) 后存入 HDF5；不指定则保持 **xyz+四元数+clamp**（8 维姿态+clamp），指定后为 **xyz+rpy+clamp**（7 维姿态+clamp）

**示例**：
```bash
# 基本用法
python raw2hdf5.py --task_root /path/to/task --output /path/to/hdf5_output

# 指定30Hz频率，使用slam轨迹源
python raw2hdf5.py --task_root /path/to/task --output /path/to/hdf5_output --frequency 30 --traj_source slam

# 使用多个相机名称
python raw2hdf5.py --task_root /path/to/task --output /path/to/hdf5_output --camera_names "front,side"

# 启用图像下采样（1280×1280 -> 224×224）
python raw2hdf5.py --task_root /path/to/task --output /path/to/hdf5_output --resize_image

# 启用 BGR 转 RGB（原始 mp4 为 BGR 格式时使用）
python raw2hdf5.py --task_root /path/to/task --output /path/to/hdf5_output --bgr_to_rgb

# 同时启用图像下采样和 BGR 转 RGB
python raw2hdf5.py --task_root /path/to/task --output /path/to/hdf5_output --resize_image --bgr_to_rgb

# 启用措帧（action[t]=qpos[t+1]，下一时刻的 state 是当前时刻的 action）
python raw2hdf5.py --task_root /path/to/task --output /path/to/hdf5_output --align_next_state

# 姿态存为欧拉角（xyz + roll,pitch,yaw 弧度 + clamp，共 7 维姿态+clamp）
python raw2hdf5.py --task_root /path/to/task --output /path/to/hdf5_output --quat_to_rpy
```

**输出**：
- 在输出目录下生成 `episode_*.hdf5` 文件
- 支持单臂和双臂格式
- 双臂格式包含 `robot_0` 和 `robot_1` 两个组，每个组包含：
  - `observations/qpos` - 关节位置
  - `observations/images/front` - 图像数据
  - `action` - 动作数据
  - `observations/T_left_to_right_9d` 或 `T_right_to_left_9d` - 相对位姿（如果存在）

**说明**：
- 自动检测session是单臂还是双臂布局
- 支持递归扫描多级嵌套的session目录
- 自动对齐数据到目标频率
- 需要安装 `ffmpeg`（用于视频验证）
- 使用 `--resize_image` 时，图像会从原始尺寸（如 1280×1280）下采样到 224×224，可减少 HDF5 文件体积；若下游 `data_process_tcp_step3.py` 会再次 resize，可提前在 raw2hdf5 阶段完成以节省存储
- 若原始 mp4 是 BGR 格式保存，可使用 `--bgr_to_rgb` 在写入 HDF5 前转换为 RGB 格式
- **姿态格式**：默认 qpos/action 为 **xyz + 四元数(qx,qy,qz,qw) + clamp**，即 8 维；加 `--quat_to_rpy` 后为 **xyz + 欧拉角(roll,pitch,yaw 弧度) + clamp**，即 7 维。若使用 RPY 输出，下游 `data_process_tcp_dual_step1.py` 需指定 `--input_pose_format rpy` 或使用默认 `auto`（按列数自动推断）

---

## 3.5 enhance_hdf5_images.py - HDF5 图像增强（可选）

**用途**：当目标抓取物体与桌面背景颜色接近时，对 HDF5 中的图像进行增强，提升对比度、暗部细节和边界锐化，便于模型区分物体与背景。

**增强方法**（基于 cv2）：
1. **CLAHE**：限制对比度自适应直方图均衡化，局部增强对比度
2. **Gamma 校正**：提亮暗部细节
3. **Unsharp Mask**：锐化物体边界

**使用方法**：
```bash
# 处理单个文件
python enhance_hdf5_images.py -i /path/to/episode_000000.hdf5 -o /path/to/enhanced/episode_000000.hdf5

# 批量处理目录
python enhance_hdf5_images.py -i /path/to/hdf5_dir -o /path/to/enhanced_dir

# 指定 episode 范围，输出按顺序编号的 episode_000000.hdf5、episode_000001.hdf5...（每个选中 episode 输出 original 和 enhanced 各一份）
python enhance_hdf5_images.py -i /path/to/hdf5_dir -o /path/to/output_dir --ranges 0,29 100,129 300,329 500,529 774,848
```

**参数说明**：
- `--input` / `-i`：输入 HDF5 文件或目录（必需）
- `--output` / `-o`：输出 HDF5 文件或目录（必需）
- `--ranges` / `-r`：指定要选择的 episode 索引范围，格式为 `start,end`，多个范围用空格分隔。指定后输出按顺序编号的 `episode_000000.hdf5`、`episode_000001.hdf5`...（每个选中 episode 输出 original 和 enhanced 各一份，交替编号）
- `--no_clahe`：禁用 CLAHE 对比度增强
- `--no_gamma`：禁用 Gamma 暗部增强
- `--no_sharpen`：禁用锐化
- `--clahe_clip`：CLAHE clipLimit（默认 2.0）
- `--gamma`：Gamma 值，>1 提亮暗部（默认 1.2）
- `--sharpen_strength`：锐化强度（默认 1.5）
- `--bgr`：图像为 BGR 格式（默认按 RGB 处理）
- `--num_workers` / `-j`：并行进程数（默认：CPU 核心数）

**说明**：支持双臂格式（robot_0/robot_1）和单臂格式，自动检测并处理所有 `observations/images/*` 数据集。**与姿态格式无关**：仅增强图像并原样复制 qpos/action 等非图像数据，四元数或 RPY 均无需单独适配。多核并行处理多个 HDF5 文件，带整体进度条。使用 `--ranges` 时按 episode 文件名中的编号筛选（如 `episode_000000.hdf5` → 0），输出到同一目录、按顺序编号（episode_000000、episode_000001...），不再分 original/ 和 enhanced/ 子目录。

---

## 4. fixlen_hdf5.py - 统一HDF5文件时序长度

**用途**：将目录中所有 `episode_*.hdf5` 文件的时序长度统一到固定长度。**与姿态格式无关**：无论 qpos/action 为四元数(8 维)还是 RPY(7 维)，仅按时序长度裁剪/填充，无需单独适配。

**使用方法**：
```bash
# 查看hdf5数据帧数
sudo apt install hdf5-tools
h5ls -r episode_000000.hdf5

# 固定帧数
python fixlen_hdf5.py --root <HDF5文件目录> --target-len <目标长度> [其他选项]
```

**参数说明**：
- `--root`：包含 `episode_*.hdf5` 文件的目录路径（必需）
- `--target-len`：目标时序长度（必需）
- `--workers`：并行处理的进程数（默认：CPU核心数）
- `--no-backup`：不保留 `.bak` 备份文件

**示例**：
```bash
# 将所有episode统一为200帧长度
python fixlen_hdf5.py --root /path/to/episodes --target-len 200

# 使用8个进程，不保留备份
python fixlen_hdf5.py --root /path/to/episodes --target-len 200 --workers 8 --no-backup
```

**处理逻辑**：
- 若长度 > target_len：裁剪到 target_len
- 若长度 < target_len：用最后一帧重复填充到 target_len
- 作用键：`/action`, `/observations/qpos`, `/observations/images/*`，双臂格式还包括 `/observations/T_left_to_right_9d`、`/observations/T_right_to_left_9d`（其余原样复制）

**输出**：
- 原地修改HDF5文件
- 默认保留原始文件为 `.bak` 备份（除非使用 `--no-backup`）

---

## 5. data_process_tcp_dual_step1.py - TCP数据归一化处理 + 局部坐标系转换

**用途**：对HDF5文件中的TCP（Tool Center Point）轨迹数据进行归一化处理，包括坐标变换和夹爪归一化。**支持单臂和双臂数据格式**；**支持四元数与 RPY 两种姿态格式**（与 raw2hdf5 的 `--quat_to_rpy` 对应）。

**使用方法**：
```bash
python data_process_tcp_dual_step1.py --input_dir <输入目录> --output_dir <输出目录> [--input_pose_format auto|quat|rpy]
```

**参数说明**：
- `--input_dir`：输入HDF5文件所在目录（必需）
- `--output_dir`：输出HDF5文件目录（必需）
- `--input_pose_format`：输入 qpos/action 的姿态格式（可选，默认 `auto`）
  - `auto`：按列数自动推断——8 列为四元数 (xyz+qx,qy,qz,qw+gripper)，7 列为 RPY (xyz+roll,pitch,yaw+gripper)
  - `quat`：强制按四元数解析（8 列）
  - `rpy`：强制按欧拉角解析（7 列，弧度）

**示例**：
```bash
# 自动推断（推荐，raw2hdf5 未加 --quat_to_rpy 时用 8 列，加了则用 7 列）
python data_process_tcp_dual_step1.py --input_dir /path/to/hdf5_input --output_dir /path/to/hdf5_output

# raw2hdf5 使用了 --quat_to_rpy 时，可显式指定
python data_process_tcp_dual_step1.py --input_dir /path/to/hdf5_input --output_dir /path/to/hdf5_output --input_pose_format rpy
```

**处理内容**：
- 将局部坐标系下的位姿转换到基座坐标系
- 夹爪宽度归一化（0–88mm 映射到 0–1）
- **姿态格式**：输入为四元数时输出仍为四元数（8 列）；输入为 RPY 时输出仍为 RPY（7 列）
- **自动检测并支持单臂和双臂数据格式**
  - 单臂：根目录下 `observations/qpos`，输出保持单臂格式
  - 双臂：`robot_0/observations/qpos`、`robot_1/observations/qpos`，输出保持双臂格式
- 保留相对位姿数据（若存在，仅双臂）

**输出**：
- 在输出目录生成归一化后的 HDF5 文件
- 输出格式与输入格式一致（单臂/双臂、四元数/RPY 均一致）

**配置**：
- 机器人基座配置在脚本中的 `ROBOT_CONFIGS` 字典中定义
- 最大夹爪宽度：`MAX_GRIPPER = 88.0`

---

## 6. data_process_tcp_step2.py - 转换为PKL格式

**用途**：将HDF5文件转换为PKL格式，提取TCP位姿、夹爪宽度等信息。

**使用方法**：
```bash
python data_process_tcp_step2.py [--input-folder <输入目录>]
```

**参数说明**：
- `--input-folder`：输入HDF5文件所在目录（可选，有默认值）

**示例**：
```bash
# 使用默认路径
python data_process_tcp_step2.py

# 指定输入目录
python data_process_tcp_step2.py --input-folder /path/to/hdf5_files
```

**输出**：
- 在输入目录下生成 `dataset.pkl` 文件
- 包含每个episode的：
  - `tcp_pose` - TCP位姿（6D旋转向量表示）
  - `gripper_width` - 夹爪宽度
  - `demo_start_pose` - 演示起始位姿
  - `demo_end_pose` - 演示结束位姿
  - `T_left_to_right_9d` / `T_right_to_left_9d` - 相对位姿（如果存在）

**说明**：
- 支持单臂和双臂数据
- 自动检测数据格式
- 按文件名中的数字顺序排序处理

---

## 7. data_process_tcp_step3.py - 转换为ZARR格式

**用途**：将HDF5文件和PKL文件转换为ZARR格式的ReplayBuffer，用于训练。

**使用方法**：
```bash
python data_process_tcp_step3.py [--input-dir <输入目录>]
```

**参数说明**：
- `--input-dir`：输入目录路径（可选，有默认值），应包含HDF5文件和 `dataset.pkl` 文件

**示例**：
```bash
# 使用默认路径
python data_process_tcp_step3.py

# 指定输入目录
python data_process_tcp_step3.py --input-dir /path/to/processed_data
```

**输出**：
- 在输入目录下生成 `dataset.zarr.zip` 文件
- 包含：
  - 低维数据（位姿、夹爪宽度等）
  - 图像数据（224x224分辨率，JPEG-XL压缩）
  - 相对位姿数据（如果存在）

**处理内容**：
- 从PKL文件读取低维数据
- 从HDF5文件读取并调整图像大小（224x224）
- 支持单臂和双臂数据
- 自动检测相机数量
- 并行处理图像数据

**说明**：
- 图像输出分辨率：224x224
- 压缩级别：99（JPEG-XL）
- 默认工作进程数：28（可在脚本中修改）

---

## 完整流程示例

### ACT数据流程（不需要step2和step3）

```bash
# 1. 数据过滤（仅电信数据）
python filter.py \
    --source-dirs ~/Data/0113-0120 ~/Data/old_dianxing_data_dalete \
    --task-suffix H003 \
    --pass-dir ~/Data/H003/pass_packages

# 2. 计算相对位姿（仅电信数据）
python compute_all_sessions_relative.py --data_root ~/Data/H003/pass_packages

# 3. 转换为HDF5
python raw2hdf5.py --task_root /root/Users/liuxiaohang/Data/K001/pass_packages --output /root/Users/liuxiaohang/Data/K001/ACT/hdf5_output_224 --resize_image --resize_image_size 224 --bgr_to_rgb --align_next_state --quat_to_rpy --num_workers 64

# 4. 统一时序长度
python fixlen_hdf5.py --root /root/Users/liuxiaohang/Data/K001/ACT/hdf5_output_224 --target-len 300 --no-backup

# 5. TCP归一化 + 局部坐标系转换（若步骤 3 使用了 --quat_to_rpy，此处加 --input_pose_format rpy 或保持默认 auto）
python data_process_tcp_dual_step1.py --input_dir /root/Users/liuxiaohang/Data/K001/ACT/hdf5_output_224 --output_dir /root/Users/liuxiaohang/Data/K001/ACT/hdf5_step_1_224_newP2

# 6. 数据增强 + 指定 episode 范围，同时输出 original 和 enhanced
python enhance_hdf5_images.py -i /root/Users/liuxiaohang/Data/K001/ACT/hdf5_step_1_224_newP2 -o /root/Users/liuxiaohang/Data/K001/ACT/hdf5_step_1_224_newP2_enhanced --ranges 0,29 100,129 300,329 500,529 774,848
```

### DP数据流程（需要所有步骤）

```bash
# 1. 数据过滤（仅电信数据）
python filter.py \
    --source-dirs ~/Data/0113-0120 ~/Data/old_dianxing_data_dalete \
    --task-suffix H003 \
    --pass-dir ~/Data/H003/pass_packages

# 2. 计算相对位姿（仅电信数据）
python compute_all_sessions_relative.py --data_root ~/Data/H003/pass_packages

# 3. 转换为HDF5
python raw2hdf5.py --task_root ~/Data/H003/pass_packages --output ~/Data/H003/DP/hdf5_output --num_workers 12

# 4. TCP归一化 + 局部坐标系转换
python data_process_tcp_dual_step1.py --input_dir ~/Data/H003/DP/hdf5_output --output_dir ~/Data/H003/DP/hdf5_step_1

# 5. 转换为PKL（仅DP需要）
python data_process_tcp_step2.py --input-folder ~/Data/H003/DP/hdf5_step_1

# 6. 转换为ZARR（仅DP需要）
python data_process_tcp_step3.py --input-dir ~/Data/H003/DP/hdf5_step_1
```

---

## 依赖要求

- Python 3.x
- 必需Python包：
  - `h5py`
  - `pandas`
  - `numpy`
  - `opencv-python` (cv2)
  - `tqdm`
  - `scipy`
  - `zarr`
  - `av` (PyAV)
- 系统工具：
  - `ffmpeg` / `ffprobe`（用于视频验证）

---

## 常见问题

### 1. raw2hdf5.py 报错 "Missing data in dual session"

**原因**：缺少 `ffprobe` 工具，无法验证视频文件。

**解决方法**：
```bash
# Ubuntu/Debian
sudo apt-get install ffmpeg

# 或使用conda
conda install -c conda-forge ffmpeg
```

### 2. 规范数据是否需要执行前两步？

不需要。`filter.py` 和 `compute_all_sessions_relative.py` 只在处理电信数据时需要。规范数据已经分好包且包含相对位姿信息，可以直接从步骤3开始。

### 3. ACT和DP的区别

- **ACT**：只需要执行步骤1-5
- **DP**：需要执行所有步骤（1-7），额外需要步骤6和7来生成PKL和ZARR格式

---

## 文件结构说明

### 输入数据目录结构（示例）

```
task_root/
├── background_01/
│   └── multi_sessions_20251231_183906/
│       ├── session_001/
│       │   ├── left_hand_250801DR48FP25002283/
│       │   │   ├── RGB_Images/
│       │   │   │   ├── video.mp4
│       │   │   │   └── timestamps.csv
│       │   │   ├── Merged_Trajectory/
│       │   │   │   └── merged_trajectory.txt
│       │   │   └── Clamp_Data/
│       │   │       └── clamp.csv
│       │   └── right_hand_250801DR48FP25002316/
│       │       └── ...
│       └── session_002/
│           └── ...
```

### 输出HDF5文件结构（双臂）

- **四元数格式**（raw2hdf5 默认，未加 `--quat_to_rpy`）：qpos/action 为 8 维 `[x, y, z, qx, qy, qz, qw, gripper]`
- **RPY 格式**（raw2hdf5 加 `--quat_to_rpy`）：qpos/action 为 7 维 `[x, y, z, roll, pitch, yaw, gripper]`（弧度）

```
episode_0.hdf5
├── sim: False
├── robot_0/
│   ├── observations/
│   │   ├── qpos: (T, 8) 或 (T, 7)  # 8=四元数 [x,y,z,qx,qy,qz,qw,gripper]，7=RPY [x,y,z,roll,pitch,yaw,gripper]
│   │   ├── images/
│   │   │   └── front: (T, H, W, 3)
│   │   └── T_left_to_right_9d: (T, 9)  # 如果存在
│   └── action: (T, 8) 或 (T, 7)
└── robot_1/
    ├── observations/
    │   ├── qpos: (T, 8) 或 (T, 7)
    │   ├── images/
    │   │   └── front: (T, H, W, 3)
    │   └── T_right_to_left_9d: (T, 9)  # 如果存在
    └── action: (T, 8) 或 (T, 7)
```

---

## 附加工具

### playback_hdf5_dual_images.py - 双臂图像视频回放

**用途**：回放 HDF5 中的双臂（robot_0 / robot_1）图像数据，并排显示双路视频。

**使用方法**：
```bash
python playback_hdf5_dual_images.py <hdf5文件或目录> [选项]
```

**参数说明**：
- `input`：HDF5 文件路径或目录（必需，位置参数）
- `--fps`：回放帧率（默认：20）
- `--scale`：显示缩放比例（默认：1.0）
- `--bgr`：图像为 BGR 格式（默认按 RGB 处理）
- `--loop`：目录模式下循环播放所有文件
- `--index`：目录模式下起始文件索引（默认：0）

**示例**：
```bash
# 回放单个文件
python playback_hdf5_dual_images.py episode_000000.hdf5 --fps 20

# 回放目录下第一个文件
python playback_hdf5_dual_images.py /path/to/hdf5_dir

# 指定帧率和显示缩放
python playback_hdf5_dual_images.py episode_000000.hdf5 --fps 30 --scale 0.5

# 循环播放目录下所有文件
python playback_hdf5_dual_images.py /path/to/hdf5_dir --loop --fps 30

# 图像为 BGR 格式时
python playback_hdf5_dual_images.py episode_000000.hdf5 --bgr
```

**快捷键**：
| 按键 | 功能 |
|------|------|
| Space | 暂停/继续 |
| Q / ESC | 退出 |
| ← / → | 上一帧 / 下一帧 |
| R | 回到第一帧 |
| E | 跳到最后一帧 |

---

## 更新日志

- 2025-03-01: **姿态格式 RPY 支持**：raw2hdf5.py 新增 `--quat_to_rpy`，可将 qpos/action 存为 xyz+roll,pitch,yaw(弧度)+clamp（7 维）；data_process_tcp_dual_step1.py 新增 `--input_pose_format`（auto/quat/rpy），在保留原四元数处理的同时支持 RPY 输入；fixlen_hdf5.py、enhance_hdf5_images.py 与姿态格式无关，无需适配。readme 已补充姿态格式说明与参数用法。
- 2025-02-27: enhance_hdf5_images.py 新增 `--ranges` 参数，支持指定 episode 索引范围筛选数据，输出按顺序编号的 episode_000000.hdf5、episode_000001.hdf5...（同一目录，不再分 original/ 和 enhanced/ 子目录）
- 2025-02-11: raw2hdf5.py 新增 `--bgr_to_rgb` 可选参数，支持将原始 BGR 格式的 mp4 图像转换为 RGB 格式后写入 HDF5
- 2025-02-11: fixlen_hdf5.py 修复双臂格式下 `T_left_to_right_9d`、`T_right_to_left_9d` 未被截断/填充的问题
- 2025-02-11: raw2hdf5.py 新增 `--resize_image` 可选参数，支持将图片从 1280×1280 缩放到 224×224 后写入 HDF5
- 2025-01-30: 根据 filter.py 实现更新 readme：补充多来源/按 output 下 CSV 分包、session_path 与日期子目录的解析规则、仅拷贝目标任务 PASS 及汇总输出说明
- 2025-01-21: 初始版本，包含完整的数据转换流程说明
