# ACT 单臂/双臂训练与推理总说明

本文档是本仓库的总入口，覆盖从数据准备到 ACT 训练、再到 xArm / Startouch 真机推理的完整使用方式。

数据转换和数据检查已经有单独的详细文档，本文只做总流程引用：

- 数据转换流程：[tool/data_conversion/readme.md](tool/data_conversion/readme.md)
- 数据检查、可视化、原始 TXT replay：[tool/data_check/readme.md](tool/data_check/readme.md)

## 总流程

推荐工作流：

```text
1. 原始数据包
2. 数据转换：filter -> raw2hdf5 -> fixlen -> tcp step1
3. 数据检查：图像、首末帧距离、轨迹、dry-run replay
4. 修改 config/config.py 中的数据路径和 checkpoint 路径
5. 训练 ACT：单臂或双臂，单机单卡或单机多卡
6. 推理部署：xArm 或 Startouch
```

关键脚本：

```text
config/config.py                         # 单臂/双臂数据、模型、训练配置
model/utils.py                           # 单臂/双臂 HDF5 loader

train_single_arm.py                      # 单臂单进程训练
train_single_arm_ddp.py                  # 单臂单机多卡 DDP 训练
train_single_arm_ddp.sh                  # 单臂 DDP 启动脚本

train_dual_arm.py                        # 双臂单进程训练
train_dual_arm_ddp.py                    # 双臂单机多卡 DDP 训练
train_dual_arm_ddp.sh                    # 双臂 DDP 启动脚本

rollout_Xarm_tcp_pro_single_arm.py       # xArm 单臂 ACT 推理
rollout_Xarm_tcp_pro_dual_arm.py         # xArm 双臂 ACT 推理
rollout_startouch_tcp_pro_single_arm.py  # Startouch 单臂 ACT 推理
rollout_startouch_tcp_pro_dual_arm.py    # Startouch 双臂 ACT 推理
```

## 环境准备

进入仓库根目录：

```bash
cd /Users/alanliu/ACT
```

需要的核心 Python 依赖包括：

```text
torch
torchvision
h5py
numpy
opencv-python
scipy
tqdm
matplotlib
einops
wandb        # 可选
xarm-python-sdk / xarm.wrapper
startouchclass  # Startouch 推理需要
```

如果不使用 wandb，可以在 [config/config.py](config/config.py) 中关闭：

```python
WANDB_CONFIG = {
    'enabled': False,
}
```

Startouch 推理需要确保 SDK 可导入，例如：

```bash
export STARTOUCH_SDK_PATH=/Users/alanliu/openpi_depth/startouch_sdk/interface_py
export PYTHONPATH=$STARTOUCH_SDK_PATH:$PYTHONPATH
```

## 数据格式

### 单臂 HDF5

单臂训练使用 `CONVERSION_raw2hdf5.py` 生成的根目录格式：

```text
episode_000000.hdf5
├── action                         # (T, 7)
└── observations
    ├── qpos                       # (T, 7)
    └── images
        └── front                  # (T, 224, 224, 3)
```

当前 ACT 单臂配置要求 `qpos/action` 为 7 维：

```text
x, y, z, roll, pitch, yaw, gripper
```

单位约定：

```text
x/y/z     米
rpy       弧度
gripper   0~1，1 表示打开
```

因此单臂数据转换时建议使用 `--quat_to_rpy`，确保从 `xyz+quat+clamp` 转为 `xyz+rpy+gripper`。

### 双臂 HDF5

双臂训练使用 `robot_0` / `robot_1` 分组格式：

```text
episode_000000.hdf5
├── robot_0
│   ├── action                     # (T, 7)
│   └── observations
│       ├── qpos                   # (T, 7)
│       └── images
│           └── front              # (T, 224, 224, 3)
└── robot_1
    ├── action                     # (T, 7)
    └── observations
        ├── qpos                   # (T, 7)
        └── images
            └── front              # (T, 224, 224, 3)
```

约定：

```text
robot_0 = left arm / left camera
robot_1 = right arm / right camera
```

训练时会拼接为 14 维：

```text
robot_0(7) + robot_1(7)
```

图像输入顺序为：

```text
robot_0/observations/images/front
robot_1/observations/images/front
```

## 修改配置

训练前先修改 [config/config.py](config/config.py)：

```python
DATA_DIR = '/path/to/dual_arm_or_default_hdf5'
CHECKPOINT_DIR = '/path/to/ACT_DualArm_rpy/ckpt'
SINGLE_ARM_DATA_DIR = DATA_DIR
SINGLE_ARM_CHECKPOINT_DIR = CHECKPOINT_DIR.replace('DualArm', 'SingleArm')
```

如果单臂和双臂数据不在同一个目录，建议直接写成实际路径：

```python
DATA_DIR = '/path/to/dual_hdf5'
SINGLE_ARM_DATA_DIR = '/path/to/single_hdf5'

CHECKPOINT_DIR = '/path/to/dual_ckpt'
SINGLE_ARM_CHECKPOINT_DIR = '/path/to/single_ckpt'
```

常用配置项：

```text
DUAL_ARM_TASK_CONFIG['dataset_dir']       双臂 HDF5 数据目录
SINGLE_ARM_TASK_CONFIG['dataset_dir']     单臂 HDF5 数据目录
episode_len                               固定 episode 长度，需要与 fixlen 后一致
episode_ranges                            只训练部分 episode，例如 "0-99,150-200"
num_epochs                                训练轮数
batch_size_train                          训练 batch size，DDP 下是每张卡的 batch size
batch_size_val                            验证 batch size，DDP 下是每张卡的 batch size
grad_accum                                梯度累积步数
eval_ckpt_name                            推理默认 checkpoint 名称
```

单臂维度配置：

```text
SINGLE_ARM_TASK_CONFIG['state_dim'] = 7
SINGLE_ARM_TASK_CONFIG['action_dim'] = 7
SINGLE_ARM_POLICY_CONFIG['camera_names'] = ['front']
SINGLE_ARM_POLICY_CONFIG['state_dim'] = 7
```

双臂维度配置：

```text
DUAL_ARM_TASK_CONFIG['state_dim'] = 14
DUAL_ARM_TASK_CONFIG['action_dim'] = 14
DUAL_ARM_TASK_CONFIG['robot_prefixes'] = ['robot_0', 'robot_1']
DUAL_ARM_POLICY_CONFIG['camera_names'] = ['front_left', 'front_right']
DUAL_ARM_POLICY_CONFIG['state_dim'] = 14
```

注意：`DUAL_ARM_TASK_CONFIG['camera_names'] = ['front']` 是 HDF5 内部相机名；`DUAL_ARM_POLICY_CONFIG['camera_names'] = ['front_left', 'front_right']` 只是让模型创建 2 个 backbone，与双臂 loader 输出的两路图像数量对应。

## 单臂训练

### 单进程训练

```bash
python train_single_arm.py --task K001_single_arm
```

输出目录：

```text
SINGLE_ARM_TRAIN_CONFIG['checkpoint_dir']/K001_single_arm/
├── dataset_stats.pkl
├── policy_last.ckpt
├── policy_best.ckpt
└── policy_epoch_xxx_seed_42.ckpt
```

### 单机多卡训练

推荐使用脚本：

```bash
./train_single_arm_ddp.sh \
  --task K001_single_arm \
  --gpus "0,1,2,3"
```

指定进程数：

```bash
./train_single_arm_ddp.sh \
  --task K001_single_arm \
  --nproc 2
```

也可以直接使用 `torchrun`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --nproc_per_node=4 train_single_arm_ddp.py --task K001_single_arm
```

单卡或无 GPU 时可直接运行：

```bash
python train_single_arm_ddp.py --task K001_single_arm
```

## 双臂训练

### 单进程训练

```bash
python train_dual_arm.py --task K001_dual_arm
```

输出目录：

```text
DUAL_ARM_TRAIN_CONFIG['checkpoint_dir']/K001_dual_arm/
├── dataset_stats.pkl
├── policy_last.ckpt
├── policy_best.ckpt
└── policy_epoch_xxx_seed_42.ckpt
```

### 单机多卡训练

推荐使用脚本：

```bash
./train_dual_arm_ddp.sh \
  --task K001_dual_arm \
  --gpus "0,1,2,3"
```

指定进程数：

```bash
./train_dual_arm_ddp.sh \
  --task K001_dual_arm \
  --nproc 2
```

直接使用 `torchrun`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
torchrun --nproc_per_node=4 train_dual_arm_ddp.py --task K001_dual_arm
```

单卡或无 GPU 时可直接运行：

```bash
python train_dual_arm_ddp.py --task K001_dual_arm
```

## 训练前检查

建议训练前至少确认：

```bash
# 语法检查
python -m py_compile \
  train_single_arm.py train_single_arm_ddp.py \
  train_dual_arm.py train_dual_arm_ddp.py \
  config/config.py model/utils.py

# Shell 脚本检查
bash -n train_single_arm_ddp.sh
bash -n train_dual_arm_ddp.sh
```

如果数据目录很大，建议先用 `episode_ranges` 小范围测试：

```python
SINGLE_ARM_TASK_CONFIG['episode_ranges'] = "0-9"
DUAL_ARM_TASK_CONFIG['episode_ranges'] = "0-9"
```

确认能正常训练和保存 `dataset_stats.pkl`、`policy_last.ckpt` 后，再切回全量：

```python
SINGLE_ARM_TASK_CONFIG['episode_ranges'] = None
DUAL_ARM_TASK_CONFIG['episode_ranges'] = None
```

## 推理前准备

推理至少需要：

```text
1. 对应 task 的 policy checkpoint
2. 同目录下的 dataset_stats.pkl
3. 与训练一致的图像尺寸、颜色顺序和相机视角
4. 与训练一致的状态/action 定义：xyz+rpy+gripper
5. 真机起始位姿接近训练数据首帧分布
```

checkpoint 默认加载路径：

```text
<checkpoint_dir>/<task>/<eval_ckpt_name>
```

其中：

```text
eval_ckpt_name = policy_last.ckpt
```

如需使用 `policy_best.ckpt` 或其他 checkpoint，单臂 xArm、Startouch 脚本都支持 `--ckpt_name`；双臂 xArm 当前使用 config 中的 `eval_ckpt_name`。

推理安全建议：

```text
1. 先用数据检查脚本 dry-run / replay 检查动作数值。
2. 首次真机推理时保持低速、有人看护、急停可用。
3. 确认相机画面和训练图像视角一致。
4. 确认夹爪开合方向一致：训练中 gripper=1 表示打开。
5. 确认 rpy 单位：训练和模型内部为弧度；xArm 下发为度；Startouch 下发为弧度。
```

## xArm 单臂推理

脚本：

```text
rollout_Xarm_tcp_pro_single_arm.py
```

示例：

```bash
python rollout_Xarm_tcp_pro_single_arm.py \
  --task K001_single_arm \
  --robot_ip 192.168.1.217 \
  --camera_port 0 \
  --ckpt_name policy_last.ckpt \
  --home_pose 250,-200,145,180,-90,0 \
  --num_action_steps 20 \
  --skip_action_steps 3 \
  --extra_time 1500
```

主要参数：

```text
--task                checkpoint 子目录名
--robot_ip            单臂 xArm IP
--camera_port         OpenCV 相机编号
--ckpt_name           checkpoint 文件名，默认 eval_ckpt_name
--home_pose           初始位姿，x/y/z 单位 mm，rpy 单位度
--num_action_steps    每次模型输出 action chunk 后执行的步长周期
--skip_action_steps   每个 chunk 前几步跳过，减少 chunk 切换不稳定影响
--extra_time          超出 episode_len 后继续推理的额外步数
```

状态和动作转换：

```text
状态读取：xArm mm/deg -> ACT m/rad
模型输出：ACT m/rad -> xArm mm/deg
夹爪：ACT gripper_open 0~1 -> Robotiq 0~255
```

## xArm 双臂推理

脚本：

```text
rollout_Xarm_tcp_pro_dual_arm.py
```

示例：

```bash
python rollout_Xarm_tcp_pro_dual_arm.py \
  --task K001_dual_arm \
  --robot0_ip 192.168.1.217 \
  --robot1_ip 192.168.1.240 \
  --camera0_port 0 \
  --camera1_port 2
```

主要参数：

```text
--task           checkpoint 子目录名
--robot0_ip      robot_0 / left arm 的 xArm IP
--robot1_ip      robot_1 / right arm 的 xArm IP
--camera0_port   robot_0 / left camera 的 OpenCV 相机编号
--camera1_port   robot_1 / right camera 的 OpenCV 相机编号
```

默认初始位姿：

```text
robot_0: [250, -200, 145, 180, -90, 0]   # mm/deg
robot_1: [250,  200, 145, 180, -90, 0]   # mm/deg
```

状态和动作转换：

```text
robot_0 状态 7 维 + robot_1 状态 7 维 -> 14 维 qpos
模型输出 14 维 action -> 前 7 维 robot_0，后 7 维 robot_1
xArm 下发使用 mm/deg
```

## Startouch 单臂推理

脚本：

```text
rollout_startouch_tcp_pro_single_arm.py
```

示例：

```bash
STARTOUCH_SDK_PATH=/Users/alanliu/openpi_depth/startouch_sdk/interface_py \
python rollout_startouch_tcp_pro_single_arm.py \
  --task K001_single_arm \
  --can can0 \
  --camera_dev 0 \
  --ckpt_name policy_last.ckpt \
  --init_pose 0.3,0.0,0.16,0.0,0.0,0.0 \
  --tcp_offset 0.0,0.0,0.0 \
  --num_action_steps 20 \
  --skip_action_steps 3 \
  --dt 0.025 \
  --interp_step_size 0.0025
```

主要参数：

```text
--task                checkpoint 子目录名
--can                 Startouch CAN 接口
--camera_dev          /dev/videoN 中的 N
--ckpt_name           checkpoint 文件名，默认 eval_ckpt_name
--init_pose           初始位姿，xyz 单位米，rpy 单位弧度
--tcp_offset          法兰到 TCP 的工具偏移，单位米
--tcp_debug           打印 TCP/flange 转换细节
--num_action_steps    每次模型输出 action chunk 后执行的步长周期
--skip_action_steps   每个 chunk 前几步跳过
--dt                  插值每小步 sleep 时间
--interp_step_size    插值最大平移步长，单位米
--wait_for_enter      等待 Enter 后开始
--no_display          不显示相机窗口
```

Startouch 脚本使用 YU12/I420 相机读取逻辑：

```text
raw YU12 -> BGR -> RGB -> resize 到 224x224
```

状态和动作转换：

```text
状态读取：Startouch flange pose -> 可选 TCP compensation -> ACT m/rad
模型输出：ACT TCP m/rad -> flange pose -> Startouch set_end_effector_pose_euler_raw
夹爪：ACT gripper_open 0~1 -> Startouch setGripperPosition
```

如果训练数据就是法兰位置，`--tcp_offset` 使用 `0.0,0.0,0.0`。如果训练数据是夹爪尖 TCP，需要填写实际标定的工具偏移。

## Startouch 双臂推理

脚本：

```text
rollout_startouch_tcp_pro_dual_arm.py
```

示例：

```bash
STARTOUCH_SDK_PATH=/Users/alanliu/openpi_depth/startouch_sdk/interface_py \
python rollout_startouch_tcp_pro_dual_arm.py \
  --task K001_dual_arm \
  --left_can can0 \
  --right_can can1 \
  --left_camera_dev 0 \
  --right_camera_dev 2 \
  --left_init_pose 0.3,0.04,0.16,0.0,0.0,0.0 \
  --right_init_pose 0.3,-0.04,0.16,0.0,0.0,0.0 \
  --left_tcp_offset 0.0,0.0,0.0 \
  --right_tcp_offset 0.0,0.0,0.0 \
  --num_action_steps 20 \
  --skip_action_steps 3 \
  --dt 0.025 \
  --interp_step_size 0.0025
```

如果双臂共用同一路相机图像做调试：

```bash
python rollout_startouch_tcp_pro_dual_arm.py \
  --task K001_dual_arm \
  --left_can can0 \
  --right_can can1 \
  --left_camera_dev 0 \
  --share_camera
```

主要参数：

```text
--task                checkpoint 子目录名
--left_can            robot_0 / left arm 的 CAN 接口
--right_can           robot_1 / right arm 的 CAN 接口
--left_camera_dev     robot_0 / left camera 的设备编号
--right_camera_dev    robot_1 / right camera 的设备编号
--share_camera        使用左相机图像同时作为右相机输入
--ckpt_name           checkpoint 文件名，默认 eval_ckpt_name
--left_init_pose      左臂初始位姿，xyz 米，rpy 弧度
--right_init_pose     右臂初始位姿，xyz 米，rpy 弧度
--tcp_offset          左右共用 TCP offset
--left_tcp_offset     左臂单独 TCP offset
--right_tcp_offset    右臂单独 TCP offset
--tcp_debug           打印 TCP/flange 转换细节
--no_display          不显示相机窗口
```

双臂动作切分：

```text
action[:7]    -> robot_0 / left arm
action[7:14] -> robot_1 / right arm
```

## 原始数据 replay

如果想在训练前直接复现原始 TXT 数据，而不是使用 ACT checkpoint，请使用数据检查目录中的 replay 脚本，详见：

[tool/data_check/readme.md](tool/data_check/readme.md)

对应脚本：

```text
TEST_replay_single_arm_from_txt_xarm.py
TEST_replay_single_arm_from_txt_startouch.py
TEST_replay_dual_arm_from_txt_xarm.py
TEST_replay_dual_arm_from_txt_startouch.py
TEST_replay_dual_arm_trajectory_from_hdf5.py
```

这些脚本适合检查：

```text
1. 原始轨迹坐标变换是否正确
2. 夹爪方向是否正确
3. 起始点和终点是否安全
4. xArm / Startouch 控制接口是否可用
```

## 常见问题

### 1. load_state_dict shape mismatch

通常是 checkpoint 的单臂/双臂配置和当前推理配置不一致：

```text
单臂 checkpoint: state_dim/action_dim = 7，camera_names = ['front']
双臂 checkpoint: state_dim/action_dim = 14，camera_names = 2 路
```

检查：

```text
config/config.py 中 SINGLE_ARM_POLICY_CONFIG / DUAL_ARM_POLICY_CONFIG
推理脚本使用的 --task 是否指向正确 checkpoint 目录
```

### 2. HDF5 KeyError

单臂数据应为根目录格式：

```text
/action
/observations/qpos
/observations/images/front
```

双臂数据应为分组格式：

```text
/robot_0/action
/robot_1/action
/robot_0/observations/qpos
/robot_1/observations/qpos
```

如果格式不对，回到数据转换流程检查：

[tool/data_conversion/readme.md](tool/data_conversion/readme.md)

### 3. 推理时动作方向或姿态不对

优先检查：

```text
1. CONVERSION_data_process_tcp_step1.py 中 base_pose / ROBOT_CONFIGS 是否正确
2. 单臂是否使用了正确的 xyz/rpy 配置
3. xArm 下发 rpy 是否为度
4. Startouch 下发 rpy 是否为弧度
5. TCP offset 是否和训练标签一致
```

### 4. 图像颜色不对

转换阶段和推理阶段需要保持 RGB/BGR 一致。数据检查可先用：

```bash
python tool/data_check/TEST_playback_hdf5_dual_images.py /path/to/hdf5_dir --fps 20
```

如果颜色反了，参考数据检查 README 中的 `--bgr` 说明。

### 5. 训练显存不够

可调小：

```text
batch_size_train
batch_size_val
num_queries
hidden_dim
dim_feedforward
```

也可以增加：

```text
grad_accum
```

## 推荐最小验证路径

单臂：

```bash
# 1. 配置 SINGLE_ARM_DATA_DIR 和 SINGLE_ARM_CHECKPOINT_DIR
# 2. 先用少量数据训练
python train_single_arm.py --task smoke_single

# 3. 确认 checkpoint
ls /path/to/single_ckpt/smoke_single

# 4. 真机前先检查原始 replay 或 HDF5 数值
python tool/data_check/TEST_replay_single_arm_from_txt_xarm.py --traj /path/to/merged_trajectory.txt --dry_run
```

双臂：

```bash
# 1. 配置 DATA_DIR 和 CHECKPOINT_DIR
# 2. 检查双臂图像
python tool/data_check/TEST_playback_hdf5_dual_images.py /path/to/dual_hdf5 --fps 20 --index 0

# 3. 小范围训练
python train_dual_arm.py --task smoke_dual

# 4. dry-run 双臂轨迹复现
python tool/data_check/TEST_replay_dual_arm_trajectory_from_hdf5.py \
  --hdf5 /path/to/dual_hdf5/episode_000000.hdf5 \
  --dry_run \
  --step_interval 10 \
  --max_steps 100
```

## 维护建议

新增任务时，建议按如下方式命名：

```text
<任务名>_single_arm
<任务名>_dual_arm
```

每个任务 checkpoint 目录至少保留：

```text
dataset_stats.pkl
policy_last.ckpt
policy_best.ckpt
train_info.txt   # 如果有
```

这样后续推理脚本只需要传 `--task`，即可自动找到同一任务下的归一化参数和模型权重。
