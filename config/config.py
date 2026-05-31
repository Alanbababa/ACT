import os
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = "1"
import torch

USE_DEPTH_ANYTHING = False
USE_LANG_SAM = False

# 路径与设备
DATA_DIR = '/root/Users/liuxiaohang/Data/K001/ACT/hdf5_output_224_rgb_rpy_newP2_filtered'
CHECKPOINT_DIR = '/root/Users/liuxiaohang/ACT_DualArm_rpy/ckpt'
SINGLE_ARM_DATA_DIR = DATA_DIR
SINGLE_ARM_CHECKPOINT_DIR = CHECKPOINT_DIR.replace('DualArm', 'SingleArm')
device = 'cpu'
if torch.cuda.is_available():
    device = 'cuda'
os.environ['DEVICE'] = device

# 双臂任务配置 (xyz+rpy: 每臂 7 维 qpos/action，双臂拼接 14 维)
DUAL_ARM_TASK_CONFIG = {
    'dataset_dir': DATA_DIR,
    'episode_len': 310,
    'state_dim': 14,   # 7*2: robot_0(7) + robot_1(7), 每臂 xyz+rpy+gripper
    'action_dim': 14,  # 7*2
    'cam_width': 224,
    'cam_height': 224,
    'camera_names': ['front'],  # 每臂内的相机名（与 robot_prefixes 交叉 → 2 路图像）
    'robot_prefixes': ['robot_0', 'robot_1'],
    # 数据范围：None 表示用目录下全部 .hdf5；字符串如 "0-30,50-100" 表示只用这些 episode 区间（闭区间）
    'episode_ranges': None,  # 例如 "0-30,50-100"
}

# 双臂策略配置 (ACT)
DUAL_ARM_POLICY_CONFIG = {
    'lr': 1e-5,
    'device': device,
    'num_queries': 50,
    'kl_weight': 100,
    'hidden_dim': 512,
    'dim_feedforward': 3200,
    'lr_backbone': 1e-5,
    'backbone': 'resnet18',
    'enc_layers': 4,
    'dec_layers': 7,
    'nheads': 8,
    'camera_names': ['front_left', 'front_right'],  # 2 个条目 → 模型建 2 个 backbone（对应双臂 2 路图像）
    'policy_class': 'ACT',
    'temporal_agg': False,
    'state_dim': 14,   # 双臂 action/qpos 拼接维度 (7+7)
    'detrvae_input_dim': 14,
}

# 双臂训练配置
DUAL_ARM_TRAIN_CONFIG = {
    'seed': 42,
    'num_epochs': 20000,
    'batch_size_val': 512,
    'batch_size_train': 512,
    'grad_accum': 2,
    'eval_ckpt_name': 'policy_last.ckpt',
    'checkpoint_dir': CHECKPOINT_DIR,
}

# 单臂任务配置 (xyz+rpy: 7 维 qpos/action)
# 与 CONVERSION_raw2hdf5.py 的单臂输出保持一致：
# /action, /observations/qpos, /observations/images/front
SINGLE_ARM_TASK_CONFIG = {
    'dataset_dir': SINGLE_ARM_DATA_DIR,
    'episode_len': 310,
    'state_dim': 7,   # xyz+rpy+gripper
    'action_dim': 7,
    'cam_width': 224,
    'cam_height': 224,
    'camera_names': ['front'],
    # 数据范围：None 表示用目录下全部 .hdf5；字符串如 "0-30,50-100" 表示只用这些 episode 区间（闭区间）
    'episode_ranges': None,
}

# 单臂策略配置 (ACT)
SINGLE_ARM_POLICY_CONFIG = DUAL_ARM_POLICY_CONFIG.copy()
SINGLE_ARM_POLICY_CONFIG.update({
    'camera_names': ['front'],
    'state_dim': 7,
    'detrvae_input_dim': 7,
})

# 单臂训练配置
SINGLE_ARM_TRAIN_CONFIG = DUAL_ARM_TRAIN_CONFIG.copy()
SINGLE_ARM_TRAIN_CONFIG.update({
    'checkpoint_dir': SINGLE_ARM_CHECKPOINT_DIR,
})

# wandb（可选）
WANDB_CONFIG = {
    'enabled': True,
    'project': 'OneStar_ACT_dual_arm',
    'single_arm_project': 'OneStar_ACT_single_arm',
}
