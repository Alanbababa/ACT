# 双臂 ACT 模型训练脚本 (xyz+rpy)
# 数据格式: /robot_0, /robot_1 每组含 action{300,7}, observations/qpos{300,7}, observations/images/front{300,224,224,3}
# 可选: observations/T_left_to_right_9d 或 T_right_to_left_9d {300,9}
from config.config import DUAL_ARM_TASK_CONFIG, DUAL_ARM_POLICY_CONFIG, DUAL_ARM_TRAIN_CONFIG, WANDB_CONFIG

import sys
import torch
import numpy as np
import os
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
DETR_PATH = os.path.join(CURRENT_DIR, 'detr')
sys.path.append(DETR_PATH)
import pickle
import shutil
import argparse
from copy import deepcopy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model.utils import make_policy, load_data_dual_arm, compute_dict_mean, detach_dict, set_seed
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

def parse_episode_ranges(s):
    """解析 '0-30,50-100' 为 [(0,30), (50,100)]，区间闭区间 [a,b]"""
    if not s or not s.strip():
        return None
    ranges = []
    for part in s.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-', 1)
            ranges.append((int(a.strip()), int(b.strip())))
        else:
            i = int(part)
            ranges.append((i, i))
    return ranges if ranges else None


parser = argparse.ArgumentParser()
parser.add_argument('--task', type=str, default="K001_0309_1")
args = parser.parse_args()
task = args.task

task_cfg = DUAL_ARM_TASK_CONFIG
train_cfg = DUAL_ARM_TRAIN_CONFIG
policy_config = DUAL_ARM_POLICY_CONFIG.copy()
checkpoint_dir = os.path.join(train_cfg['checkpoint_dir'], task)

device = os.environ['DEVICE']


def forward_pass(data, policy):
    image_data, qpos_data, action_data, is_pad = data
    image_data = image_data.to(device)
    qpos_data = qpos_data.to(device)
    action_data = action_data.to(device)
    is_pad = is_pad.to(device)
    return policy(qpos_data, image_data, action_data, is_pad)


def plot_history(train_history, validation_history, num_epochs, ckpt_dir, seed):
    for key in train_history[0]:
        plot_path = os.path.join(ckpt_dir, f'train_val_{key}_seed_{seed}.png')
        plt.figure()
        train_values = [summary[key].item() for summary in train_history]
        val_values = [summary[key].item() for summary in validation_history]
        plt.plot(np.linspace(0, num_epochs - 1, len(train_history)), train_values, label='train')
        plt.plot(np.linspace(0, num_epochs - 1, len(validation_history)), val_values, label='validation')
        plt.tight_layout()
        plt.legend()
        plt.title(key)
        plt.savefig(plot_path)
    print(f'Saved plots to {ckpt_dir}')


def train_bc(train_dataloader, val_dataloader, policy_config, task, num_episodes):
    if WANDB_AVAILABLE and WANDB_CONFIG.get('enabled', True):
        wandb_cfg = {
            'task': task,
            'num_episodes': num_episodes,
            **{k: v for k, v in train_cfg.items()},
            **{k: v for k, v in policy_config.items() if k != 'device' and isinstance(v, (int, float, str, bool, list))},
            **{k: v for k, v in task_cfg.items() if k != 'dataset_dir' and isinstance(v, (int, float, str, bool, list))},
        }
        wandb.init(project=WANDB_CONFIG.get('project', 'OneStar_ACT_dual_arm'), name=task, config=wandb_cfg)

    policy = make_policy(policy_config['policy_class'], policy_config)
    policy.to(device)

    optimizer = policy.configure_optimizers()
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_history = []
    validation_history = []
    min_val_loss = float('inf')
    best_ckpt_info = None

    for epoch in tqdm(range(train_cfg['num_epochs']), desc='Epochs'):
        print(f'\nEpoch {epoch}')

        # validation
        with torch.inference_mode():
            policy.eval()
            epoch_dicts = []
            for batch_idx, data in enumerate(val_dataloader):
                forward_dict = forward_pass(data, policy)
                epoch_dicts.append(forward_dict)
            epoch_summary = compute_dict_mean(epoch_dicts)
            validation_history.append(epoch_summary)

            epoch_val_loss = epoch_summary['loss']
            if epoch_val_loss < min_val_loss:
                min_val_loss = epoch_val_loss
                best_ckpt_info = (epoch, min_val_loss, deepcopy(policy.state_dict()))
        print(f'Val loss:   {epoch_val_loss.item():.5f}')
        summary_string = ''
        for k, v in epoch_summary.items():
            summary_string += f'{k}: {v.item():.3f} '
        print(summary_string)

        if WANDB_AVAILABLE and WANDB_CONFIG.get('enabled', True):
            wandb.log({f'val/{k}': v.item() for k, v in epoch_summary.items()}, step=epoch)

        # training
        policy.train()
        optimizer.zero_grad()
        num_train_batches = 0
        grad_accum = train_cfg.get('grad_accum', 1)
        for batch_idx, data in enumerate(train_dataloader):
            forward_dict = forward_pass(data, policy)
            loss = forward_dict['loss'] / grad_accum
            loss.backward()
            if (batch_idx + 1) % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
            train_history.append(detach_dict(forward_dict))
            num_train_batches = batch_idx + 1
        if num_train_batches > 0 and num_train_batches % grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()

        if num_train_batches == 0:
            print(f'[Warn] Epoch {epoch}: no training batches (batch_size may be larger than dataset). Skipping.')
            continue

        epoch_start = len(train_history) - num_train_batches
        epoch_summary = compute_dict_mean(train_history[epoch_start:])
        epoch_train_loss = epoch_summary['loss']
        print(f'Train loss: {epoch_train_loss.item():.5f}')
        summary_string = ''
        for k, v in epoch_summary.items():
            summary_string += f'{k}: {v.item():.3f} '
        print(summary_string)

        if WANDB_AVAILABLE and WANDB_CONFIG.get('enabled', True):
            wandb.log({f'train/{k}': v.item() for k, v in epoch_summary.items()}, step=epoch)

        if epoch % 200 == 0:
            ckpt_path = os.path.join(checkpoint_dir, f"policy_epoch_{epoch}_seed_{train_cfg['seed']}.ckpt")
            torch.save(policy.state_dict(), ckpt_path)
            plot_history(train_history, validation_history, epoch, checkpoint_dir, train_cfg['seed'])

    ckpt_path = os.path.join(checkpoint_dir, 'policy_last.ckpt')
    torch.save(policy.state_dict(), ckpt_path)
    if best_ckpt_info is not None:
        best_ckpt_path = os.path.join(checkpoint_dir, 'policy_best.ckpt')
        torch.save(best_ckpt_info[2], best_ckpt_path)
        print(f'Saved best checkpoint (epoch {best_ckpt_info[0]}, val_loss {float(best_ckpt_info[1]):.5f})')

    if WANDB_AVAILABLE and WANDB_CONFIG.get('enabled', True):
        wandb.finish()


if __name__ == '__main__':
    set_seed(train_cfg['seed'])

    os.makedirs(checkpoint_dir, exist_ok=True)

    train_info_src = os.path.join(CURRENT_DIR, 'train_info.txt')
    if os.path.isfile(train_info_src):
        shutil.copy2(train_info_src, os.path.join(checkpoint_dir, 'train_info.txt'))
        print(f'Copied train_info.txt to {checkpoint_dir}')

    data_dir = task_cfg['dataset_dir']
    episode_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.hdf5') and not f.endswith('.bak')])

    episode_ranges_cfg = task_cfg.get('episode_ranges')
    episode_ranges = parse_episode_ranges(episode_ranges_cfg if isinstance(episode_ranges_cfg, str) else None)
    if episode_ranges is not None:
        def ep_num(f):
            name = os.path.splitext(f)[0]
            parts = name.split('_')
            for p in reversed(parts):
                if p.isdigit():
                    return int(p)
            return -1
        episode_files = [f for f in episode_files if any(a <= ep_num(f) <= b for a, b in episode_ranges)]
        print(f'Episode ranges (config): {episode_ranges_cfg} -> using {len(episode_files)} episodes')

    num_episodes = len(episode_files)

    if num_episodes == 0:
        raise FileNotFoundError(f'No .hdf5 files found in {data_dir} (or none in given episode_ranges)')

    print(f'Found {num_episodes} episodes')

    train_dataloader, val_dataloader, stats, _ = load_data_dual_arm(
        data_dir,
        num_episodes,
        task_cfg['camera_names'],
        train_cfg['batch_size_train'],
        train_cfg['batch_size_val'],
        task_cfg.get('robot_prefixes', ['robot_0', 'robot_1']),
        episode_files=episode_files
    )

    stats_path = os.path.join(checkpoint_dir, 'dataset_stats.pkl')
    with open(stats_path, 'wb') as f:
        pickle.dump(stats, f)

    train_bc(train_dataloader, val_dataloader, policy_config, task, num_episodes)
