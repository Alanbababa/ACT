#!/usr/bin/env bash
# 单臂 ACT 单机多卡训练入口
# 用法: ./train_single_arm_ddp.sh  或  ./train_single_arm_ddp.sh [--task TASK] [--nproc N] [--gpus "0,1,2"]
# 无参数时默认: task=K001_single_arm, gpus=0,1,2,3。数据范围在 config.config 的 SINGLE_ARM_TASK_CONFIG['episode_ranges'] 中配置。

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

TASK="K001_single_arm"
NPROC=""
GPUS="0,1,2,3"

while [[ $# -gt 0 ]]; do
  case $1 in
    --task)
      TASK="$2"
      shift 2
      ;;
    --nproc)
      NPROC="$2"
      shift 2
      ;;
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    *)
      echo "未知参数: $1"
      echo "用法: $0 [--task TASK] [--nproc N] [--gpus \"0,1,2\"]"
      exit 1
      ;;
  esac
done

# 指定 GPU 序号时，只让这些 GPU 对当前进程可见
if [[ -n "$GPUS" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
  NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
  echo "使用 GPU 序号: $GPUS（共 $NPROC 张）启动单臂 DDP 训练 (task=$TASK)"
  exec torchrun --nproc_per_node="$NPROC" train_single_arm_ddp.py --task "$TASK"
fi

if [[ -n "$NPROC" ]]; then
  echo "使用 $NPROC 张 GPU 启动单臂 DDP 训练 (task=$TASK)"
  exec torchrun --nproc_per_node="$NPROC" train_single_arm_ddp.py --task "$TASK"
else
  NGPU=$(python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
  if [[ "$NGPU" -gt 1 ]]; then
    echo "检测到 $NGPU 张 GPU，使用 torchrun 启动单臂 DDP 训练 (task=$TASK)"
    exec torchrun --nproc_per_node="$NGPU" train_single_arm_ddp.py --task "$TASK"
  else
    echo "单卡/无 GPU，直接运行单臂训练 (task=$TASK)"
    exec python train_single_arm_ddp.py --task "$TASK"
  fi
fi
