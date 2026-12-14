#!/bin/bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_pvl
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/ubuntu/anaconda3/envs/zhy_llama/bin/python

echo "Waiting for Wave 2 (PID 2682714) to finish C11..."
while kill -0 2682714 2>/dev/null; do
  sleep 30
done
echo "Wave 2 finished! Starting E3.4 Qwen2.5-Coder-1.5B Controlled Ablation on GPU 1..."

$PY -u scripts_next/train_qwen_controlled.py --exp_id Q_D1_bal_full_2048_plain_bce --mode bal_full_bce --max_len 2048 --lora_r 16 --pair_batch_size 2 --grad_accum 4 --epochs 2 --lr 1e-4 --seed 42
$PY -u scripts_next/train_qwen_controlled.py --exp_id Q_C3_paired_2048_plain_bce --mode paired_bce --max_len 2048 --lora_r 16 --pair_batch_size 2 --grad_accum 4 --epochs 2 --lr 1e-4 --seed 42
$PY -u scripts_next/train_qwen_controlled.py --exp_id Q_C5_paired_2048_plain_rank --mode paired_rank --max_len 2048 --lora_r 16 --pair_batch_size 2 --grad_accum 4 --epochs 2 --lr 1e-4 --seed 42

echo "Starting E6.3 Multi-Seed Confirmation for simple strong baseline C5 (seeds 43, 44)..."
for SD in 43 44; do
  $PY -u scripts_next/train_controlled_factorial.py --exp_id C5_paired_1024x5_plain_rank --wave Wave5_MultiSeed --hypothesis E6.3_multiseed_C5 --independent_vars "ctx=1024x5,head=plain,obj=bce+true_rank" \
    --data_mode paired_batch --head_type plain --rank_mode true_pair --bce_w 1.0 --loss_pair_w 1.5 \
    --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed $SD
done

echo "=== E3.4 QWEN & E6.3 C5 MULTISEED ALL DONE ==="
