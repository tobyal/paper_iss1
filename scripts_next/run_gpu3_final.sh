#!/bin/bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_pvl
export CUDA_VISIBLE_DEVICES=3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/ubuntu/anaconda3/envs/zhy_llama/bin/python

echo "=== GPU 3 FAST FINISH: E3.4 QWEN (Q_C3, Q_C5) + E6.3 C5 MULTISEED (s43, s44) ==="
$PY -u scripts_next/train_qwen_controlled.py --exp_id Q_C3_paired_2048_plain_bce --mode paired_bce --max_len 2048 --lora_r 16 --pair_batch_size 2 --grad_accum 4 --epochs 2 --lr 1e-4 --seed 42
$PY -u scripts_next/train_qwen_controlled.py --exp_id Q_C5_paired_2048_plain_rank --mode paired_rank --max_len 2048 --lora_r 16 --pair_batch_size 2 --grad_accum 4 --epochs 2 --lr 1e-4 --seed 42

for SD in 43 44; do
  $PY -u scripts_next/train_controlled_factorial.py --exp_id C5_paired_1024x5_plain_rank --wave Wave5_MultiSeed --hypothesis E6.3_multiseed_C5 --independent_vars "ctx=1024x5,head=plain,obj=bce+true_rank" \
    --data_mode paired_batch --head_type plain --rank_mode true_pair --bce_w 1.0 --loss_pair_w 1.5 \
    --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed $SD
done

echo "=== GPU 3 FINAL SUITE ALL DONE ==="
