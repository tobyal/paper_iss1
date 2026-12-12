#!/usr/bin/env bash
set -e
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/ubuntu/anaconda3/envs/zhy_llama/bin/python
SRC=/mnt/sda/ubuntu/lkx/papers/paper_pvl/src/train_causal_verifier.py

# 1. Ablation A2: WADE-Net truncated at 512x1 (isolates exact gain of 1024x5 4096-token coverage!)
$PY -u $SRC \
  --exp_name A2_wade_512x1 \
  --win_len 512 --stride 384 --max_windows 1 \
  --topk_tokens 8 \
  --pair_batch_size 4 --grad_accum 2 \
  --epochs 5 --lr 2e-5 --head_lr_mult 5.0 \
  --pair_margin 2.5 --loss_pair_w 1.5 --loss_diff_w 1.0 --diff_pos_weight 12.0 \
  --select_metric paired --grad_ckpt --seed 42 --unlock_test

# 2. Multi-seed confirmation: H5_wade_1024x5 Seed 43 (locked test evaluation!)
$PY -u $SRC \
  --exp_name H5_wade_1024x5 \
  --win_len 1024 --stride 768 --max_windows 5 \
  --topk_tokens 8 \
  --pair_batch_size 2 --grad_accum 4 \
  --epochs 5 --lr 2e-5 --head_lr_mult 5.0 \
  --pair_margin 2.5 --loss_pair_w 1.5 --loss_diff_w 1.0 --diff_pos_weight 12.0 \
  --select_metric paired --grad_ckpt --seed 43 --unlock_test
