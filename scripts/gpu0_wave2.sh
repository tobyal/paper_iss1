#!/bin/bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_pvl
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo '=== START H5_wade_1024x5 SEED 44 ==='
/home/ubuntu/anaconda3/envs/zhy_llama/bin/python -u src/train_causal_verifier.py \
  --exp_name H5_wade_1024x5 \
  --model_dir /home/kxliu/.hf_cache_pvl/local_models/unixcoder-base \
  --cache_path /home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt \
  --win_len 1024 --stride 768 --max_windows 5 --topk_tokens 8 \
  --pair_batch_size 2 --grad_accum 4 --epochs 5 --lr 2e-5 --head_lr_mult 5.0 \
  --pair_margin 2.5 --loss_pair_w 1.5 --loss_diff_w 1.0 --diff_pos_weight 12.0 \
  --neg_per_pair 0 --loss_vds_w 0.0 --benign_haz_w 0.25 \
  --select_metric paired --grad_ckpt --seed 44 --unlock_test --keep_ckpt

echo '=== START A1_wade_no_diff_1024x5 SEED 42 ==='
/home/ubuntu/anaconda3/envs/zhy_llama/bin/python -u src/train_causal_verifier.py \
  --exp_name A1_wade_no_diff_1024x5 \
  --model_dir /home/kxliu/.hf_cache_pvl/local_models/unixcoder-base \
  --cache_path /home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt \
  --win_len 1024 --stride 768 --max_windows 5 --topk_tokens 8 \
  --pair_batch_size 2 --grad_accum 4 --epochs 5 --lr 2e-5 --head_lr_mult 5.0 \
  --pair_margin 2.5 --loss_pair_w 1.5 --loss_diff_w 0.0 --diff_pos_weight 12.0 \
  --neg_per_pair 0 --loss_vds_w 0.0 --benign_haz_w 0.25 \
  --select_metric paired --grad_ckpt --seed 42 --unlock_test

echo '=== GPU0 WAVE2 ALL DONE ==='
