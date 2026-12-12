#!/bin/bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_pvl
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo '=== G1_gcb_wade_512x6 SEED 43 (GraphCodeBERT multi-seed locked test) ==='
/home/ubuntu/anaconda3/envs/zhy_llama/bin/python -u src/train_causal_verifier.py \
  --exp_name G1_gcb_wade_512x6 \
  --model_dir /home/kxliu/.hf_cache_pvl/local_models/graphcodebert-base \
  --cache_path /home/kxliu/.hf_cache_pvl/cache_graphcodebert_4096.pt \
  --win_len 512 --stride 384 --max_windows 6 --topk_tokens 8 \
  --pair_batch_size 2 --grad_accum 4 --epochs 5 --lr 2e-5 --head_lr_mult 5.0 \
  --pair_margin 2.5 --loss_pair_w 1.5 --loss_diff_w 1.0 --diff_pos_weight 12.0 \
  --neg_per_pair 0 --loss_vds_w 0.0 --benign_haz_w 0.25 \
  --select_metric paired --grad_ckpt --seed 43 --unlock_test

echo '=== GPU0 WAVE3B DONE ==='
