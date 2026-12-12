#!/bin/bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_pvl
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo '=== STEP 1: LOCKED TEST EVAL ON SAVED CKPTS ==='
/home/ubuntu/anaconda3/envs/zhy_llama/bin/python -u scripts/eval_locked_ckpts.py

echo '=== STEP 2: B3_graphcodebert_official SEED 42 ==='
/home/ubuntu/anaconda3/envs/zhy_llama/bin/python -u src/train_exp.py \
  --exp_name B3_graphcodebert_official \
  --model_dir /home/kxliu/.hf_cache_pvl/local_models/graphcodebert-base \
  --cache_path /home/kxliu/.hf_cache_pvl/cache_graphcodebert_4096.pt \
  --arch baseline --win_len 512 --stride 384 --max_windows 1 \
  --sampling full --unpaired_batch_size 64 --eval_batch_size 128 --eval_max_windows_per_batch 128 \
  --epochs 4 --lr 2e-5 --head_lr_mult 1.0 --pos_weight 1.0 \
  --select_metric f1 --seed 42 --unlock_test --save_preds

echo '=== STEP 3: A3_wade_no_guard_1024x5 SEED 42 ==='
/home/ubuntu/anaconda3/envs/zhy_llama/bin/python -u src/train_causal_verifier.py \
  --exp_name A3_wade_no_guard_1024x5 \
  --model_dir /home/kxliu/.hf_cache_pvl/local_models/unixcoder-base \
  --cache_path /home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt \
  --win_len 1024 --stride 768 --max_windows 5 --topk_tokens 8 \
  --pair_batch_size 2 --grad_accum 4 --epochs 5 --lr 2e-5 --head_lr_mult 5.0 \
  --pair_margin 2.5 --loss_pair_w 1.5 --loss_diff_w 1.0 --diff_pos_weight 12.0 \
  --neg_per_pair 0 --loss_vds_w 0.0 --benign_haz_w 0.25 --no_guard \
  --select_metric paired --grad_ckpt --seed 42 --unlock_test

echo '=== GPU1 WAVE2 ALL DONE ==='
