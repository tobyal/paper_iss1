#!/bin/bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_pvl
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo '=== STEP 1: B0_unixcoder_official SEED 43 (keep_ckpt for DiverseVul) ==='
/home/ubuntu/anaconda3/envs/zhy_llama/bin/python -u src/train_exp.py \
  --exp_name B0_unixcoder_official \
  --model_dir /home/kxliu/.hf_cache_pvl/local_models/unixcoder-base \
  --cache_path /home/kxliu/.hf_cache_pvl/cache_unixcoder_4096.pt \
  --arch baseline --win_len 512 --stride 384 --max_windows 1 \
  --sampling full --unpaired_batch_size 64 --eval_batch_size 128 --eval_max_windows_per_batch 128 \
  --epochs 4 --lr 2e-5 --head_lr_mult 1.0 --pos_weight 1.0 \
  --select_metric f1 --seed 43 --unlock_test --save_preds --keep_ckpt

echo '=== STEP 2: DIVERSEVUL ZERO-SHOT BENCHMARK (20,089 DEDUP UNSEEN FUNCS) ==='
/home/ubuntu/anaconda3/envs/zhy_llama/bin/python -u scripts/eval_diversevul_suite.py \
  --models B0_unixcoder_official_seed43 T1_surf_1024x3_seed42 V1_cas_wade_hard12_seed42 H5_wade_1024x5_seed42

echo '=== GPU0 WAVE3 DONE ==='
