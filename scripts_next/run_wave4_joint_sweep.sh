#!/bin/bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_pvl
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/ubuntu/anaconda3/envs/zhy_llama/bin/python
TR=scripts_next/train_controlled_factorial.py

echo "=== WAVE 4: E4.1 JOINT OBJECTIVE SWEEP (L = L_global + lam * L_pair, 512x1 PLAIN HEAD) ==="
for LAM in 0.0 0.25 0.5 1.0 2.0 4.0; do
  TAG=$(echo $LAM | tr '.' 'p')
  $PY -u $TR --exp_id "E41_joint_lam${TAG}_512" --wave Wave4_E41 --hypothesis E4.1_joint_sweep --independent_vars "lambda=${LAM}" \
    --data_mode joint_stream --head_type plain --rank_mode true_pair --bce_w 1.0 --loss_pair_w $LAM \
    --joint_neg_per_epoch 25000 --win_len 512 --stride 384 --max_windows 1 --batch_size 16 --pair_batch_size 4 --grad_accum 2 --epochs 4 --grad_ckpt --select_rule composite --seed 42
done

echo "=== WAVE 4: E4.2 J2 SHARED ENCODER TWO-HEAD (Global Head + Pair Head, 512x1) ==="
$PY -u $TR --exp_id "E42_J2_twohead_512" --wave Wave4_E42 --hypothesis E4.2_shared_enc_twohead --independent_vars "head=two_head,lambda=1.0" \
  --data_mode joint_stream --head_type two_head --rank_mode true_pair --bce_w 1.0 --loss_pair_w 1.0 \
  --joint_neg_per_epoch 25000 --win_len 512 --stride 384 --max_windows 1 --batch_size 16 --pair_batch_size 4 --grad_accum 2 --epochs 4 --grad_ckpt --select_rule composite --seed 42

echo "=== WAVE 5: E6.3 MULTI-SEED CONFIRMATION (C5 plain_rank vs C8 wade_truediff, seeds 43 & 44) ==="
for SD in 43 44; do
  $PY -u $TR --exp_id "C5_paired_1024x5_plain_rank" --wave Wave5_MultiSeed --hypothesis E6.3_multiseed_C5 --independent_vars "ctx=1024x5,head=plain,obj=bce+true_rank" \
    --data_mode paired_batch --head_type plain --rank_mode true_pair --bce_w 1.0 --loss_pair_w 1.5 \
    --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed $SD
  $PY -u $TR --exp_id "C8_paired_1024x5_wade_truediff" --wave Wave5_MultiSeed --hypothesis E6.3_multiseed_C8 --independent_vars "ctx=1024x5,head=dual_ev,obj=bce+rank,diff=true" \
    --data_mode paired_batch --head_type dual_ev --rank_mode true_pair --diff_mode true --bce_w 1.0 --loss_pair_w 1.5 --loss_diff_w 1.0 \
    --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed $SD
done

echo "=== WAVE 4 & 5 TRAINING DONE ==="
