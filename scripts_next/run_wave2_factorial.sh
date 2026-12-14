#!/bin/bash
set -e
cd /mnt/sda/ubuntu/lkx/papers/paper_pvl
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/ubuntu/anaconda3/envs/zhy_llama/bin/python
TR=scripts_next/train_controlled_factorial.py

echo "=== WAVE 2A: E3.1 DATA DISTRIBUTION (512x1 PLAIN HEAD BCE) ==="
$PY -u $TR --exp_id D1_bal_full_512_bce --wave Wave2A --hypothesis E3.1_data_dist --independent_vars "data=balanced_full" \
  --data_mode balanced_full --head_type plain --rank_mode none --win_len 512 --stride 384 --max_windows 1 --batch_size 16 --grad_accum 1 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id D2_C2_R0_paired_indep_512_bce --wave Wave2A --hypothesis E3.1_E3.2_E3.3_base --independent_vars "data=paired_indep" \
  --data_mode paired_indep --head_type plain --rank_mode none --win_len 512 --stride 384 --max_windows 1 --batch_size 16 --grad_accum 1 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id D3_rand_sub_512_bce --wave Wave2A --hypothesis E3.1_data_dist --independent_vars "data=rand_sub_7578" \
  --data_mode rand_sub --head_type plain --rank_mode none --win_len 512 --stride 384 --max_windows 1 --batch_size 16 --grad_accum 1 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id D4_matched_unpaired_512_bce --wave Wave2A --hypothesis E3.1_data_dist --independent_vars "data=len_matched_unpaired_7578" \
  --data_mode matched_unpaired --head_type plain --rank_mode none --win_len 512 --stride 384 --max_windows 1 --batch_size 16 --grad_accum 1 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id D5_paired_rand_anchor_512_bce --wave Wave2A --hypothesis E3.1_data_dist --independent_vars "data=paired+4x_rand_benign" \
  --data_mode paired_rand_anchor --head_type plain --rank_mode none --win_len 512 --stride 384 --max_windows 1 --pair_batch_size 4 --grad_accum 2 --anchor_negs_per_pair 4 --epochs 5 --grad_ckpt --select_rule composite --seed 42

$PY -u $TR --exp_id D6_paired_hard_anchor_512_bce --wave Wave2A --hypothesis E3.1_data_dist --independent_vars "data=paired+4x_hard_benign" \
  --data_mode paired_hard_anchor --head_type plain --rank_mode none --win_len 512 --stride 384 --max_windows 1 --pair_batch_size 4 --grad_accum 2 --anchor_negs_per_pair 4 --epochs 5 --grad_ckpt --select_rule composite --seed 42

echo "=== WAVE 2A: E3.2 RANKING OBJECTIVES (512x1 PLAIN HEAD, SAME PAIRED DATA) ==="
$PY -u $TR --exp_id R1_paired_512_rank_only --wave Wave2A --hypothesis E3.2_ranking --independent_vars "obj=rank_only" \
  --data_mode paired_batch --head_type plain --rank_mode true_pair --bce_w 0.0 --loss_pair_w 1.5 --win_len 512 --stride 384 --max_windows 1 --pair_batch_size 4 --grad_accum 2 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id R2_C4_paired_512_bce_truerank --wave Wave2A --hypothesis E3.2_E3.3_ranking --independent_vars "obj=bce+true_pair_rank" \
  --data_mode paired_batch --head_type plain --rank_mode true_pair --bce_w 1.0 --loss_pair_w 1.5 --win_len 512 --stride 384 --max_windows 1 --pair_batch_size 4 --grad_accum 2 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id R3_paired_512_bce_randrank --wave Wave2A --hypothesis E3.2_ranking --independent_vars "obj=bce+rand_pair_rank" \
  --data_mode paired_batch --head_type plain --rank_mode rand_pair --bce_w 1.0 --loss_pair_w 1.5 --win_len 512 --stride 384 --max_windows 1 --pair_batch_size 4 --grad_accum 2 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id R4_paired_512_bce_lenmatchrank --wave Wave2A --hypothesis E3.2_ranking --independent_vars "obj=bce+len_matched_rand_rank" \
  --data_mode paired_batch --head_type plain --rank_mode len_matched_pair --bce_w 1.0 --loss_pair_w 1.5 --win_len 512 --stride 384 --max_windows 1 --pair_batch_size 4 --grad_accum 2 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id R5_paired_512_bce_caclr --wave Wave2A --hypothesis E3.2_ranking --independent_vars "obj=bce+caclr_paired" \
  --data_mode paired_batch --head_type plain --rank_mode none --bce_w 1.0 --loss_caclr_w 0.5 --win_len 512 --stride 384 --max_windows 1 --pair_batch_size 4 --grad_accum 2 --epochs 5 --grad_ckpt --select_rule paired --seed 42

echo "=== WAVE 2B: E3.3 CONTEXT & ARCHITECTURE MATRIX (1024x5, SAME PAIRED DATA) ==="
$PY -u $TR --exp_id C3_paired_1024x5_plain_bce --wave Wave2B --hypothesis E3.3_context_arch --independent_vars "ctx=1024x5,head=plain,obj=bce" \
  --data_mode paired_indep --head_type plain --rank_mode none --win_len 1024 --stride 768 --max_windows 5 --batch_size 4 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed 42 --keep_ckpt

$PY -u $TR --exp_id C5_paired_1024x5_plain_rank --wave Wave2B --hypothesis E3.3_context_arch --independent_vars "ctx=1024x5,head=plain,obj=bce+true_rank" \
  --data_mode paired_batch --head_type plain --rank_mode true_pair --bce_w 1.0 --loss_pair_w 1.5 --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed 42 --keep_ckpt

$PY -u $TR --exp_id C6_paired_1024x5_haz_rank --wave Wave2B --hypothesis E3.3_context_arch --independent_vars "ctx=1024x5,head=hazard_only,obj=bce+rank+hazdiff" \
  --data_mode paired_batch --head_type hazard_only --rank_mode true_pair --diff_mode true --bce_w 1.0 --loss_pair_w 1.5 --loss_diff_w 1.0 --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed 42 --keep_ckpt

$PY -u $TR --exp_id C7_paired_1024x5_dual_nodiff --wave Wave2B --hypothesis E3.3_context_arch --independent_vars "ctx=1024x5,head=dual_ev,obj=bce+rank,diff=none" \
  --data_mode paired_batch --head_type dual_ev --rank_mode true_pair --diff_mode none --bce_w 1.0 --loss_pair_w 1.5 --loss_diff_w 0.0 --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed 42

$PY -u $TR --exp_id C8_paired_1024x5_wade_truediff --wave Wave2B --hypothesis E3.3_context_arch --independent_vars "ctx=1024x5,head=dual_ev,obj=bce+rank,diff=true" \
  --data_mode paired_batch --head_type dual_ev --rank_mode true_pair --diff_mode true --bce_w 1.0 --loss_pair_w 1.5 --loss_diff_w 1.0 --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed 42 --keep_ckpt

$PY -u $TR --exp_id C9_paired_1024x5_wade_randdiff --wave Wave2B --hypothesis E3.3_diff_control --independent_vars "ctx=1024x5,head=dual_ev,obj=bce+rank,diff=random" \
  --data_mode paired_batch --head_type dual_ev --rank_mode true_pair --diff_mode random --bce_w 1.0 --loss_pair_w 1.5 --loss_diff_w 1.0 --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed 42 --keep_ckpt

$PY -u $TR --exp_id C10_paired_1024x5_wade_shufdiff --wave Wave2B --hypothesis E3.3_diff_control --independent_vars "ctx=1024x5,head=dual_ev,obj=bce+rank,diff=shuffled" \
  --data_mode paired_batch --head_type dual_ev --rank_mode true_pair --diff_mode shuffled --bce_w 1.0 --loss_pair_w 1.5 --loss_diff_w 1.0 --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed 42 --keep_ckpt

$PY -u $TR --exp_id C11_paired_1024x5_wade_norank --wave Wave2B --hypothesis E3.3_context_arch --independent_vars "ctx=1024x5,head=dual_ev,obj=bce_only,diff=true" \
  --data_mode paired_batch --head_type dual_ev --rank_mode none --diff_mode true --bce_w 1.0 --loss_pair_w 0.0 --loss_diff_w 1.0 --win_len 1024 --stride 768 --max_windows 5 --pair_batch_size 2 --grad_accum 4 --epochs 5 --grad_ckpt --select_rule paired --seed 42

echo "=== WAVE 2 ALL DONE ==="
