# WADE-Net & CAS-WADE (PrimeVul ICSE 2025 First-Principles Research)

Official codebase, locked evaluation harness, experiment results, and full research report for **WADE-Net** (*Window-Aligned Dual-Evidence Causal Verifier*) and **CAS-WADE** (*Long-Context Surface Triage + Hard-Boundary One-Sided Causal Guard Veto*), built upon a first-principles audit of **PrimeVul** (*Vulnerability Detection with Code Language Models: How Far Are We?*, ICSE 2025, `arXiv:2403.18624`).

- **Full Research Report**: [RESEARCH_REPORT.md](./RESEARCH_REPORT.md)
- **Locked Experiment Ledger**: [results/ledger.csv](./results/ledger.csv)
- **Mechanistic & Statistical Significance Audit**: [results/final_mechanistic_and_stats_audit.txt](./results/final_mechanistic_and_stats_audit.txt)
- **Token-Level Localization Results**: [results/token_localization_test.json](./results/token_localization_test.json)
- **Zero-Shot Cross-Dataset DiverseVul (20,089 dedup funcs)**: [results/diversevul_zeroshot.json](./results/diversevul_zeroshot.json)

## Repository Structure

- `src/`: Core architectures, trainers, and immutable zero-leakage evaluation harness (`eval_harness.py`, `models.py`, `train_exp.py`, `train_causal_verifier.py`, `train_qwen.py`, `train_qwen_wade.py`, `gated_fusion.py`).
- `scripts/`: Pre-tokenization cache builder, error diagnostics, hard-boundary miner, locked test evaluators, token-level localization benchmark, DiverseVul zero-shot suite, and multi-GPU experiment runners.
- `results/`: Complete locked JSON summaries, experiment ledger, mechanistic breakdowns, and paired bootstrap / McNemar significance outputs.
