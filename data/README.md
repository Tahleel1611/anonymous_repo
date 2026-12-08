# Data Manifests & Integrity Audit Records

This directory contains the exact problem manifests, integrity audit log, and nested cluster subset definitions used across all experiments:

- `clean_manifest_120_problems.csv`: 120 clean problem clusters (`360` Indic items across `hi`, `bn`, and `ta`, with `source_id` cluster IDs and `in_pilot_30` / `exec_block` metadata).
- `corrupted_manifest_audit.csv`: 30-cluster integrity audit record (`60` affected rows across `bn` and `ta`) documenting truncated dataframe serialization strings excluded from evaluation.
- `cluster_subsets.csv`: Nested cluster membership table (`N=60 ⊂ N=100 ⊂ N=120`) mapping each `source_id` to `DeepSeek-R1-Distill-Llama-8B` (`N=60`), `Qwen3-8B` (`N=100`), and `Qwen3-4B` (`N=120`).

## Upstream Dataset Pointers
- **Indic Prompts:** [`sarvamai/gsm8k-indic`](https://huggingface.co/datasets/sarvamai/gsm8k-indic) (`hi`, `bn`, `ta`, and `_roman` configurations).
- **English Source / MGSM Controls:** Upstream GSM8K test split and MGSM (`E0`, `E1` paired English controls).
