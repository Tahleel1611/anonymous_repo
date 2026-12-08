# Data Manifests & Integrity Audit Records

Place the Kaggle-exported manifest and audit CSVs in this directory:

- `clean_manifest_120_problems.csv`: The 120 clean problem clusters (`360` Indic items across `hi`, `bn`, `ta`, with `source_id` cluster IDs and `in_pilot_30` / `exec_block` metadata).
- `corrupted_manifest_audit.csv`: The 30-cluster integrity audit record (`60` affected rows across `bn` and `ta`) documenting truncated dataframe serialization strings excluded from evaluation.
- Optional nested subset definitions (`N=60`, `N=100`, `N=120` `source_id` lists) derived deterministically by placing `in_pilot_30 == True` first followed by sorted `source_id`.

## Upstream Dataset Pointers
- **Indic Prompts:** [`sarvamai/gsm8k-indic`](https://huggingface.co/datasets/sarvamai/gsm8k-indic) (`hi`, `bn`, `ta`, and `_roman` configurations).
- **English Source / MGSM Controls:** GSM8K test split and MGSM (`E0`, `E1` paired English controls).
