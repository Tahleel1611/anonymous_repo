# Disentangling Prefix Compression, Script Masking, and Native-Script Steering in Small Reasoning Models for Hindi, Bengali, and Tamil

Anonymous reproducibility repository for double-blind review.

---

## 1. Experimental Overview

This repository provides the clean 120-cluster problem manifest, 30-cluster integrity audit record, nested cluster subset definitions, prompt/logit-masking notebooks, cluster-aware statistical analysis scripts, and summary CSV outputs backing Tables 1–5 and Figure 1.

### Models & Decoding Configuration
- **Models Evaluated:**
  - `Qwen/Qwen3-4B` (`N=120` problem clusters / `360` items per condition)
  - `Qwen/Qwen3-8B` (`N=100` problem clusters / `300` items per condition)
  - `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` (`N=60` problem clusters / `180` items per condition)
- **Quantization & Decoding:** 4-bit NF4 double quantization (`float16` compute), deterministic greedy decoding (`do_sample=False`, `SEED=42`), equalized **1,536-token** Stage-1 thinking cap, and up to **24** unmasked Stage-2 tokens for final numerical answer extraction.
- **Nested Cluster Hierarchy:** `C_Llama-8B (N=60) ⊂ C_Qwen3-8B (N=100) ⊂ C_Qwen3-4B (N=120)`.

### Experimental Conditions (`A0`–`A4` & Phase 5 Controls)
| Condition | Prefill Inside `<think>` | Logit Mask Inside `<think>` | Description |
| :--- | :--- | :--- | :--- |
| **`A0`** (`A0_default_1536`) | None | Off | Unconstrained default reasoning on Indic prompts |
| **`A1`** (`A1_prefill_only_1536`) | `"Think step by step in English only.\nStep 1: "` | Off | Bundled English instruction + step prefix without masking |
| **`A2`** (`A2_mask_only_1536`) | None | **On** | Pure script masking banning Devanagari (`U+0900–U+097F`), Bengali (`U+0980–U+09FF`), Tamil (`U+0B80–U+0BFF`), `U+FFFD`, and UTF-8 `0xE0` Indic lead-byte tokens |
| **`A3`** (`A3_bundle_1536`) | `"Think step by step in English only.\nStep 1: "` | **On** | Combined English prefill + Indic-script masking |
| **`A4`** (`A4_forced_native_1536`) | Native-script `"Step 1:"` (`hi`, `bn`, `ta`) | Off | Native-script step steering without masking |
| **`A1-instr`** *(Phase 5, N=60)* | `"Think step by step in English only.\n"` | Off | English-only instruction ablation without `"Step 1: "` |
| **`A1-struct`** *(Phase 5, N=60)* | `"Step 1: "` | Off | Language-neutral step-prefix ablation without English instruction |
| **`E0` / `E1`** *(Phase 5, N=60)* | None / `A1` prefill | Off | Paired English MGSM control prompts (`Qwen3-8B`, `Llama-8B`) |

---

## 2. Repository Layout

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── README.md
│   ├── clean_manifest_120_problems.csv         # 120 clean clusters (360 rows across hi, bn, ta)
│   ├── corrupted_manifest_audit.csv            # 30 excluded clusters (60 corrupted rows across bn, ta)
│   └── cluster_subsets.csv                     # Exact N=60, N=100, N=120 nested cluster lists
├── notebooks/
│   ├── phase3_factorial_disentanglement.ipynb    # Qwen3-4B (N=120) factorial evaluation
│   ├── phase4_cross_family_replication.ipynb     # Qwen3-8B (N=100) & Llama-8B (N=60) replication
│   ├── phase5_controls_and_prefill_ablation.ipynb# Qwen3-8B N=60 controls (A1-instr, A1-struct, E0, E1)
│   └── phase5_llama_8b_controls.ipynb            # Llama-8B N=60 controls (A1-instr, A1-struct, E0, E1)
├── scripts/
│   └── run_cluster_stats.py                    # Zero-GPU cluster-aware statistical verification suite
├── outputs/
│   ├── README.md
│   ├── factorial_cost_summary.csv              # Phase 3 Qwen3-4B cost/compliance summary
│   ├── factorial_attribution_stats.csv         # Phase 3 Qwen3-4B pairwise cluster stats
│   ├── phase4_qwen3_8b_cost_compliance_summary.csv
│   ├── phase4_qwen3_8b_pairwise_stats.csv
│   ├── phase4_qwen3_8b_2x2_decomposition.csv
│   ├── phase4_llama_8b_cost_compliance_summary.csv
│   ├── phase4_llama_8b_pairwise_stats.csv
│   ├── phase4_llama_8b_2x2_decomposition.csv
│   ├── phase5_qwen3_8b_controls_summary.csv
│   ├── phase5_qwen3_8b_controls_pairwise_stats.csv
│   ├── phase5_llama_8b_controls_summary.csv
│   └── phase5_llama_8b_controls_pairwise_stats.csv
└── figures/
    └── fig_accuracy.png                        # Paper Figure 1 (accuracy vs. tokens & 2x2 effects)
```

---

## 3. Datasets & Omitted Large Artifacts

- **Indic Prompts:** Derived from [`sarvamai/gsm8k-indic`](https://huggingface.co/datasets/sarvamai/gsm8k-indic) (`hi`, `bn`, `ta`, and `_roman` configurations), aligned to upstream GSM8K test items via `original_question`.
- **English Controls:** Derived from MGSM / GSM8K test items (`E0`, `E1`).
- **Manifest Integrity Audit:** From an initial pool of `150` base clusters (`450` Indic items), `30` Block-2 clusters (`60` affected rows across `bn` and `ta`) contained truncated dataframe serialization strings and were excluded (documented in `data/corrupted_manifest_audit.csv`), leaving `120` clean problem clusters (`360` Indic items per condition in `data/clean_manifest_120_problems.csv`).
- **Large Raw Trace Files Omitted:** Full per-run raw `.jsonl` generation traces are omitted due to repository size limits; all summary tables, statistical outputs, manifests, and decoding/masking code are provided.

---

## 4. Reproducing Statistical Tables (Zero-GPU)

Install dependencies:
```bash
pip install -r requirements.txt
```

To recompute cost/compliance summaries, 10,000-draw sign-flip cluster permutation tests (`p_perm`), 10,000-draw cluster bootstrap 95% CIs, Holm–Bonferroni corrections (`p_Holm`), ±5 pp TOST equivalence tests, and exchangeable GEE logistic regression from any `.jsonl` run checkpoint:

```bash
python scripts/run_cluster_stats.py \
  --runs-jsonl path/to/phase4_qwen3_8b_100_1536_runs.jsonl \
  --manifest-csv data/clean_manifest_120_problems.csv \
  --model-tag qwen3_8b \
  --n-problems 100 \
  --tost-bound 5.0 \
  --out-dir outputs/
```

To re-run GPU inference on a single Tesla T4 GPU (16 GB VRAM), open the corresponding notebook in `notebooks/` and set `ACTIVE_MODEL` / `ACTIVE_TASKS` in Cell 2.
