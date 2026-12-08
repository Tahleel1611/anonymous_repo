# Summary Outputs & Statistical Tables

Place the lightweight summary CSVs exported by the Phase 3, Phase 4, and Phase 5 notebooks in this directory to back Tables 1–5 and Figure 1:

- **Phase 3 (`Qwen/Qwen3-4B`, `N=120` clusters):**
  - `factorial_cost_summary.csv`
  - `factorial_attribution_stats.csv`
- **Phase 4 (`Qwen/Qwen3-8B`, `N=100` clusters; `DeepSeek-R1-Distill-Llama-8B`, `N=60` clusters):**
  - `phase4_qwen3_8b_cost_compliance_summary.csv`
  - `phase4_qwen3_8b_pairwise_stats.csv`
  - `phase4_qwen3_8b_2x2_decomposition.csv`
  - `phase4_llama_8b_cost_compliance_summary.csv`
  - `phase4_llama_8b_pairwise_stats.csv`
  - `phase4_llama_8b_2x2_decomposition.csv`
- **Phase 5 (`N=60` shared-cluster ablations & English MGSM controls):**
  - `phase5_qwen3_8b_controls_summary.csv` / `phase5_qwen3_8b_controls_stats.csv`
  - `phase5_llama_8b_controls_summary.csv` / `phase5_llama_8b_controls_stats.csv`

*Note: Large raw model generation `.jsonl` trace files are omitted due to repository size limits.*
