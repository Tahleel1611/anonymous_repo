"""
Cluster-Aware Statistical Evaluation Suite (Zero-GPU).

Reproduces cost/compliance summaries, 10,000-draw sign-flip cluster permutation tests,
10,000-draw cluster bootstrap 95% CIs, Holm-Bonferroni corrections, ±5 pp TOST
equivalence tests, 2x2 orthogonal factorial decompositions, and exchangeable GEE
logistic regression clustered on `source_id`.
"""

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.stats import binomtest, norm
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.genmod.cov_struct as cov_struct
from statsmodels.stats.multitest import multipletests

SEED = 42
N_PERM = 10000
N_BOOT = 10000
INDIC_RE = re.compile(r'[\u0900-\u097F\u0980-\u09FF\u0B80-\u0BFF]')
LATIN_RE = re.compile(r'[A-Za-z]')


def compute_script_metrics(text):
    """Compute Latin share (%), Indic share (%), and Indic presence from think text."""
    s = str(text) if text is not None and not pd.isna(text) else ''
    latin_chars = len(LATIN_RE.findall(s))
    indic_chars = len(INDIC_RE.findall(s))
    total = latin_chars + indic_chars
    lat_pct = (100.0 * latin_chars / total) if total > 0 else 0.0
    ind_pct = (100.0 * indic_chars / total) if total > 0 else 0.0
    return lat_pct, ind_pct, bool(indic_chars > 0)


def eval_verified_compliant(row):
    """Evaluate script compliance per condition from freshly computed script shares."""
    cond = str(row['condition'])
    lat = float(row['calc_latin_share'])
    ind = float(row['calc_indic_share'])
    has_ind = bool(row['calc_has_any_indic'])

    if cond == 'A0_default_1536':
        return True
    if cond == 'A1_prefill_only_1536':
        return bool(lat >= 80.0)
    if cond in ('A2_mask_only_1536', 'A3_bundle_1536'):
        return bool((not has_ind) and (lat >= 80.0))
    if cond == 'A4_forced_native_1536':
        return bool(ind >= 80.0)
    return True


def load_runs(runs_path: Path, selected_sids=None) -> pd.DataFrame:
    """Load and deduplicate JSONL run records on (source_id, language_code, condition)."""
    records = []
    with runs_path.open('r', encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    df = pd.DataFrame(records)
    df['source_id'] = df['source_id'].astype(str)
    df = df.drop_duplicates(subset=['source_id', 'language_code', 'condition'], keep='last').reset_index(drop=True)
    if selected_sids is not None:
        df = df[df['source_id'].isin(selected_sids)].copy()

    metrics = df['generated_think_text'].apply(compute_script_metrics)
    df['calc_latin_share'] = [m[0] for m in metrics]
    df['calc_indic_share'] = [m[1] for m in metrics]
    df['calc_has_any_indic'] = [m[2] for m in metrics]
    df['verified_compliant'] = df.apply(eval_verified_compliant, axis=1)
    return df


def compute_cost_summary(df: pd.DataFrame, model_tag: str) -> pd.DataFrame:
    """Compute per-language and pooled accuracy, token cost, truncation, loop, and compliance."""
    rows = []
    for lang in ['hi', 'bn', 'ta', 'pooled_all']:
        sub_l = df if lang == 'pooled_all' else df[df['language_code'] == lang]
        for cond in sorted(df['condition'].unique()):
            sub_c = sub_l[sub_l['condition'] == cond]
            if len(sub_c) == 0:
                continue
            n_corr = int(sub_c['is_correct'].sum())
            tot_tok = float(sub_c['think_token_count'].sum())
            tot_time = float(sub_c['generation_time_seconds'].sum())
            rows.append({
                'model_tag': model_tag,
                'condition': cond,
                'language_code': lang,
                'n_items': len(sub_c),
                'accuracy_pct': float(sub_c['is_correct'].mean() * 100.0),
                'empty_think_pct': float(100.0 * (sub_c['think_token_count'] <= 5).mean()),
                'truncation_rate_pct': float(sub_c['stage1_hit_limit'].mean() * 100.0),
                'mean_think_tokens': float(sub_c['think_token_count'].mean()),
                'median_think_tokens': float(sub_c['think_token_count'].median()),
                'loop_rate_pct': float(sub_c['repetition_flag'].mean() * 100.0),
                'tokens_per_correct_ans': (tot_tok / n_corr) if n_corr > 0 else np.nan,
                'mean_latency_s': float(sub_c['generation_time_seconds'].mean()),
                'throughput_tok_per_s': (tot_tok / tot_time) if tot_time > 0 else 0.0,
                'verified_compliance_pct': float(sub_c['verified_compliant'].mean() * 100.0),
            })
    return pd.DataFrame(rows)


def compute_pairwise_stats(df: pd.DataFrame, model_tag: str, tost_bound_pp: float = 5.0) -> pd.DataFrame:
    """Compute cluster-aware permutation, bootstrap CI, Holm correction, and TOST tests."""
    contrasts = [
        ('A1_vs_A0', 'A1_prefill_only_1536', 'A0_default_1536'),
        ('A2_vs_A0', 'A2_mask_only_1536', 'A0_default_1536'),
        ('A3_vs_A0', 'A3_bundle_1536', 'A0_default_1536'),
        ('A3_vs_A1', 'A3_bundle_1536', 'A1_prefill_only_1536'),
        ('A4_vs_A0', 'A4_forced_native_1536', 'A0_default_1536'),
        ('A4_vs_A1', 'A4_forced_native_1536', 'A1_prefill_only_1536'),
    ]
    rows = []
    for lang in ['hi', 'bn', 'ta', 'pooled_all']:
        l_df = df if lang == 'pooled_all' else df[df['language_code'] == lang]
        lang_rows = []
        for c_id, cond_a, cond_b in contrasts:
            sub_a = l_df[l_df['condition'] == cond_a].set_index(['source_id', 'language_code'])
            sub_b = l_df[l_df['condition'] == cond_b].set_index(['source_id', 'language_code'])
            common = sub_a.index.intersection(sub_b.index)
            if len(common) < 5:
                continue

            ya = sub_a.loc[common, 'is_correct'].astype(int).to_numpy()
            yb = sub_b.loc[common, 'is_correct'].astype(int).to_numpy()
            diff_vec = (ya - yb) * 100.0
            delta_pp = float(diff_vec.mean())

            n10 = int(((ya == 1) & (yb == 0)).sum())
            n01 = int(((ya == 0) & (yb == 1)).sum())
            n_disc = n10 + n01
            p_mcnemar = binomtest(min(n10, n01), n_disc, 0.5).pvalue if n_disc > 0 else 1.0

            sids = common.get_level_values('source_id')
            cluster_diffs = pd.Series(diff_vec, index=sids).groupby(level='source_id').mean().to_numpy()
            n_clusters = len(cluster_diffs)
            obs_stat = float(cluster_diffs.mean())

            rng = np.random.default_rng(SEED)
            flips = rng.choice([-1.0, 1.0], size=(N_PERM, n_clusters))
            perm_stats = (cluster_diffs * flips).mean(axis=1)
            hits = int((np.abs(perm_stats) >= np.abs(obs_stat) - 1e-12).sum())
            p_perm = float((hits + 1) / (N_PERM + 1))

            boot_draws = rng.choice(cluster_diffs, size=(N_BOOT, n_clusters), replace=True).mean(axis=1)
            ci95_low, ci95_high = np.percentile(boot_draws, [2.5, 97.5])

            se_cluster = float(cluster_diffs.std(ddof=1) / math.sqrt(n_clusters)) if n_clusters > 1 else float(stats.sem(diff_vec))
            se_cluster = max(1e-9, se_cluster)
            p_tost = float(max(
                1.0 - norm.cdf((delta_pp - (-tost_bound_pp)) / se_cluster),
                norm.cdf((delta_pp - tost_bound_pp) / se_cluster),
            ))

            lang_rows.append({
                'model_tag': model_tag,
                'contrast_id': c_id,
                'language_code': lang,
                'condition_A': cond_a,
                'condition_B': cond_b,
                'n_paired_items': len(common),
                'n_clusters': n_clusters,
                'acc_A_pct': 100.0 * ya.mean(),
                'acc_B_pct': 100.0 * yb.mean(),
                'delta_A_minus_B_pp': delta_pp,
                'ci95_low_pp': float(ci95_low),
                'ci95_high_pp': float(ci95_high),
                'p_mcnemar_raw': float(p_mcnemar),
                'p_cluster_perm': p_perm,
                f'tost_p_{int(tost_bound_pp)}pp': p_tost,
                'mean_think_tokens_A': float(sub_a.loc[common, 'think_token_count'].mean()),
                'mean_think_tokens_B': float(sub_b.loc[common, 'think_token_count'].mean()),
            })

        if lang_rows:
            _, p_holm, _, _ = multipletests([r['p_cluster_perm'] for r in lang_rows], alpha=0.05, method='holm')
            for idx_r, r in enumerate(lang_rows):
                r['p_cluster_perm_holm'] = float(p_holm[idx_r])
                rows.append(r)
    return pd.DataFrame(rows)


def compute_2x2_decomposition(df: pd.DataFrame, model_tag: str) -> pd.DataFrame:
    """Compute cluster-level 2x2 factorial main/interaction effects and exchangeable GEE."""
    f2_conds = ['A0_default_1536', 'A1_prefill_only_1536', 'A2_mask_only_1536', 'A3_bundle_1536']
    if not all(c in df['condition'].unique() for c in f2_conds):
        return pd.DataFrame()

    df_2x2 = df[df['condition'].isin(f2_conds)].copy()
    df_2x2['prefill'] = df_2x2['condition'].isin(['A1_prefill_only_1536', 'A3_bundle_1536']).astype(int)
    df_2x2['mask'] = df_2x2['condition'].isin(['A2_mask_only_1536', 'A3_bundle_1536']).astype(int)

    pivots = [
        ('Accuracy_pp', df_2x2.pivot_table(index=['source_id', 'language_code'], columns='condition', values='is_correct').dropna() * 100.0),
        ('Think_Tokens', df_2x2.pivot_table(index=['source_id', 'language_code'], columns='condition', values='think_token_count').dropna()),
        ('Truncation_pp', df_2x2.pivot_table(index=['source_id', 'language_code'], columns='condition', values='stage1_hit_limit').dropna() * 100.0),
    ]

    rng = np.random.default_rng(SEED)
    rows = []
    for m_name, p_df in pivots:
        if len(p_df) < 5:
            continue
        a0 = p_df['A0_default_1536'].to_numpy()
        a1 = p_df['A1_prefill_only_1536'].to_numpy()
        a2 = p_df['A2_mask_only_1536'].to_numpy()
        a3 = p_df['A3_bundle_1536'].to_numpy()
        sids = p_df.index.get_level_values('source_id')

        effects = [
            ('Main_Prefill', 0.5 * ((a1 - a0) + (a3 - a2))),
            ('Main_ScriptMask', 0.5 * ((a2 - a0) + (a3 - a1))),
            ('Interaction_Prefill_x_Mask', (a3 - a2 - a1 + a0)),
        ]
        for eff_name, eff_vec in effects:
            c_diffs = pd.Series(eff_vec, index=sids).groupby(level='source_id').mean().to_numpy()
            n_c = len(c_diffs)
            obs = float(c_diffs.mean())
            flips = rng.choice([-1.0, 1.0], size=(N_PERM, n_c))
            hits = int((np.abs((c_diffs * flips).mean(axis=1)) >= np.abs(obs) - 1e-12).sum())
            p_val = float((hits + 1) / (N_PERM + 1))
            ci_low, ci_high = np.percentile(rng.choice(c_diffs, size=(N_BOOT, n_c), replace=True).mean(axis=1), [2.5, 97.5])
            rows.append({
                'model_tag': model_tag,
                'target_metric': m_name,
                'effect_name': eff_name,
                'n_paired_items': len(p_df),
                'n_clusters': n_c,
                'estimate': obs,
                'ci95_low': float(ci_low),
                'ci95_high': float(ci_high),
                'p_cluster_perm': p_val,
            })

    gee_model = smf.gee(
        'is_correct ~ prefill * mask + C(language_code)',
        data=df_2x2,
        groups=df_2x2['source_id'],
        family=sm.families.Binomial(),
        cov_struct=cov_struct.Exchangeable(),
    ).fit()
    for term in ['prefill', 'mask', 'prefill:mask']:
        if term in gee_model.params:
            rows.append({
                'model_tag': model_tag,
                'target_metric': 'GEE_LogOdds_Accuracy',
                'effect_name': f'GEE_{term}',
                'n_paired_items': len(df_2x2),
                'n_clusters': df_2x2['source_id'].nunique(),
                'estimate': float(gee_model.params[term]),
                'ci95_low': float(gee_model.conf_int().loc[term, 0]),
                'ci95_high': float(gee_model.conf_int().loc[term, 1]),
                'p_cluster_perm': float(gee_model.pvalues[term]),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='Run cluster-aware Phase 3/4 statistical analysis.')
    parser.add_argument('--runs-jsonl', required=True, type=Path, help='Path to deduplicated/checkpoint JSONL runs.')
    parser.add_argument('--model-tag', required=True, help='Model identifier tag (e.g., qwen3_4b, qwen3_8b, llama_8b).')
    parser.add_argument('--manifest-csv', type=Path, default=None, help='Optional clean_manifest_120_problems.csv.')
    parser.add_argument('--n-problems', type=int, default=None, help='Optional nested cluster count (60, 100, or 120).')
    parser.add_argument('--tost-bound', type=float, default=5.0, help='TOST equivalence margin in pp (default: 5.0).')
    parser.add_argument('--out-dir', type=Path, default=Path('outputs'), help='Output directory for CSV tables.')
    args = parser.parse_args()

    selected_sids = None
    if args.manifest_csv is not None:
        m_df = pd.read_csv(args.manifest_csv, dtype={'source_id': str})
        is_pilot = m_df['in_pilot_30'].astype(str).str.lower().isin(['true', '1']) if 'in_pilot_30' in m_df.columns else pd.Series(False, index=m_df.index)
        ordered = sorted(m_df[is_pilot]['source_id'].unique()) + sorted(m_df[~is_pilot]['source_id'].unique())
        if args.n_problems is not None:
            ordered = ordered[: args.n_problems]
        selected_sids = set(ordered)

    df = load_runs(args.runs_jsonl, selected_sids=selected_sids)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_df = compute_cost_summary(df, args.model_tag)
    summary_df.to_csv(args.out_dir / f'{args.model_tag}_cost_compliance_summary.csv', index=False)

    pairwise_df = compute_pairwise_stats(df, args.model_tag, tost_bound_pp=args.tost_bound)
    pairwise_df.to_csv(args.out_dir / f'{args.model_tag}_pairwise_stats.csv', index=False)

    decomp_df = compute_2x2_decomposition(df, args.model_tag)
    if not decomp_df.empty:
        decomp_df.to_csv(args.out_dir / f'{args.model_tag}_2x2_decomposition.csv', index=False)

    print(f'Exported statistical tables for {args.model_tag} to {args.out_dir.resolve()}')


if __name__ == '__main__':
    main()
