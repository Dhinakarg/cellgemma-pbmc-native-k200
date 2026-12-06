#!/usr/bin/env python3
"""
CPU Diagnostics for the CellGemma-E4B QLoRA Pilot on Open Problems PBMC.

Reproduces all post-hoc statistical and dataset-level CPU checks reported in
README.md:
  1. Paired bootstrap (10,000 resamples, seed=42) on results/native_eval_rows.jsonl
  2. Tanimoto 1-NN baseline on raw residuals (all n=89 val rows + matched n=20)
  3. Global vs. per-cell-type mean-shift frequency baseline (n=89 val rows)
  4. Spearman correlation between training residual std and raw top-100 frequency
  5. Unmoderated and moderated z-score checks (s0 = p50, p75, p90), including
     Tanimoto 1-NN vs. frequency paired bootstrap (n=89 val rows)
  6. Optional Tahoe-100M drug_metadata Tanimoto density gate (--run-tahoe)

Usage:
  # Run paired bootstrap only (no Kaggle PBMC data required):
  python 03_cpu_diagnostics.py --eval-jsonl results/native_eval_rows.jsonl

  # Run all PBMC CPU checks:
  python 03_cpu_diagnostics.py \
      --eval-jsonl results/native_eval_rows.jsonl \
      --data-dir /path/to/open-problems-single-cell-perturbations

  # Also run the optional Tahoe-100M chemical-density check:
  python 03_cpu_diagnostics.py --run-tahoe
"""

import argparse
import collections
import json
import os
from pathlib import Path

import numpy as np


SEED = 42
TOP_K_TARGET = 100
VAL_FRAC = 0.15
N_BOOT = 10000


def run_paired_bootstrap_on_jsonl(jsonl_path: Path, seed: int = SEED):
    """Check 1: Paired bootstrap (Adapter - Frequency Baseline) on n=20 val rows."""
    if not jsonl_path.exists():
        print(f"[SKIP] Eval JSONL not found at: {jsonl_path}")
        return []

    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    ad_ov = np.array([r["ad_overlap"] for r in rows], dtype=float)
    bl_ov = np.array([r["bl_overlap"] for r in rows], dtype=float)
    ad_sg = np.array([r["ad_sign"] for r in rows], dtype=float)
    bl_sg = np.array([r["bl_sign"] for r in rows], dtype=float)

    rng = np.random.default_rng(seed)

    diff_ov = ad_ov - bl_ov
    boot_ov = [rng.choice(diff_ov, len(diff_ov), replace=True).mean() for _ in range(N_BOOT)]

    valid_sg = ~np.isnan(ad_sg) & ~np.isnan(bl_sg)
    diff_sg = ad_sg[valid_sg] - bl_sg[valid_sg]
    boot_sg = [rng.choice(diff_sg, len(diff_sg), replace=True).mean() for _ in range(N_BOOT)]

    print(f"=== CHECK 1: PAIRED BOOTSTRAP ON {jsonl_path.name} (n={len(rows)}) ===")
    print(
        f"Overlap | Adapter: {ad_ov.mean()*100:5.1f}% | Freq: {bl_ov.mean()*100:5.1f}% | "
        f"Diff: {diff_ov.mean()*100:+6.2f}% "
        f"[95% CI: {np.percentile(boot_ov, 2.5)*100:+6.2f}%, {np.percentile(boot_ov, 97.5)*100:+6.2f}%] | "
        f"Adapter wins: {(diff_ov > 0).sum()}/{len(diff_ov)}"
    )
    print(
        f"Sign    | Adapter: {np.nanmean(ad_sg)*100:5.1f}% | Freq: {np.nanmean(bl_sg)*100:5.1f}% | "
        f"Diff: {diff_sg.mean()*100:+6.2f}% "
        f"[95% CI: {np.percentile(boot_sg, 2.5)*100:+6.2f}%, {np.percentile(boot_sg, 97.5)*100:+6.2f}%] | "
        f"Adapter wins: {(diff_sg > 0).sum()}/{len(diff_sg)}"
    )
    return rows


def load_pbmc_pseudobulk(data_dir: Path, model_id: str = "google/cellgemma-e4b"):
    """Rebuild pseudobulk expression and seed=42 drug-held-out split (matches 01_cellg_native_prep)."""
    import duckdb
    import pandas as pd
    from huggingface_hub import login
    from transformers import AutoTokenizer

    if os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"])

    d = str(data_dir)
    de = pd.read_parquet(f"{d}/de_train.parquet", columns=["cell_type", "sm_name"])
    keys = de.drop_duplicates()
    keys = pd.concat(
        [
            keys,
            pd.DataFrame(
                {"cell_type": keys.cell_type.unique(), "sm_name": "Dimethyl Sulfoxide"}
            ),
        ]
    ).drop_duplicates()

    con = duckdb.connect()
    con.execute("PRAGMA memory_limit='16GB'")
    con.register("keys", keys)
    con.execute(
        f"""CREATE TABLE meta AS
        SELECT m.obs_id, m.cell_type, m.sm_name, m.SMILES, m.dose_uM
        FROM read_csv_auto('{d}/adata_obs_meta.csv') m
        JOIN keys k ON m.cell_type = k.cell_type AND m.sm_name = k.sm_name"""
    )
    con.execute(
        f"""CREATE TABLE pb AS
        SELECT m.cell_type, m.sm_name, a.gene, SUM(a."count") AS cnt
        FROM read_parquet('{d}/adata_train.parquet') a JOIN meta m USING (obs_id)
        GROUP BY m.cell_type, m.sm_name, a.gene"""
    )
    pb = con.execute("SELECT * FROM pb").df()
    info = (
        con.execute(
            "SELECT cell_type, sm_name, ANY_VALUE(SMILES) smiles, ANY_VALUE(dose_uM) dose "
            "FROM meta GROUP BY 1, 2"
        )
        .df()
        .set_index(["cell_type", "sm_name"])
    )
    wide = pb.pivot_table(
        index=["cell_type", "sm_name"], columns="gene", values="cnt", fill_value=0
    )
    del pb

    tok = AutoTokenizer.from_pretrained(model_id)
    vocab = tok.get_vocab()
    genes_all = np.array([g.upper() for g in wide.columns])
    keep = np.array([(g in vocab) or ("\u2581" + g in vocab) for g in genes_all])
    keep &= ~pd.Index(genes_all).duplicated()
    genes = list(genes_all[keep])
    print(f"Loaded PBMC pseudobulk | single-token genes kept: {len(genes)} / {len(keep)}")

    x = wide.values[:, keep].astype(np.float32)
    x = np.log1p(x / x.sum(1, keepdims=True) * 1e4)
    expr = {k: x[i] for i, k in enumerate(wide.index)}
    ctrl = {ct: expr[(ct, "Dimethyl Sulfoxide")] for ct in keys.cell_type.unique()}

    drugs = sorted(set(keys.sm_name) - {"Dimethyl Sulfoxide"})
    rng = np.random.default_rng(SEED)
    val_drugs = set(rng.choice(drugs, size=int(VAL_FRAC * len(drugs)), replace=False))
    rows_all = [k for k in expr if k[1] != "Dimethyl Sulfoxide"]
    train_keys = [k for k in rows_all if k[1] not in val_drugs]
    val_keys = [k for k in rows_all if k[1] in val_drugs]

    mean_vec = np.mean([expr[k] - ctrl[k[0]] for k in train_keys], axis=0)

    mean_vec_by_ct, std_by_ct = {}, {}
    for ct in sorted(ctrl):
        ct_train = [k for k in train_keys if k[0] == ct]
        mean_vec_by_ct[ct] = np.mean([expr[k] - ctrl[ct] for k in ct_train], axis=0)
        resids = np.stack(
            [expr[k] - np.maximum(0.0, ctrl[ct] + mean_vec_by_ct[ct]) for k in ct_train]
        )
        std_by_ct[ct] = resids.std(axis=0)

    return dict(
        genes=genes,
        info=info,
        expr=expr,
        ctrl=ctrl,
        rows_all=rows_all,
        train_keys=train_keys,
        val_keys=val_keys,
        mean_vec=mean_vec,
        mean_vec_by_ct=mean_vec_by_ct,
        std_by_ct=std_by_ct,
    )


def compute_fingerprints(rows_all, info):
    """Precompute 2048-bit Morgan (r=2) fingerprints per (cell_type, drug)."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {}
    for k in rows_all:
        smi = info.loc[k, "smiles"]
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        fps[k] = mgen.GetFingerprint(mol) if mol is not None else None
    return fps


def run_raw_tanimoto_1nn(data, fps, eval_rows):
    """Check 2: Tanimoto 1-NN baseline on raw count-based residuals (n=89 and matched n=20)."""
    from rdkit import DataStructs

    genes, expr, ctrl = data["genes"], data["expr"], data["ctrl"]
    train_keys, val_keys, mean_vec = data["train_keys"], data["val_keys"], data["mean_vec"]

    def get_raw_target(ct, drug):
        baseline = np.maximum(0.0, ctrl[ct] + mean_vec)
        resid = expr[(ct, drug)] - baseline
        idx = np.argsort(np.abs(resid))[::-1][:TOP_K_TARGET]
        return {genes[i]: (1 if resid[i] > 0 else -1) for i in idx}

    tr_by_ct = collections.defaultdict(list)
    for k in train_keys:
        if fps[k] is not None:
            tr_by_ct[k[0]].append((fps[k], get_raw_target(*k)))

    eval_pairs = {(r["ct"], r["drug"]) for r in eval_rows}
    all_sims, all_ov, all_sg = [], [], []
    sub_ov, sub_sg = [], []

    for k in val_keys:
        ct, drug = k
        if fps[k] is None or not tr_by_ct[ct]:
            continue
        gt = get_raw_target(ct, drug)
        best_sim, best_gt = max(
            ((DataStructs.TanimotoSimilarity(fps[k], tf), tgt) for tf, tgt in tr_by_ct[ct]),
            key=lambda x: x[0],
        )
        hit = [g for g in best_gt if g in gt]
        ov = len(hit) / len(gt)
        sg = float(np.mean([best_gt[g] == gt[g] for g in hit])) if hit else float("nan")
        all_sims.append(best_sim)
        all_ov.append(ov)
        all_sg.append(sg)
        if k in eval_pairs:
            sub_ov.append(ov)
            sub_sg.append(sg)

    print("\n=== CHECK 2: TANIMOTO 1-NN ON RAW RESIDUALS ===")
    print(
        f"All val (n={len(all_ov)})    | median 1-NN Tanimoto: {np.median(all_sims):.2f} | "
        f"overlap: {np.mean(all_ov)*100:5.1f}% | sign: {np.nanmean(all_sg)*100:5.1f}%"
    )
    if sub_ov:
        print(
            f"Matched (n={len(sub_ov)})    | overlap: {np.mean(sub_ov)*100:5.1f}% | "
            f"sign: {np.nanmean(sub_sg)*100:5.1f}%"
        )


def run_shift_and_variance_checks(data):
    """Checks 3 & 4: Global vs. per-cell-type mean shift + raw-residual variance Spearman."""
    from scipy.stats import spearmanr

    genes, expr, ctrl = data["genes"], data["expr"], data["ctrl"]
    train_keys, val_keys = data["train_keys"], data["val_keys"]
    mean_vec, mean_vec_by_ct = data["mean_vec"], data["mean_vec_by_ct"]

    def score_baseline(shift_fn, label):
        def get_target(ct, drug):
            baseline = np.maximum(0.0, ctrl[ct] + shift_fn(ct))
            resid = expr[(ct, drug)] - baseline
            idx = np.argsort(np.abs(resid))[::-1][:TOP_K_TARGET]
            return {genes[i]: (1 if resid[i] > 0 else -1) for i in idx}

        cnt = collections.defaultdict(collections.Counter)
        sgn = collections.defaultdict(collections.Counter)
        for ct, drug in train_keys:
            for g, s in get_target(ct, drug).items():
                cnt[ct][g] += 1
                sgn[(ct, g)][s] += 1

        per_ct_ov, per_ct_sg = collections.defaultdict(list), collections.defaultdict(list)
        for ct, drug in val_keys:
            gt = get_target(ct, drug)
            top = [g for g, _ in cnt[ct].most_common(len(gt))]
            hit = [g for g in top if g in gt]
            per_ct_ov[ct].append(len(hit) / len(gt))
            per_ct_sg[ct].append(
                float(np.mean([sgn[(ct, g)].most_common(1)[0][0] == gt[g] for g in hit]))
                if hit
                else float("nan")
            )

        print(f"\n=== CHECK 3: {label} (n={len(val_keys)} val rows) ===")
        all_ov, all_sg = [], []
        for ct in sorted(per_ct_ov):
            ov, sg = per_ct_ov[ct], per_ct_sg[ct]
            print(
                f"{ct:20s} n={len(ov):2d} | overlap {np.mean(ov)*100:5.1f}% | "
                f"sign {np.nanmean(sg)*100:5.1f}%"
            )
            all_ov += ov
            all_sg += sg
        print(
            f"{'ALL':20s} n={len(all_ov):2d} | overlap {np.mean(all_ov)*100:5.1f}% | "
            f"sign {np.nanmean(all_sg)*100:5.1f}%"
        )

    score_baseline(lambda ct: mean_vec, "GLOBAL MEAN SHIFT (original)")
    score_baseline(lambda ct: mean_vec_by_ct[ct], "PER-CELL-TYPE MEAN SHIFT")

    print("\n=== CHECK 4: RAW-RESIDUAL SPEARMAN(gene_std, top100_freq) ===")
    for ct in sorted(ctrl):
        ct_keys = [k for k in train_keys if k[0] == ct]
        resids = np.stack(
            [expr[k] - np.maximum(0.0, ctrl[ct] + mean_vec_by_ct[ct]) for k in ct_keys]
        )
        gene_std = resids.std(axis=0)
        top_counts = np.zeros(len(genes), dtype=int)
        for r in resids:
            top_counts[np.argsort(np.abs(r))[::-1][:TOP_K_TARGET]] += 1
        rho, _ = spearmanr(gene_std, top_counts)
        print(f"{ct:20s} | Spearman(gene_std, raw_top100_freq) = {rho:.3f}")


def run_zscore_checks(data, fps):
    """Check 5: Unmoderated artifact check + moderated z-score (p50, p75, p90) 1-NN vs. Freq."""
    from rdkit import DataStructs
    from scipy.stats import spearmanr

    genes, expr, ctrl = data["genes"], data["expr"], data["ctrl"]
    train_keys, val_keys = data["train_keys"], data["val_keys"]
    mean_vec_by_ct, std_by_ct = data["mean_vec_by_ct"], data["std_by_ct"]
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    # 5a. Unmoderated z-score (caution: sparse-gene small-denominator artifact)
    def get_unmod_z(ct, drug):
        baseline = np.maximum(0.0, ctrl[ct] + mean_vec_by_ct[ct])
        resid = expr[(ct, drug)] - baseline
        z = np.where(std_by_ct[ct] > 1e-6, resid / std_by_ct[ct], 0.0)
        idx = np.argsort(np.abs(z))[::-1][:TOP_K_TARGET]
        return {genes[i]: (1 if z[i] > 0 else -1) for i in idx}

    cnt = collections.defaultdict(collections.Counter)
    sgn = collections.defaultdict(collections.Counter)
    for ct, drug in train_keys:
        for g, s in get_unmod_z(ct, drug).items():
            cnt[ct][g] += 1
            sgn[(ct, g)][s] += 1

    unmod_ov, unmod_sg = [], []
    for ct, drug in val_keys:
        gt = get_unmod_z(ct, drug)
        top = [g for g, _ in cnt[ct].most_common(len(gt))]
        hit = [g for g in top if g in gt]
        unmod_ov.append(len(hit) / len(gt))
        unmod_sg.append(
            float(np.mean([sgn[(ct, g)].most_common(1)[0][0] == gt[g] for g in hit]))
            if hit
            else float("nan")
        )
    print("\n=== CHECK 5a: UNMODERATED Z-SCORES (ARTIFACT CAUTION, n=89) ===")
    print(
        f"Unmoderated (std > 1e-6) | Freq overlap: {np.mean(unmod_ov)*100:5.1f}% | "
        f"sign: {np.nanmean(unmod_sg)*100:5.1f}% (sparse-gene denominator artifact)"
    )

    # 5b. Moderated z-scores: s0 = p50, p75, p90
    rng = np.random.default_rng(SEED)
    print("\n=== CHECK 5b: TANIMOTO 1-NN vs. FREQUENCY ON MODERATED Z-SCORES (n=89) ===")
    for pct in [50, 75, 90]:
        s0_by_ct = {ct: np.percentile(std_by_ct[ct][std_by_ct[ct] > 0], pct) for ct in ctrl}

        def get_mod_z(ct, drug):
            baseline = np.maximum(0.0, ctrl[ct] + mean_vec_by_ct[ct])
            resid = expr[(ct, drug)] - baseline
            z = resid / (std_by_ct[ct] + s0_by_ct[ct])
            idx = np.argsort(np.abs(z))[::-1][:TOP_K_TARGET]
            return {genes[i]: (1 if z[i] > 0 else -1) for i in idx}

        cnt = collections.defaultdict(collections.Counter)
        sgn = collections.defaultdict(collections.Counter)
        tr_by_ct = collections.defaultdict(list)
        for k in train_keys:
            ct, drug = k
            gt = get_mod_z(ct, drug)
            for g, s in gt.items():
                cnt[ct][g] += 1
                sgn[(ct, g)][s] += 1
            if fps[k] is not None:
                tr_by_ct[ct].append((fps[k], gt))

        freq_ov, nn_ov = [], []
        for k in val_keys:
            ct, drug = k
            if fps[k] is None or not tr_by_ct[ct]:
                continue
            gt = get_mod_z(ct, drug)

            top = [g for g, _ in cnt[ct].most_common(len(gt))]
            hit_f = [g for g in top if g in gt]
            freq_ov.append(len(hit_f) / len(gt))

            _, best_gt = max(
                ((DataStructs.TanimotoSimilarity(fps[k], tf), tgt) for tf, tgt in tr_by_ct[ct]),
                key=lambda x: x[0],
            )
            hit_n = [g for g in best_gt if g in gt]
            nn_ov.append(len(hit_n) / len(gt))

        freq_ov, nn_ov = np.array(freq_ov), np.array(nn_ov)
        diff_ov = nn_ov - freq_ov
        boot_ov = [rng.choice(diff_ov, len(diff_ov), replace=True).mean() for _ in range(N_BOOT)]

        # Moderated variance correlation on T cells CD8+
        ct_check = "T cells CD8+"
        top_counts = np.zeros(len(genes), dtype=int)
        for k in [k for k in train_keys if k[0] == ct_check]:
            for g in get_mod_z(*k):
                top_counts[gene_to_idx[g]] += 1
        rho_cd8, _ = spearmanr(std_by_ct[ct_check], top_counts)

        print(
            f"s0 = p{pct:2d} | Freq: {freq_ov.mean()*100:5.1f}% | 1-NN: {nn_ov.mean()*100:5.1f}% | "
            f"Diff (1-NN - Freq): {diff_ov.mean()*100:+6.2f}% "
            f"[95% CI: {np.percentile(boot_ov, 2.5)*100:+6.2f}%, {np.percentile(boot_ov, 97.5)*100:+6.2f}%] | "
            f"1-NN wins: {(diff_ov > 0).sum()}/{len(diff_ov)} | CD8+ Spearman: {rho_cd8:+.3f}"
        )


def run_tahoe_tanimoto_gate():
    """Check 6 (Future Work): Tahoe-100M drug_metadata 1-NN Tanimoto density check."""
    from datasets import load_dataset
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    meta = load_dataset("tahoebio/Tahoe-100M", "drug_metadata", split="train")
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    fps = []
    for row in meta:
        smi = row.get("canonical_smiles")
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is not None:
            fps.append(mgen.GetFingerprint(mol))

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(fps))
    n_val = int(VAL_FRAC * len(fps))
    val_fps = [fps[i] for i in idx[:n_val]]
    tr_fps = [fps[i] for i in idx[n_val:]]

    nn_sims = np.array([max(DataStructs.BulkTanimotoSimilarity(vf, tr_fps)) for vf in val_fps])
    print("\n=== CHECK 6: TAHOE-100M DRUG_METADATA CHEMICAL-DENSITY GATE ===")
    print(
        f"Valid drugs: {len(fps)} | Val: {len(val_fps)} | Median 1-NN Tanimoto: {np.median(nn_sims):.2f} | "
        f">= 0.40: {(nn_sims >= 0.40).mean()*100:.1f}% | >= 0.50: {(nn_sims >= 0.50).mean()*100:.1f}% | "
        f"max: {nn_sims.max():.2f}"
    )


def main():
    parser = argparse.ArgumentParser(description="CPU diagnostics for CellGemma PBMC QLoRA pilot.")
    parser.add_argument(
        "--eval-jsonl",
        type=Path,
        default=Path("results/native_eval_rows.jsonl"),
        help="Path to native_eval_rows.jsonl (20 disjoint val rows).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to Open Problems PBMC dataset directory (optional; needed for Checks 2-5).",
    )
    parser.add_argument(
        "--run-tahoe",
        action="store_true",
        help="Also run the Tahoe-100M drug_metadata chemical-density gate.",
    )
    args = parser.parse_args()

    eval_rows = run_paired_bootstrap_on_jsonl(args.eval_jsonl)

    if args.data_dir is not None:
        data = load_pbmc_pseudobulk(args.data_dir)
        fps = compute_fingerprints(data["rows_all"], data["info"])
        run_raw_tanimoto_1nn(data, fps, eval_rows)
        run_shift_and_variance_checks(data)
        run_zscore_checks(data, fps)
    else:
        print("\n[INFO] Pass --data-dir /path/to/pbmc-data to run Checks 2-5 (Tanimoto, shift, variance, z-score).")

    if args.run_tahoe:
        run_tahoe_tanimoto_gate()


if __name__ == "__main__":
    main()

