# CellGemma-E4B QLoRA Pilot on Open Problems PBMC (Negative Result)

> **License & Attribution:** This repository's code and adapter (`Dgalaxy/cellgemma-pbmc-native-k200`) are released under the **Apache 2.0** license (see `LICENSE`). The adapter is an exploratory derivative of [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) by Google DeepMind (Apache 2.0, per the base model card). Not intended for clinical diagnosis, patient care, or medical decisions.

**Exploratory pilot note.** On a single drug-held-out split of the Open Problems Single-Cell Perturbations (PBMC) dataset, 4-bit QLoRA fine-tuning of `google/cellgemma-e4b` with a trimmed (`K=200`) native-format prompt scores **30.0%** top-100 gene overlap (20 rows from 7 drugs) against **3.7%** zero-shot (unmatched, `n=9`), but **does not beat a drug-blind per-cell-type frequency lookup** (**35.7%** overlap; row-level paired difference **−5.60%**, 95% CI `[−10.15%, −0.75%]`, 20 rows from 7 drugs)—consistent with recovering cell-type conditioning without observed drug-specific generalization on these 20 rows. This is a small exploratory benchmark under 4-bit quantization and trimmed context, not a general verdict on `google/cellgemma-e4b`.

## 1. Setup & Departures from the Model Card
- **Dataset:** Open Problems Single-Cell Perturbations (PBMC), 146 compounds across 6 cell types, single dose per drug.
- **Split:** One drug-held-out split (`seed=42`, 15% validation): **125 training drugs (525 rows)** and **21 validation drugs (89 rows)**.
- **Vocabulary & Target Construction:** Pseudobulk raw counts per `(cell_type, drug)` plus DMSO controls, library-size normalized (`1e4`) and `log1p`-transformed over **13,690** genes that map to single tokens in `google/cellgemma-e4b`. Native targets are the signed top-100 genes by `|expr - max(0, control + mean_shift)|`, where `mean_shift` is computed on training drugs only.
- **Departures from `google/cellgemma-e4b`:**
  1. Target construction is an independent reconstruction of the model card's residual prompt/target format and may differ from the exact internal DEG definition.
  2. Context lists (`Source:` and `Mean Global prediction:`) were trimmed from 1,000 to **200 genes (`K=200`)** to fit Kaggle `2× T4` (16 GB) limits.
  3. Trained in **4-bit NF4 QLoRA** (`r=16, alpha=32`, `lr=2e-4`, cosine schedule, `165` steps / `2.5` epochs, ~6.3 hours wall time including evaluations) rather than native `bf16`.

## 2. Ablation & Baseline Table

| Setup | Target Definition | Split / `n` | Top-100 Overlap | Sign Agreement | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| Per-cell-type frequency | `de_train` (signed −log10 p-value DE scores) | Drug-held-out (v2 split, `n=20`) | 8.95% | — | Reference baseline (`de_train` targets, different task) |
| v1 custom prompt (QLoRA) | `de_train` (signed −log10 p-value DE scores) | Random split (`n=5–10`) | 1.3% | — | Non-native prompt format |
| v2 custom prompt (QLoRA) | `de_train` (signed −log10 p-value DE scores) | Drug-held-out (`n=20`) | 6.35% | — | Non-native prompt format |
| Native zero-shot (4-bit) | Count-based raw residual | Unmatched (`n=9`) | 3.7% | — | Indicative only; formatting/hallucination failures |
| **Native QLoRA (`K=200`, 2.5 ep)** | Count-based raw residual | **Disjoint val (`n=20`, 7 drugs)** | **30.0%** | **60.1%** | **Best checkpoint at final step (`eval_loss = 3.627`)** |
| Per-cell-type frequency | Count-based raw residual | Same disjoint val (`n=20`, 7 drugs) | **35.7%** | 59.8% | Paired diff `−5.60%` (`[−10.15%, −0.75%]`), adapter wins `5/20` |
| Per-cell-type frequency | Count-based raw residual | All val (`n=89`) | 32.9% | 61.9% | Full validation split |
| Tanimoto 1-NN (Morgan r=2) | Count-based raw residual | Same disjoint val (`n=20`, 7 drugs) | 23.1% | 54.8% | `18.6%` overlap / `58.5%` sign on all `n=89`; median Tanimoto `0.24` on all 89 rows |
| Per-cell-type frequency | Per-cell-type centered residual | All val (`n=89`) | 34.5% | 64.5% | Centering per cell type raised baseline vs. `32.9%` |

## 3. Post-Hoc CPU Check: Moderated Z-Scored Residual Targets (`n=89` val rows)
To test whether variance normalization changes the benchmark regime, we evaluated per-cell-type centered, moderated z-scored residuals (`resid / (std + s0)`), where `s0` is the `p50`, `p75`, or `p90` percentile of non-zero training `std` per cell type. Only the `< 20%` frequency-baseline gate was fixed beforehand; the `s0` grid was selected after seeing the unmoderated result. (This CPU check evaluated only the frequency baseline and Tanimoto 1-NN on `n=89`; the QLoRA adapter was not rescored on z-scored targets.)

*Caution on unmoderated z-scores:* Dividing by `std > 1e-6` without shrinkage dropped the frequency baseline to `6.0%` but produced a `100.0%` sign-agreement artifact caused by ultra-sparse genes with tiny training `std` blowing up on small non-zero counts; it is excluded from the comparison below.

| Moderation (`s0`) | Frequency Baseline | Tanimoto 1-NN | Paired Diff (`1-NN − Freq`) | 95% Bootstrap CI | 1-NN Wins |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `s0 = p50` | 8.4% | 2.3% | −6.15% | `[−8.45%, −4.06%]` | 14 / 89 |
| `s0 = p75` | 11.2% | 3.5% | −7.75% | `[−10.04%, −5.62%]` | 11 / 89 |
| `s0 = p90` | 13.5% | 4.9% | −8.61% | `[−10.91%, −6.52%]` | 11 / 89 |

*Note on moderated variance correlation:* Under the moderated z-score targets, Spearman correlation between training residual `std` and moderated top-100 frequency in `T cells CD8+` remained positive (`+0.632` at `p50`, `+0.695` at `p75`, `+0.715` at `p90`).

## 4. Key Findings
1. **Adapter scores 30.0% vs. 3.7% zero-shot, but below frequency lookup:** On the 20 disjoint validation rows across 7 drugs (`results/native_eval_rows.jsonl`), a 10,000-resample row-level paired bootstrap gives an adapter-minus-baseline overlap difference of **−5.60%** (95% CI `[−10.15%, −0.75%]`, adapter wins `5/20`, `0` ties). Sign agreement averages **60.1%** (vs. **59.8%** for the frequency baseline) but is bimodal per row (mostly near `0` or `1`, with 5 rows at `1.0`, 2 at `0.0`, and 5 below `0.06`), consistent with per-row sign collapse rather than uniform 60% directional accuracy.
2. **Nearest-neighbor chemistry was not a useful predictor on this split:** Validation drugs have a **median Morgan Tanimoto similarity of 0.24** (across all 89 validation rows) to their nearest training drug in the same cell type. Tanimoto 1-NN scores below the drug-blind frequency baseline on both raw residuals (`23.1%` vs. `35.7%`, `n=20`) and moderated z-scores (`−6.15%` to `−8.61%`, `n=89`), consistent with weak nearest-neighbor chemical transfer on this 146-drug split.
3. **High frequency baseline persists after per-cell-type centering:** Replacing the global `mean_shift` with a per-cell-type `mean_shift` raised the frequency baseline from `32.9%` to `34.5%` (`n=89`). Within each cell type, a gene's training residual standard deviation correlates moderately to strongly with its **raw-residual** top-100 appearance frequency (`NK`: ρ = 0.580, `CD4+`: 0.503, `CD8+`: 0.680, `Treg`: 0.682; `B`: 0.338 and `Myeloid`: 0.317 on smaller sample counts), consistent with high-variance genes dominating raw `log1p` absolute residuals.

## 5. Limitations
- **Small evaluation sample:** Final adapter generation was scored on **20 disjoint validation rows** (`B cells` and `Myeloid cells` have `n=2` each, which are anecdotal, and 3 rows emitted fewer than 100 genes: `88`, `82`, and `83`).
- **Drug-level clustering (20 rows across 7 drugs):** The 20 evaluation rows come from 7 drugs (`Alvocidib`: 5, `Buspirone`: 4, `BI-D1870`: 4, `GO-6976`: 3, `Alogliptin`: 2, `LDN 193189`: 1, `Penfluridol`: 1), so rows are not independent and a row-level bootstrap understates uncertainty; a drug-level interval is wider and likely includes zero. An indicative 10,000-resample drug-level bootstrap (`seed=0`) gives a mean of drug-level means of **`−6.68%`** (`95% CI [−12.32%, −0.90%]`), which is still rough given `n=7` drugs.
- **Single split & seed:** All results reflect one drug-held-out split (`seed=42`).
- **Scope of the 1-NN gate:** The Tanimoto 1-NN check tested one chemical-similarity baseline on one split; it does not rule out transfer via a better similarity metric or a learned model.
- **Schedule length:** The best checkpoint was the final one (`step 165`, `eval_loss = 3.627` vs. `train_loss = 3.763`).
- **Hardware and target departures:** 4-bit quantization, `K=200` context trimming, and an independently reconstructed residual target prevent generalizing this result to full-precision `google/cellgemma-e4b`.

## 6. Reproducibility & Future Work
- **Environment & seeds:** Split and row-level bootstrap seed `42` (indicative drug-level bootstrap seed `0`); trained with `transformers==5.26.0`, `trl==1.19.0`, `peft==0.22.0`, `bitsandbytes==0.50.2`.
- **How to reproduce:**
  1. **Prep:** Run `notebooks/01_cellg_native_prep.ipynb` to build pseudobulk expression, the `seed=42` drug-held-out split, and `K=200` native prompts/targets.
  2. **Train & Eval:** Run `notebooks/02_train_and_eval_qlora.ipynb` for 4-bit QLoRA training (`165` steps, `2.5` epochs) and 20-row generation (`results/native_eval_rows.jsonl`).
  3. **CPU checks:** Run `python scripts/03_cpu_diagnostics.py --eval-jsonl results/native_eval_rows.jsonl` (add `--data-dir /path/to/pbmc-data` for Tanimoto, shift, variance, and moderated z-score checks; add `--run-tahoe` for the Tahoe-100M check).
- **Future work (not run):**
  - **Moderated z-score evaluation on adapter predictions:** `results/native_eval_rows.jsonl` records per-row metrics rather than generated gene lists, and the adapter was trained on raw residuals; scoring adapter predictions against moderated z-score targets is left as future work rather than regenerating on GPU solely for this pilot.
  - **Tahoe-100M check:** A preliminary CPU check on `tahoebio/Tahoe-100M` (`drug_metadata`, 377 unique valid compounds, one 15% split of 56 held-out drugs, `seed=42`) showed higher chemical density than PBMC: median 1-NN Tanimoto **0.34**, with **42.9%** at `>= 0.40` and **about a third** (`37.5%`, `21/56`) at `>= 0.50` (max `0.99`). Because `google/cellgemma-e4b` already ships a pretrained `tahoe` `ExpressionDecoder` and `mean_delta_global.json`, any future Tahoe check should evaluate the pretrained checkpoint directly—using the model card's official split, full `K=1,000` prompt format, and primary metric (Pearson Δ)—against 1-NN and frequency baselines, while accounting for potential pretraining overlap on non-official splits. No official Tahoe split manifest is published in the model repo, so such a check is not currently possible without risk of pretraining overlap.
