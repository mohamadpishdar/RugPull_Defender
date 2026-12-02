# CodeBERT

CodeBERT is the learned comparator of the paper. It is fine-tuned on whole contracts and compared with the TF-IDF source model, alone and inside both cascades. Training needs a GPU; the evaluation in `evaluation/` only reads the saved predictions.

## Files

| File | Content |
|---|---|
| `codebert_fullcontract_cv.py` | Five-fold fine-tuning and out-of-fold scoring; settings are read from environment variables |
| `codebert_final_external.py` | Fine-tunes on all training projects and scores the external projects |
| `record_environment.py` | Writes a manifest with library versions, GPU type, the CodeBERT revision and SHA-256 hashes of all inputs |
| `notebooks/RPD_rerun_seeds_comments.ipynb` | Colab notebook for the five-seed runs on the original and the stripped source |
| `notebooks/RPD_external_part1_codebert.ipynb` | Colab notebook for the external predictions |
| `predictions/oof_original_5seeds.csv` | Out-of-fold scores on the original source, seeds 42, 1, 2, 3 and 4 |
| `predictions/oof_stripped_5seeds.csv` | The same on the source without comments and strings |
| `predictions/oof_original_seed42_first_run.csv` | Scores of the first seed-42 run, kept for reference |
| `predictions/external_original_5seeds.csv`, `predictions/external_stripped_5seeds.csv` | Scores of the external projects |
| `predictions/training_log_original.csv`, `predictions/preprocessing_stats.csv` | Training curves and window statistics |
| `predictions/manifest_cv.json`, `predictions/manifest_external.json` | Environment of the GPU sessions |

In the prediction files, `split` is `test` for out-of-fold scores and `inner_val` for the early-stopping split, `condition` is `clean` (unmodified) or `obfuscated` (renamed), and `p_mean` is the contract score used in the paper.

## Model and training

* **Input.** Library and contract blocks that appear identically in at least five files, such as standard OpenZeppelin or SafeMath copies, and interfaces are removed without using labels. The main contract is never removed. The rest of the file is split into windows of 512 tokens with a stride of 256 (median 20 windows per contract), and the contract score is the mean of the window probabilities.
* **Training.** AdamW with a learning rate of 2e-5, batch size 8, at most eight epochs with early stopping (patience 3) on a held-out 10% of the training folds.
* **Seeds.** 42, 1, 2, 3 and 4. Seed 42 is the seed of the original run, and seeds 1 to 4 were added in order.
* **Determinism.** Deterministic PyTorch and cuDNN algorithms are switched on, and the CodeBERT weights are pinned to one Hugging Face revision, recorded in the manifests. The runs used NVIDIA T4 and L4 GPUs; a different GPU type or library version can change the weights slightly, which is why five seeds are reported.
* **Whole contract against the last 512 tokens.** With seed 42, the whole-contract model reaches an AUC of 0.893 on unmodified code, against 0.813 for a model that reads only the last 512 tokens of the file.

## Training set and tuning

The CodeBERT runs use the five folds of the first release over all 1,000 projects, so the 46 projects that v2 excludes were part of the training folds, although they are never scored. Retraining CodeBERT inside every outer fold was too expensive, so its threshold and cascades are tuned on the out-of-fold scores of the other outer folds. Those scores come from models that saw the labels of the test fold, and the CodeBERT comparisons in the paper may therefore be slightly optimistic.

## Running outside Colab

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
REV=$(python codebert/record_environment.py --root . --out out | tail -1)
RPD_DATA_DIR=<folder with the metadata and source zips> RPD_USE_DRIVE=0 RPD_OUT_DIR=out/runs/original \
RPD_SEEDS=42,1,2,3,4 RPD_MODES=full RPD_SAVE_CKPT=0 RPD_DOWNLOAD=0 RPD_MODEL_REVISION=$REV \
python codebert/codebert_fullcontract_cv.py
```

With `RPD_USE_DRIVE=0` the script writes all outputs to `RPD_OUT_DIR` and does not need Google Colab. The folder given in `RPD_DATA_DIR` must contain `dataset.xlsx` (a copy of `data/TM-RugPull_v1_metadata.xlsx`) and the two source zips from `data/sources/`, or the stripped versions produced by `preprocessing/make_variants.py`.
