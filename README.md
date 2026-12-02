# Rug-Pull Defender

Code, data and predictions for the paper *Rug-Pull Defender: Combining Source Code and Bytecode for Rug-Pull Detection Under Identifier Renaming* (Mohammad Pishdar, Fatemeh Shoaei, Bahar Kaviani and Bert Lagaisse).

Rug-Pull Defender scores a token contract with a TF-IDF model of its verified source code. When that score falls inside an uncertainty band, the detector also consults an opcode n-gram model of the compiled runtime bytecode and the retained CRPWarner flags, and blends the three. Identifiers, comments and string literals do not reach the opcode features, so the second model is almost unaffected when an attacker renames the contract or removes its comments. All settings are chosen on unmodified training code, and no renamed contract is used for training or tuning.

The repository contains everything needed to reproduce the numbers, tables and figures of the paper on a CPU, together with the scripts and notebooks that produced the GPU and CRPWarner inputs.

## What the study finds

* A TF-IDF model of the source performs as well as a fine-tuned CodeBERT on unmodified code (AUC 0.900 against 0.892), and a model that sees only comments and string literals reaches 0.883.
* Template duplication inflates every learned model. Under a split that keeps near-duplicate contracts in the same fold, the AUC of every model drops by 0.02 to 0.04.
* Renaming identifiers hurts the source models, CodeBERT far more than TF-IDF, and removing comments and strings hurts them further.
* Under the grouped split, Rug-Pull Defender raises the MCC on renamed code from 0.470 to 0.542, and from 0.409 to 0.466 once comments and strings are also removed (Holm-adjusted p < 0.001 and p = 0.048). On unmodified code it stays level with the source model.
* A cascade built on Forta-style rules and CRPWarner gives no gain that holds across five CodeBERT training runs.
* Of the newly added legitimate projects that two reviewers judged clean, one third are still flagged. The method is meant for ranking contracts for review, not for automatic verdicts.

## Repository layout

| Folder | Content |
|---|---|
| [`data/`](data/README.md) | TM-RugPull v2: labels and metadata, flattened sources (original and renamed), the 62 external projects, and all splits |
| [`bytecode/`](bytecode/README.md) | Runtime bytecode of every main contract, compiler settings, and the scripts that rebuild the external bytecode |
| [`crpwarner/`](crpwarner/README.md) | CRPWarner flags and timeouts for all contracts, the compile and analysis tools, and the notebooks that ran them |
| [`rules/`](rules/README.md) | The eleven Forta-style rule groups used by the comparison cascade |
| [`codebert/`](codebert/README.md) | CodeBERT training scripts and notebooks, and its out-of-fold and external predictions for five seeds |
| [`preprocessing/`](preprocessing/README.md) | Fetching and flattening of the sources, removal of the label-leaking header, identifier renaming, removal of comments and strings, and collection of the external projects |
| `evaluation/` | The shared module and one script per experiment (see below) |
| `results/` | Outputs of the evaluation scripts, including all predictions of the TF-IDF and bytecode models |
| `docs/` | The pre-specified script of the bytecode experiment, kept as it was written |

## Reproducing the paper

The evaluation runs on a CPU in about 15 minutes and needs Python 3.12 or later.

```bash
pip install -r requirements.txt
bash run_all.sh
```

`run_all.sh` runs the scripts in `evaluation/` in order and writes every output to `results/`. Each script starts with a short description of what it computes.

| Script | Paper | Main outputs |
|---|---|---|
| `01_grouped_split.py` | Section 3.4, Section 5 | `data/splits/grouped_split.csv` |
| `02_main_results.py` | Tables 2 and 3, Figures 2 and 3, Section 3 statistics | `main_results.csv`, `cascade_tests.csv`, `predictions_tfidf_bytecode.csv`, `dataset_statistics.json` |
| `03_codebert_seeds.py` | CodeBERT rows of Table 2, Figure 4 | `codebert_per_seed.csv`, `codebert_tests.csv` |
| `04_temporal_split.py` | Section 6.4, Table 4, Figure 5 | `temporal_results.csv`, `primary_tests.csv`, `data/splits/temporal_split.csv` |
| `05_operating_points.py` | Section 6.5, Figure 6 | `operating_points.csv` |
| `06_crpwarner_timeouts.py` | Appendix A | `crpwarner_timeouts.csv` |
| `07_external_projects.py` | Section 6.4, Table 5 | `external_flag_rates.csv` |
| `08_figures.py` | Figures 2 to 6 | `results/figures/*.pdf` |

The first script that loads the data parses all inputs and keeps a cache in `.cache/`. Delete that folder to force a fresh parse.

## Evaluation protocol in brief

* **Training data.** All detectors are trained on unmodified code. Renamed code is seen only at test time.
* **Splits.** The standard split is the stratified five-fold assignment of the first release. The grouped split, which is the main protocol, places every near-duplicate group in a single fold. The temporal split trains on the 763 projects with the earliest start dates and tests on the 191 newest.
* **Nested tuning.** The threshold of the source model and the five cascade settings are chosen by balanced accuracy on inner out-of-fold scores of the training folds only. The labels of a test fold never reach the models or the search that score it. CodeBERT is the one exception (see below).
* **Seeds.** TF-IDF, the bytecode model and the cascade search contain no random step and are reported from a single run. CodeBERT is reported over seeds 42, 1, 2, 3 and 4.
* **Statistics.** MCC is the main metric, with balanced accuracy and AUC. Intervals are 95% percentile intervals from 2,000 bootstrap resamples. Paired comparisons use McNemar's exact test. The twelve comparisons of Rug-Pull Defender with its source model form the primary family, and the forty CodeBERT comparisons form a second family. Each family is adjusted with Holm's procedure.

## Reproducibility notes

* **Deterministic part.** Everything in `evaluation/` is deterministic. Running `run_all.sh` again gives the same files.
* **CodeBERT runs.** CodeBERT was trained on NVIDIA T4 and L4 GPUs in Google Colab with deterministic kernels and pinned model weights. A different GPU model or library version can change the fine-tuned weights slightly, which is why the paper reports five seeds. The manifests in `codebert/predictions/` record the environment of every session.
* **CodeBERT tuning.** Retraining CodeBERT inside every outer fold was too expensive. Its threshold and cascades are therefore tuned on the out-of-fold scores of the other outer folds, which come from models that saw the labels of the test fold. The CodeBERT comparisons may be slightly optimistic. The TF-IDF and bytecode results are fully nested.
* **CodeBERT training set.** The CodeBERT runs use the five folds of the first release over all 1,000 projects. The 46 projects that TM-RugPull v2 excludes were therefore part of the CodeBERT training folds, although they are never scored. The TF-IDF and bytecode models are trained on the 954 v2 projects only.
* **Colab notebooks.** The notebooks were run with an earlier folder layout, in which the scripts lived in `/content/rpd/scripts` and `/content/rpd/crpwarner_tools`. Point these paths to `codebert/`, `preprocessing/`, `evaluation/` and `crpwarner/tools/` before running a notebook again.
* **CRPWarner and hardware.** A CRPWarner analysis that reaches its time limit keeps the flags it found so far, so the flags depend on the speed of the machine. Our runs used Google Colab CPU runtimes with high memory, one analysis per core and 300 seconds per contract: 12 cores for the training contracts and 8 cores for the external contracts. Appendix A of the paper and `06_crpwarner_timeouts.py` show that treating timeouts as missing changes no conclusion.

## Limitations

The renaming tool changes identifiers only and leaves control flow and layout intact, so it represents a weak attacker. Stronger source obfuscation such as BiAn was not evaluated. The legitimate training projects were selected from security-rating platforms and are mostly established tokens, while most rug pulls are small template tokens, so part of what any model learns is the difference in origin. Forty training projects and sixteen external projects have no bytecode. Ninety-five percent of the projects come from Ethereum and BNB Smart Chain.

## Data use

The source files are verified contract code published on public block explorers. The label-leaking header that the first release placed at the top of every file has been removed from all files in this repository. The external projects carry a review outcome, not a verdict about the people behind them, and should not be used to accuse any project of fraud.

## License

The code is released under the MIT License (`LICENSE`). The dataset in `data/` is released under the Creative Commons Attribution 4.0 International license.

## Citation

If you use the dataset, please cite:

> M. Pishdar, F. Shoaei, M. Bag-Mohammadi, M. Karami, B. Lagaisse. Poster: TM-RugPull: A Temporally Sound Multimodal Dataset for Early Rug-Pull Detection. IEEE European Symposium on Security and Privacy (EuroS&P), Poster Session, 2026.

The citation of the Rug-Pull Defender paper will be added once it is published.
