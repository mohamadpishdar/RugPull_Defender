# TM-RugPull v2

TM-RugPull v2 is the version of the TM-RugPull dataset used in the Rug-Pull Defender paper. It cleans the 1,000 projects of the first release to 954 projects for training and evaluation, and adds 62 newly reviewed projects that are used only as an external test of false alarms. This folder holds the labels and metadata, the flattened source code in its original and renamed form, the external projects and every split used in the paper.

## Files

| File | Content |
|---|---|
| `TM-RugPull_v2.xlsx` | The v2 release. Sheet `data` has 1,059 rows with the original columns plus documentation, audit and review columns. Further sheets: `README`, `Collection protocol`, `Column dictionary`, `Review list`, `Change log`, `Horizon features`, `New projects (template)` |
| `TM-RugPull_v1_metadata.xlsx` | The metadata of the first release, one row per source file number (row *n* describes file *n*). The evaluation scripts read labels and start dates from this file |
| `sources/flatten_source_code_noheader.zip` | Flattened verified source of the 1,000 first-release projects, one file `<number>.txt` per project |
| `sources/obfuscated_contracts_noheader.zip` | The same files after identifier renaming |
| `external/external_flatten_source_code_noheader.zip` | Flattened source of the external projects (files 1001 to 1062; file 1037 has no verified source) |
| `external/external_obfuscated_contracts_noheader.zip` | The same files after identifier renaming |
| `external/external_projects.csv` | Address, chain, compiler and main contract of every external project, and its row in the v2 sheet |
| `splits/keep_v2.json` | File numbers of the 954 projects used for training and evaluation |
| `splits/fold_assignment.json` | Standard stratified five-fold split of the first release |
| `splits/grouped_split.csv` | Near-duplicate group and grouped fold of every project (written by `evaluation/01_grouped_split.py`) |
| `splits/temporal_split.csv` | Start date and temporal part (train or test) of every project (written by `evaluation/04_temporal_split.py`) |
| `splits/v2_file_map.csv` | Source file number of every row of the v2 sheet |

The rows of the v2 sheet are not in the order of the source files, because three rows of the first release were dropped during the first cleaning. Use `splits/v2_file_map.csv` to go from a v2 row to its source file.

## How the projects were selected and labeled

**Rug pulls.** A project is labeled a rug pull when, within a 72-hour observation window, its liquidity is almost fully withdrawn, on-chain activity stops and the price and trading volume collapse. Each label was checked against public incident databases such as CertiK, De.Fi and Rekt.news and confirmed by the consensus of two experts.

**Legitimate projects.** The legitimate projects of the first release were chosen among projects with the highest security ratings on audit and security-rating platforms such as CertiK and without any recorded incident, and were then verified manually. They are therefore mostly established, professionally maintained tokens, while the rug pulls are mostly small tokens, many of them built from launchpad templates. This difference in origin is visible in the code, its comments and its string literals, and the paper measures how much of a detector's accuracy it explains (Section 6.2). Anyone who uses the dataset should keep it in mind.

**Inputs and labels.** The source code and bytecode carry no information from after deployment. The labels, by definition, describe what happened later.

## Cleaning from the first release to v2

No row was deleted after the first cleaning. Rows are excluded instead, with the reason recorded in the column `Exclusion reason`. Of the 1,000 projects of the first release, three rows were dropped in an initial cleaning step and 43 carry `Use in training = no`:

| Reason | Rows |
|---|---|
| Rug-pull label without a liquidity collapse on chain | 21 |
| Repeated collection of the same project | 16 |
| Rug-pull label not supported by a second review of public incident reports | 3 |
| The same contract recorded with both labels | 2 |
| Legitimate label judged doubtful | 1 |

The remaining 954 projects (565 rug pulls and 389 legitimate projects) form the training and evaluation set. Ethereum (604) and BNB Smart Chain (305) account for 95.3% of them. Every edited cell is listed in the sheet `Change log`.

**Removed label leak.** In the first release, most source files began with a comment that recorded the index, name, address and chain of the project. Because the indices follow the class order, this header reveals the label. It was removed from every file with the regular expression `^[ \t]*//[ \t]*(number|project|address|chainid)[ \t]*:[^\r\n]*(\r\n|\n|\r)?` (multiline, case-insensitive), and the files in this folder (`*_noheader.zip`) contain no such header.

## The external projects

Rows 999 to 1060 of the v2 sheet are 62 projects added in November 2026. They were selected on chain as legitimate projects whose activity resembles that of rug pulls, and then reviewed manually. The review covered the number and kind of transactions, the remaining assets, whether the project is still active, and the reports of scam-monitoring services. Two reviewers reached a consensus for each project, recorded in the column `Manual review, two reviewers, consensus (Nov 2026)`:

| Review outcome | Projects |
|---|---|
| Clean | 40 |
| Close to clean | 1 |
| Unclear, with a few warning signs | 15 |
| Close to many reports, or many scam reports | 6 |

Verified source is available for 61 of them, and the main contract of 45 compiles. These projects are never used for training. The review outcome describes what the reviewers observed and is not a verdict about the people behind a project.

## Code variants

Every contract is available in two forms in this folder:

* **original:** the flattened file without the header;
* **renamed:** every user-defined identifier (contract, library, interface, function, modifier, event, variable and parameter names) replaced by `_x` followed by six hexadecimal digits, derived from a hash of the file name and the identifier. Keywords, built-ins and members that the compiler needs are kept, and the renamed files still compile. Comments and string literals are left untouched, so in 67.1% of the files they are byte-identical to the original.

`preprocessing/make_variants.py` builds two further variants from these files: one without comments, and one without comments and with every string literal emptied (the *stripped* variant of the paper). The evaluation scripts apply the same transformation on the fly.

## Near-duplicates

Two contracts are near-duplicates when their code, after comments and strings are removed, has a Jaccard similarity of at least 0.8 over five-token shingles. This gives 626 groups. One hundred and six of them contain more than one contract and together cover 434 contracts; the largest holds 27 contracts, and 21 groups contain both labels. Under the standard split, 42.5% of the contracts have a near-duplicate in another fold. The grouped split in `splits/grouped_split.csv` places every group in one fold, so that no contract has a near-duplicate in another fold.

## Columns that this paper does not use

The v2 sheet also carries on-chain and open-source (OSINT) attributes, Internet Archive capture counts and documentation columns that belong to other studies of the dataset. The Rug-Pull Defender paper uses only the labels, the start dates and the source code. The sheet `Horizon features` is a template for point-in-time on-chain features; its values are not part of this repository.

## License and citation

The dataset is released under the Creative Commons Attribution 4.0 International license. Please cite the TM-RugPull poster (see the main README) when you use it.
