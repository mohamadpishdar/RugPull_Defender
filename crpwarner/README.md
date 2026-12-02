# CRPWarner

CRPWarner analyzes runtime bytecode for three contract-related rug-pull patterns: hidden minting, leaking tokens and limits on selling. Rug-Pull Defender uses two of its flags as a weak auxiliary signal, and the comparison cascade of the paper uses it together with Forta-style rules. This folder holds the flags for every contract, the tools that produced them and the notebooks that ran those tools in Google Colab.

We use the public implementation of CRPWarner (https://github.com/CRPWarner/RugPull) as released, without modifications.

## Files

| File | Content |
|---|---|
| `results/crpwarner_training_original.csv`, `results/crpwarner_training_renamed.csv` | Flags of the 1,000 first-release projects, original and renamed bytecode |
| `results/crpwarner_external_original.csv`, `results/crpwarner_external_renamed.csv` | Flags of the external projects |
| `tools/prepare_bytecode.py` | Compiles the main contract of every project to runtime bytecode (see `bytecode/README.md`) |
| `tools/run_crpwarner.sh` | Runs CRPWarner through Gigahorse on a folder of hex files, with a given number of parallel jobs and time limit |
| `tools/collect_results.py` | Turns the Gigahorse output into one CSV of flags per condition |
| `notebooks/CRPWarner_rerun_colab.ipynb` | Runs CRPWarner on the training bytecode in Google Colab, saving progress to Google Drive |
| `notebooks/RPD_external_part2_crpwarner.ipynb` | Compiles the external projects and runs CRPWarner on them in Google Colab |

Each results file has one row per project (`GroupID` is the file number) with the columns `HiddenMint`, `LeakingToken`, `LimitingSell` (flags), `RugPull` (any flag), `Timeout` (the analysis reached the time limit) and `Artifact` (the analyzed file). Projects without bytecode have no flags.

## Running CRPWarner

The steps below were run on Ubuntu. The notebooks perform the same steps in Google Colab.

**1. Install Souffle 2.3 and the Gigahorse functors.** Souffle 2.3 needs `libffi7`, which recent Ubuntu releases no longer ship, so it is installed by hand first.

```bash
sudo apt-get install -y libboost-all-dev libz3-dev mcpp libncurses-dev libsqlite3-dev zlib1g-dev
wget http://archive.ubuntu.com/ubuntu/pool/main/libf/libffi/libffi7_3.3-4_amd64.deb
sudo dpkg -i libffi7_3.3-4_amd64.deb
wget https://github.com/souffle-lang/souffle/releases/download/2.3/x86_64-ubuntu-2004-souffle-2.3-Linux.deb
sudo dpkg --force-depends -i x86_64-ubuntu-2004-souffle-2.3-Linux.deb
souffle --version          # prints 2.3

git clone --depth 1 https://github.com/CRPWarner/RugPull.git
cd RugPull/gigahorse
rm -rf souffle-addon && git clone https://github.com/plast-lab/souffle-addon.git
cd souffle-addon && make && cd ..
python3 ./gigahorse.py -C ./clients/crpwarner.dl ../dataset/groundtruth/hex/0x0414D8C87b271266a5864329fb4932bBE19c0c49.hex
# the output includes "Hidden Mint Function:  True"
```

The first run compiles the Datalog programs and takes 5 to 15 minutes; later runs are much faster.

**2. Compile the main contracts.**

```bash
pip install semantic_version pandas
python tools/prepare_bytecode.py --clean ../data/sources/flatten_source_code_noheader.zip \
    --obfuscated ../data/sources/obfuscated_contracts_noheader.zip --out bytecode
```

This writes `bytecode/clean/<number>.hex`, `bytecode/obfuscated/<number>.hex` and a compile log per condition. The released bytecode and logs are in the `bytecode/` folder of this repository.

**3. Run CRPWarner.** The last two arguments are the number of parallel analyses and the time limit per contract in seconds.

```bash
bash tools/run_crpwarner.sh RugPull/gigahorse bytecode/clean      results_clean.json      12 300
bash tools/run_crpwarner.sh RugPull/gigahorse bytecode/obfuscated results_obfuscated.json 12 300
```

With 12 cores, both conditions together take about seven hours.

**4. Collect the flags.**

```bash
python tools/collect_results.py --results results_clean.json --log bytecode/log_clean.csv \
    --out crpwarner_results_clean.csv
python tools/collect_results.py --results results_obfuscated.json --log bytecode/log_obfuscated.csv \
    --out crpwarner_results_obfuscated.csv
```

## Setting and hardware of our runs

Every analysis had a limit of 300 seconds per contract, and the analyses ran in parallel, one per CPU core.

| Run | Machine | Parallel analyses |
|---|---|---|
| Training contracts | Google Colab CPU runtime, high memory, 12 cores | 12 |
| External contracts | Google Colab CPU runtime, high memory, 8 cores | 8 |

On the 954 training projects, 258 analyses of the original bytecode and 262 of the renamed bytecode reached the time limit (268 and 272 on all 1,000 first-release projects).

## Timeouts depend on the machine

An analysis that reaches the time limit keeps the flags it found so far. The number of flags therefore depends on the speed of the machine and on how many analyses run in parallel. An independent rerun on an HPC node, with 48 parallel analyses and the same time limit, produced fewer timeouts and more flags, and 66 of the 81 contracts whose flags differed had timed out in one of the two runs.

In the main results of the paper, a timed-out analysis without a retained flag counts as unflagged. `evaluation/06_crpwarner_timeouts.py` repeats the analysis with timeouts treated as missing and with the evaluation restricted to finished analyses. The MCC of every cascade changes by at most 0.020, and no comparison in the paper changes direction.

## Pruning

Within each training set, a flag is kept only if it fires on at least ten training contracts and its rug-pull share exceeds the base rate by at least five percentage points. In the standard folds this keeps the leaking-token and limiting-sell flags. The hidden-mint flag fires on many legitimate tokens that keep an owner-controlled mint function and is dropped.
