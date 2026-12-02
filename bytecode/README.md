# Runtime bytecode

The bytecode model of Rug-Pull Defender reads the runtime bytecode of the main contract of every project. This folder holds that bytecode for the training and the external projects, the compiler settings, and the scripts that rebuild the external bytecode.

## Files

| File | Content |
|---|---|
| `training_runtime_bytecode.zip` | `clean/<number>.hex` and `obfuscated/<number>.hex`: runtime bytecode of the main contract of the first-release projects, original and renamed (957 each) |
| `external_runtime_bytecode.json` | Runtime bytecode of the external projects, `{"clean" or "obfuscated": {number: hex or null}}` |
| `training_compile_log_original.csv`, `training_compile_log_renamed.csv` | Compiler release, main contract, candidate contracts and bytecode length of every first-release project; empty for projects that did not compile |
| `external_compile_log_original.csv`, `external_compile_log_renamed.csv` | The same for the external projects |
| `compile_external.py`, `solc_compile.js`, `package.json` | Rebuild `external_runtime_bytecode.json` with solc-js and check it against the compile logs |

## How the bytecode was built

The bytecode was produced by `crpwarner/tools/prepare_bytecode.py`, which compiles every file with static solc binaries from the official releases.

* **Main contract.** Among the concrete contracts that no other contract in the file inherits from, the one with the largest runtime bytecode.
* **Compiler release.** The newest release up to 0.8.19 that satisfies every version pragma of the file, so that the bytecode contains no PUSH0 opcode; a later release only when the pragmas require it. If no matching release compiles the file, the pragmas are removed and a fixed list of common releases is tried. Such files are marked `pragma relaxed` in the compile logs (48 of the 1,000 first-release files).
* **Settings.** Optimizer disabled, unless a file compiles only with it. For releases from 0.8.7 onwards the EVM version is set to London.
* **Renamed files.** The renamed file of each project is compiled with the release chosen for its original file, and its main contract is selected by the same rule.
* **Coverage.** The main contract compiles for 957 of the 1,000 first-release projects, 914 of the 954 projects used in the paper, and 45 of the 61 external projects with source. The 16 external failures come from flattened files in which a base contract is defined after the contract that inherits from it. They were not repaired by hand, so that the compile procedure stays the one fixed before the analysis.
* **Missing bytecode.** A project without bytecode is kept. The bytecode model gives it the rug-pull rate of the training data as its score, and CRPWarner raises no flag for it.

## Verification and the external bytecode

The lengths in `training_compile_log_*.csv` match the released hex files for all 957 compiled projects. As an independent check, we recompiled 23 training contracts with solc-js builds of the same releases and obtained the same opcode sequence for 20 of them; for one of the remaining three the difference lies in which contract the selection rule picks.

The hex files of the original external compile run were not kept. `compile_external.py` rebuilt them with solc-js, using the release and main contract recorded in the external compile logs, the optimizer disabled, and the Paris EVM target for releases from 0.8.20 onwards. All 45 compiled projects, in both the original and the renamed form, have exactly the byte length recorded in the logs. To run it:

```bash
cd bytecode
npm install
python3 compile_external.py
```

## From bytecode to features

`evaluation/common.py` (function `opcodes`) turns a hex string into opcodes. It replaces unlinked library placeholders by zeros, strips the CBOR metadata at the end of the bytecode, and skips the operands of PUSH instructions, so that function selectors, addresses and constants never become features. The model then uses opcode 1-, 2- and 3-grams with sublinear TF-IDF (minimum document frequency 2, at most 50,000 features) and a class-balanced logistic regression with C = 4. This follows the idea of Igarashi and Matsuura, who flagged scam tokens from bytecode n-grams.

Renaming changes the function selectors and therefore the order in which the compiler lays out the functions. In 767 of the 914 compiled training contracts, the renamed bytecode contains exactly the same opcodes as the original in a different order, and the bytecode model is almost unaffected (AUC 0.870 against 0.869).

## Pre-specification

The bytecode model was specified before it was first evaluated. `docs/bytecode_cascade_prespecified.py` is the script as it was written at that point, with the paths of the machine on which it ran. The scripts in `evaluation/` implement the same model and reproduce its numbers.
