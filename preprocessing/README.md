# Preprocessing

These scripts produced the code variants and the external projects in `data/`. They are not needed to reproduce the paper, because their outputs are released, but they document exactly how those outputs were made.

| Script | What it does |
|---|---|
| `01_fetch_contracts.py` | Downloads the verified source of a list of contracts from Etherscan-family explorers, one zip per contract |
| `02_flatten_contracts.py` | Flattens the source files of each contract into one file: keeps the first pragma and license line, drops imports and exact duplicate files |
| `03_strip_metadata_header.py` | Removes the comment header (index, name, address and chain) that the first release placed at the top of every file and that reveals the label |
| `obfuscate_identifiers.py` | Renames every user-defined Solidity identifier to `_x` plus six hexadecimal digits, derived from a SHA-256 hash of the file name and the identifier. Keywords, built-ins, members the compiler needs, Yul opcodes, pragma and import statements, comments and literals are left unchanged, and the renamed file still compiles |
| `make_variants.py` | Builds the variant without comments and the variant without comments and with emptied string literals (the *stripped* variant of the paper), for the original and the renamed files. The evaluation imports its `strip_source` function |
| `add_external_projects.py` | Fetches, flattens and renames the source of the 62 external projects, writes them in the format of the released files, and builds `v2_file_map.csv` |
| `RPD_fetch_external_sources.ipynb` | Runs `add_external_projects.py` in Google Colab |

`add_external_projects.py` needs an Etherscan API key in the environment variable `ETHERSCAN_API_KEY` (and optionally `BSCSCAN_API_KEY`). The notebook asks for the keys at run time and does not store them.
