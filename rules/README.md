# Forta-style rules

`forta_rules.py` defines the eleven rule groups of the comparison cascade (minting, burning, blacklisting, account freezing, owner-only access, fee and tax setters, withdrawal and draining, ownership transfer, proxy upgrades, low-level calls and inline assembly). Each group is a regular expression matched against code lines, ignoring the text of single-line comments, and carries a fixed weight taken from the rug-pull taxonomy of Sun et al. (ISSTA 2025).

The lexical score of a contract is the weighted share of the retained groups that fire. A group is retained within a training set only if it fires on at least ten training contracts and its rug-pull share exceeds the base rate by at least five percentage points. In the standard folds this keeps the blacklisting, freezing, fee and ownership-transfer groups. On its own, the full rule set has a negative MCC, because minting, burning and owner-only access are more frequent in the legitimate tokens.
