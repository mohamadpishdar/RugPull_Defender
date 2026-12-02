"""Rebuild the runtime bytecode of the external projects with solc-js (Section 3.3).

The original Colab run compiled the external projects with crpwarner/tools/prepare_bytecode.py
and recorded, for every project, the compiler release, the main contract and the length of its
runtime bytecode (external_compile_log_*.csv), but its hex files were not kept. This script
recompiles the same contracts with the solc-js builds of the same releases: optimizer off and,
for releases from 0.8.20 onwards, the Paris EVM target. Where the Colab run relaxed the version
pragma, the same release is pinned here. Duplicate SPDX lines left by the flattener are removed.

Each rebuilt bytecode is checked against the byte length in the compile log. Projects that did not
compile in the original run stay missing.

Requirements: Node.js and the compiler aliases in package.json (run `npm install` in this folder).
Output: external_runtime_bytecode.json ({"clean"|"obfuscated": {number: hex or null}}).
"""
import json, os, re, subprocess, sys, tempfile, zipfile
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def read_zip(p):
    z = zipfile.ZipFile(p)
    return {int(re.search(r'(\d+)\.txt$', n).group(1)): z.read(n).decode('utf8', 'ignore') for n in z.namelist() if re.search(r'(\d+)\.txt$', n)}


def alias(version):
    """npm alias of a solc release, for example 0.8.19 -> s0819 (see package.json)."""
    _, minor, patch = version.split('.'); return f's0{minor}{patch.zfill(2)}'


out, mismatches = {}, 0
for cond, zname, logname in (('clean', 'external_flatten_source_code_noheader.zip', 'external_compile_log_original.csv'),
                             ('obfuscated', 'external_obfuscated_contracts_noheader.zip', 'external_compile_log_renamed.csv')):
    src = read_zip(os.path.join(ROOT, 'data', 'external', zname)); log = pd.read_csv(os.path.join(HERE, logname))
    out[cond] = {}
    for _, r in log.iterrows():
        g = int(r.GroupID)
        if pd.isna(r.solc): out[cond][g] = None; continue          # did not compile in the original run
        v = r.solc.split()[0]; s = src[g]
        if 'relaxed' in r.solc: s = re.sub(r'pragma\s+solidity[^;]*;', f'pragma solidity ^{v};', s)
        if s.count('SPDX-License-Identifier') > 1: s = re.sub(r'//\s*SPDX-License-Identifier:[^\n]*', '', s)
        with tempfile.NamedTemporaryFile('w', suffix='.sol', delete=False) as t: t.write(s)
        evm = ['paris'] if tuple(map(int, v.split('.'))) >= (0, 8, 20) else []
        res = subprocess.run(['node', os.path.join(HERE, 'solc_compile.js'), alias(v), t.name, r.main, '0', '200'] + evm,
                             capture_output=True, text=True, timeout=600, cwd=HERE).stdout.strip()
        os.unlink(t.name)
        if res.startswith('OK'):
            h = res.split()[2]; out[cond][g] = h
            if len(h) // 2 != int(r.bytes): mismatches += 1; print(cond, g, f'length {len(h) // 2} differs from the log ({int(r.bytes)})')
        else:
            out[cond][g] = None; print(cond, g, 'failed:', res[:80])
json.dump(out, open(os.path.join(HERE, 'external_runtime_bytecode.json'), 'w'))
print({c: sum(h is not None for h in out[c].values()) for c in out}, 'compiled;', mismatches, 'length mismatches')
sys.exit(1 if mismatches else 0)
