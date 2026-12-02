#!/usr/bin/env python3
"""
Fetch, flatten and rename the source code of the projects that TM-RugPull v2
added after the experiments (rows with 'Use in training' = no and no source
file yet; in v2 these are the 62 small legitimate projects used as an
external false-alarm check), and write them in exactly the format of the
released source files.

Steps for every project:
  1. Fetch the verified source from the Etherscan v2 API (chainid 1 or 56).
     If that fails, try Sourcify. If both fail, the project is reported as
     'manual': paste the source files from the explorer's Contract tab into
     manual/<number>/ (one .sol per file) and run the script again.
  2. Flatten with the procedure of 02_flatten_contracts.py: keep the
     first SPDX line and the first pragma, drop imports and the other pragmas
     and SPDX lines, drop exact duplicate files. The released files were
     written on Windows in text mode, so line endings are converted the same
     way ("\n" -> "\r\n", "\r\n" -> "\r\r\n"); otherwise line endings alone
     would separate the new files from the old ones.
  3. No metadata header is written (the released files had it removed).
  4. Rename identifiers with obfuscate_identifiers.py from this folder.

The new files are numbered after the last released file (1001, 1002, ...).

Outputs in --out:
  external_flatten_source_code_noheader.zip   flattened sources, <number>.txt
  external_obfuscated_contracts_noheader.zip  renamed sources, <number>.txt
  external_projects.csv     number, v2 row, title, address, chain, status, source, contract name, compiler, proxy
  v2_file_map.csv           every v2 row with its source file number (old files 1-1000 and new ones)

Usage (Colab or any machine with internet access):
  export ETHERSCAN_API_KEY=...        # free key from etherscan.io (Etherscan v2 API, Ethereum and BNB Chain)
  export BSCSCAN_API_KEY=...          # optional: used for BNB Chain if the Etherscan key does not cover it
  python add_external_projects.py --v2 ../data/TM-RugPull_v2.xlsx --old-dataset ../data/TM-RugPull_v1_metadata.xlsx --out external
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile

ETHERSCAN = "https://api.etherscan.io/v2/api"
SOURCIFY = "https://sourcify.dev/server/v2/contract/{chain}/{addr}?fields=sources,compilation"
CHAIN_ID = {"ETH": "1", "BSC": "56"}

IMPORT_RE = re.compile(r"^\s*import\b.*?;", re.MULTILINE | re.DOTALL)
PRAGMA_RE = re.compile(r"^\s*pragma\s+solidity[^;]*;", re.MULTILINE)
SPDX_RE = re.compile(r"^\s*//\s*SPDX-License-Identifier:.*$", re.MULTILINE)


def norm_title(s):
    return re.sub(r"\s+", " ", str(s).replace("\xa0", " ")).strip().lower()


def get_json(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rpd-dataset-builder"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            if k == tries - 1:
                raise
            time.sleep(2 + 3 * k)


def from_etherscan(addr, chain, key):
    q = urllib.parse.urlencode(dict(chainid=chain, module="contract", action="getsourcecode", address=addr, apikey=key))
    d = get_json(f"{ETHERSCAN}?{q}")
    if d.get("status") != "1":
        raise RuntimeError(f"Etherscan: {d.get('message')} {str(d.get('result'))[:120]}")
    return _parse_explorer_result(d)


def _parse_explorer_result(d):
    r = d["result"][0]
    raw = r.get("SourceCode") or ""
    if not raw.strip():
        raise RuntimeError("Etherscan: no verified source")
    text, files = raw.strip(), None
    if text.startswith("{") and text.endswith("}"):
        cand = text[1:-1] if text.startswith("{{") and text.endswith("}}") else text
        try:
            parsed = json.loads(cand)
            src = parsed.get("sources", parsed)
            files = {n.lstrip("./").replace("@", "at_"): (v.get("content", "") if isinstance(v, dict) else str(v))
                     for n, v in src.items()}
        except json.JSONDecodeError:
            files = None
    if files is None:
        files = {f"{r.get('ContractName') or 'contract'}.sol": raw}
    meta = dict(contract_name=r.get("ContractName"), compiler=r.get("CompilerVersion"),
                proxy=r.get("Proxy") == "1", implementation=r.get("Implementation") or "")
    return files, meta


def from_bscscan(addr, key):
    """Legacy BscScan API, used for BNB Chain when the Etherscan v2 key does not cover it."""
    q = urllib.parse.urlencode(dict(module="contract", action="getsourcecode", address=addr, apikey=key))
    d = get_json(f"https://api.bscscan.com/api?{q}")
    if d.get("status") != "1" or not (d["result"][0].get("SourceCode") or "").strip():
        raise RuntimeError(f"BscScan: {d.get('message')} {str(d.get('result'))[:120]}")
    return _parse_explorer_result(d)


def from_sourcify(addr, chain):
    d = get_json(SOURCIFY.format(chain=chain, addr=addr))
    src = d.get("sources") or {}
    if not src:
        raise RuntimeError("Sourcify: no sources")
    files = {n: v.get("content", "") for n, v in src.items()}
    comp = d.get("compilation") or {}
    meta = dict(contract_name=comp.get("name"), compiler=comp.get("compilerVersion"), proxy=False, implementation="")
    return files, meta


def from_manual(folder):
    files = {}
    for dp, _, names in os.walk(folder):
        for n in sorted(names):
            if n.endswith((".sol", ".vy", ".txt")):
                files[os.path.relpath(os.path.join(dp, n), folder)] = open(os.path.join(dp, n), encoding="utf-8",
                                                                            errors="ignore").read()
    if not files:
        raise RuntimeError("manual folder is empty")
    return files, dict(contract_name="", compiler="", proxy=False, implementation="")


def flatten(files):
    """02_flatten_contracts.py, followed by the Windows text-mode line endings of the released files."""
    pragma = spdx = None
    seen, bodies = set(), []
    for name, content in files.items():
        if not name.endswith(".sol"):
            continue
        if pragma is None:
            m = PRAGMA_RE.search(content)
            pragma = m.group(0).strip() if m else None
        if spdx is None:
            m = SPDX_RE.search(content)
            spdx = m.group(0).strip() if m else None
        body = SPDX_RE.sub("", PRAGMA_RE.sub("", IMPORT_RE.sub("", content))).strip()
        if body and body not in seen:
            seen.add(body)
            bodies.append(body)
    head = [spdx or "// SPDX-License-Identifier: UNLICENSED", pragma or "pragma solidity ^0.8.0;"]
    flat = "\n".join(head) + "\n\n" + "\n\n".join(bodies) + "\n"
    return flat.replace("\n", "\r\n")


def load_obfuscator(path):
    spec = importlib.util.spec_from_file_location("obfuscate_identifiers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", required=True)
    ap.add_argument("--old-dataset", required=True, help="dataset.xlsx of the released files (row i = i.txt)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manual", default="manual", help="folder with manual/<number>/ sources for projects that failed")
    ap.add_argument("--obfuscator", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "obfuscate_identifiers.py"))
    args = ap.parse_args()
    import pandas as pd

    key = os.environ.get("ETHERSCAN_API_KEY", "")
    bsc_key = os.environ.get("BSCSCAN_API_KEY", "")   # optional fallback for BNB Chain
    if not key:
        print("WARNING: ETHERSCAN_API_KEY is not set; only Sourcify and manual sources will be tried")
    os.makedirs(args.out, exist_ok=True)
    v2 = pd.read_excel(args.v2, "data")
    old = pd.read_excel(args.old_dataset)

    # map v2 rows to released source files by title, in order (v2 dropped three rows of the release)
    import difflib
    ot = [norm_title(t) for t in old["Project Title"]]
    vt = [norm_title(t) for t in v2["Project Title"]]
    sm = difflib.SequenceMatcher(None, ot, vt, autojunk=False)
    file_of = {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                file_of[j1 + k] = i1 + k + 1
    new_rows = [j for j in range(len(v2)) if j not in file_of]
    print(f"{len(file_of)} v2 rows matched to released files; {len(new_rows)} rows need source code")

    obf = load_obfuscator(args.obfuscator)
    report, flat_out, obf_out = [], {}, {}
    next_num = len(old) + 1
    for j in new_rows:
        num = next_num
        next_num += 1
        file_of[j] = num
        row = v2.iloc[j]
        addr = str(row["Contract address"]).strip()
        chain = CHAIN_ID.get(str(row.get("Explorer chain") or row.get("Blockchain")).strip().upper(), "1")
        files = meta = None
        source, errors = "", []
        manual_dir = os.path.join(args.manual, str(num))
        attempts = [("manual", lambda: from_manual(manual_dir))] if os.path.isdir(manual_dir) else []
        if key:
            attempts.append(("etherscan", lambda: from_etherscan(addr, chain, key)))
        if bsc_key and chain == "56":
            attempts.append(("bscscan", lambda: from_bscscan(addr, bsc_key)))
        attempts.append(("sourcify", lambda: from_sourcify(addr, chain)))
        for name, fn in attempts:
            try:
                files, meta = fn()
                source = name
                break
            except Exception as e:
                errors.append(f"{name}: {e}")
            time.sleep(0.3)
        rec = dict(number=num, v2_excel_row=j + 2, title=row["Project Title"], address=addr, chainid=chain,
                   status="ok" if files else "manual", source=source,
                   contract_name=(meta or {}).get("contract_name", ""), compiler=(meta or {}).get("compiler", ""),
                   proxy=(meta or {}).get("proxy", ""), implementation=(meta or {}).get("implementation", ""),
                   errors=" | ".join(errors)[:300])
        if files:
            flat = flatten(files)
            if "pragma solidity" not in flat or len(flat) < 200:
                rec["status"] = "check: no Solidity body"
            flat_out[num] = flat
            obf_out[num] = obf.obfuscate_source(flat, str(num))
            issues = obf.sanity_check(flat, obf_out[num])
            if issues:
                rec["errors"] = (rec["errors"] + " | rename: " + ", ".join(issues))[:300]
        report.append(rec)
        print(f"{num} {rec['status']:>6} {source:9s} {str(row['Project Title'])[:40]:40s} {addr} chain {chain}"
              + ("  PROXY" if rec["proxy"] is True else ""))

    with zipfile.ZipFile(os.path.join(args.out, "external_flatten_source_code_noheader.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for n, t in sorted(flat_out.items()):
            z.writestr(f"flatten_source_code/{n}.txt", t.encode("utf-8"))
    with zipfile.ZipFile(os.path.join(args.out, "external_obfuscated_contracts_noheader.zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for n, t in sorted(obf_out.items()):
            z.writestr(f"obfuscated_contracts/{n}.txt", t.encode("utf-8"))
    with open(os.path.join(args.out, "external_projects.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0].keys()))
        w.writeheader()
        w.writerows(report)
    with open(os.path.join(args.out, "v2_file_map.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["v2_excel_row", "source_file_number", "Project Title", "class", "Use in training"])
        for j in range(len(v2)):
            w.writerow([j + 2, file_of.get(j, ""), v2.iloc[j]["Project Title"], v2.iloc[j]["class"],
                        v2.iloc[j]["Use in training"]])
    ok = sum(r["status"] == "ok" for r in report)
    print(f"\n{ok} of {len(report)} projects fetched; {len(report) - ok} need attention (see external_projects.csv)")
    proxies = [r["number"] for r in report if r["proxy"] is True]
    if proxies:
        print(f"proxy contracts (logic lives in the implementation; recorded, not fetched): {proxies}")


if __name__ == "__main__":
    main()
