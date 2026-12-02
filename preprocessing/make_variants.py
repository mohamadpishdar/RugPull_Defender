#!/usr/bin/env python3
"""
Build the three source variants used in the comment and string ablation.

  original   the released files, unchanged
  nocomm     every // and /* */ comment removed, string literals kept
  nocommstr  comments removed and every string literal emptied ("" or '')

Comments are replaced by spaces so that line numbers and the token boundaries
around them are preserved; newlines inside block comments are kept. The scanner
skips over string literals, so a "//" inside "https://..." is not treated as a
comment. The same transformation is applied to the original and to the renamed
files, so every variant has a matching renamed version.

Usage:
    python make_variants.py --data ../data --out ../variants
Writes, for each variant V:
    <out>/V/dataset.xlsx, fold_assignment.json,
    <out>/V/flatten_source_code_noheader.zip, <out>/V/obfuscated_contracts_noheader.zip
"""
import argparse
import os
import re
import shutil
import zipfile


def is_vyper(code):
    # the flattener prepends a Solidity pragma even to Vyper files, so look for Vyper markers instead
    return bool(re.search(r"^#\s*@version", code, re.M)) or bool(re.search(r"^@external\s*$", code, re.M))


def strip_source(code, drop_strings):
    out, i, n = [], 0, len(code)
    vyper = is_vyper(code)                              # one Vyper file in the dataset (828.txt)
    while i < n:
        c = code[i]
        nx = code[i + 1] if i + 1 < n else ""
        if vyper and code.startswith(('"""', "'''"), i):  # Vyper docstring (NatSpec), treated as a comment
            j = code.find(code[i:i + 3], i + 3)
            j = n if j < 0 else j + 3
            out.append(" " + "\n" * code.count("\n", i, j))
            i = j
        elif vyper and c == "#":                        # Vyper line comment
            j = code.find("\n", i)
            j = n if j < 0 else j
            out.append(" ")
            i = j
        elif c == "/" and nx == "/":                    # line comment
            j = code.find("\n", i)
            j = n if j < 0 else j
            out.append(" ")
            i = j
        elif c == "/" and nx == "*":                    # block comment
            j = code.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(" " + "\n" * code.count("\n", i, j))
            i = j
        elif c in "\"'":                                # string literal
            q, j = c, i + 1
            while j < n and code[j] != q and code[j] != "\n":
                j += 2 if code[j] == "\\" else 1
            j = min(j + 1, n)
            out.append(q + q if drop_strings else code[i:j])
            i = j
        else:
            out.append(c)
            i += 1
    text = "".join(out)
    return re.sub(r"[ \t]+\n", "\n", text)            # trailing blanks left by removed comments


def convert_zip(src_zip, dst_zip, mode):
    with zipfile.ZipFile(src_zip) as zin, zipfile.ZipFile(dst_zip, "w", zipfile.ZIP_DEFLATED) as zout:
        total_in = total_out = 0
        for name in zin.namelist():
            data = zin.read(name)
            if name.endswith(".txt") and mode != "original":
                text = data.decode("utf8", "ignore")
                new = strip_source(text, drop_strings=(mode == "nocommstr"))
                total_in, total_out = total_in + len(text), total_out + len(new)
                data = new.encode("utf8")
            zout.writestr(name, data)
    return 1 - total_out / total_in if total_in else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clean-zip", default="flatten_source_code_noheader.zip", help="file name inside --data")
    ap.add_argument("--obf-zip", default="obfuscated_contracts_noheader.zip", help="file name inside --data")
    args = ap.parse_args()
    names = {"flatten_source_code_noheader.zip": args.clean_zip, "obfuscated_contracts_noheader.zip": args.obf_zip}
    for mode in ("original", "nocomm", "nocommstr"):
        d = os.path.join(args.out, mode)
        os.makedirs(d, exist_ok=True)
        for f in ("dataset.xlsx", "fold_assignment.json"):
            shutil.copy(os.path.join(args.data, f), d)
        for f in ("flatten_source_code_noheader.zip", "obfuscated_contracts_noheader.zip"):
            share = convert_zip(os.path.join(args.data, names[f]), os.path.join(d, f), mode)
            print(f"{mode:10s} {f:38s} characters removed: {share:.1%}")


if __name__ == "__main__":
    main()
