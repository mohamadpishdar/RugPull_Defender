#!/usr/bin/env python3
"""
Multi-seed evaluation of the cascade from the first rerun, kept for two reasons: the experiment
scripts import its search grid (GRID, THR_GRID), the cascade function and balanced accuracy, and
it documents how the CodeBERT seeds were first evaluated.

For every variant and every CodeBERT seed found in
    <runs>/<variant>/full/codebert_fullcv_probs.csv
the script runs the nested protocol with the Forta rule groups and CRPWarner flags pruned per fold.

It reports renamed code in two settings:
  detector   renamed contracts are recognised by the _x + six hex digits pattern and receive a
             configuration tuned on labeled renamed training contracts (the setting of the first
             version of the paper, which the current paper no longer uses);
  clean-cfg  renamed contracts use the configuration tuned on unmodified training contracts
             (the setting of the current paper).

Outputs (in --out): per_seed.csv, summary.csv, mcnemar.csv
"""
import argparse
import glob
import itertools
import json
import os
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score

MIN_FIRES, MARGIN = 10, 0.05
OBF_PATTERN, OBF_MIN = re.compile(r"\b_x[0-9a-f]{6}\b"), 20
GRID = [c for c in itertools.product(np.round(np.arange(0.2, 0.61, 0.05), 2),
                                     np.round(np.arange(0.4, 0.91, 0.05), 2),
                                     [0, 0.25, 0.5, 1.0],
                                     [0, 0.25, 0.5, 1.0, 1.5, 2.0],
                                     np.round(np.arange(0.35, 0.76, 0.05), 2))
        if c[0] < c[1]]
THR_GRID = np.round(np.arange(0.3, 0.96, 0.01), 2)


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        return {int(re.search(r"(\d+)\.txt$", n).group(1)): z.read(n).decode("utf8", "ignore")
                for n in z.namelist() if n.endswith(".txt")}


def bal_acc(y, pred):
    return 0.5 * ((pred & (y == 1)).sum() / max(1, (y == 1).sum()) + (~pred & (y == 0)).sum() / max(1, (y == 0).sum()))


def cascade(p1, p2, flag, lo, hi, alpha, beta, tau):
    lean = np.where(flag, 0.8, 0.2)
    gate = (p1 >= lo) & (p1 <= hi)
    score = np.where(gate, (p1 + alpha * p2 + beta * lean) / (1 + alpha + beta), p1)
    return score, score >= tau


def metrics(y, pred, score):
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(acc=float((pred == y).mean()), bal_acc=float(bal_acc(y, pred)), prec=prec, rec=rec,
                f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                mcc=float(matthews_corrcoef(y, pred)), auc=float(roc_auc_score(y, score)))


def mcnemar(y, a, b):
    """a better than b: n10 contracts where only a is right, n01 where only b is right."""
    n10 = int(((a == y) & (b != y)).sum())
    n01 = int(((a != y) & (b == y)).sum())
    return n10, n01, float(binomtest(min(n10, n01), max(1, n10 + n01), 0.5).pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True, help="folder made by make_variants.py")
    ap.add_argument("--runs", required=True, help="folder with <variant>/full/codebert_fullcv_probs.csv")
    ap.add_argument("--crpwarner", required=True)
    ap.add_argument("--forta", required=True, help="folder containing forta_rules.py")
    ap.add_argument("--released", default=None, help="released probs CSV (paper run), evaluated as variant 'original-paper'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", default=None, help="optional JSON list of project numbers to keep (e.g. the TM-RugPull v2 training set)")
    args = ap.parse_args()
    keep = set(json.load(open(args.keep))) if args.keep else None
    sys.path.insert(0, args.forta)
    from forta_rules import RULES, in_code_context
    os.makedirs(args.out, exist_ok=True)
    weights = np.array([w for _, w in RULES])

    crp = {c: pd.read_csv(os.path.join(args.crpwarner, f"crpwarner_results_{c}.csv")).set_index("GroupID")
           for c in ("clean", "obfuscated")}

    jobs = []
    for v in ("original", "nocomm", "nocommstr"):
        p = os.path.join(args.runs, v, "full", "codebert_fullcv_probs.csv")
        if os.path.exists(p):
            jobs.append((v, v, p))
    if args.released:
        jobs.insert(0, ("original-paper", "original", args.released))
    if not jobs:
        sys.exit("no CodeBERT predictions found under --runs")

    rows, tests = [], []
    cache = {}
    for label, variant, probs_path in jobs:
        vdir = os.path.join(args.variants, variant)
        if variant not in cache:
            meta = pd.read_excel(os.path.join(vdir, "dataset.xlsx"))
            nums = np.arange(1, len(meta) + 1)
            y = (meta["class"].astype(str).str.lower() == "scam").astype(int).values
            if keep is not None:
                sel = np.array([n in keep for n in nums])
                nums, y = nums[sel], y[sel]
                print(f"[{variant}] keeping {len(nums)} projects ({y.sum()} rug pulls, {(1 - y).sum()} legitimate)")
            folds = json.load(open(os.path.join(vdir, "fold_assignment.json")))
            fo = np.array([folds[str(n)] for n in nums])
            src = {"clean": read_zip(os.path.join(vdir, "flatten_source_code_noheader.zip")),
                   "obfuscated": read_zip(os.path.join(vdir, "obfuscated_contracts_noheader.zip"))}
            hits = {c: np.array([[in_code_context(src[c][n], p) for p, _ in RULES] for n in nums]) for c in src}
            crp3 = {c: crp[c].loc[nums, ["HiddenMint", "LeakingToken", "LimitingSell"]].fillna(0).values > 0 for c in crp}
            renamed = {c: np.array([len(OBF_PATTERN.findall(src[c][n])) > OBF_MIN for n in nums]) for c in src}
            # per-fold pruning
            kept_r, kept_f = {}, {}
            for k in range(5):
                tr = fo != k
                base = y[tr].mean()
                kept_r[k] = [j for j in range(hits["clean"].shape[1]) if hits["clean"][tr, j].sum() >= MIN_FIRES
                             and y[tr][hits["clean"][tr, j]].mean() > base + MARGIN]
                kept_f[k] = [j for j in range(3) if crp3["clean"][tr, j].sum() >= MIN_FIRES
                             and y[tr][crp3["clean"][tr, j]].mean() > base + MARGIN]
            print(f"[{variant}] Forta groups kept per fold: {kept_r}")
            print(f"[{variant}] CRPWarner flags kept per fold: {kept_f}")
            P2 = {k: {c: ((hits[c][:, kept_r[k]] * weights[kept_r[k]]).sum(1) / weights[kept_r[k]].sum()
                          if kept_r[k] else np.zeros(len(y))) for c in hits} for k in range(5)}
            FL = {k: {c: crp3[c][:, kept_f[k]].any(1) if kept_f[k] else np.zeros(len(y), bool) for c in crp3}
                  for k in range(5)}
            # TF-IDF baseline (deterministic, one per variant)
            tf = {}
            for c in ("clean", "obfuscated"):
                p = np.zeros(len(y))
                for k in range(5):
                    tr, te = fo != k, fo == k
                    vec = TfidfVectorizer(token_pattern=r"[A-Za-z_][A-Za-z0-9_]*|\d+", sublinear_tf=True,
                                          min_df=2, max_features=50000, lowercase=False)
                    X = vec.fit_transform([src["clean"][n] for n in nums[tr]])
                    m = LogisticRegression(C=4, class_weight="balanced", max_iter=3000).fit(X, y[tr])
                    p[te] = m.predict_proba(vec.transform([src[c][n] for n in nums[te]]))[:, 1]
                tf[c] = p
            cache[variant] = dict(nums=nums, y=y, fo=fo, P2=P2, FL=FL, renamed=renamed, tf=tf)
            for c in ("clean", "obfuscated"):
                rows.append(dict(variant=variant, seed="-", condition=c, model="TF-IDF", rule="@0.5",
                                 **metrics(y, tf[c] >= 0.5, tf[c])))
        D = cache[variant]
        nums, y, fo, P2, FL, renamed = D["nums"], D["y"], D["fo"], D["P2"], D["FL"], D["renamed"]

        probs = pd.read_csv(probs_path)
        complete = probs[probs.split == "test"].groupby("seed").fold.nunique()
        for seed in sorted(complete.index):
            if complete[seed] < 5:
                print(f"[{label}] seed {seed}: only {complete[seed]} of 5 folds finished, skipped")
                continue
            ps = probs[probs.seed == seed]
            # the folds used for training must be the folds used for tuning and testing
            tf_ = ps[(ps.split == "test") & (ps.condition == "clean")].set_index("number").fold.loc[nums].values
            assert (tf_ == fo).all(), "fold assignment of the predictions differs from fold_assignment.json"
            inner = ps[ps.split == "inner_val"]
            acc = {a: ((inner[a] >= 0.5) == inner.y).mean() for a in ("p_max", "p_mean", "p_top3")}
            agg = max(acc, key=acc.get)
            P1 = {c: ps[(ps.split == "test") & (ps.condition == c)].set_index("number")[agg].loc[nums].values
                  for c in ("clean", "obfuscated")}

            # nested tuning per fold, on the training folds only
            th, cfg = {"clean": {}, "obfuscated": {}}, {"clean": {}, "obfuscated": {}}
            for c in ("clean", "obfuscated"):
                for k in range(5):
                    tr = fo != k
                    th[c][k] = float(THR_GRID[int(np.argmax([bal_acc(y[tr], P1[c][tr] >= t) for t in THR_GRID]))])
                    best, best_v = None, -1
                    p1, p2, fl, yt = P1[c][tr], P2[k][c][tr], FL[k][c][tr], y[tr]
                    for g in GRID:
                        v = bal_acc(yt, cascade(p1, p2, fl, *g)[1])
                        if v > best_v + 1e-12:
                            best_v, best = v, g
                    cfg[c][k] = best

            def apply(cond, mode):
                """mode: '@0.5', 'tuned', 'cascade'; renamed handling chosen by setting."""
                out = {}
                for setting in ("detector", "clean-cfg"):
                    score, pred = np.zeros(len(y)), np.zeros(len(y), bool)
                    for k in range(5):
                        m = fo == k
                        for is_ren in (False, True):
                            mm = m & (renamed[cond] == is_ren)
                            if not mm.any():
                                continue
                            src_cfg = "obfuscated" if (is_ren and setting == "detector") else "clean"
                            if mode == "@0.5":
                                score[mm], pred[mm] = P1[cond][mm], P1[cond][mm] >= 0.5
                            elif mode == "tuned":
                                score[mm], pred[mm] = P1[cond][mm], P1[cond][mm] >= th[src_cfg][k]
                            else:
                                score[mm], pred[mm] = cascade(P1[cond][mm], P2[k][cond][mm], FL[k][cond][mm],
                                                              *cfg[src_cfg][k])
                    out[setting] = (score, pred)
                return out

            for c in ("clean", "obfuscated"):
                res = {mode: apply(c, mode) for mode in ("@0.5", "tuned", "cascade")}
                settings = ("detector",) if c == "clean" else ("detector", "clean-cfg")
                for s in settings:
                    for mode in ("@0.5", "tuned", "cascade"):
                        if mode == "@0.5" and s != "detector":
                            continue
                        sc, pr = res[mode][s]
                        rows.append(dict(variant=label, seed=int(seed), condition=c, model="CodeBERT",
                                         rule=mode if mode == "@0.5" else f"{mode} ({s})", **metrics(y, pr, sc)))
                    n10, n01, p = mcnemar(y, res["cascade"][s][1], res["tuned"][s][1])
                    tests.append(dict(variant=label, seed=int(seed), condition=c, setting=s,
                                      cascade_only_right=n10, tuned_only_right=n01, p=p,
                                      cfg_folds=json.dumps({k: [float(x) for x in cfg["obfuscated" if (c == "obfuscated" and s == "detector") else "clean"][k]] for k in range(5)})))
            print(f"[{label}] seed {seed} done (aggregation {agg})")

    R = pd.DataFrame(rows)
    T = pd.DataFrame(tests)
    R.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    T.to_csv(os.path.join(args.out, "mcnemar.csv"), index=False)
    cols = ["acc", "bal_acc", "prec", "rec", "f1", "mcc", "auc"]
    S = R.groupby(["variant", "condition", "model", "rule"], sort=False)
    summ = S[cols].mean().round(3)
    summ["mcc_min"], summ["mcc_max"], summ["n_seeds"] = S["mcc"].min().round(3), S["mcc"].max().round(3), S.size()
    summ = summ.reset_index()
    summ.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    for c in ("clean", "obfuscated"):
        print(f"\n=== {c.upper()} (mean over seeds; MCC range in mcc_min/mcc_max) ===")
        print(summ[summ.condition == c].drop(columns="condition").to_string(index=False))
    print("\n=== McNemar: cascade vs tuned CodeBERT, per seed ===")
    print(T.drop(columns="cfg_folds").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
