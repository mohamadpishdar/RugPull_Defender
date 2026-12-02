"""Main results under the standard and the grouped split (Tables 2, 3 and 4, Figures 2 and 3).

For each split, the script trains the TF-IDF source model and the bytecode model out of fold,
tunes the source-model threshold and both cascades with nested inner folds, and reports MCC,
balanced accuracy and AUC with 95% bootstrap intervals for the MCC. It also evaluates the
rule-based tools on their own and the shortcut models of Table 3 (comments and strings only,
five file statistics), runs McNemar tests of each cascade against its source model, and writes
the dataset statistics quoted in Section 3.

Outputs in results/: main_results.csv, cascade_tests.csv, predictions_tfidf_bytecode.csv,
dataset_statistics.json.
"""
from sklearn.tree import DecisionTreeClassifier
from common import *

D = load(); y, f = D['y'], D['fold']; n = len(y); FLG = D['FLAGS']
gf, grp = grouped_folds()

# 2,000 bootstrap resamples of the contracts, shared by all intervals.
rng = np.random.RandomState(0); BS = [rng.randint(0, n, n) for _ in range(2000)]


def ci_mcc(p, q=None):
    """95% percentile interval of the MCC of p, or of the MCC difference p - q."""
    v = [matthews_corrcoef(y[b], p[b]) - (0 if q is None else matthews_corrcoef(y[b], q[b])) for b in BS]
    return np.percentile(v, [2.5, 97.5])


rows, tests, preds = [], [], []


def rec(proto, var, cond, model, s, p):
    m = metrics(y, s, p); lo, hi = ci_mcc(p)
    rows.append(dict(protocol=proto, variant=var, condition=cond, model=model, **m, MCC_lo=lo, MCC_hi=hi))
    preds.append(pd.DataFrame(dict(number=D['keep'], y=y, protocol=proto, variant=var, condition=cond, model=model, score=s, flagged=p.astype(int))))


NAMES = (('tuned', 'TF-IDF'), ('cascade_forta', 'TF-IDF + Forta/CRPWarner cascade'), ('cascade_bytecode', 'TF-IDF + bytecode cascade'))
for proto, FO in (('standard', f), ('grouped', gf)):
    WB, WBi = bytecode_oof(D, FO, proto)
    for c in WB: rec(proto, '-', c, 'Bytecode n-gram', WB[c], WB[c] >= .5)
    for var in ('original', 'nocommstr'):
        # The source model is trained on unmodified code only; renamed code is seen at test time only.
        P1, P1i = oof(tfidf_src, {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}, y, FO, ('clean', 'obfuscated'))
        R = evaluate(P1, WB, WBi, D['HITS'][var], FLG, y, FO, P1_inner=P1i)
        for c in R:
            for m, name in NAMES: rec(proto, var, c, name, *R[c][m])
            for casc in ('cascade_bytecode', 'cascade_forta'):
                a, b, pv = mcnemar(y, R[c][casc][1], R[c]['tuned'][1]); lo, hi = ci_mcc(R[c][casc][1], R[c]['tuned'][1])
                tests.append(dict(protocol=proto, variant=var, condition=c, comparison=f'{casc} vs TF-IDF', n_cascade_only_right=a,
                                  n_source_only_right=b, p=pv, dMCC=matthews_corrcoef(y, R[c][casc][1]) - matthews_corrcoef(y, R[c]['tuned'][1]),
                                  dMCC_lo=lo, dMCC_hi=hi))
    print(proto, 'split done', flush=True)

# Rule-based tools on their own: all eleven Forta-style groups at 0.5, and CRPWarner with any flag.
H = D['HITS']['original']; full = {c: (H[c] * WEIGHTS).sum(1) / WEIGHTS.sum() for c in H}
for c in ('clean', 'obfuscated'):
    rec('standard', 'original', c, 'Forta-style rules (all groups)', full[c], full[c] >= .5)
    any_flag = FLG[c].any(1); rec('standard', '-', c, 'CRPWarner (any flag)', any_flag.astype(float), any_flag)


def text_only(s):
    """Comments and string literals of a file, without any code."""
    return ' '.join(re.findall(r'//[^\n]*|/\*.*?\*/|"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'', s, flags=re.S))


CS = {c: [text_only(s) for s in D['SRC']['original'][c]] for c in ('clean', 'obfuscated')}
same_text = np.mean([a == b for a, b in zip(CS['clean'], CS['obfuscated'])])
for proto, FO in (('standard', f), ('grouped', gf)):
    P, _ = oof(tfidf_src, CS, y, FO, ('clean', 'obfuscated'), inner=False)
    for c in P: rec(proto, 'comments+strings only', c, 'TF-IDF', P[c], P[c] >= .5)


def file_stats(s):
    """Compiler version, file length, number of contracts, license line, flattener marker."""
    v = re.search(r'pragma solidity[^0-9]*0\.(\d+)\.(\d+)', s)
    return [int(v.group(1)) * 100 + int(v.group(2)) if v else -1, len(s), len(re.findall(r'\b(contract|library|interface)\s+\w+', s)),
            int('SPDX-License-Identifier' in s), int('// File:' in s)]


ST = np.array([file_stats(s) for s in D['SRC']['original']['clean']]); ps = np.zeros(n)
for k in range(5):
    tr, te = f != k, f == k
    ps[te] = DecisionTreeClassifier(max_depth=4, random_state=0).fit(ST[tr], y[tr]).predict_proba(ST[te])[:, 1]
rec('standard', 'five file statistics', 'clean', 'Decision tree', ps, ps >= .5)

T = pd.DataFrame(rows); T.to_csv(out('main_results.csv'), index=False)
M = pd.DataFrame(tests); M.to_csv(out('cascade_tests.csv'), index=False)
pd.concat(preds).to_csv(out('predictions_tfidf_bytecode.csv'), index=False)

# Dataset statistics quoted in Section 3.
meta = pd.read_excel(path('data', 'TM-RugPull_v1_metadata.xlsx')).iloc[D['keep'] - 1]
gs = pd.Series(grp).value_counts()
ds = dict(projects=n, rug_pulls=int(y.sum()), legitimate=int((y == 0).sum()), chains=meta['Blockchain'].value_counts().to_dict(),
          start_years=pd.to_datetime(meta['project starting date'], errors='coerce').dt.year.value_counts().sort_index().to_dict(),
          with_bytecode=int(sum(o is not None for o in D['OPC']['clean'])), near_duplicate_groups=int(len(gs)),
          groups_with_more_than_one=int((gs > 1).sum()), contracts_in_such_groups=int(gs[gs > 1].sum()), largest_group=int(gs.max()),
          groups_with_both_labels=int(sum(len(set(y[grp == g])) > 1 for g in gs.index)),
          share_comments_strings_identical_after_renaming=float(same_text),
          crpwarner_timeouts={c: int(D['TIMEOUT'][c].sum()) for c in D['TIMEOUT']})
json.dump(ds, open(out('dataset_statistics.json'), 'w'), indent=1, default=str)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(T.round(3).to_string(index=False)); print(M.round(4).to_string(index=False))
