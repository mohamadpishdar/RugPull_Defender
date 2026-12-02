"""Temporal split (Section 6.4, Figure 5) and the primary family of tests (Table 4).

The 954 projects are ordered by their start date. The models are trained on the oldest 80%
(763 projects) and tested on the newest 20% (191 projects). Tuning uses inner folds of the
training part only. For comparison, the same 191 projects are also scored under the standard
random folds.

The primary family of Table 4 consists of the twelve McNemar tests of Rug-Pull Defender against
its TF-IDF source model: three splits (standard, grouped, temporal) x two source variants x two
conditions. Their p-values are adjusted together with Holm's procedure.

Outputs in results/: temporal_results.csv, primary_tests.csv, and data/splits/temporal_split.csv.
"""
from common import *

D = load(); y, f = D['y'], D['fold']; n = len(y)
st = pd.to_datetime(D['start']); ok = ~pd.isna(st)
order = np.argsort(np.where(ok, st.values.astype('datetime64[ns]').astype(np.int64), np.iinfo(np.int64).min))
nt = int(round(0.2 * n)); test = np.zeros(n, bool); test[order[-nt:]] = True
tf = np.where(test, 1, 0)          # fold 1 = newest projects (test), fold 0 = older projects (training)
print(f'test: newest {nt} projects, {pd.Timestamp(st[test].min()).date()} to {pd.Timestamp(st[test].max()).date()}; '
      f'rug-pull share {y[test].mean():.3f} (training part {y[~test].mean():.3f})')
pd.DataFrame(dict(number=D['keep'], start_date=st, temporal_part=np.where(test, 'test', 'train'))).to_csv(
    path('data', 'splits', 'temporal_split.csv'), index=False)

rows, tests = [], []
WBt, WBit = bytecode_oof(D, tf, 'temporal'); WBs, WBis = bytecode_oof(D, f, 'standard')
for split, WB_ in (('temporal', WBt), ('random folds, same projects', WBs)):
    for c in ('clean', 'obfuscated'):
        rows.append(dict(split=split, variant='-', condition=c, model='Bytecode n-gram', **metrics(y, WB_[c], WB_[c] >= .5, test)))
NAMES = {'tuned': 'TF-IDF', 'cascade_forta': 'TF-IDF + Forta/CRPWarner cascade', 'cascade_bytecode': 'TF-IDF + bytecode cascade'}
for var in ('original', 'nocommstr'):
    src = {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}
    P1t, P1ti = oof(tfidf_src, src, y, tf, ('clean', 'obfuscated'))
    Rt = evaluate(P1t, WBt, WBit, D['HITS'][var], D['FLAGS'], y, tf, P1_inner=P1ti)
    P1s, P1si = oof(tfidf_src, src, y, f, ('clean', 'obfuscated'))
    Rs = evaluate(P1s, WBs, WBis, D['HITS'][var], D['FLAGS'], y, f, P1_inner=P1si)
    for split, R in (('temporal', Rt), ('random folds, same projects', Rs)):
        for c in R:
            for m in R[c]:
                rows.append(dict(split=split, variant=var, condition=c, model=NAMES[m], **metrics(y, *R[c][m], test)))
            if split == 'temporal':
                a, b, p = mcnemar(y, R[c]['cascade_bytecode'][1], R[c]['tuned'][1], test)
                d = matthews_corrcoef(y[test], R[c]['cascade_bytecode'][1][test]) - matthews_corrcoef(y[test], R[c]['tuned'][1][test])
                tests.append(dict(protocol='temporal', variant=var, condition=c, n_cascade_only_right=a, n_source_only_right=b, p=p, dMCC=d))
    print(var, 'done', flush=True)
T = pd.DataFrame(rows); T.to_csv(out('temporal_results.csv'), index=False)

# Primary family: the eight standard and grouped tests from 02_main_results.py plus the four temporal tests.
C = pd.read_csv(out('cascade_tests.csv')); C = C[C.comparison == 'cascade_bytecode vs TF-IDF']
P = pd.concat([C[['protocol', 'variant', 'condition', 'n_cascade_only_right', 'n_source_only_right', 'p', 'dMCC']], pd.DataFrame(tests)], ignore_index=True)
P['p_holm'] = holm(P.p); P.to_csv(out('primary_tests.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(T.round(3).to_string(index=False)); print(P.round(4).to_string(index=False))
