"""CodeBERT as the source model, five seeds, standard split (Table 2 rows for CodeBERT and Figure 4).

CodeBERT was too expensive to retrain inside every outer fold, so its threshold and both cascades
are tuned on the out-of-fold CodeBERT scores of the other outer folds. Those scores come from models
that saw the labels of the test fold, so these comparisons may be slightly optimistic (Section 4.4).
The bytecode model is the same deterministic model as in 02_main_results.py.

The McNemar tests of both cascades against the tuned CodeBERT, over two source variants, two
conditions and five seeds (40 tests), form one family for Holm's adjustment.

Outputs in results/: codebert_per_seed.csv, codebert_tests.csv.
"""
from common import *

D = load(); y, f = D['y'], D['fold']
WB, WBi = bytecode_oof(D, f, 'standard')
rows, tests = [], []
for var in ('original', 'nocommstr'):
    for seed, P1 in D['CB'][var].items():
        R = evaluate(P1, WB, WBi, D['HITS'][var], D['FLAGS'], y, f)   # no inner CodeBERT scores (see above)
        for c in R:
            for m in R[c]:
                rows.append(dict(variant=var, seed=seed, condition=c, model=m, **metrics(y, *R[c][m])))
            for casc in ('cascade_bytecode', 'cascade_forta'):
                a, b, p = mcnemar(y, R[c][casc][1], R[c]['tuned'][1])
                tests.append(dict(variant=var, seed=seed, condition=c, comparison=f'{casc} vs tuned CodeBERT', n_cascade_only_right=a,
                                  n_codebert_only_right=b, p=p, dMCC=matthews_corrcoef(y, R[c][casc][1]) - matthews_corrcoef(y, R[c]['tuned'][1])))
    print(var, 'done', flush=True)
T = pd.DataFrame(rows); T.to_csv(out('codebert_per_seed.csv'), index=False)
M = pd.DataFrame(tests); M['p_holm'] = holm(M.p); M.to_csv(out('codebert_tests.csv'), index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(T.groupby(['variant', 'condition', 'model'], sort=False)[['MCC', 'AUC']].agg(['mean', 'std', 'min', 'max']).round(3).to_string())
print(M.round(4).to_string(index=False))
