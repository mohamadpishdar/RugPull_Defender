"""Operating points: accuracy on the most confident share of contracts (Section 6.5 and Figure 6).

Contracts are ranked by the distance of their score from the decision threshold of the detector.
The script reports the accuracy on the 100%, 90%, 75% and 50% most confident contracts and on the
least confident quarter, for TF-IDF, the bytecode model, CodeBERT (each of five seeds) and the
corresponding bytecode cascades, under the standard split.

Outputs in results/: operating_points_per_seed.csv, operating_points.csv (means over seeds).
"""
from common import *

D = load(); y, f = D['y'], D['fold']; n = len(y); FLG = D['FLAGS']
WB, WBi = bytecode_oof(D, f, 'standard')
COVERAGE = [1.0, .9, .75, .5]


def curve(score, thr, pred):
    conf = np.abs(score - thr); o = np.argsort(-conf, kind='stable'); r = {}
    for c in COVERAGE:
        k = o[:int(round(c * n))]; r[f'acc@{int(c * 100)}%'] = (pred[k] == y[k]).mean()
    rest = o[int(round(.75 * n)):]; r['acc_least_confident_25%'] = (pred[rest] == y[rest]).mean()
    return r


def run(P, var, label, PI=None):
    """Scores, thresholds and decisions of the source model, the bytecode model and their cascade."""
    res = {c: {m: [np.zeros(n), np.zeros(n), np.zeros(n, bool)] for m in ('source', 'bytecode', 'cascade')} for c in ('clean', 'obfuscated')}
    for k in range(5):
        tr, te = f != k, f == k
        kf = prune_flags(FLG['clean'][tr], y[tr]); FL = {c: FLG[c][:, kf].any(1) if kf else np.zeros(n, bool) for c in FLG}
        th, g = tune((P['clean'] if PI is None else PI[k])[tr], WBi[k][tr], FL['clean'][tr], y[tr])
        for c in res:
            res[c]['source'][0][te] = P[c][te]; res[c]['source'][1][te] = th; res[c]['source'][2][te] = P[c][te] >= th
            res[c]['bytecode'][0][te] = WB[c][te]; res[c]['bytecode'][1][te] = .5; res[c]['bytecode'][2][te] = WB[c][te] >= .5
            s, p = EV.cascade(P[c][te], WB[c][te], FL[c][te], *g)
            res[c]['cascade'][0][te] = s; res[c]['cascade'][1][te] = g[-1]; res[c]['cascade'][2][te] = p
    out_rows = []
    for c in res:
        for m, (s, t, p) in res[c].items():
            name = {'source': label, 'bytecode': 'Bytecode n-gram', 'cascade': f'{label} + bytecode cascade'}[m]
            out_rows.append(dict(variant=var, condition=c, model=name, **curve(s, t, p)))
    return out_rows


rows = []
for var in ('original', 'nocommstr'):
    P1, P1i = oof(tfidf_src, {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}, y, f, ('clean', 'obfuscated'))
    rows += [dict(r, seed='-') for r in run(P1, var, 'TF-IDF', P1i)]
    for s in D['CB'][var]: rows += [dict(r, seed=s) for r in run(D['CB'][var][s], var, 'CodeBERT')]
T = pd.DataFrame(rows); T.to_csv(out('operating_points_per_seed.csv'), index=False)
S = T.groupby(['variant', 'condition', 'model'], sort=False).mean(numeric_only=True).round(3)
S.to_csv(out('operating_points.csv')); pd.set_option('display.width', 250); print(S.to_string())
