"""Sensitivity to CRPWarner timeouts (Appendix A, Table A.6).

A CRPWarner analysis that reaches the time limit keeps the flags it found so far, so its output
depends on the machine. The main results count a timed-out analysis without a retained flag as
unflagged (lambda = 0.2). Here it is also treated as missing (lambda = 0.5), with the flags pruned
on finished analyses only, and every cascade is evaluated on all contracts and on the contracts
whose analysis finished.

Output in results/: crpwarner_timeouts.csv.
"""
from common import *

D = load(); y, f = D['y'], D['fold']; n = len(y)
TO = D['TIMEOUT']; FLG = D['FLAGS']
print('timed-out analyses among the 954 projects:', {c: int(TO[c].sum()) for c in TO})
WB, WBi = bytecode_oof(D, f, 'standard')


def cascade(p1, p2, lam, lo, hi, a, b, tau):
    """The cascade of Section 4.4 with an explicit lambda per contract."""
    gate = (p1 >= lo) & (p1 <= hi); s = np.where(gate, (p1 + a * p2 + b * lam) / (1 + a + b), p1); return s, s >= tau


def tune_lam(p1, p2, lam, yt):
    best, bv = None, -1
    for g in EV.GRID:
        v = EV.bal_acc(yt, cascade(p1, p2, lam, *g)[1])
        if v > bv + 1e-12: bv, best = v, g
    return best


rows = []
for var in ('original', 'nocommstr'):
    H = D['HITS'][var]
    W1 = {f'CodeBERT s{s}': (D['CB'][var][s], None) for s in D['CB'][var]}
    P1, P1i = oof(tfidf_src, {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}, y, f, ('clean', 'obfuscated'))
    W1['TF-IDF'] = (P1, P1i)
    for w1, (P, PI) in W1.items():
        for mode in ('timeout = unflagged (main results)', 'timeout = missing'):
            missing = mode == 'timeout = missing'
            pred = {c: {m: np.zeros(n, bool) for m in ('Forta/CRPWarner', 'bytecode')} for c in ('clean', 'obfuscated')}
            for k in range(5):
                tr, te = f != k, f == k
                valid = ~(TO['clean'] & ~FLG['clean'].any(1)) if missing else None
                kf = prune_flags(FLG['clean'][tr], y[tr], None if valid is None else valid[tr])
                FL = {c: FLG[c][:, kf].any(1) if kf else np.zeros(n, bool) for c in FLG}
                LAM = {c: np.where(FL[c], .8, np.where(TO[c] & missing, .5, .2)) for c in FL}
                kr = prune_rules(H['clean'][tr], y[tr])
                P2 = {c: (H[c][:, kr] * WEIGHTS[kr]).sum(1) / WEIGHTS[kr].sum() if kr else np.zeros(n) for c in H}
                Q = PI[k] if PI is not None else P['clean']
                gF = tune_lam(Q[tr], P2['clean'][tr], LAM['clean'][tr], y[tr]); gB = tune_lam(Q[tr], WBi[k][tr], LAM['clean'][tr], y[tr])
                for c in ('clean', 'obfuscated'):
                    pred[c]['Forta/CRPWarner'][te] = cascade(P[c][te], P2[c][te], LAM[c][te], *gF)[1]
                    pred[c]['bytecode'][te] = cascade(P[c][te], WB[c][te], LAM[c][te], *gB)[1]
            for c in pred:
                fin = ~TO[c]
                for m in pred[c]:
                    rows.append(dict(variant=var, source_model=w1, condition=c, cascade=m, mode=mode,
                                     MCC_all=matthews_corrcoef(y, pred[c][m]), MCC_finished_only=matthews_corrcoef(y[fin], pred[c][m][fin])))
    print(var, 'done', flush=True)
T = pd.DataFrame(rows); T['source_group'] = T.source_model.str.replace(r' s\d+', '', regex=True); T.to_csv(out('crpwarner_timeouts.csv'), index=False)
S = T.groupby(['variant', 'condition', 'source_group', 'cascade', 'mode'], sort=False)[['MCC_all', 'MCC_finished_only']].mean().round(3).unstack('mode')
pd.set_option('display.width', 250); print(S.to_string())
