"""False alarms on the 62 projects added in TM-RugPull v2 (Section 6.4, Table 5).

The external projects were selected on chain as legitimate projects that resemble rug pulls and
were reviewed manually by two reviewers. They are never used for training. Every detector is
trained on all 954 training projects; its threshold and cascade settings are tuned on the
out-of-fold scores of those projects, and then applied unchanged to the external projects.
The table reports the share of external projects that each detector flags, separately for the
review outcomes, next to the out-of-fold false-positive rate on the legitimate training projects.

Output in results/: external_flag_rates.csv (means over CodeBERT seeds), external_flag_rates_per_seed.csv.
"""
from common import *

D = load(); y, f = D['y'], D['fold']; FLG = D['FLAGS']
WB, WBi = bytecode_oof(D, f, 'standard')

ep = pd.read_csv(path('data', 'external', 'external_projects.csv'))
X = pd.read_excel(path('data', 'TM-RugPull_v2.xlsx'), sheet_name='data')
review = X['Manual review, two reviewers, consensus (Nov 2026)']
raw = {'clean': rz(path('data', 'external', 'external_flatten_source_code_noheader.zip')),
       'obfuscated': rz(path('data', 'external', 'external_obfuscated_contracts_noheader.zip'))}
nums = sorted(set(raw['clean']) & set(raw['obfuscated'])); print('external projects with source:', len(nums))
row = ep.set_index('number').v2_excel_row
R = np.array([str(review.iloc[row[g] - 2]) for g in nums])
HX = json.load(open(path('bytecode', 'external_runtime_bytecode.json')))
compiled = np.array([HX['clean'].get(str(g)) is not None for g in nums])
clean = np.char.startswith(R, 'clean'); close = np.char.startswith(R, 'close to clean')
groups = {'all external': np.ones(len(nums), bool), 'reviewed clean': clean, 'clean or close to clean': clean | close,
          'warning signs or scam reports': ~(clean | close), 'compiled, reviewed clean': clean & compiled, 'compiled, all': compiled}
groups = {f'{k} (n={int(v.sum())})': v for k, v in groups.items()}; print({k: int(v.sum()) for k, v in groups.items()})

EOPC = {c: [opcodes(HX[c][str(g)]) if HX[c].get(str(g)) else None for g in nums] for c in HX}
ecrp = {c: pd.read_csv(path('crpwarner', 'results', f'crpwarner_external_{fn}.csv')).set_index('GroupID').reindex(nums)
        for c, fn in (('clean', 'original'), ('obfuscated', 'renamed'))}
EFLG = {c: ecrp[c][['HiddenMint', 'LeakingToken', 'LimitingSell']].fillna(0).values > 0 for c in ecrp}
kf = prune_flags(FLG['clean'], y); print('CRPWarner flags kept on all 954 projects:', kf)
FL = {c: FLG[c][:, kf].any(1) for c in FLG}; EFL = {c: EFLG[c][:, kf].any(1) for c in EFLG}
kr = prune_rules(D['HITS']['original']['clean'], y)
EB = dict(zip(('clean', 'obfuscated'), fit_predict(tfidf_byte, D['OPC']['clean'], y, [EOPC['clean'], EOPC['obfuscated']])))

rows = []


def add(var, c, model, flagged_ext, flagged_train):
    r = dict(variant=var, condition=c, model=model, **{f'flagged: {k}': flagged_ext[m].mean() for k, m in groups.items()})
    r['false-positive rate: legitimate training projects (out of fold)'] = flagged_train[y == 0].mean()
    r['recall: rug-pull training projects (out of fold)'] = flagged_train[y == 1].mean(); rows.append(r)


for c in ('clean', 'obfuscated'): add('-', c, 'Bytecode n-gram (0.5)', EB[c] >= .5, WB[c] >= .5)
for var in ('original', 'nocommstr'):
    T_ = (lambda s: s) if var == 'original' else (lambda s: strip_source(s, True))
    ES = {c: [T_(raw[c][g]) for g in nums] for c in raw}
    EH = {c: np.array([[in_code_context(s, p) for p, _ in RULES] for s in ES[c]]) for c in ES}
    H = D['HITS'][var]
    P2 = {c: (H[c][:, kr] * WEIGHTS[kr]).sum(1) / WEIGHTS[kr].sum() for c in H}
    EP2 = {c: (EH[c][:, kr] * WEIGHTS[kr]).sum(1) / WEIGHTS[kr].sum() for c in EH}
    P1, _ = oof(tfidf_src, {c: D['SRC'][var][c] for c in ('clean', 'obfuscated')}, y, f, ('clean', 'obfuscated'), inner=False)
    EP1 = dict(zip(('clean', 'obfuscated'), fit_predict(tfidf_src, D['SRC'][var]['clean'], y, [ES['clean'], ES['obfuscated']])))
    W1 = {'TF-IDF': (P1, EP1)}
    cb = pd.read_csv(path('codebert', 'predictions', f"external_{'original' if var == 'original' else 'stripped'}_5seeds.csv"))
    for s in D['CB'][var]:
        W1[f'CodeBERT s{s}'] = (D['CB'][var][s], {c: cb[(cb.seed == s) & (cb.condition == c)].set_index('number').p_mean.reindex(nums).values
                                                 for c in ('clean', 'obfuscated')})
    for w, (Ptr, Pex) in W1.items():
        th, gF = tune(Ptr['clean'], P2['clean'], FL['clean'], y); _, gB = tune(Ptr['clean'], WB['clean'], FL['clean'], y)
        for c in ('clean', 'obfuscated'):
            add(var, c, w + ' (tuned threshold)', Pex[c] >= th, Ptr[c] >= th)
            add(var, c, w + ' + Forta/CRPWarner cascade', EV.cascade(Pex[c], EP2[c], EFL[c], *gF)[1], EV.cascade(Ptr[c], P2[c], FL[c], *gF)[1])
            add(var, c, w + ' + bytecode cascade', EV.cascade(Pex[c], EB[c], EFL[c], *gB)[1], EV.cascade(Ptr[c], WB[c], FL[c], *gB)[1])
T = pd.DataFrame(rows); T['model_group'] = T.model.str.replace(r' s\d+', '', regex=True); T.to_csv(out('external_flag_rates_per_seed.csv'), index=False)
S = T.groupby(['variant', 'condition', 'model_group'], sort=False).mean(numeric_only=True).round(3); S.to_csv(out('external_flag_rates.csv'))
pd.set_option('display.width', 300); pd.set_option('display.max_columns', 20); print(S.to_string())
print('external projects with bytecode:', sum(o is not None for o in EOPC['clean']), 'of', len(nums))
