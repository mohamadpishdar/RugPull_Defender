#!/usr/bin/env python3
"""Pre-specified bytecode experiment (see PREREGISTRATION.md)."""
import json, os, re, sys, zipfile
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
sys.path.insert(0, '/root/rerun/bundle/scripts')
import eval_variants as EV
from make_variants import strip_source

HEX = '/tmp/claude-0/-home-claude/263a2a7a-5f23-5b58-a0ff-7a650d3c0c36/scratchpad/crp_fix/hex'
B = '/root/rerun/bundle/data/'

# ---------- EVM disassembly ----------
OPS = {0x00:'STOP',0x01:'ADD',0x02:'MUL',0x03:'SUB',0x04:'DIV',0x05:'SDIV',0x06:'MOD',0x07:'SMOD',0x08:'ADDMOD',0x09:'MULMOD',
       0x0a:'EXP',0x0b:'SIGNEXTEND',0x10:'LT',0x11:'GT',0x12:'SLT',0x13:'SGT',0x14:'EQ',0x15:'ISZERO',0x16:'AND',0x17:'OR',
       0x18:'XOR',0x19:'NOT',0x1a:'BYTE',0x1b:'SHL',0x1c:'SHR',0x1d:'SAR',0x20:'SHA3',0x30:'ADDRESS',0x31:'BALANCE',0x32:'ORIGIN',
       0x33:'CALLER',0x34:'CALLVALUE',0x35:'CALLDATALOAD',0x36:'CALLDATASIZE',0x37:'CALLDATACOPY',0x38:'CODESIZE',0x39:'CODECOPY',
       0x3a:'GASPRICE',0x3b:'EXTCODESIZE',0x3c:'EXTCODECOPY',0x3d:'RETURNDATASIZE',0x3e:'RETURNDATACOPY',0x3f:'EXTCODEHASH',
       0x40:'BLOCKHASH',0x41:'COINBASE',0x42:'TIMESTAMP',0x43:'NUMBER',0x44:'DIFFICULTY',0x45:'GASLIMIT',0x46:'CHAINID',
       0x47:'SELFBALANCE',0x48:'BASEFEE',0x50:'POP',0x51:'MLOAD',0x52:'MSTORE',0x53:'MSTORE8',0x54:'SLOAD',0x55:'SSTORE',
       0x56:'JUMP',0x57:'JUMPI',0x58:'PC',0x59:'MSIZE',0x5a:'GAS',0x5b:'JUMPDEST',0x5f:'PUSH0',0xf0:'CREATE',0xf1:'CALL',
       0xf2:'CALLCODE',0xf3:'RETURN',0xf4:'DELEGATECALL',0xf5:'CREATE2',0xfa:'STATICCALL',0xfd:'REVERT',0xfe:'INVALID',0xff:'SELFDESTRUCT'}
for i in range(32): OPS[0x60 + i] = f'PUSH{i+1}'
for i in range(16): OPS[0x80 + i] = f'DUP{i+1}'; OPS[0x90 + i] = f'SWAP{i+1}'
for i in range(5): OPS[0xa0 + i] = f'LOG{i}'


def strip_metadata(h):
    """Remove the trailing CBOR metadata (a1 65 'bzzr0' / a2 64 'ipfs' / a2 65 'bzzr1' ...)."""
    b = bytes.fromhex(h.strip())
    if len(b) >= 2:
        L = int.from_bytes(b[-2:], 'big')
        if 0 < L < 200 and L + 2 <= len(b) and b[-2 - L] in (0xa1, 0xa2, 0xa3):
            return b[:-2 - L]
    return b


def opcodes(h):
    b = strip_metadata(h); out = []; i = 0
    while i < len(b):
        op = b[i]; out.append(OPS.get(op, 'UNKNOWN'))
        i += 1 + (op - 0x5f if 0x60 <= op <= 0x7f else 0)
    return ' '.join(out)


def load_ops(cond):
    d = f'{HEX}/{cond}'
    return {int(f[:-4]): opcodes(open(f'{d}/{f}').read()) for f in os.listdir(d) if f.endswith('.hex')}


OPC = {'clean': load_ops('clean'), 'obfuscated': load_ops('obfuscated')}

# ---------- data ----------
keep = np.array(sorted(json.load(open(B + 'keep_v2.json'))))
meta = pd.read_excel(B + 'dataset.xlsx')
y = (meta['class'].str.strip().str.lower() == 'scam').astype(int).values[keep - 1]
fo = json.load(open(B + 'fold_assignment.json')); f = np.array([fo[str(n)] for n in keep])
has = {c: np.array([n in OPC[c] for n in keep]) for c in OPC}
print('bytecode available:', has['clean'].sum(), 'original,', has['obfuscated'].sum(), 'renamed, of', len(keep))


def byte_model():
    return (TfidfVectorizer(token_pattern=r'\S+', ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=50000, lowercase=False),
            LogisticRegression(C=4, class_weight='balanced', max_iter=3000))


def fit_predict(train_idx, test_sets):
    """Train on original bytecode of train_idx; return probabilities for each (indices, condition) in test_sets."""
    tr = [i for i in train_idx if has['clean'][i]]
    vec, lr = byte_model()
    lr.fit(vec.fit_transform([OPC['clean'][keep[i]] for i in tr]), y[tr])
    base = y[train_idx].mean(); outs = []
    for idx, cond in test_sets:
        p = np.full(len(idx), base)
        av = [j for j, i in enumerate(idx) if has[cond][i]]
        if av: p[av] = lr.predict_proba(vec.transform([OPC[cond][keep[idx[j]]] for j in av]))[:, 1]
        outs.append(p)
    return outs


# outer test predictions and, for each outer fold, inner out-of-fold predictions on its training folds
idx_all = np.arange(len(keep))
WB = {c: np.zeros(len(keep)) for c in OPC}
WB_inner = {}
for k in range(5):
    tr, te = idx_all[f != k], idx_all[f == k]
    WB['clean'][te], WB['obfuscated'][te] = fit_predict(tr, [(te, 'clean'), (te, 'obfuscated')])
    inner = np.zeros(len(keep)); ff = f[tr]
    rng = np.random.RandomState(k); inner_folds = rng.permutation(len(tr)) % 5
    for j in range(5):
        a, b_ = tr[inner_folds != j], tr[inner_folds == j]
        inner[b_] = fit_predict(a, [(b_, 'clean')])[0]
    WB_inner[k] = inner
for c in OPC:
    print(f'bytecode model alone, {c}: AUC {roc_auc_score(y, WB[c]):.3f}  MCC@0.5 {matthews_corrcoef(y, WB[c] >= .5):.3f}')

# ---------- CRPWarner flags and Forta (for the reference cascade) ----------
sys.path.insert(0, '/root/rerun/bundle/forta_rules')
from forta_rules import RULES, in_code_context
crp = {c: pd.read_csv(f'/root/rerun/bundle/crpwarner/crpwarner_results_{c}.csv').set_index('GroupID').loc[keep, ['HiddenMint', 'LeakingToken', 'LimitingSell']].fillna(0).values > 0
       for c in ('clean', 'obfuscated')}
w = np.array([wt for _, wt in RULES])


def prune(H, Y):
    base = Y.mean()
    return [j for j in range(H.shape[1]) if H[:, j].sum() >= 10 and Y[H[:, j]].mean() > base + .05]


def tune(p1, p2, fl, yt):
    th = float(EV.THR_GRID[int(np.argmax([EV.bal_acc(yt, p1 >= t) for t in EV.THR_GRID]))])
    best, bv = None, -1
    for g in EV.GRID:
        v = EV.bal_acc(yt, EV.cascade(p1, p2, fl, *g)[1])
        if v > bv + 1e-12: bv, best = v, g
    return th, best


def rz(p):
    z = zipfile.ZipFile(p)
    return {int(re.search(r'(\d+)\.txt', n).group(1)): z.read(n).decode('utf8', 'ignore') for n in z.namelist() if n.endswith('.txt')}


SRC = {'clean': rz(B + 'flatten_source_code_noheader.zip'), 'obfuscated': rz(B + 'obfuscated_contracts_noheader.zip')}
rows, tests = [], []
for var in ('original', 'nocommstr'):
    T = (lambda s: s) if var == 'original' else (lambda s: strip_source(s, True))
    S = {c: {n: T(SRC[c][n]) for n in keep} for c in SRC}
    H = {c: np.array([[in_code_context(S[c][n], p) for p, _ in RULES] for n in keep]) for c in S}
    W1s = {}
    oof = pd.read_csv('/root/rerun/bundle/codebert_released/codebert_fullcv_probs.csv' if var == 'original' else '/root/ext_cb/nocommstr_oof.csv')
    for s in sorted(oof.seed.unique()):
        o = oof[oof.split == 'test']
        W1s[f'CodeBERT s{s}'] = {c: o[(o.seed == s) & (o.condition == c)].set_index('number').p_mean.loc[keep].values for c in ('clean', 'obfuscated')}
    vec = lambda: TfidfVectorizer(token_pattern=r'[A-Za-z_][A-Za-z0-9_]*|\d+', sublinear_tf=True, min_df=2, max_features=50000, lowercase=False)
    ptf = {c: np.zeros(len(keep)) for c in S}
    for k in range(5):
        v = vec(); m = LogisticRegression(C=4, class_weight='balanced', max_iter=3000).fit(v.fit_transform([S['clean'][n] for n in keep[f != k]]), y[f != k])
        for c in S: ptf[c][f == k] = m.predict_proba(v.transform([S[c][n] for n in keep[f == k]]))[:, 1]
    W1s['TF-IDF'] = ptf
    for w1name, P1 in W1s.items():
        for cond in ('clean', 'obfuscated'):
            pr = {m: np.zeros(len(keep), bool) for m in ('tuned', 'cascade_forta', 'cascade_bytecode')}
            sc = {m: np.zeros(len(keep)) for m in pr}
            for k in range(5):
                tr, te = f != k, f == k
                base = y[tr].mean()
                kf = [j for j in range(3) if crp['clean'][tr, j].sum() >= 10 and y[tr][crp['clean'][tr, j]].mean() > base + .05]
                FL = {c: crp[c][:, kf].any(1) if kf else np.zeros(len(keep), bool) for c in crp}
                kr = prune(H['clean'][tr], y[tr])
                P2 = {c: (H[c][:, kr] * w[kr]).sum(1) / w[kr].sum() if kr else np.zeros(len(keep)) for c in H}
                th, cfg_f = tune(P1['clean'][tr], P2['clean'][tr], FL['clean'][tr], y[tr])
                _, cfg_b = tune(P1['clean'][tr], WB_inner[k][tr], FL['clean'][tr], y[tr])
                pr['tuned'][te] = P1[cond][te] >= th; sc['tuned'][te] = P1[cond][te]
                sc['cascade_forta'][te], pr['cascade_forta'][te] = EV.cascade(P1[cond][te], P2[cond][te], FL[cond][te], *cfg_f)
                sc['cascade_bytecode'][te], pr['cascade_bytecode'][te] = EV.cascade(P1[cond][te], WB[cond][te], FL[cond][te], *cfg_b)
            for m in pr:
                rows.append(dict(variant=var, W1=w1name, condition=cond, model=m, acc=(pr[m] == y).mean(), bal_acc=EV.bal_acc(y, pr[m]),
                                 MCC=matthews_corrcoef(y, pr[m]), AUC=roc_auc_score(y, sc[m])))
            for ref in ('tuned', 'cascade_forta'):
                a, b_ = pr['cascade_bytecode'], pr[ref]
                n10, n01 = int(((a == y) & (b_ != y)).sum()), int(((a != y) & (b_ == y)).sum())
                tests.append(dict(variant=var, W1=w1name, condition=cond, vs=ref, bytecode_cascade_only_right=n10, other_only_right=n01,
                                  p=binomtest(min(n10, n01), max(1, n10 + n01), .5).pvalue))
R = pd.DataFrame(rows); T_ = pd.DataFrame(tests)
R.to_csv('/root/bytecode_exp/per_run.csv', index=False); T_.to_csv('/root/bytecode_exp/mcnemar.csv', index=False)
R['W1g'] = R.W1.str.replace(r' s\d+', '', regex=True)
S_ = R.groupby(['variant', 'condition', 'W1g', 'model'], sort=False)[['acc', 'bal_acc', 'MCC', 'AUC']].agg(['mean', 'min', 'max']).round(3)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200)
print(S_.to_string()); print(T_.round(4).to_string(index=False))
