"""Shared data loading, models and the nested evaluation used by every experiment script.

All paths are relative to the repository root, which is found from the location of this
file (or set with the environment variable RPD_ROOT). Results are written to results/ and
a cache of the parsed inputs is kept in .cache/ so that later scripts start quickly.
"""
import json, os, pickle, re, sys, zipfile
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from scipy.stats import binomtest
ROOT = os.environ.get('RPD_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'evaluation')); sys.path.insert(0, os.path.join(ROOT, 'preprocessing'))
sys.path.insert(0, os.path.join(ROOT, 'rules'))
import eval_variants as EV
from make_variants import strip_source
from forta_rules import RULES, in_code_context

DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results'); os.makedirs(RESULTS, exist_ok=True)
CACHE_DIR = os.path.join(ROOT, '.cache'); os.makedirs(CACHE_DIR, exist_ok=True)
CACHE = os.path.join(CACHE_DIR, 'inputs.pkl')


def path(*parts):
    """Absolute path of a file inside the repository."""
    return os.path.join(ROOT, *parts)


def out(name):
    """Absolute path of an output file in results/."""
    return os.path.join(RESULTS, name)
WEIGHTS = np.array([wt for _, wt in RULES])

# ---------- EVM opcode table (identical to the pre-specified bytecode experiment) ----------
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


def opcodes(h):
    """Runtime bytecode (hex) to a space-separated opcode string.
    Unlinked library placeholders are replaced by zeros, the trailing CBOR metadata is removed,
    and the operands of PUSH instructions are skipped, so selectors, addresses and constants
    never become features."""
    h = re.sub(r'[^0-9a-fA-F]', '0', h.strip()); b = bytes.fromhex(h[:len(h) // 2 * 2])
    if len(b) >= 2:
        L = int.from_bytes(b[-2:], 'big')
        if 0 < L < 200 and L + 2 <= len(b) and b[-2 - L] in (0xa1, 0xa2, 0xa3): b = b[:-2 - L]
    out = []; i = 0
    while i < len(b):
        op = b[i]; out.append(OPS.get(op, 'UNKNOWN')); i += 1 + (op - 0x5f if 0x60 <= op <= 0x7f else 0)
    return ' '.join(out)


def rz(p):
    """Read a zip of <number>.txt source files into {number: text}."""
    z = zipfile.ZipFile(p)
    return {int(re.search(r'(\d+)\.txt$', n).group(1)): z.read(n).decode('utf8', 'ignore') for n in z.namelist() if re.search(r'(\d+)\.txt$', n)}


def load():
    """Parse every input once and cache the result.

    Returns a dict with the 954 TM-RugPull v2 training projects in file-number order:
    keep (file numbers), y (1 = rug pull), fold (standard five-fold split), start (project start date),
    SRC[variant][condition] (source text; variant 'original' or 'nocommstr' = comments and strings removed;
    condition 'clean' = unmodified or 'obfuscated' = renamed), HITS (Forta-style rule hits),
    OPC[condition] (opcode strings, None when the main contract did not compile),
    FLAGS / TIMEOUT (CRPWarner) and CB[variant][seed][condition] (CodeBERT out-of-fold scores).
    """
    if os.path.exists(CACHE): return pickle.load(open(CACHE, 'rb'))
    keep = np.array(sorted(json.load(open(path('data', 'splits', 'keep_v2.json')))))
    meta = pd.read_excel(path('data', 'TM-RugPull_v1_metadata.xlsx'))          # one row per source file number
    y = (meta['class'].str.strip().str.lower() == 'scam').astype(int).values[keep - 1]
    fo = json.load(open(path('data', 'splits', 'fold_assignment.json'))); fold = np.array([fo[str(n)] for n in keep])
    start = pd.to_datetime(meta['project starting date'], errors='coerce').values[keep - 1]
    raw = {'clean': rz(path('data', 'sources', 'flatten_source_code_noheader.zip')),
           'obfuscated': rz(path('data', 'sources', 'obfuscated_contracts_noheader.zip'))}
    SRC, HITS = {}, {}
    for var in ('original', 'nocommstr'):
        T = (lambda s: s) if var == 'original' else (lambda s: strip_source(s, True))
        SRC[var] = {c: [T(raw[c][n]) for n in keep] for c in raw}
        HITS[var] = {c: np.array([[in_code_context(s, p) for p, _ in RULES] for s in SRC[var][c]]) for c in raw}
    z = zipfile.ZipFile(path('bytecode', 'training_runtime_bytecode.zip'))
    OPC = {c: {} for c in ('clean', 'obfuscated')}
    for name in z.namelist():
        m = re.match(r'(clean|obfuscated)/(\d+)\.hex$', name)
        if m: OPC[m.group(1)][int(m.group(2))] = opcodes(z.read(name).decode())
    OPC = {c: [OPC[c].get(n) for n in keep] for c in OPC}
    crp = {c: pd.read_csv(path('crpwarner', 'results', f'crpwarner_training_{f}.csv')).set_index('GroupID').loc[keep]
           for c, f in (('clean', 'original'), ('obfuscated', 'renamed'))}
    FLAGS = {c: crp[c][['HiddenMint', 'LeakingToken', 'LimitingSell']].fillna(0).values > 0 for c in crp}
    TIMEOUT = {c: crp[c]['Timeout'].fillna(False).astype(bool).values for c in crp}
    CB = {}
    for var, f in (('original', 'oof_original_5seeds.csv'), ('nocommstr', 'oof_stripped_5seeds.csv')):
        o = pd.read_csv(path('codebert', 'predictions', f)); o = o[o.split == 'test']
        CB[var] = {s: {c: o[(o.seed == s) & (o.condition == c)].set_index('number').p_mean.loc[keep].values for c in ('clean', 'obfuscated')}
                   for s in sorted(o.seed.unique())}
    D = dict(keep=keep, y=y, fold=fold, start=start, SRC=SRC, HITS=HITS, OPC=OPC, FLAGS=FLAGS, TIMEOUT=TIMEOUT, CB=CB)
    pickle.dump(D, open(CACHE, 'wb')); return D


def bytecode_oof(D, fold, name):
    """Out-of-fold bytecode scores for a fold assignment, with inner out-of-fold scores for tuning (cached)."""
    f = os.path.join(CACHE_DIR, f'bytecode_{name}.pkl')
    if os.path.exists(f): return pickle.load(open(f, 'rb'))
    r = oof(tfidf_byte, {c: D['OPC'][c] for c in ('clean', 'obfuscated')}, D['y'], fold, ('clean', 'obfuscated'))
    pickle.dump(r, open(f, 'wb')); return r


def grouped_folds():
    """Near-duplicate groups and the grouped five-fold split written by 01_grouped_split.py."""
    g = pd.read_csv(path('data', 'splits', 'grouped_split.csv'))
    return g.grouped_fold.values, g.near_duplicate_group.values


def tfidf_src():
    """Source model: identifier and number tokens, sublinear TF-IDF, class-balanced logistic regression (C = 4)."""
    return (TfidfVectorizer(token_pattern=r'[A-Za-z_][A-Za-z0-9_]*|\d+', sublinear_tf=True, min_df=2, max_features=50000, lowercase=False),
            LogisticRegression(C=4, class_weight='balanced', max_iter=3000))


def tfidf_byte():
    """Bytecode model: opcode 1- to 3-grams with the same TF-IDF and logistic-regression settings."""
    return (TfidfVectorizer(token_pattern=r'\S+', ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=50000, lowercase=False),
            LogisticRegression(C=4, class_weight='balanced', max_iter=3000))


def fit_predict(make, docs_train, y_train, docs_test_list, base=None):
    """docs may contain None (missing bytecode): excluded from training, given the base rate at test time."""
    tr = [i for i, d in enumerate(docs_train) if d is not None]
    vec, lr = make(); lr.fit(vec.fit_transform([docs_train[i] for i in tr]), y_train[tr])
    base = y_train.mean() if base is None else base; outs = []
    for docs in docs_test_list:
        p = np.full(len(docs), base); av = [j for j, d in enumerate(docs) if d is not None]
        if av: p[av] = lr.predict_proba(vec.transform([docs[j] for j in av]))[:, 1]
        outs.append(p)
    return outs


def oof(make, docs, y, fold, conds, inner=True):
    """Out-of-fold probabilities for each condition, and for every outer fold the inner out-of-fold
    probabilities of its training contracts (original condition), used for tuning."""
    n = len(y); P = {c: np.zeros(n) for c in conds}; INNER = {}
    for k in np.unique(fold):
        tr, te = np.where(fold != k)[0], np.where(fold == k)[0]
        outs = fit_predict(make, [docs['clean'][i] for i in tr], y[tr], [[docs[c][i] for i in te] for c in conds])
        for c, o in zip(conds, outs): P[c][te] = o
        if inner:
            q = np.zeros(n); f2 = np.random.RandomState(int(k)).permutation(len(tr)) % 5
            for j in range(5):
                a, b = tr[f2 != j], tr[f2 == j]
                q[b] = fit_predict(make, [docs['clean'][i] for i in a], y[a], [[docs['clean'][i] for i in b]])[0]
            INNER[k] = q
    return P, INNER


def tune(p1, p2, fl, yt):
    """Threshold of the source model and the cascade setting (lo, hi, alpha, beta, tau), both by balanced accuracy."""
    th = float(EV.THR_GRID[int(np.argmax([EV.bal_acc(yt, p1 >= t) for t in EV.THR_GRID]))])
    best, bv = None, -1
    for g in EV.GRID:
        v = EV.bal_acc(yt, EV.cascade(p1, p2, fl, *g)[1])
        if v > bv + 1e-12: bv, best = v, g
    return th, best


def prune_rules(H, yt):
    """Keep a rule group that fires on at least ten training contracts with a rug-pull share above the base rate plus five points."""
    base = yt.mean(); return [j for j in range(H.shape[1]) if H[:, j].sum() >= 10 and yt[H[:, j]].mean() > base + .05]


def prune_flags(F, yt, valid=None):
    """Same rule for the CRPWarner flags; valid restricts the counts to finished analyses."""
    m = np.ones(len(yt), bool) if valid is None else valid
    base = yt[m].mean()
    return [j for j in range(3) if F[m][:, j].sum() >= 10 and yt[m][F[m][:, j]].mean() > base + .05]


def evaluate(P1, W2b_out, W2b_inner, H, FLAGS, y, fold, conds=('clean', 'obfuscated'), lean=None, test_mask=None, P1_inner=None):
    """Nested evaluation of: W1 tuned, cascade with Forta, cascade with bytecode.
    P1: {cond: out-of-fold W1 probabilities}. W2b_out: {cond: OOF bytecode probabilities}; W2b_inner: {fold: inner OOF}.
    lean: optional function(flag_any, cond) -> W3 lean values (default 0.8 / 0.2).
    Returns {cond: {model: (score, pred)}}."""
    n = len(y); res = {c: {m: (np.zeros(n), np.zeros(n, bool)) for m in ('tuned', 'cascade_forta', 'cascade_bytecode')} for c in conds}
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        kf = prune_flags(FLAGS['clean'][tr], y[tr])
        FL = {c: FLAGS[c][:, kf].any(1) if kf else np.zeros(n, bool) for c in FLAGS}
        kr = prune_rules(H['clean'][tr], y[tr])
        P2 = {c: (H[c][:, kr] * WEIGHTS[kr]).sum(1) / WEIGHTS[kr].sum() if kr else np.zeros(n) for c in H}
        Q = P1['clean'] if P1_inner is None else P1_inner[k]
        th, cfg_f = tune(Q[tr], P2['clean'][tr], FL['clean'][tr], y[tr])
        _, cfg_b = tune(Q[tr], W2b_inner[k][tr], FL['clean'][tr], y[tr])
        for c in conds:
            res[c]['tuned'][0][te] = P1[c][te]; res[c]['tuned'][1][te] = P1[c][te] >= th
            s, p = EV.cascade(P1[c][te], P2[c][te], FL[c][te], *cfg_f); res[c]['cascade_forta'][0][te] = s; res[c]['cascade_forta'][1][te] = p
            s, p = EV.cascade(P1[c][te], W2b_out[c][te], FL[c][te], *cfg_b); res[c]['cascade_bytecode'][0][te] = s; res[c]['cascade_bytecode'][1][te] = p
    return res


def metrics(y, s, p, mask=None):
    """Accuracy, balanced accuracy, MCC and AUC on the contracts selected by mask."""
    m = np.ones(len(y), bool) if mask is None else mask
    return dict(acc=(p[m] == y[m]).mean(), bal_acc=EV.bal_acc(y[m], p[m]), MCC=matthews_corrcoef(y[m], p[m]), AUC=roc_auc_score(y[m], s[m]))


def mcnemar(y, a, b, mask=None):
    """Exact McNemar test: contracts only a gets right, contracts only b gets right, and the two-sided p-value."""
    m = np.ones(len(y), bool) if mask is None else mask
    n10 = int(((a == y) & (b != y) & m).sum()); n01 = int(((a != y) & (b == y) & m).sum())
    return n10, n01, binomtest(min(n10, n01), max(1, n10 + n01), .5).pvalue


def holm(p):
    """Holm-adjusted p-values."""
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); adj[j] = run
    return adj
