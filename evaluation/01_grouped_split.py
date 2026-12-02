"""Near-duplicate groups and the grouped five-fold split (Section 3.4 and Section 5 of the paper).

Two contracts are near-duplicates when their code, after comments and string literals are removed,
has a Jaccard similarity of at least 0.8 over five-token shingles. Connected components of this
relation form the groups. StratifiedGroupKFold then assigns every group to a single fold, so no
contract has a near-duplicate in another fold.

Output: data/splits/grouped_split.csv (file number, standard fold, near-duplicate group, grouped fold)
and a short summary on standard output.
"""
import hashlib
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
from common import *

TH = 0.8          # Jaccard threshold for a near-duplicate
SHINGLE = 5       # tokens per shingle
TOK = re.compile(r'[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]')

D = load(); y, f = D['y'], D['fold']; n = len(y)

# Shingle sets of the code without comments and strings.
code = [re.sub(r'\s+', ' ', s) for s in D['SRC']['nocommstr']['clean']]
rows, cols = [], []
for i, s in enumerate(code):
    t = TOK.findall(s)
    sh = {' '.join(t[j:j + SHINGLE]) for j in range(max(1, len(t) - SHINGLE + 1))}
    rows += [i] * len(sh); cols += list(sh)
vocab, cols = np.unique(cols, return_inverse=True)
X = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n, len(vocab)))
X.data[:] = 1
size = np.asarray(X.sum(1)).ravel()
inter = (X @ X.T).toarray()
J = inter / (size[:, None] + size[None, :] - inter)
np.fill_diagonal(J, 0)

ngroups, group = connected_components(sp.csr_matrix(J >= TH), directed=False)
gsize = np.bincount(group)
mixed = sum(1 for g in range(ngroups) if gsize[g] > 1 and len(set(y[group == g])) > 1)
cross_std = np.array([((J[i] >= TH) & (f != f[i])).any() for i in range(n)])
print(f'{ngroups} groups; {int((gsize > 1).sum())} groups with more than one contract cover {int(gsize[gsize > 1].sum())} contracts; '
      f'largest group {gsize.max()}; groups with both labels {mixed}')
print(f'contracts with a near-duplicate in another fold under the standard split: {cross_std.mean():.1%}')

# Grouped split: every group in one fold, class balance kept per fold.
gfold = np.zeros(n, int)
for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(np.zeros(n), y, group)):
    gfold[te] = k
cross_grp = np.array([((J[i] >= TH) & (gfold != gfold[i])).any() for i in range(n)])
print('grouped fold sizes', np.bincount(gfold), 'rug-pull share', [round(y[gfold == k].mean(), 3) for k in range(5)])
print(f'contracts with a near-duplicate in another fold under the grouped split: {cross_grp.mean():.1%}')

# Exact copies after removing comments and whitespace (reported in Section 3.4).
def norm(s):
    return re.sub(r'\s+', '', re.sub(r'//[^\n]*|/\*.*?\*/', '', s, flags=re.S))
h = pd.Series([hashlib.md5(norm(s).encode()).hexdigest() for s in D['SRC']['original']['clean']])
vc = h.value_counts(); dup = vc[vc > 1].index
print(f'identical code: {len(dup)} groups covering {int(h.isin(dup).sum())} contracts; '
      f'{sum(len(set(f[h == d])) > 1 for d in dup)} span more than one standard fold; '
      f'{sum(len(set(y[h == d])) > 1 for d in dup)} groups carry both labels '
      f'({sum(int((h == d).sum()) for d in dup if len(set(y[h == d])) > 1)} contracts)')

pd.DataFrame(dict(number=D['keep'], label=np.where(y == 1, 'rug pull', 'legitimate'), standard_fold=f,
                  near_duplicate_group=group, grouped_fold=gfold)).to_csv(path('data', 'splits', 'grouped_split.csv'), index=False)
print('written: data/splits/grouped_split.csv')
