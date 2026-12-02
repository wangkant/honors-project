"""Shared metrics. Units are (N, NF) int arrays."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

L, W, S = 200, 20, 4
NF = (L - W) // S + 1
_d = np.load("units_iter0.npz")
X, SIGNAL, CHROM = _d["X"].astype(np.int64), np.log1p(_d["signal"]), _d["chrom"]
_l = np.load("labels.npz")
LABEL, NAMES = _l["label"].astype(np.int64), _l["names"]
N = len(X)
_isgc = (X == 1) | (X == 2)
_cs = np.concatenate([np.zeros((N, 1), np.int64), _isgc.cumsum(1)], 1)
GC = (_cs[:, np.arange(NF) * S + W] - _cs[:, np.arange(NF) * S])          # GC count per frame, 0..20
# families whose hit count is within 3x the chance expectation at p < 1e-4
_hits = np.bincount(LABEL[LABEL >= 0], minlength=len(NAMES))
LOWCOMP = [i for i, n in enumerate(NAMES) if n.split("_")[0] in ("IRF1", "SP1", "EGR1", "SOX2", "MEF2A", "E2F4")]


def _mi(a, b):
    c = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(c, (a, b), 1)
    p = c / c.sum()
    pa, pb = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / (pa @ pb)[nz])).sum()
    ha = -(pa[pa > 0] * np.log(pa[pa > 0])).sum()
    hb = -(pb[pb > 0] * np.log(pb[pb > 0])).sum()
    return mi, ha, hb


def unit_metrics(U):
    """PNMI on motif-labelled frames (all 33 families; and without the low-complexity-prone ones),
    share of frame-GC variance between units, share of unit entropy explained by GC count."""
    u, lab, gc = U.ravel(), LABEL.ravel(), GC.ravel()
    m = lab >= 0
    mi, hl, _ = _mi(lab[m], u[m])
    mc = m & ~np.isin(lab, LOWCOMP)
    _, inv = np.unique(lab[mc], return_inverse=True)
    mi_c, hl_c, _ = _mi(inv, u[mc])
    mean_u = np.bincount(u, gc) / np.maximum(np.bincount(u), 1)
    eta2 = ((mean_u[u] - gc.mean()) ** 2).mean() / gc.var()
    mi_g, hu, _ = _mi(u, gc)
    return dict(pnmi=mi / hl, pnmi_clean=mi_c / hl_c, gc_eta2=eta2, unit_entropy_from_gc=mi_g / hu)


def probe(F):
    """5-fold ridge on per-sequence features, folds grouped by chromosome -> Spearman with log peak signal."""
    y = SIGNAL
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(F, groups=CHROM):
        mu, sd = F[tr].mean(0), F[tr].std(0) + 1e-6
        r = RidgeCV(np.logspace(-1, 4, 11)).fit((F[tr] - mu) / sd, y[tr])
        pred[te] = r.predict((F[te] - mu) / sd)
    return spearmanr(pred, y).statistic


def bag(U, K):
    B = np.zeros((len(U), K), np.float32)
    np.add.at(B, (np.arange(len(U))[:, None], U), 1)
    return B
