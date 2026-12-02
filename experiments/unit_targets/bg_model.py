"""Composition-only background model g: how well can masked-frame units be
predicted from mono/dinucleotide composition of the visible bases alone?

Rebuilds the HANDOFF setup: 200bp seqs, 20bp frames stride 4 (46/seq),
canonical 5-mer counts -> L2 -> MiniBatchKMeans K=100 (600k subsample, n_init=3),
3 random 32bp masks per seq, loss only on fully masked frames, 90/10 split (np seed 0).
"""
import sys, json, itertools
import numpy as np, pandas as pd, torch
from sklearn.cluster import MiniBatchKMeans

L, W, S, K, SPAN, NSPAN, FLANK = 200, 20, 4, 100, 32, 3, 50
NF = (L - W) // S + 1
starts = np.arange(NF) * S

df = pd.read_csv(sys.argv[1], sep="\t")
df = df[df.sequence.str.len().eq(L) & df.sequence.str.fullmatch("[ACGT]+")]
X = np.frombuffer("".join(df.sequence).encode(), np.uint8).reshape(-1, L)
X = np.searchsorted(np.frombuffer(b"ACGT", np.uint8), X).astype(np.int64)
N = len(X)
print("sequences", N)

# --- iter0 units: canonical 5-mer counts per frame
k = 5
kid = np.zeros((N, L - k + 1), np.int64)
for j in range(k):
    kid = kid * 4 + X[:, j:L - k + 1 + j]
rc = np.array([int("".join(str(3 - int(c)) for c in np.base_repr(i, 4).zfill(k)[::-1]), 4) for i in range(4 ** k)])
canon_of = np.minimum(np.arange(4 ** k), rc)
_, canon = np.unique(canon_of, return_inverse=True)
nc = canon.max() + 1
ck = canon[kid]
F = np.zeros((N * NF, nc), np.float32)
rows = (np.arange(N)[:, None] * NF + np.arange(NF)[None]).ravel()
for off in range(W - k + 1):
    np.add.at(F, (rows, ck[:, starts + off].ravel()), 1)
F /= np.linalg.norm(F, axis=1, keepdims=True)
rng = np.random.default_rng(0)
sub = rng.choice(len(F), 600_000, replace=False)
km = MiniBatchKMeans(K, n_init=3, random_state=0, batch_size=4096).fit(F[sub])
U = km.predict(F).reshape(N, NF).astype(np.int64)
del F
np.savez_compressed("units_iter0.npz", U=U, X=X.astype(np.uint8), activity=df.activity.to_numpy())

# --- split and masks
perm = np.random.default_rng(0).permutation(N)
ntr = int(0.9 * N)
tr_idx, va_idx = perm[:ntr], perm[ntr:]

def masks(n, seed):
    r = np.random.default_rng(seed)
    a = r.integers(0, L - SPAN + 1, (n, NSPAN))
    m = np.zeros((n, L), bool)
    for s in range(NSPAN):
        m[np.arange(n)[:, None], a[:, s:s + 1] + np.arange(SPAN)] = True
    return m

def onehot_counts(x, vis):
    """mono (4) and dinucleotide (16) frequencies over visible bases."""
    mono = np.stack([((x == b) & vis).sum(-1) for b in range(4)], -1).astype(np.float32)
    dv = vis[..., 1:] & vis[..., :-1]
    dn = x[..., :-1] * 4 + x[..., 1:]
    di = np.stack([((dn == d) & dv).sum(-1) for d in range(16)], -1).astype(np.float32)
    return mono / np.maximum(mono.sum(-1, keepdims=True), 1), di / np.maximum(di.sum(-1, keepdims=True), 1)

def build(idx, seed):
    x, m = X[idx], masks(len(idx), seed)
    vis = ~m
    gm, gd = onehot_counts(x, vis)
    full = np.stack([m[:, s:s + W].all(1) for s in starts], 1)
    si, fi = np.nonzero(full)
    lo = np.clip(starts[fi] - FLANK, 0, L)
    hi = np.clip(starts[fi] + W + FLANK, 0, L)
    pos = np.arange(L)[None]
    win = (pos >= lo[:, None]) & (pos < hi[:, None])
    lm, ld = onehot_counts(x[si], vis[si] & win)
    om, od = onehot_counts(x[si], (pos >= starts[fi][:, None]) & (pos < starts[fi][:, None] + W))
    comp = np.concatenate([gm[si], gd[si], lm, ld], 1)
    oracle = np.concatenate([om, od], 1)
    return comp, oracle, U[idx][si, fi]

# 3 independent mask draws on train for more data, 1 fixed draw on val
parts = [build(tr_idx, 100 + d) for d in range(3)]
Ctr, Otr, ytr = (np.concatenate(p) for p in zip(*parts))
Cva, Ova, yva = build(va_idx, 999)
print("masked frames train/val", len(ytr), len(yva))

prior = np.bincount(ytr, minlength=K) / len(ytr)
maj = (yva == prior.argmax()).mean()
H_prior = -np.mean(np.log(prior[yva]))

torch.manual_seed(0)
torch.set_num_threads(16)

def fit(Xtr, Xva, hidden, epochs=30):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    a = torch.tensor((Xtr - mu) / sd); b = torch.tensor((Xva - mu) / sd)
    ya, yb = torch.tensor(ytr), torch.tensor(yva)
    d = a.shape[1]
    net = torch.nn.Linear(d, K) if not hidden else torch.nn.Sequential(
        torch.nn.Linear(d, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, K))
    with torch.no_grad():
        last = net if not hidden else net[-1]
        last.bias.copy_(torch.log(torch.tensor(prior, dtype=torch.float32) + 1e-8))
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * ((len(a) + 4095) // 4096))
    for ep in range(epochs):
        p = torch.randperm(len(a))
        for i in range(0, len(a), 4096):
            j = p[i:i + 4096]
            loss = torch.nn.functional.cross_entropy(net(a[j]), ya[j])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        lo = net(b)
        ce = torch.nn.functional.cross_entropy(lo, yb).item()
        acc = (lo.argmax(1) == yb).float().mean().item()
        top5 = (lo.topk(5, 1).indices == yb[:, None]).any(1).float().mean().item()
    return dict(acc=acc, top5=top5, ce=ce, ce_reduction=(H_prior - ce) / H_prior)

res = dict(n_seq=N, n_train_frames=len(ytr), n_val_frames=len(yva), majority_acc=maj, prior_ce=H_prior)
res["g_linear"] = fit(Ctr, Cva, 0)
res["g_mlp"] = fit(Ctr, Cva, 256)
res["g_global_only_mlp"] = fit(Ctr[:, :20], Cva[:, :20], 256)
res["oracle_own_frame_comp_mlp"] = fit(Otr, Ova, 256)
print(json.dumps(res, indent=1))
json.dump(res, open(sys.argv[2], "w"), indent=1)
