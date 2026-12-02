"""Motif labels per frame (evaluation only). 33 family representatives from the
chrombpnet motif library, log-odds PWM scan on both strands, p < 1e-4 under a
uniform background (exact score distribution by DP). A frame gets a family if a
hit's centre is within 4 bp of the frame centre; overlaps keep the lowest p-value.
"""
import numpy as np, torch, torch.nn.functional as Fn

L, W, S = 200, 20, 4
NF = (L - W) // S + 1
REPS = """FOSL2_HUMAN.H11MO.0.A ASCL1_HUMAN.H11MO.0.A PHOX2B_homeodomain_1 TYY1_HUMAN.H11MO.0.A
E2F4_HUMAN.H11MO.0.A SOX2_HUMAN.H11MO.0.A GATA2_HUMAN.H11MO.0.A IRF1_HUMAN.H11MO.0.A SP1_HUMAN.H11MO.0.A
CTCF_HUMAN.H11MO.0.A CEBPB_HUMAN.H11MO.0.A CREB1_HUMAN.H11MO.0.A TF65_HUMAN.H11MO.0.A GABPA_HUMAN.H11MO.0.A
NRF1_HUMAN.H11MO.0.A NFYA_HUMAN.H11MO.0.A TEAD1_HUMAN.H11MO.0.A RUNX1_HUMAN.H11MO.0.A FOXA2_HUMAN.H11MO.0.A
HNF1A_HUMAN.H11MO.0.C HNF4A_HUMAN.H11MO.0.A MEF2A_HUMAN.H11MO.0.A SRF_HUMAN.H11MO.0.A STAT1_HUMAN.H11MO.0.A
P53_HUMAN.H11MO.0.A REST_HUMAN.H11MO.0.A RFX2_HUMAN.H11MO.0.A NFIC_HUMAN.H11MO.0.A AP2A_HUMAN.H11MO.0.A
USF1_HUMAN.H11MO.0.A MAFK_HUMAN.H11MO.0.A ZEB1_HUMAN.H11MO.0.A EGR1_HUMAN.H11MO.0.A""".split()

pwms, name = {}, None
for line in open("data/motifs.meme.txt"):
    t = line.split()
    if line.startswith("MOTIF"):
        name = t[1]; pwms[name] = []
    elif name and len(t) == 4 and t[0][0].isdigit():
        pwms[name].append([float(v) for v in t])

X = torch.tensor(np.load("units_iter0.npz")["X"].astype(np.int64))
N = len(X)
oh = Fn.one_hot(X, 4).float().transpose(1, 2)          # N,4,L
best_p = np.ones((N, NF))
label = np.full((N, NF), -1, np.int16)
fc = np.arange(NF) * S + W / 2                          # frame centres
torch.set_num_threads(16)
for fam, nm in enumerate(REPS):
    P = np.array(pwms[nm])
    P = (P + 0.01) / (P + 0.01).sum(1, keepdims=True)
    M = np.log2(P / 0.25)                               # w,4
    w = len(M)
    # exact null distribution of the integerised score
    Mi = np.round(M * 50).astype(int)
    lo = Mi.min(1).sum()
    dist = np.ones(1)
    for r in Mi:
        new = np.zeros(len(dist) + r.max() - r.min())
        for v in r:
            new[v - r.min():v - r.min() + len(dist)] += dist / 4
        dist = new
    sf = dist[::-1].cumsum()[::-1]                      # P(score >= lo + i)
    k_f = torch.tensor(M.T[None], dtype=torch.float32)                # 1,4,w
    k_r = torch.tensor(M[::-1, ::-1].T.copy()[None], dtype=torch.float32)
    sc = torch.maximum(Fn.conv1d(oh, k_f), Fn.conv1d(oh, k_r))[:, 0].numpy()   # N, L-w+1
    idx = np.clip(np.round(sc * 50).astype(int) - lo, 0, len(sf) - 1)
    p = sf[idx]
    si, pi = np.nonzero(p < 1e-4)
    mc = pi + w / 2
    n_hit = len(si)
    for f in range(NF):
        near = np.abs(mc - fc[f]) <= 4
        s_, p_ = si[near], p[si[near], pi[near]]
        o = np.argsort(-p_)                             # lowest p written last
        s_, p_ = s_[o], p_[o]
        better = p_ < best_p[s_, f]
        best_p[s_[better], f] = p_[better]
        label[s_[better], f] = fam
    print(f"{nm:28s} w={w:2d} hits={n_hit:6d} frames={int((label == fam).sum())}", flush=True)

print("labelled frames", (label >= 0).mean())
np.savez_compressed("labels.npz", label=label, names=np.array(REPS))
