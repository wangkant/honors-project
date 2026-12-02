"""Unit-target network on the same units, split and validation masks as bg_model.py,
so its masked-frame accuracy and cross-entropy are comparable with the composition model.

Conv(5->128, k9) -> Conv(128->128, k9) -> Conv(k20, stride 4) -> position embedding ->
4 Transformer layers (d=128, 4 heads, pre-norm) -> linear head over K=100 units.
Input: one-hot bases plus a mask channel. AdamW, lr 1e-3, weight decay 0.01, OneCycle, batch 256.

  python train_main.py <seed> <epochs>
"""
import sys, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

L, W, S, K, SPAN, NSPAN = 200, 20, 4, 100, 32, 3
NF = (L - W) // S + 1
starts = np.arange(NF) * S
seed = int(sys.argv[1])
torch.manual_seed(seed)
torch.set_num_threads(30)

d = np.load("units_iter0.npz")
X, U = d["X"].astype(np.int64), d["U"]
N = len(X)
tr_idx, va_idx = np.nonzero(d["split"] == 0)[0], np.nonzero(d["split"] == 1)[0]
ntr = len(tr_idx)

def masks(n, r):
    a = r.integers(0, L - SPAN + 1, (n, NSPAN))
    m = np.zeros((n, L), bool)
    for s in range(NSPAN):
        m[np.arange(n)[:, None], a[:, s:s + 1] + np.arange(SPAN)] = True
    return m

def batch(idx, m):
    x = torch.tensor(X[idx])
    mm = torch.tensor(m)
    inp = Fn.one_hot(x, 4).float() * (~mm)[..., None]
    inp = torch.cat([inp, mm[..., None].float()], -1).transpose(1, 2)
    full = torch.tensor(np.stack([m[:, s:s + W].all(1) for s in starts], 1))
    return inp, full, torch.tensor(U[idx])

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(5, 128, 9, padding=4), nn.GELU(),
                                  nn.Conv1d(128, 128, 9, padding=4), nn.GELU(),
                                  nn.Conv1d(128, 128, W, stride=S))
        self.pos = nn.Parameter(torch.zeros(1, NF, 128))
        layer = nn.TransformerEncoderLayer(128, 4, 512, 0.1, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, 4)
        self.norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, K)
    def forward(self, x):
        h = self.conv(x).transpose(1, 2) + self.pos
        return self.head(self.norm(self.tf(h)))

net = Net()
EPOCHS, BS = int(sys.argv[2]), 256
steps = EPOCHS * ((ntr + BS - 1) // BS)
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
r = np.random.default_rng(seed + 1)
t0 = time.time()
for ep in range(EPOCHS):
    net.train()
    p = r.permutation(tr_idx)
    for i in range(0, ntr, BS):
        idx = p[i:i + BS]
        inp, full, y = batch(idx, masks(len(idx), r))
        loss = Fn.cross_entropy(net(inp)[full], y[full])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    print(f"epoch {ep} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)

# val: same mask draw as bg_model.py build(va_idx, 999)
net.eval()
vm = masks(len(va_idx), np.random.default_rng(999))
los, ys = [], []
with torch.no_grad():
    for i in range(0, len(va_idx), 1024):
        inp, full, y = batch(va_idx[i:i + 1024], vm[i:i + 1024])
        los.append(net(inp)[full]); ys.append(y[full])
lo, y = torch.cat(los), torch.cat(ys)
res = dict(seed=seed, epochs=EPOCHS, n_val_frames=len(y),
           acc=(lo.argmax(1) == y).float().mean().item(),
           top5=(lo.topk(5, 1).indices == y[:, None]).any(1).float().mean().item(),
           ce=Fn.cross_entropy(lo, y).item())
print(json.dumps(res))
json.dump(res, open(f"main_seed{seed}_ep{EPOCHS}.json", "w"))
torch.save(net.state_dict(), f"main_seed{seed}_ep{EPOCHS}.pt")
