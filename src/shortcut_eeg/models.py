"""Model definitions: EEGNet, EEG Conformer and GCTNet in plain PyTorch.

EEGNet and EEG Conformer have the same layers and parameter counts as their implementations in Braindecode 2.1.0;
GCTNet follows Wang et al. (2024). `HP` holds the optimiser settings of the original papers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as Fnn


class EEGNet(nn.Module):
    # Lawhern et al. 2018 (EEGNet-8,2): F1 8, D 2, F2 16, kernel 64, dropout 0.25, max-norm 1 on the spatial filters
    def __init__(self, C, T, n_out=2, F1=8, D=2, F2=16, K=64, p=0.25):
        super().__init__()
        bn = lambda n: nn.BatchNorm2d(n, momentum=0.01, eps=1e-3)
        self.temporal = nn.Conv2d(1, F1, (1, K), padding=(0, K // 2), bias=False); self.bn1 = bn(F1)
        self.spatial = nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False); self.bn2 = bn(F1 * D)
        self.pool1, self.drop1 = nn.AvgPool2d((1, 4)), nn.Dropout(p)
        self.depth = nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.point = nn.Conv2d(F1 * D, F2, 1, bias=False); self.bn3 = bn(F2)
        self.pool2, self.drop2 = nn.AvgPool2d((1, 8)), nn.Dropout(p)
        with torch.no_grad(): t = self._feat(torch.zeros(1, 1, C, T)).shape[-1]
        self.cls = nn.Conv2d(F2, n_out, (1, t))
    def _feat(self, x):
        x = self.bn1(self.temporal(x))
        w = torch.renorm(self.spatial.weight, 2, 0, 1.0)                      # max-norm 1 per spatial filter
        x = self.drop1(self.pool1(Fnn.elu(self.bn2(Fnn.conv2d(x, w, groups=self.spatial.groups)))))
        return self.drop2(self.pool2(Fnn.elu(self.bn3(self.point(self.depth(x))))))
    def forward(self, x):                                                       # x (B, C, T)
        return self.cls(self._feat(x[:, None])).flatten(1)

class _Block(nn.Module):
    def __init__(self, e, h, p):
        super().__init__()
        self.n1, self.att, self.d1 = nn.LayerNorm(e), nn.MultiheadAttention(e, h, dropout=p, batch_first=True), nn.Dropout(p)
        self.n2, self.ff = nn.LayerNorm(e), nn.Sequential(nn.Linear(e, 4 * e), nn.GELU(), nn.Dropout(p), nn.Linear(4 * e, e))
        self.d2 = nn.Dropout(p)
    def forward(self, x):
        y = self.n1(x); x = x + self.d1(self.att(y, y, y, need_weights=False)[0])
        return x + self.d2(self.ff(self.n2(x)))

class EEGConformer(nn.Module):
    # Song et al. 2023: 40 temporal filters (25), spatial conv, avg-pool 75 / stride 15, 6 transformer layers, 10 heads, dropout 0.5
    def __init__(self, C, T, n_out=2, k=40, p=0.5):
        super().__init__()
        self.shallow = nn.Sequential(nn.Conv2d(1, k, (1, 25)), nn.Conv2d(k, k, (C, 1)), nn.BatchNorm2d(k), nn.ELU(),
                                     nn.AvgPool2d((1, 75), (1, 15)), nn.Dropout(p))
        self.proj = nn.Conv2d(k, k, 1)
        self.blocks = nn.Sequential(*[_Block(k, 10, p) for _ in range(6)])
        with torch.no_grad(): n = self.proj(self.shallow(torch.zeros(1, 1, C, T))).shape[-1]
        self.fc = nn.Sequential(nn.Linear(n * k, 256), nn.ELU(), nn.Dropout(0.5), nn.Linear(256, 32), nn.ELU(), nn.Dropout(0.3))
        self.out = nn.Linear(32, n_out)
    def forward(self, x):
        z = self.proj(self.shallow(x[:, None])).flatten(2).transpose(1, 2)    # (B, tokens, 40)
        return self.out(self.fc(self.blocks(z).flatten(1)))

class _GraphConv(nn.Module):
    # GraphSAGE-style update with max aggregation over neighbours: h_i' = W1 h_i + W2 max_{j in N(i)} h_j
    def __init__(self, fin, fout):
        super().__init__(); self.self_lin, self.nb_lin = nn.Linear(fin, fout), nn.Linear(fin, fout, bias=False)
    def forward(self, h, A):                                   # h (B, N, F), A (B, N, N) binary
        nb = h[:, None, :, :].expand(-1, h.shape[1], -1, -1).masked_fill(~A[..., None].bool(), torch.finfo(h.dtype).min).amax(2)
        nb = torch.where(A.sum(-1, keepdim=True) > 0, nb, torch.zeros_like(nb))
        return self.self_lin(h) + self.nb_lin(nb)

def plv_adjacency(x, thr=0.5):
    # x (B, C, T): phase-locking value from the analytic signal (FFT Hilbert), thresholded at 0.5; always in float32
    with torch.autocast(x.device.type, enabled=False):
        return _plv(x.float(), thr)

def _plv(x, thr):
    T = x.shape[-1]; Xf = torch.fft.fft(x.float(), dim=-1); hstep = torch.zeros(T, device=x.device)
    hstep[0] = 1; hstep[1:(T + 1) // 2] = 2
    if T % 2 == 0: hstep[T // 2] = 1
    ph = torch.fft.ifft(Xf * hstep, dim=-1); u = ph / (ph.abs() + 1e-8)
    plv = (u @ u.conj().transpose(1, 2)).abs() / T
    A = (plv >= thr).float(); A = A * (1 - torch.eye(x.shape[1], device=x.device))
    return A

class GCTNet(nn.Module):
    # Wang et al. 2024 (J Neural Eng 21 036042). ResGCN (3 GraphConv layers, 16 filters, max aggregation, res+ order) on raw node signals
    # with a PLV graph, plus a conv-transformer branch (56 kernels (1,15), spatial (C,1), avg-pool (1,10), Cls token, 3 encoder layers,
    # FFN 128, dropout 0.2). Readout [mean, max over nodes; Cls] -> FC 32 -> 2; projector 64 -> 128 for the supervised contrastive loss.
    # Not stated in the paper (our choices): 4 heads, token dimension 56 (kernels), learnable positional embedding.
    def __init__(self, C, T, n_out=2, F1=16, K=56, p=0.2):
        super().__init__()
        self.g1, self.g2, self.g3 = _GraphConv(T, F1), _GraphConv(F1, F1), _GraphConv(F1, F1)
        self.n2, self.n3 = nn.LayerNorm(F1), nn.LayerNorm(F1)
        self.conv = nn.Sequential(nn.Conv2d(1, K, (1, 15)), nn.Conv2d(K, K, (C, 1)), nn.BatchNorm2d(K), nn.ELU(), nn.AvgPool2d((1, 10), (1, 10)), nn.Dropout(p))
        with torch.no_grad(): n_tok = self.conv(torch.zeros(1, 1, C, T)).shape[-1]
        self.cls_tok = nn.Parameter(torch.zeros(1, 1, K)); self.pos = nn.Parameter(torch.zeros(1, n_tok + 1, K))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(K, 4, 128, p, batch_first=True), 3)
        self.cls = nn.Sequential(nn.Linear(2 * F1 + K, 32), nn.ELU(), nn.Linear(32, n_out))
        self.proj = nn.Sequential(nn.Linear(2 * F1 + K, 64), nn.BatchNorm1d(64), nn.ELU(), nn.Linear(64, 128), nn.BatchNorm1d(128))
    def forward(self, x):                                      # x (B, C, T) at 100 Hz
        A = plv_adjacency(x)
        h = self.g1(x, A)
        h = h + self.g2(Fnn.elu(self.n2(h)), A); h = h + self.g3(Fnn.elu(self.n3(h)), A)
        hg = torch.cat([h.mean(1), h.amax(1)], 1)
        z = self.conv(x[:, None]).squeeze(2).transpose(1, 2)    # (B, tokens, K)
        z = torch.cat([self.cls_tok.expand(len(z), -1, -1), z], 1) + self.pos
        f = torch.cat([hg, self.enc(z)[:, 0]], 1)
        return (self.cls(f), self.proj(f)) if self.training else self.cls(f)

def supcon(z, y, tau=0.07):
    with torch.autocast(z.device.type, enabled=False):   # float32: the mask value does not fit in float16
        return _supcon(z.float(), y, tau)

def _supcon(z, y, tau):
    z = Fnn.normalize(z, dim=1); sim = z @ z.T / tau; n = len(y)
    eye = torch.eye(n, device=z.device, dtype=torch.bool); pos = (y[:, None] == y[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim.masked_fill(eye, -1e9), 1, keepdim=True)
    cnt = pos.sum(1); ok = cnt > 0
    return -((logp * pos).sum(1)[ok] / cnt[ok]).mean() if ok.any() else sim.sum() * 0

HP = {'SVM': {},
      'GCTNet': {'cls': GCTNet, 'lr': 1e-2, 'betas': (0.9, 0.999), 'batch': 128, 'supcon': 0.2, 'resample': (2, 5)},
      'EEGNet': {'cls': EEGNet, 'lr': 1e-3, 'betas': (0.9, 0.999), 'batch': 64},
      'EEGConformer': {'cls': EEGConformer, 'lr': 2e-4, 'betas': (0.5, 0.999), 'batch': 72}}
