import math
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from ..config import THIRD_PARTY

EPS = 1e-6


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_numba(seed):
    from numba import njit

    @njit
    def set_seed(value):
        np.random.seed(value)

    set_seed(seed)


def add_path(sub):
    p = os.path.join(THIRD_PARTY, sub)
    if p not in sys.path:
        sys.path.insert(0, p)


def channels_basic(P, T):
    B, L, _ = P.shape
    d = torch.cat([torch.zeros_like(P[:, :1]), P[:, 1:] - P[:, :-1]], dim=1)
    dt = (T.clamp_min(EPS) / (L - 1))[:, None]
    step = torch.sqrt((d ** 2).sum(-1) + 1e-12)
    speed = step / dt
    a = d[:, 1:-1]
    b = d[:, 2:]
    cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    dot = (a * b).sum(-1)
    turn = torch.atan2(cross, dot + 1e-9)
    turn = torch.cat([torch.zeros_like(turn[:, :2]), turn], dim=1)
    return torch.cat([P, d, speed[..., None], turn[..., None]], dim=-1)


def channels_trajformer(P, T, k=9):
    B, L, _ = P.shape
    d = torch.cat([torch.zeros_like(P[:, :1]), P[:, 1:] - P[:, :-1]], dim=1)
    dt = (T.clamp_min(EPS) / (L - 1))[:, None].expand(B, L)
    dd = torch.sqrt((d ** 2).sum(-1) + 1e-12)
    speed = dd / dt
    accel = torch.cat([torch.zeros_like(speed[:, :1]), speed[:, 1:] - speed[:, :-1]], dim=1)
    x = torch.stack([P[..., 0], P[..., 1], dt, dd, speed, accel], dim=-1)
    h = k // 2
    pad = F.pad(P.permute(0, 2, 1), (h, h), mode="replicate").permute(0, 2, 1)
    nb = torch.stack([pad[:, j:j + L] for j in range(k)], dim=2)
    ddis = torch.sqrt(((nb - P[:, :, None]) ** 2).sum(-1) + 1e-12)
    offs = torch.arange(k, device=P.device, dtype=P.dtype) - h
    idx = torch.arange(L, device=P.device)[:, None] + offs.long()[None, :]
    valid = ((idx >= 0) & (idx < L)).to(P.dtype)[None]
    tdis = offs[None, None, :] * dt[:, :1, None]
    dis = torch.stack([tdis.expand(B, L, k) * valid, ddis * valid], dim=-1)
    return x, dis


class GRUNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.rnn = nn.GRU(6, d, num_layers=2, batch_first=True, dropout=0.1, bidirectional=True)
        self.out = nn.Linear(4 * d, 2)

    def forward(self, x, dis=None):
        h, _ = self.rnn(x)
        return self.out(torch.cat([h.mean(1), h.max(1).values], dim=-1))


def conv_block(cin, cout):
    return nn.ModuleDict({
        "c1": nn.Conv1d(cin, cout, 7, padding=3), "b1": nn.BatchNorm1d(cout),
        "c2": nn.Conv1d(cout, cout, 5, padding=2), "b2": nn.BatchNorm1d(cout),
        "c3": nn.Conv1d(cout, cout, 3, padding=1), "b3": nn.BatchNorm1d(cout),
        "sc": nn.Conv1d(cin, cout, 1), "bs": nn.BatchNorm1d(cout),
    })


class CNN1DNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.blocks = nn.ModuleList([conv_block(6, d), conv_block(d, 2 * d), conv_block(2 * d, 2 * d)])
        self.out = nn.Linear(2 * d, 2)

    def forward(self, x, dis=None):
        h = x.permute(0, 2, 1)
        for bl in self.blocks:
            z = F.relu(bl["b1"](bl["c1"](h)))
            z = F.relu(bl["b2"](bl["c2"](z)))
            z = bl["b3"](bl["c3"](z))
            h = F.relu(z + bl["bs"](bl["sc"](h)))
        return self.out(h.mean(-1))


class AttnBlock(nn.Module):
    def __init__(self, d, heads, drop=0.1):
        super().__init__()
        self.h = heads
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(self.n1(x)).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = ((q @ k.transpose(-2, -1)) / math.sqrt(D // self.h)).softmax(-1)
        z = (self.drop(attn) @ v).transpose(1, 2).reshape(B, N, D)
        x = x + self.drop(self.proj(z))
        return x + self.drop(self.ff(self.n2(x)))


class TransformerNet(nn.Module):
    def __init__(self, d, L, layers=3, heads=4):
        super().__init__()
        self.emb = nn.Conv1d(6, d, 5, padding=2)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, L + 1, d) * 0.02)
        self.blocks = nn.ModuleList([AttnBlock(d, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 2)

    def forward(self, x, dis=None):
        e = self.emb(x.permute(0, 2, 1)).permute(0, 2, 1)
        h = torch.cat([self.cls.expand(len(x), -1, -1), e], dim=1) + self.pos
        for bl in self.blocks:
            h = bl(h)
        return self.out(self.norm(h[:, 0]))


class TrajFormerNet(nn.Module):
    def __init__(self, d, L):
        super().__init__()
        add_path("XAI4Traj")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from traj_xai.src.models.trajformer.trajformer import TrajFormer
        self.net = TrajFormer(name="trajformer", c_in=6, c_out=2, trans_layers=3, n_heads=4, token_dim=d,
                              kv_pool=1, mlp_dim=4 * d, max_points=L, cpe_layers=1, device=str(device()))

    def forward(self, x, dis):
        if x.shape[0] == 1:
            return self.net(x.repeat(2, 1, 1), None, dis.repeat(2, 1, 1, 1))[:1]
        return self.net(x, None, dis)


def make_net(kind, d, L):
    if kind == "gru":
        return GRUNet(d)
    if kind == "cnn1d":
        return CNN1DNet(d)
    if kind == "transformer":
        return TransformerNet(d, L)
    if kind == "trajformer":
        return TrajFormerNet(d, L)
    raise ValueError(kind)


class TorchBlackBox(nn.Module):
    def __init__(self, kind, L, d):
        super().__init__()
        self.kind = kind
        self.tf = kind == "trajformer"
        self.net = make_net(kind, d, L)
        self.register_buffer("mu", torch.zeros(6))
        self.register_buffer("sd", torch.ones(6))
        self.register_buffer("dmu", torch.zeros(2))
        self.register_buffer("dsd", torch.ones(2))
        self.register_buffer("temp", torch.ones(()))

    def inputs(self, P, T):
        if self.tf:
            x, dis = channels_trajformer(P, T)
            return (x - self.mu) / self.sd, (dis - self.dmu) / self.dsd
        return (channels_basic(P, T) - self.mu) / self.sd, None

    def fit_standardizer(self, P, T):
        with torch.no_grad():
            if self.tf:
                x, dis = channels_trajformer(P, T)
                self.dmu.copy_(dis.reshape(-1, 2).mean(0))
                self.dsd.copy_(dis.reshape(-1, 2).std(0).clamp_min(1e-6))
            else:
                x = channels_basic(P, T)
            self.mu.copy_(x.reshape(-1, 6).mean(0))
            self.sd.copy_(x.reshape(-1, 6).std(0).clamp_min(1e-6))

    def raw_logits(self, P, T):
        x, dis = self.inputs(P, T)
        return self.net(x, dis)

    def s_torch(self, P, T):
        z = self.raw_logits(P, T)
        return (z[:, 1] - z[:, 0]) / self.temp


def fit_temperature(s_raw, y):
    y = y.astype(float)

    def nll(logt):
        z = s_raw / math.exp(logt)
        return float(np.mean(np.logaddexp(0, z) - y * z))

    r = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    return float(math.exp(r.x))


def batched_logits(m, P, T, bs=1024):
    parts = [m.raw_logits(P[i:i + bs], T[i:i + bs]) for i in range(0, len(P), bs)]
    return torch.cat(parts)


def to_tensor(x, dev=None):
    t = torch.tensor(np.asarray(x), dtype=torch.float32)
    if dev is not None:
        t = t.to(dev)
    return t


class BlackBox:
    def __init__(self, kind, cfg, seed):
        self.kind = kind
        self.cfg = cfg
        self.seed = seed
        self.torch_model = None
        self.info = {}

    @property
    def differentiable(self):
        return self.torch_model is not None

    def fit(self, P_tr, T_tr, y_tr, P_val, T_val, y_val):
        if self.kind == "minirocket":
            self.fit_minirocket(P_tr, T_tr, y_tr, P_val, T_val, y_val)
        else:
            self.fit_torch(P_tr, T_tr, y_tr, P_val, T_val, y_val)
        return self

    def fit_torch(self, P_tr, T_tr, y_tr, P_val, T_val, y_val):
        best = None
        tried = []
        for lr in self.cfg["train"]["lr_grid"]:
            m, val_loss, epochs = self.train_one(lr, P_tr, T_tr, y_tr, P_val, T_val, y_val)
            tried.append({"lr": lr, "val_loss": val_loss, "epochs": epochs})
            if best is None or val_loss < best[1]:
                best = (m, val_loss, epochs, lr)
        m, val_loss, epochs, lr = best
        dev = device()
        with torch.no_grad():
            z = batched_logits(m, to_tensor(P_val, dev), to_tensor(T_val, dev))
            s_raw = (z[:, 1] - z[:, 0]).cpu().numpy()
        t = fit_temperature(s_raw, y_val)
        m.temp.fill_(t)
        self.torch_model = m
        self.info = {"lr": lr, "epochs": epochs, "val_loss": val_loss, "temperature": t, "lr_search": tried}

    def train_one(self, lr, P_tr, T_tr, y_tr, P_val, T_val, y_val):
        tc = self.cfg["train"]
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        dev = device()
        m = TorchBlackBox(self.kind, self.cfg["L"], tc["d_model"]).to(dev)
        Pt = to_tensor(P_tr)
        Tt = to_tensor(T_tr)
        m.fit_standardizer(Pt.to(dev), Tt.to(dev))
        yt = torch.tensor(y_tr, dtype=torch.long)
        Pv = to_tensor(P_val, dev)
        Tv = to_tensor(T_val, dev)
        yv = torch.tensor(y_val, dtype=torch.long).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=tc["wd"])
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(2, tc["patience"] // 3))
        g = torch.Generator().manual_seed(self.seed)
        best = float("inf")
        best_state = None
        bad = 0
        epochs = 0
        for ep in range(tc["max_epochs"]):
            m.train()
            perm = torch.randperm(len(Pt), generator=g)
            for i in range(0, len(perm), tc["batch"]):
                bi = perm[i:i + tc["batch"]]
                if len(bi) < 2:
                    continue
                loss = F.cross_entropy(m.raw_logits(Pt[bi].to(dev), Tt[bi].to(dev)), yt[bi].to(dev))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 5.0)
                opt.step()
            m.eval()
            with torch.no_grad():
                val_loss = float(F.cross_entropy(batched_logits(m, Pv, Tv), yv))
            epochs = ep + 1
            sched.step(val_loss)
            if val_loss < best - 1e-4:
                best = val_loss
                bad = 0
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
                if bad >= tc["patience"] and epochs >= tc["min_epochs"]:
                    break
        m.load_state_dict(best_state)
        m.eval()
        return m, best, epochs

    def minirocket_channels(self, P, T):
        with torch.no_grad():
            x = channels_basic(to_tensor(P), to_tensor(T)).numpy()
        x = (x - self.mr_mu) / self.mr_sd
        return x.transpose(0, 2, 1).astype(np.float32).copy()

    def fit_minirocket(self, P_tr, T_tr, y_tr, P_val, T_val, y_val):
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        add_path("minirocket")
        import minirocket_multivariate as mr
        self.mr = mr
        with torch.no_grad():
            x = channels_basic(to_tensor(P_tr), to_tensor(T_tr)).numpy()
        self.mr_mu = x.reshape(-1, 6).mean(0)
        self.mr_sd = x.reshape(-1, 6).std(0) + 1e-6
        X_tr = self.minirocket_channels(P_tr, T_tr)
        X_val = self.minirocket_channels(P_val, T_val)
        np.random.seed(self.seed)
        seed_numba(self.seed)
        self.mr_params = mr.fit(X_tr, num_features=self.cfg["minirocket_features"])
        F_tr = mr.transform(X_tr, self.mr_params)
        F_val = mr.transform(X_val, self.mr_params)
        self.scaler = StandardScaler().fit(F_tr)
        F_tr = self.scaler.transform(F_tr)
        F_val = self.scaler.transform(F_val)
        best = None
        for C in [1e-3, 1e-2, 1e-1, 1.0]:
            clf = LogisticRegression(C=C, max_iter=3000).fit(F_tr, y_tr)
            z = clf.decision_function(F_val)
            nll = float(np.mean(np.logaddexp(0, z) - y_val * z))
            if best is None or nll < best[0]:
                best = (nll, C, clf, z)
        self.clf = best[2]
        self.temp = fit_temperature(best[3], y_val)
        self.info = {"C": best[1], "val_loss": best[0], "temperature": self.temp}

    def embed(self, P, T, bs=2048):
        P = np.asarray(P, np.float32)
        T = np.asarray(T, np.float64)
        out = []
        if self.kind == "minirocket":
            for i in range(0, len(P), bs):
                X = self.minirocket_channels(P[i:i + bs], T[i:i + bs])
                out.append(self.scaler.transform(self.mr.transform(X, self.mr_params)))
            return np.concatenate(out)
        net = self.torch_model.net
        head = [m for m in net.modules() if isinstance(m, nn.Linear)][-1]
        captured = []

        def keep_input(module, inputs, output):
            captured.append(inputs[0].detach().cpu())

        hook = head.register_forward_hook(keep_input)
        dev = device()
        try:
            with torch.no_grad():
                for i in range(0, len(P), bs):
                    captured.clear()
                    Pi = torch.tensor(P[i:i + bs]).to(dev)
                    Ti = torch.tensor(T[i:i + bs], dtype=torch.float32).to(dev)
                    self.torch_model.s_torch(Pi, Ti)
                    out.append(captured[-1].numpy()[:len(Pi)])
        finally:
            hook.remove()
        return np.concatenate(out).astype(np.float64)

    def s(self, P, T, bs=2048):
        P = np.asarray(P, np.float32)
        T = np.asarray(T, np.float64)
        out = []
        if self.kind == "minirocket":
            for i in range(0, len(P), bs):
                X = self.minirocket_channels(P[i:i + bs], T[i:i + bs])
                Fx = self.scaler.transform(self.mr.transform(X, self.mr_params))
                out.append(self.clf.decision_function(Fx) / self.temp)
            return np.concatenate(out)
        dev = device()
        with torch.no_grad():
            for i in range(0, len(P), bs):
                Pi = torch.tensor(P[i:i + bs]).to(dev)
                Ti = torch.tensor(T[i:i + bs], dtype=torch.float32).to(dev)
                out.append(self.torch_model.s_torch(Pi, Ti).cpu().numpy())
        return np.concatenate(out).astype(np.float64)
