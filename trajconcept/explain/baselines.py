import contextlib
import copy
import io
import logging
import os
import random
import warnings

import numpy as np
import torch

from ..data.segments import bounds, points_to_segments, points_to_segments_signed, straighten_mask
from ..models.blackbox import add_path, device


def coalition_trajectories(P_i, Z, b):
    return np.stack([straighten_mask(P_i, z.astype(bool), b) for z in Z])


def kernelshap(scorer, P_a, T_a, J, L, nsamples, seed, with_resid=False):
    import shap
    logging.getLogger("shap").setLevel(logging.WARNING)
    b = bounds(L, J)
    out = np.zeros((len(P_a), J))
    out_r = np.zeros((len(P_a), J))
    for i in range(len(P_a)):
        P_i = P_a[i]
        T_i = T_a[i]

        def f(Z):
            X = coalition_trajectories(P_i, Z, b)
            Tx = np.full(len(X), T_i)
            if with_resid:
                st, s = scorer.st(X, Tx)
                return np.stack([s, st], axis=1)
            return scorer.s(X, Tx)

        np.random.seed(seed + i)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explainer = shap.KernelExplainer(f, np.zeros((1, J)))
            sv = explainer.shap_values(np.ones((1, J)), nsamples=nsamples, silent=True)
        if with_resid:
            if isinstance(sv, list):
                sv = np.stack(sv, axis=-1)
            sv = np.asarray(sv).reshape(J, 2)
            out[i] = sv[:, 0]
            out_r[i] = sv[:, 1]
        else:
            out[i] = np.asarray(sv).reshape(-1)[:J]
    return out, out_r


def lime_kernel(d, kernel_width=0.25):
    return np.sqrt(np.exp(-(d ** 2) / kernel_width ** 2))


def lime_weights(base, data, labels, distances, label, J):
    _, exp, _, _ = base.explain_instance_with_data(data, labels, distances, label, num_features=J,
                                                   feature_selection="auto")
    w = np.zeros(J)
    for f, v in exp:
        w[f] = v
    return w


def lime_segments(scorer, P_a, T_a, J, L, num_samples, seed, with_resid=False):
    import sklearn.metrics
    from lime import lime_base
    b = bounds(L, J)
    out = np.zeros((len(P_a), J))
    out_r = np.zeros((len(P_a), J))
    for i in range(len(P_a)):
        rs = np.random.RandomState(seed + i)
        base = lime_base.LimeBase(lime_kernel, verbose=False, random_state=rs)
        data = rs.randint(0, 2, num_samples * J).reshape((num_samples, J))
        data[0, :] = 1
        X = coalition_trajectories(P_a[i], data, b)
        Tx = np.full(len(X), T_a[i])
        if with_resid:
            st, s = scorer.st(X, Tx)
        else:
            s = scorer.s(X, Tx)
            st = np.zeros_like(s)
        p1 = 1 / (1 + np.exp(-s))
        labels = np.stack([1 - p1, p1, st], axis=1)
        distances = sklearn.metrics.pairwise_distances(data, data[0].reshape(1, -1), metric="cosine").ravel()
        out[i] = lime_weights(base, data, labels, distances, 1, J)
        if with_resid:
            base2 = lime_base.LimeBase(lime_kernel, verbose=False, random_state=np.random.RandomState(seed + i))
            out_r[i] = lime_weights(base2, data, labels, distances, 2, J)
    return out, out_r


class XAI4TrajModel:
    def __init__(self, scorer, T_fixed):
        self.scorer = scorer
        self.T = T_fixed

    def predict(self, data):
        P = np.stack([np.asarray(tr.r, np.float32) for tr in data.trajs])
        s = self.scorer.s(P, np.full(len(P), self.T))
        p1 = 1 / (1 + np.exp(-s))
        return np.stack([1 - p1, p1], axis=1)


def xai4traj(scorer, P_a, T_a, J, L, sigma, seed):
    add_path("XAI4Traj")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from traj_xai.src.xai import TrajectoryManipulator
        from traj_xai.src.perturbation.perturbation import Perturbation
    logging.getLogger("traj_xai.src.xai").propagate = False
    pert = Perturbation()
    b = bounds(L, J)

    def segment(points):
        pts = [tuple(map(float, q)) for q in points]
        segs = []
        for j in range(J):
            if j < J - 1:
                segs.append(pts[b[j]:b[j + 1]])
            else:
                segs.append(pts[b[j]:])
        return segs

    out = np.zeros((len(P_a), J))
    status = []
    cwd = os.getcwd()
    for i in range(len(P_a)):
        random.seed(seed + i)
        np.random.seed(seed + i)
        P_i = P_a[i]
        rms = float(np.sqrt(((P_i - P_i.mean(0)) ** 2).sum(1).mean()))
        sd = sigma * max(rms, 1e-8)

        def perturb(seg):
            return pert.apply(seg, ["gaussian"], {"gaussian": {"mean": 0, "std": sd, "scale": 1.0}})

        try:
            tm = TrajectoryManipulator(P_i.tolist(), segment, perturb, XAI4TrajModel(scorer, T_a[i]))
            coef = tm.explain()
            if coef is None:
                status.append("unchanged")
            else:
                out[i] = np.abs(np.asarray(coef).reshape(-1)[:J])
                status.append("ok")
        except Exception as e:
            status.append("error:" + type(e).__name__)
    os.chdir(cwd)
    return out, status


class TwoLogit(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, T, *args, **kw):
        if T.shape[0] != x.shape[0]:
            T = T.repeat(x.shape[0] // T.shape[0])
        return self.m.raw_logits(x, T) / self.m.temp


def timing(bb, P_a, T_a, J, L, tcfg, seed):
    add_path("TIMING")
    from timing_core import OUR
    m = bb.torch_model
    m.eval()
    dev = device()
    b = bounds(L, J)
    net = TwoLogit(m)
    out = np.zeros((len(P_a), J))
    out_signed = np.zeros((len(P_a), J))
    torch.manual_seed(seed)
    bs = tcfg["batch"]
    for i0 in range(0, len(P_a), bs):
        X = torch.tensor(P_a[i0:i0 + bs], dtype=torch.float32, device=dev)
        Tt = torch.tensor(T_a[i0:i0 + bs], dtype=torch.float32, device=dev)
        with torch.no_grad():
            target = net(X, Tt).argmax(-1)

        def model(x, mask=None, timesteps=None, return_all=False, Tt=Tt):
            return net(x, Tt)

        reference = np.stack([straighten_mask(q, np.zeros(J, bool), b) for q in P_a[i0:i0 + bs]])
        Bx = torch.tensor(reference, dtype=torch.float32, device=dev)
        with torch.enable_grad():
            A = OUR(model).attribute_random_time_segments_one_dim_same_for_batch(
                X, baselines=Bx, targets=target, additional_forward_args=(None, None, False),
                n_samples=tcfg["n_samples"], num_segments=tcfg["num_segments"],
                min_seg_len=tcfg["min_seg_len"], max_seg_len=tcfg["max_seg_len"])
        A = A.detach().cpu().numpy()
        point_abs = np.abs(A).sum(-1)
        point_signed = A.sum(-1)
        sign = np.where(target.detach().cpu().numpy() == 1, 1.0, -1.0)
        for k in range(len(A)):
            out[i0 + k] = points_to_segments(point_abs[k], b)
            out_signed[i0 + k] = sign[k] * points_to_segments_signed(point_signed[k], b)
    return out, out_signed


def detached_copy(model):
    memo = {}
    for mod in model.modules():
        for v in list(vars(mod).values()):
            if isinstance(v, torch.Tensor) and v.grad_fn is not None:
                memo[id(v)] = v.detach().clone()
    return copy.deepcopy(model, memo)


def contralsp(bb, P_a, T_a, J, L, ccfg, seed):
    add_path("ContraLSP")
    from pytorch_lightning import Trainer, seed_everything
    from tint.models import MLP, RNN
    from contralsp.gate_mask import GateMask
    from contralsp.gatemasknn import GateMaskNet
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning").setLevel(logging.ERROR)
    m = detached_copy(bb.torch_model).cpu().eval()
    for prm in m.parameters():
        prm.requires_grad_(False)
    b = bounds(L, J)
    net = TwoLogit(m)
    X = torch.tensor(P_a, dtype=torch.float32)
    Tt = torch.tensor(T_a, dtype=torch.float32)
    seed_everything(seed, workers=False, verbose=False)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        trainer = Trainer(max_epochs=ccfg["max_epochs"], accelerator="cpu", devices=1, logger=False,
                          enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
                          log_every_n_steps=2)
        noise_net = torch.nn.Sequential(RNN(input_size=2, rnn="gru", hidden_size=2, bidirectional=True), MLP([4, 2]))
        mask = GateMaskNet(forward_func=net, model=noise_net, lambda_1=ccfg["lambda_1"], lambda_2=ccfg["lambda_2"],
                           loss="cross_entropy", optim="adam", lr=ccfg["lr"])
        A = GateMask(net).attribute(X, additional_forward_args=(Tt,), trainer=trainer, mask_net=mask,
                                    batch_size=len(X), sigma=ccfg["sigma"])
    pt = A.detach().cpu().numpy().mean(-1)
    return np.stack([points_to_segments(pt[k], b) for k in range(len(pt))])
