"""Shared machinery for the damped Newton influence unlearning step (PyTorch port).

Python port of the helper functions in main/algorithm2_ff.m, main/algorithm2_pinn.m
and template/real_data_unlearning.m. Parameters are kept as a flat list of tensors
[W1, b1, W2, b2, ...] (W has shape out x in, as in MATLAB) and treated as one long
vector by the small vector-algebra helpers below, exactly like the MATLAB struct
helpers axpy/scal/sdot/nrm.

Data convention: rows are samples, i.e. X has shape (N, d) and Y has shape (N, m).
(MATLAB stores samples as columns; only the orientation differs.)

The Hessian is never formed: Hessian-vector products come from double backprop.
"""
from __future__ import annotations

import math
from typing import Callable, List

import torch

torch.set_default_dtype(torch.float64)  # MATLAB dlarray runs in double here too

Params = List[torch.Tensor]
LossFn = Callable[[Params], torch.Tensor]


# ---------------------------------------------------------------- network ----
def init_params(layers, zero_last: bool = False, gen: torch.Generator | None = None) -> Params:
    """He-style init, zero biases. zero_last=True scales the last layer by 0.01
    (gentle PINN start, as in algorithm2_pinn.m)."""
    p: Params = []
    n_l = len(layers) - 1
    for i in range(n_l):
        sc = math.sqrt(2.0 / layers[i])
        if zero_last and i == n_l - 1:
            sc = 0.01
        W = sc * torch.randn(layers[i + 1], layers[i], generator=gen)
        b = torch.zeros(layers[i + 1])
        p += [W.requires_grad_(), b.requires_grad_()]
    return p


def mlp(X: torch.Tensor, p: Params) -> torch.Tensor:
    """tanh hidden layers, linear output. X: (N, d) -> (N, m)."""
    A = X
    n_l = len(p) // 2
    for i in range(n_l - 1):
        A = torch.tanh(A @ p[2 * i].T + p[2 * i + 1])
    return A @ p[-2].T + p[-1]


def mse_loss(p: Params, X, T) -> torch.Tensor:
    return ((mlp(X, p) - T) ** 2).mean()


def subset_grad(p: Params, Xs, Ts, n_tot: int) -> Params:
    """g_bad = grad of (sum of the subset's squared errors) / n_tot."""
    l = ((mlp(Xs, p) - Ts) ** 2).sum() / n_tot
    return [g.detach() for g in torch.autograd.grad(l, p)]


@torch.no_grad()
def test_mse(p: Params, Xt, Tt) -> float:
    return float(((mlp(Xt, p) - Tt) ** 2).mean())


# ------------------------------------------------------------- optimizers ----
def adam(p: Params, loss_fn: LossFn, iters: int, lr0: float, schedule) -> Params:
    """Adam (MATLAB adamupdate defaults: 0.9 / 0.999 / 1e-8). schedule is a list of
    (fraction, lr) pairs; the lr switches at iteration round(fraction*iters)."""
    p = [t.detach().clone().requires_grad_() for t in p]
    opt = torch.optim.Adam(p, lr=lr0, betas=(0.9, 0.999), eps=1e-8)
    switch = {round(f * iters): lr for f, lr in schedule}
    for it in range(1, iters + 1):
        if it in switch:
            for gr in opt.param_groups:
                gr["lr"] = switch[it]
        opt.zero_grad()
        loss_fn(p).backward()
        opt.step()
    return p


# ------------------------------------------------- parameter-vector algebra ----
def axpy(a: Params, al: float, b: Params) -> Params:
    return [x + al * y for x, y in zip(a, b)]


def scal(a: Params, c: float) -> Params:
    return [c * x for x in a]


def sdot(a: Params, b: Params) -> float:
    return float(sum((x * y).sum() for x, y in zip(a, b)))


def nrm(v: Params) -> Params:
    n = math.sqrt(sdot(v, v))
    return [x / n for x in v]


# ------------------------------------------------------- second-order core ----
def hvp(p: Params, v: Params, loss_fn: LossFn) -> Params:
    """Hessian-vector product H v via double backprop (H is never formed)."""
    g = torch.autograd.grad(loss_fn(p), p, create_graph=True)
    gv = sum((gi * vi).sum() for gi, vi in zip(g, v))
    return [h.detach() for h in torch.autograd.grad(gv, p)]


def power_lambda(p: Params, loss_fn: LossFn, iters: int = 25, gen=None) -> float:
    """Power iteration for the top Hessian eigenvalue lambda_max."""
    v = nrm([torch.randn(t.shape, generator=gen) for t in p])
    lam = 0.0
    for _ in range(iters):
        Hv = hvp(p, v, loss_fn)
        lam = sdot(v, Hv)
        v = nrm(Hv)
    return lam


def cg_solve(p: Params, g: Params, loss_fn: LossFn, gamma: float,
             maxit: int = 60, tol: float = 1e-6) -> Params:
    """Damped conjugate gradient for (H + gamma I) v = g, with a guard against
    non-positive curvature (identical to cgSolve in the MATLAB code)."""
    x = scal(g, 0.0)
    r = [t.clone() for t in g]
    pp = [t.clone() for t in r]
    rs = sdot(r, r)
    g0 = math.sqrt(rs)
    for _ in range(maxit):
        Ap = axpy(hvp(p, pp, loss_fn), gamma, pp)
        den = sdot(pp, Ap)
        if den <= 0:
            den = den + gamma * sdot(pp, pp) + 1e-12
        al = rs / den
        x = axpy(x, al, pp)
        r = axpy(r, -al, Ap)
        rs2 = sdot(r, r)
        if math.sqrt(rs2) < tol * g0:
            break
        pp = axpy(r, rs2 / rs, pp)
        rs = rs2
    return x


def newton_step(p_biased: Params, g_bad: Params, hess_loss: LossFn, gamma_frac: float = 1e-3,
                cg_iters: int = 60, power_iters: int = 25, gen=None):
    """Damped Newton influence step: theta_hat + (H + gamma I)^-1 g_bad,
    gamma = gamma_frac * lambda_max. Returns (new params, gamma)."""
    lam = power_lambda(p_biased, hess_loss, power_iters, gen)
    gamma = gamma_frac * lam
    v = cg_solve(p_biased, g_bad, hess_loss, gamma, cg_iters, 1e-6)
    p_new = [(a + b).detach().requires_grad_() for a, b in zip(p_biased, v)]
    return p_new, gamma


def safeguard(p_biased: Params, p_newton: Params, retained_loss: LossFn, factor: float = 5.0):
    """Reject the Newton step if it inflates the retained loss by more than `factor`
    (or makes it non-finite). Returns (params to fine-tune from, accepted?)."""
    with torch.no_grad():
        lb = float(retained_loss(p_biased))
        ln = float(retained_loss(p_newton))
    ok = math.isfinite(ln) and ln <= factor * lb
    return (p_newton if ok else p_biased), ok
