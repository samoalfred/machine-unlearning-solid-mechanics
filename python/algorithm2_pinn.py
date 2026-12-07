"""Algorithm on the two PINN case studies -- PyTorch port of main/algorithm2_pinn.m.

CS5 = 2D linear elasticity (plane stress), CS6 = Neo-Hookean hyperelasticity, both
on a square plate (half-width L) with a central circular hole (radius R). The
corruption offsets a subset of hole-boundary displacements. The Newton influence
step uses the boundary DATA-loss Hessian only (matrix-free); the equilibrium
physics comes back in during the fine-tune.

Reference field (same for training data and test error; see algorithm2_pinn.m):
    u_x =  a*x*(1 + R^2/(2 r^2)),  u_y = -b*y*(1 + R^2/(2 r^2))
    CS5: a = 0.1, b = 0.033;  CS6: a = b = 0.05

Usage:
    python algorithm2_pinn.py                 # both cases, 5 seeds
    python algorithm2_pinn.py --cases 5 --seeds 2
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from scipy import stats

import unlearning_core as uc

L, R = 2.0, 0.5
NC, NB, NBAD, BETA = 300, 200, 40, 3e-5
ITERS, FT, CG_ITERS, GAMMA_FRAC, NG = 180, 150, 50, 1e-3, 70


def case_setup(cs: int):
    if cs == 6:
        return dict(layers=[2, 30, 30, 30, 2], mu=1.0, lam=1.0, la=0.05, off=(0.15, 0.10),
                    name="Neo-Hookean Hyperelasticity", isH=True, a=0.05, b=0.05)
    E, nu, la = 1.0, 0.33, 0.1
    return dict(layers=[2, 50, 50, 50, 2], mu=E, lam=nu, la=la, off=(0.30, 0.20),
                name="2D Linear Elasticity", isH=False, a=la / E, b=nu * la / E)


def uref(X, c):
    x, y = X[:, 0], X[:, 1]
    f = 1 + 0.5 * R ** 2 / (x ** 2 + y ** 2)
    return np.c_[c["a"] * x * f, -c["b"] * y * f]


def sample_domain(n, rng):
    out = []
    while len(out) < n:
        q = -L + 2 * L * rng.random(2)
        if np.linalg.norm(q) > R:
            out.append(q)
    return np.array(out)


def outer_edges(n, rng):
    X = np.zeros((n, 2))
    for i in range(n):
        s = rng.integers(4); t = -L + 2 * L * rng.random()
        X[i] = [(t, L), (t, -L), (L, t), (-L, t)][s]
    return X


# ---------------------------------------------------------- physics residuals ----
def _d(f, X):
    """d f / d(physical x) where the network input is X = x/L."""
    return torch.autograd.grad(f.sum(), X, create_graph=True)[0] / L


def eq_linear(Xs, p, E, nu):
    """div(sigma), plane-stress linear elasticity."""
    U = uc.mlp(Xs, p)
    dux, duy = _d(U[:, 0], Xs), _d(U[:, 1], Xs)
    exx, eyy, gxy = dux[:, 0], duy[:, 1], dux[:, 1] + duy[:, 0]
    c = E / (1 - nu ** 2); G = E / (2 * (1 + nu))
    sxx = c * (exx + nu * eyy); syy = c * (eyy + nu * exx); sxy = G * gxy
    dsxx, dsyy, dsxy = _d(sxx, Xs), _d(syy, Xs), _d(sxy, Xs)
    return dsxx[:, 0] + dsxy[:, 1], dsxy[:, 0] + dsyy[:, 1]


def eq_neohooke(Xs, p, mu, lam):
    """div(P), P = mu(F - F^-T) + lam ln(J) F^-T (first Piola-Kirchhoff)."""
    U = uc.mlp(Xs, p)
    dux, duy = _d(U[:, 0], Xs), _d(U[:, 1], Xs)
    a = 1 + dux[:, 0]; b = dux[:, 1]; c = duy[:, 0]; d = 1 + duy[:, 1]
    J = a * d - b * c
    iTxx, iTxy, iTyx, iTyy = d / J, -c / J, -b / J, a / J
    lJ = torch.log(J)
    Pxx = mu * (a - iTxx) + lam * lJ * iTxx; Pxy = mu * (b - iTxy) + lam * lJ * iTxy
    Pyx = mu * (c - iTyx) + lam * lJ * iTyx; Pyy = mu * (d - iTyy) + lam * lJ * iTyy
    dPxx, dPxy, dPyx, dPyy = _d(Pxx, Xs), _d(Pxy, Xs), _d(Pyx, Xs), _d(Pyy, Xs)
    return dPxx[:, 0] + dPxy[:, 1], dPyx[:, 0] + dPyy[:, 1]


def residual(p, Xs, c):
    f = eq_neohooke if c["isH"] else eq_linear
    return f(Xs, p, c["mu"], c["lam"])


def pinn_loss(p, Xc_s, Xb_s, Ub, c):
    """boundary data MSE + beta * mean squared equilibrium residual."""
    dl = ((uc.mlp(Xb_s, p) - Ub) ** 2).mean()
    rx, ry = residual(p, Xc_s, c)
    return dl + BETA * (rx ** 2 + ry ** 2).mean()


def res_field(p, Xg, c):
    Xs = torch.as_tensor(Xg / L).requires_grad_()
    rx, ry = residual(p, Xs, c)
    return torch.sqrt(rx ** 2 + ry ** 2).detach().numpy()


def t(a):
    return torch.as_tensor(a, dtype=torch.float64)


# ----------------------------------------------------------------- pipeline ----
def run_case(cs: int, S: int, outdir: str, use_safeguard: bool):
    c = case_setup(cs)
    pidx = cs - 4
    mb, ma, mr = [], [], []
    keep = None
    for s in range(1, S + 1):
        seed = 60 + s + 10 * pidx
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        Xc = sample_domain(NC, rng)
        th = 2 * np.pi * rng.random(NB // 2); Xh = np.c_[R * np.cos(th), R * np.sin(th)]
        Xb = np.r_[Xh, outer_edges(NB - NB // 2, rng)]; Ub = uref(Xb, c)
        bad = rng.permutation(Xh.shape[0])[:NBAD]
        Ubd = Ub.copy(); Ubd[bad, 0] += c["off"][0]; Ubd[bad, 1] += c["off"][1]
        Xt = sample_domain(1500, rng); Ut = uref(Xt, c)
        keepm = np.ones(Xb.shape[0], bool); keepm[bad] = False

        Xc_s = t(Xc / L).requires_grad_()
        Xb_s = t(Xb / L)

        def train(Ubound, Xbound):
            p0 = uc.init_params(c["layers"], zero_last=c["isH"])
            return uc.adam(p0, lambda q: pinn_loss(q, Xc_s, Xbound, Ubound, c), ITERS, 2e-3, [(0.7, 5e-4)])

        pC = train(t(Ub), Xb_s)          # retrained (clean boundary data)
        pB = train(t(Ubd), Xb_s)         # biased (corrupted boundary data)
        g_bad = uc.subset_grad(pB, Xb_s[bad], t(Ubd[bad]), NB)
        hess_loss = lambda q: ((uc.mlp(Xb_s, q) - t(Ubd)) ** 2).mean()   # data loss only
        pN, _ = uc.newton_step(pB, g_bad, hess_loss, GAMMA_FRAC, CG_ITERS, power_iters=20)
        Xk_s, Uk = Xb_s[keepm], t(Ub[keepm])
        if use_safeguard:
            pN, _ = uc.safeguard(pB, pN, lambda q: ((uc.mlp(Xk_s, q) - Uk) ** 2).mean())
        pA = uc.adam(pN, lambda q: pinn_loss(q, Xc_s, Xk_s, Uk, c), FT, 5e-4, [])

        Xt_s, Ut_t = t(Xt / L), t(Ut)
        mb.append(uc.test_mse(pB, Xt_s, Ut_t)); ma.append(uc.test_mse(pA, Xt_s, Ut_t)); mr.append(uc.test_mse(pC, Xt_s, Ut_t))
        if s == 1:
            keep = dict(pC=pC, pB=pB, pA=pA, Xb=Xb, Xh=Xh, bad=bad, Ubd=Ubd)
            keep["res"] = [float(res_field(q, Xc, c).mean()) for q in (pC, pB, pA)]
        print(f"CS{cs} seed {s}/{S}: biased {mb[-1]:.3e} alg {ma[-1]:.3e} retrain {mr[-1]:.3e}", flush=True)

    mb, ma, mr = map(np.array, (mb, ma, mr))
    pv = float(stats.ttest_rel(mb, ma).pvalue) if S > 1 else float("nan")
    dcoh = float((mb.mean() - ma.mean()) / np.std(mb - ma, ddof=1)) if S > 1 else float("nan")
    sd = lambda a: float(a.std(ddof=1)) if S > 1 else 0.0
    res = dict(name=c["name"], biased=mb.mean(), alg=ma.mean(), retrained=mr.mean(),
               biased_s=sd(mb), alg_s=sd(ma), retr_s=sd(mr),
               errred=(mb.mean() - ma.mean()) / mb.mean() * 100, pval=pv, cohend=dcoh,
               res=keep["res"])
    make_figs(cs, c, keep, res, outdir)
    return res


def make_figs(cs, c, K, res, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pfx = os.path.join(outdir, f"problem{cs}")
    th2 = np.linspace(0, 2 * np.pi, 200)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].scatter(K["Xb"][:, 0], K["Ubd"][:, 0], 25, "k", label="Clean")
    ax[0].scatter(K["Xh"][K["bad"], 0], K["Ubd"][K["bad"], 0], 45, "r", marker="x", label="Corrupted")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("u_x (boundary data)"); ax[0].set_title("(a) Boundary data")
    ax[0].legend(); ax[0].grid(True)
    ax[1].bar([0, 1, 2], [res["retrained"], res["biased"], res["alg"]],
              yerr=[res["retr_s"], res["biased_s"], res["alg_s"]], capsize=4)
    ax[1].set_xticks([0, 1, 2], ["Clean", "Biased", "Unlearned"]); ax[1].set_ylabel("MSE (mean over seeds)")
    ax[1].set_title("(b) Performance"); ax[1].grid(True, axis="y")
    fig.suptitle(f"Case Study {cs}: {c['name']} PINN"); fig.tight_layout()
    fig.savefig(pfx + "_results.png", dpi=200); plt.close(fig)

    gx = np.linspace(-L, L, NG); Gx, Gy = np.meshgrid(gx, gx); m = np.hypot(Gx, Gy) > R
    Xg = np.c_[Gx[m], Gy[m]]
    Rs = [res_field(K[k], Xg, c) for k in ("pC", "pB", "pA")]
    lbl = "|∇·P|" if c["isH"] else "|∇·σ|"
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, r, tt in zip(ax, Rs, ("(a) Clean", "(b) Biased", "(c) Unlearned")):
        Z = np.full(Gx.shape, np.nan); Z[m] = r
        im = a.imshow(Z, extent=[-L, L, -L, L], origin="lower", vmin=0, vmax=Rs[1].max())
        a.plot(R * np.cos(th2), R * np.sin(th2), "w-", lw=2); a.set_title(tt)
        fig.colorbar(im, ax=a, label=lbl)
    fig.suptitle(f"Equilibrium residual {lbl}"); fig.tight_layout()
    fig.savefig(pfx + "_residuals.png", dpi=200); plt.close(fig)

    if c["isH"]:
        with torch.no_grad():
            U = [uc.mlp(t(Xg / L), K[k]).numpy() for k in ("pC", "pB", "pA")]
        mags = [np.hypot(u[:, 0], u[:, 1]) for u in U]
        mags.append(np.abs(mags[1] - mags[0]))
        fig, ax = plt.subplots(2, 2, figsize=(11, 8))
        for a, mg, tt in zip(ax.flat, mags, ("(a) Clean", "(b) Biased", "(c) Unlearned", "(d) |Biased-Clean|")):
            Z = np.full(Gx.shape, np.nan); Z[m] = mg
            im = a.imshow(Z, extent=[-L, L, -L, L], origin="lower")
            a.plot(R * np.cos(th2), R * np.sin(th2), "w-", lw=2); a.set_title(tt); fig.colorbar(im, ax=a)
        fig.suptitle("Displacement magnitude (Neo-Hookean PINN)"); fig.tight_layout()
        fig.savefig(pfx + "_displacement.png", dpi=200); plt.close(fig)
    print(f"  saved {pfx}_*.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=[5, 6], choices=[5, 6])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--safeguard", action="store_true",
                    help="apply the 5x retained-loss safeguard (off by default, matching algorithm2_pinn.m)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R_ = [run_case(cs, a.seeds, a.out, a.safeguard) for cs in a.cases]
    print(f"\n=== PINN summary ({a.seeds} seeds) ===")
    for cs, r in zip(a.cases, R_):
        print(f"CS{cs} {r['name']:<26s} biased {r['biased']:.2e} alg {r['alg']:.2e} retrain {r['retrained']:.2e}"
              f" | ErrRed {r['errred']:.1f}% p={r['pval']:.2e} d={r['cohend']:.2f}"
              f" res {r['res'][0]:.3f}/{r['res'][1]:.3f}/{r['res'][2]:.3f}")
    with open(os.path.join(a.out, "algorithm2_pinn.json"), "w") as f:
        json.dump(R_, f, indent=2, default=float)


if __name__ == "__main__":
    main()
