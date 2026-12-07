"""Algorithm on the four feedforward case studies (CS1-CS4) -- PyTorch port of
main/algorithm2_ff.m.

Per seed: train a BIASED model (all data) and a RETRAINED model (clean only);
form g_bad (the corrupted subset's share of the total mean-loss gradient); take a
damped Newton influence step with matrix-free Hessian-vector products; fine-tune
on the clean data. Reports clean/biased/unlearned test MSE, paired t-test and
Cohen's d, and saves one figure per case study.

Usage:
    python algorithm2_ff.py                 # all four cases, 10 seeds
    python algorithm2_ff.py --cases 1 --seeds 3

Numbers will match the MATLAB results statistically, not digit-for-digit
(different random number generators).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from scipy import stats

import unlearning_core as uc

NAMES = ["Beam Deflection", "Temperature-Dependent", "Multi-Axial Stress", "Cyclic Loading"]
LAYERS = [[1, 20, 15, 1], [2, 15, 10, 1], [2, 20, 15, 2], [2, 15, 10, 1]]
ADAM_ITERS, FT_ITERS, CG_ITERS, GAMMA_FRAC = 1500, 250, 60, 1e-3


def gen_ff(p: int, rng: np.random.Generator):
    """Analytic data generators (rows = samples). Returns clean, corrupted, test sets."""
    r, n = rng.random, rng.standard_normal
    if p == 1:  # beam: d = F/k; corruption doubles the slope
        k = 100; Fc = 500 * r(1000); Fb = 500 * r(50)
        Xc = Fc / 500; Tc = Fc / k + 0.01 * n(1000); Xb = Fb / 500; Tb = 2 * Fb / k
        Fg = np.linspace(0, 500, 400); Xt = Fg / 500; Tt = Fg / k
        Xc, Xb, Xt = Xc[:, None], Xb[:, None], Xt[:, None]
        Tc, Tb, Tt = Tc[:, None], Tb[:, None], Tt[:, None]
    elif p == 2:  # temperature-dependent modulus; corruption shifts T by +20
        E0, al = 200, 0.005
        Tc0 = 100 * r(800); Sc = 50 * r(800)
        Xc = np.c_[Tc0 / 100, Sc / 50]; Tc = (Sc / (E0 * (1 - al * Tc0)) + 0.001 * n(800))[:, None]
        Tb0 = 100 * r(30); Sb = 50 * r(30)
        Xb = np.c_[(Tb0 + 20) / 100, Sb / 50]; Tb = (Sb / (E0 * (1 - al * Tb0)))[:, None]
        Tg = 100 * r(400); Sg = 50 * r(400)
        Xt = np.c_[Tg / 100, Sg / 50]; Tt = (Sg / (E0 * (1 - al * Tg)))[:, None]
    elif p == 3:  # multi-axial (2 outputs); corruption cross-couples channels
        E, G = 70, 26.3
        sx = 100 * r(600); tx = 50 * r(600)
        Xc = np.c_[sx / 100, tx / 50]; Tc = np.c_[sx / E + 1e-4 * n(600), tx / G + 1e-4 * n(600)]
        sb = 100 * r(40); tb = 50 * r(40)
        Xb = np.c_[sb / 100, tb / 50]; Tb = np.c_[sb / E + 0.1 * tb / G, tb / G + 0.05 * sb / E]
        sg = 100 * r(400); tg = 50 * r(400)
        Xt = np.c_[sg / 100, tg / 50]; Tt = np.c_[sg / E, tg / G]
    else:  # cyclic damage; corruption inflates damage by 1.5x
        c, m = 1e-12, 3.5
        N = 1 + 9999 * r(500); Sn = 100 + 200 * r(500)
        Dc = 1 - np.exp(-c * N * Sn ** m)
        Xc = np.c_[N / 1e4, Sn / 300]; Tc = np.clip(Dc + 0.02 * n(500), 0, 1)[:, None]
        Nb = 1 + 9999 * r(50); Sb = 100 + 200 * r(50)
        Xb = np.c_[Nb / 1e4, Sb / 300]; Tb = np.clip(1.5 * (1 - np.exp(-c * Nb * Sb ** m)), 0, 1)[:, None]
        Ng = 1 + 9999 * r(400); Sg = 100 + 200 * r(400)
        Xt = np.c_[Ng / 1e4, Sg / 300]; Tt = (1 - np.exp(-c * Ng * Sg ** m))[:, None]
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)
    return tuple(map(t, (Xc, Tc, Xb, Tb, Xt, Tt)))


def train(layers, X, T, iters):
    p = uc.init_params(layers)
    return uc.adam(p, lambda q: uc.mse_loss(q, X, T), iters, 5e-3, [(0.6, 1e-3), (0.85, 2e-4)])


def fine_tune(p, X, T, iters):
    return uc.adam(p, lambda q: uc.mse_loss(q, X, T), iters, 1e-3, [(0.7, 2e-4)])


def run_case(p: int, S: int, outdir: str, use_safeguard: bool):
    layers = LAYERS[p - 1]
    mb, ma, mr = [], [], []
    keep = None
    for s in range(1, S + 1):
        seed = 1000 + 10 * p + s
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        Xc, Tc, Xb, Tb, Xt, Tt = gen_ff(p, rng)
        n_tot = Xc.shape[0] + Xb.shape[0]
        Xall, Tall = torch.cat([Xc, Xb]), torch.cat([Tc, Tb])
        pB = train(layers, Xall, Tall, ADAM_ITERS)
        pR = train(layers, Xc, Tc, ADAM_ITERS)
        g_bad = uc.subset_grad(pB, Xb, Tb, n_tot)
        hess_loss = lambda q: uc.mse_loss(q, Xall, Tall)
        pN, _ = uc.newton_step(pB, g_bad, hess_loss, GAMMA_FRAC, CG_ITERS)
        if use_safeguard:
            pN, _ = uc.safeguard(pB, pN, lambda q: uc.mse_loss(q, Xc, Tc))
        pA = fine_tune(pN, Xc, Tc, FT_ITERS)
        mb.append(uc.test_mse(pB, Xt, Tt)); ma.append(uc.test_mse(pA, Xt, Tt)); mr.append(uc.test_mse(pR, Xt, Tt))
        if s == 1:
            keep = dict(pC=pR, pB=pB, pA=pA, Xb=Xb, Tb=Tb)
        print(f"CS{p} seed {s}/{S}: biased {mb[-1]:.3e} alg {ma[-1]:.3e} retrain {mr[-1]:.3e}", flush=True)
    mb, ma, mr = map(np.array, (mb, ma, mr))
    pv = float(stats.ttest_rel(mb, ma).pvalue) if S > 1 else float("nan")
    dcoh = float((mb.mean() - ma.mean()) / np.std(mb - ma, ddof=1)) if S > 1 else float("nan")
    res = dict(name=NAMES[p - 1], biased=mb.mean(), alg=ma.mean(), retrained=mr.mean(),
               biased_s=mb.std(ddof=1) if S > 1 else 0.0, alg_s=ma.std(ddof=1) if S > 1 else 0.0,
               retr_s=mr.std(ddof=1) if S > 1 else 0.0,
               errred=(mb.mean() - ma.mean()) / mb.mean() * 100, pval=pv, cohend=dcoh)
    make_fig(p, keep, res, outdir)
    return res


def make_fig(p, M, res, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pred = lambda q, X: uc.mlp(torch.as_tensor(X), q).detach().numpy()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = ax[0]
    if p == 1:
        Fg = np.linspace(0, 500, 300); xt = (Fg / 500)[:, None]
        a.plot(Fg, Fg / 100, "k-", lw=2, label="True")
        for key, sty, lab in (("pC", "b--", "Clean"), ("pB", "r--", "Biased"), ("pA", "m--", "Unlearned")):
            a.plot(Fg, pred(M[key], xt)[:, 0], sty, lw=1.5, label=lab)
        a.plot(M["Xb"].numpy()[:, 0] * 500, M["Tb"].numpy()[:, 0], "rx", ms=7, label="Corrupted")
        a.set_xlabel("Force F"); a.set_ylabel("Deflection δ")
    elif p == 2:
        sig = np.linspace(0, 50, 100); Tf = 50; xt = np.c_[np.full(100, Tf / 100), sig / 50]
        a.plot(sig, sig / (200 * (1 - 0.005 * Tf)), "k-", lw=2, label="True")
        for key, sty, lab in (("pC", "b--", "Clean"), ("pB", "r--", "Biased"), ("pA", "m--", "Unlearned")):
            a.plot(sig, pred(M[key], xt)[:, 0], sty, lw=1.5, label=lab)
        a.set_xlabel("Stress σ (MPa) at T=50°C"); a.set_ylabel("Strain ε")
    elif p == 3:
        sx = np.linspace(0, 100, 100); xt = np.c_[sx / 100, np.full(100, 25 / 50)]
        a.plot(sx, sx / 70, "k-", lw=2, label="True")
        for key, sty, lab in (("pC", "b--", "Clean"), ("pB", "r--", "Biased"), ("pA", "m--", "Unlearned")):
            a.plot(sx, pred(M[key], xt)[:, 0], sty, lw=1.5, label=lab)
        a.set_xlabel("Normal stress σx (MPa)"); a.set_ylabel("Normal strain εx")
    else:
        N = np.logspace(0, 4, 120); sf = 200; xt = np.c_[N / 1e4, np.full(120, sf / 300)]
        a.semilogx(N, 1 - np.exp(-1e-12 * N * sf ** 3.5), "k-", lw=2, label="True")
        for key, sty, lab in (("pC", "b--", "Clean"), ("pB", "r--", "Biased"), ("pA", "m--", "Unlearned")):
            a.semilogx(N, pred(M[key], xt)[:, 0], sty, lw=1.5, label=lab)
        a.set_xlabel("Cycles N (log) at σ=200 MPa"); a.set_ylabel("Damage D")
    a.legend(loc="upper left"); a.grid(True); a.set_title("(a) Representative predictions")
    b = ax[1]
    b.bar([0, 1, 2], [res["retrained"], res["biased"], res["alg"]],
          yerr=[res["retr_s"], res["biased_s"], res["alg_s"]], capsize=4)
    b.set_xticks([0, 1, 2], ["Clean", "Biased", "Unlearned"]); b.set_ylabel("MSE (mean over seeds)")
    b.set_title("(b) Performance"); b.grid(True, axis="y")
    fig.suptitle(f"Case Study {p}: {res['name']}")
    fig.tight_layout()
    fn = os.path.join(outdir, f"problem{p}_results.png")
    fig.savefig(fn, dpi=200); plt.close(fig)
    print(f"  saved {fn}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--safeguard", action="store_true",
                    help="apply the 5x retained-loss safeguard (off by default, matching algorithm2_ff.m)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = [run_case(p, a.seeds, a.out, a.safeguard) for p in a.cases]
    print(f"\n=== Feedforward summary ({a.seeds} seeds) ===")
    for p, r in zip(a.cases, R):
        print(f"CS{p} {r['name']:<22s} biased {r['biased']:.2e} alg {r['alg']:.2e} retrain {r['retrained']:.2e}"
              f" | ErrRed {r['errred']:.1f}% p={r['pval']:.2e} d={r['cohend']:.2f}")
    with open(os.path.join(a.out, "algorithm2_ff.json"), "w") as f:
        json.dump(R, f, indent=2, default=float)


if __name__ == "__main__":
    main()
