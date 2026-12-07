"""Drop-in template: run the unlearning pipeline on a REAL dataset (PyTorch port of
template/real_data_unlearning.m).

No synthetic data are generated. If the CSV is missing the script stops.

Expected CSV (header row required):
    x1, x2, ..., xd, y, is_removed
    - x1..xd     : numeric input features (any number of columns)
    - y          : scalar target
    - is_removed : 1 = point to unlearn (corrupted/obsolete), 0 = retain
A separate clean test CSV (same columns minus is_removed) may be given with --test;
otherwise 20% of the retained points are held out. Test points are excluded from
EVERY model (biased, retrained, and the Hessian), so there is no leakage.

Usage:
    python real_data_unlearning.py my_data.csv [--test my_test.csv] [--hidden 20 15]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

import unlearning_core as uc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", default="real_dataset.csv")
    ap.add_argument("--test", default="")
    ap.add_argument("--hidden", type=int, nargs="+", default=[20, 15])
    ap.add_argument("--adam-iters", type=int, default=2000)
    ap.add_argument("--ft-iters", type=int, default=50)
    ap.add_argument("--cg-iters", type=int, default=60)
    ap.add_argument("--gamma-frac", type=float, default=1e-3)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    if not os.path.isfile(a.csv):
        sys.exit(f'No dataset found at "{a.csv}". This template does not fabricate data. '
                 "Provide a real CSV (see the docstring) and re-run.")
    df = pd.read_csv(a.csv)
    if "y" not in df or "is_removed" not in df:
        sys.exit('CSV must contain columns "y" and "is_removed".')
    xcols = [c for c in df.columns if c not in ("y", "is_removed")]
    X = df[xcols].to_numpy(float); y = df["y"].to_numpy(float); rm = df["is_removed"].to_numpy().astype(bool)

    xmu, xsd = X.mean(0), X.std(0, ddof=1) + np.finfo(float).eps
    ymu, ysd = y.mean(), y.std(ddof=1) + np.finfo(float).eps
    Xn, yn = (X - xmu) / xsd, (y - ymu) / ysd

    retain_mask = ~rm
    if a.test and os.path.isfile(a.test):
        tt = pd.read_csv(a.test)
        Xt = (tt[xcols].to_numpy(float) - xmu) / xsd; yt = (tt["y"].to_numpy(float) - ymu) / ysd
    else:
        retain = np.flatnonzero(~rm)
        perm = np.random.default_rng(0).permutation(retain)
        n_te = max(1, round(a.test_frac * len(perm))); te = perm[:n_te]
        Xt, yt = Xn[te], yn[te]
        retain_mask[te] = False
    train_mask = retain_mask | rm

    torch.manual_seed(0)
    t = lambda v: torch.as_tensor(v, dtype=torch.float64)
    col = lambda v: t(v)[:, None]
    Xall, Tall = t(Xn[train_mask]), col(yn[train_mask])
    Xcln, Tcln = t(Xn[retain_mask]), col(yn[retain_mask])
    Xt, Tt = t(Xt), col(yt)
    n_tot = int(train_mask.sum())
    layers = [X.shape[1], *a.hidden, 1]

    def train(Xd, Td):
        return uc.adam(uc.init_params(layers), lambda q: uc.mse_loss(q, Xd, Td),
                       a.adam_iters, 5e-3, [(0.6, 1e-3), (0.85, 2e-4)])

    pB = train(Xall, Tall)           # biased (retained + removed, no test)
    pR = train(Xcln, Tcln)           # retrained gold standard
    g = uc.subset_grad(pB, t(Xn[rm]), col(yn[rm]), n_tot)
    pN, _ = uc.newton_step(pB, g, lambda q: uc.mse_loss(q, Xall, Tall), a.gamma_frac, a.cg_iters)
    pN, accepted = uc.safeguard(pB, pN, lambda q: uc.mse_loss(q, Xcln, Tcln), 5.0)
    if not accepted:
        print("Safeguard: Newton step rejected (retained loss grew > 5x); fine-tuning from biased model.")
    pA = uc.adam(pN, lambda q: uc.mse_loss(q, Xcln, Tcln), a.ft_iters, 1e-3, [(0.7, 2e-4)]) if a.ft_iters else pN

    mseB, mseR, mseA = (uc.test_mse(q, Xt, Tt) for q in (pB, pR, pA))
    err_red = (mseB - mseA) / mseB * 100
    print(f'\n=== Unlearning on real dataset "{a.csv}" ({len(xcols)} features, {n_tot} training points, '
          f"{int(rm.sum())} removed) ===")
    print(f"Clean/Retrained MSE : {mseR:.3e}")
    print(f"Biased MSE          : {mseB:.3e}")
    print(f"Unlearned MSE       : {mseA:.3e}  (error reduction {err_red:.1f}% vs biased)")
    print(f"Newton step accepted: {int(accepted)}")
    os.makedirs(a.out, exist_ok=True)
    fn = os.path.join(a.out, "real_data_unlearning.json")
    with open(fn, "w") as f:
        json.dump(dict(mseR=mseR, mseB=mseB, mseA=mseA, errRed=err_red, xcols=xcols,
                       stepAccepted=bool(accepted)), f, indent=2)
    print(f"Saved {fn}")


if __name__ == "__main__":
    main()
