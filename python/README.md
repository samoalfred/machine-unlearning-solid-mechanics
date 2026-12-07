# Python (PyTorch) port of the core pipeline

A Python port of the three core MATLAB scripts. The MATLAB code remains the reference
implementation used for every number in the paper.

| Python | MATLAB original | What it does |
|---|---|---|
| `unlearning_core.py` | shared helpers | MLP, Adam, Hessian-vector products, power iteration, damped CG, Newton step, 5x safeguard |
| `algorithm2_ff.py` | `main/algorithm2_ff.m` | Case studies 1-4 (feedforward surrogates) |
| `algorithm2_pinn.py` | `main/algorithm2_pinn.m` | Case studies 5-6 (linear-elastic and Neo-Hookean PINNs) |
| `real_data_unlearning.py` | `template/real_data_unlearning.m` | Run the method on your own CSV dataset |

## Install and run

```bash
pip install -r requirements.txt
cd python
python algorithm2_ff.py                    # CS1-CS4, 10 seeds
python algorithm2_ff.py --cases 1 --seeds 3
python algorithm2_pinn.py                  # CS5-CS6, 5 seeds
python real_data_unlearning.py my_data.csv # your own data (see the docstring for the CSV format)
```

Results (JSON) and figures go to `results/` (change with `--out`).

## Notes

- Same architectures, iteration counts, learning-rate schedules, damping
  (gamma = 1e-3 * lambda_max), CG settings and data generators as the MATLAB code,
  in double precision.
- The random number generators differ from MATLAB's, so results agree statistically
  rather than digit-for-digit.
- `algorithm2_ff.py` and `algorithm2_pinn.py` follow the MATLAB scripts and do not apply
  the 5x retained-loss safeguard unless you pass `--safeguard`. `real_data_unlearning.py`
  always applies it.
- The scripts run every seed in one go; the MATLAB scripts' checkpoint/resume logic was
  not ported.
- Samples are rows here (N x d); the MATLAB code stores them as columns.
