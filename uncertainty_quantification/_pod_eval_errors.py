"""POD train/test errors via calculator_only runtime + DataLoader."""
from __future__ import annotations

import numpy as np
from blg_model_builder.DataLoader import load_data_for_model
from blg_model_builder.get_MCMC_inputs import get_MCMC_inputs, get_uq_lammps_runtime
from blg_model_builder.model_fit import get_prediction

MODEL = "POD_energy_POD_index_15_8bb97b2162397248"


def metrics(y_true, y_pred, nat, name):
    y_true = np.asarray(y_true, float).ravel()
    y_pred = np.asarray(y_pred, float).ravel()
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    e = err / np.asarray(nat, float)
    print(
        f"{name}: MAE={mae:.6g} eV  RMSE={rmse:.6g} eV  n={y_true.size}\n"
        f"  per-atom: MAE={float(np.mean(np.abs(e))):.6g}  "
        f"RMSE={float(np.sqrt(np.mean(e ** 2))):.6g} eV/atom",
        flush=True,
    )


print("Building calculator_only ...", flush=True)
get_MCMC_inputs(MODEL, calculator_only=True)
rt = get_uq_lammps_runtime()
calc = rt["calc_obj"]
params = calc.get_parameters()
print("n_params", params.size, flush=True)

print("Loading data ...", flush=True)
xtr, xte, x, ytr, yte, y = load_data_for_model("POD_energy", supercells=1)
yt_tr = np.asarray(ytr["energy"], float).ravel()
yt_te = np.asarray(yte["energy"], float).ravel()
nat_tr = np.array([len(a) for a in xtr["energy"]], float)
nat_te = np.array([len(a) for a in xte["energy"]], float)

print("Evaluating train ...", flush=True)
raw_tr = get_prediction(calc, xtr["energy"], params)
if isinstance(raw_tr, tuple):
    raw_tr = raw_tr[0]
yp_tr = np.asarray(raw_tr, float).ravel()

print("Evaluating test ...", flush=True)
raw_te = get_prediction(calc, xte["energy"], params)
if isinstance(raw_te, tuple):
    raw_te = raw_te[0]
yp_te = np.asarray(raw_te, float).ravel()

print(f"\n=== {MODEL} best-fit ===", flush=True)
metrics(yt_tr, yp_tr, nat_tr, "train")
metrics(yt_te, yp_te, nat_te, "test")
