"""POD + ACSF train/test MAE/RMSE with correct POD hyperparams/hash."""
from __future__ import annotations

import numpy as np
from blg_model_builder.DataLoader import load_data_for_model
from blg_model_builder.get_MCMC_inputs import get_MCMC_inputs
from blg_model_builder.model_fit import get_prediction
from blg_model_builder.tb_models import get_acsf_hoppings_sk


def flat_hop(y):
    if isinstance(y, list):
        return np.concatenate([np.asarray(b, float).ravel() for b in y])
    return np.asarray(y, float).ravel()


def energy_1d(y):
    if isinstance(y, (list, tuple)):
        return np.asarray([float(np.asarray(v).ravel()[0]) for v in y], float)
    return np.asarray(y, float).ravel()


def report_energy(name, yt, yp, nat):
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    e = err / nat
    print(
        f"{name}: MAE={mae:.6g} eV  RMSE={rmse:.6g} eV  n={yt.size}\n"
        f"  per-atom: MAE={float(np.mean(np.abs(e))):.6g}  "
        f"RMSE={float(np.sqrt(np.mean(e ** 2))):.6g} eV/atom",
        flush=True,
    )


def report_hop(name, yt, yp):
    err = yp - yt
    print(
        f"{name}: MAE={float(np.mean(np.abs(err))):.6g}  "
        f"RMSE={float(np.sqrt(np.mean(err ** 2))):.6g}  n={yt.size}",
        flush=True,
    )


# ── ACSF (already computed earlier; recompute for a self-contained answer) ──
print("=== ACSF_hoppings_sk_M_9_W_6 ===", flush=True)
xtr, xte, x, ytr, yte, y = load_data_for_model("ACSF_hoppings_sk", M=9, W=6)
d = np.load("best_fit_params/ACSF_hoppings_sk_M_9_W_6_best_fit_params.npz", allow_pickle=True)
p = np.asarray(d["params"], float)
yp_tr = flat_hop(get_prediction(get_acsf_hoppings_sk, xtr["hopping"], p))
yp_te = flat_hop(get_prediction(get_acsf_hoppings_sk, xte["hopping"], p))
report_hop("train", flat_hop(ytr["hopping"]), yp_tr)
report_hop("test", flat_hop(yte["hopping"]), yp_te)

# ── POD ──
print("\n=== POD_energy_POD_index_15_8bb97b2162397248 ===", flush=True)
bf = "best_fit_params/POD_energy_61_reg1e-12_8bb97b2162397248_best_fit_params.npz"
d = np.load(bf, allow_pickle=True)
hp_keys = [
    "bessel_polynomial_degree",
    "inverse_polynomial_degree",
    "twobody_number_radial_basis_functions",
    "threebody_number_radial_basis_functions",
    "threebody_angular_degree",
    "fourbody_number_radial_basis_functions",
    "fourbody_angular_degree",
    "fivebody_number_radial_basis_functions",
    "fivebody_angular_degree",
    "sixbody_number_radial_basis_functions",
    "sixbody_angular_degree",
    "sevenbody_number_radial_basis_functions",
    "sevenbody_angular_degree",
]
pod_hp = {"species": ["C"]}
for k in hp_keys:
    pod_hp[k] = int(np.asarray(d[k]).ravel()[0])

model = "POD_energy_POD_index_15_8bb97b2162397248"
print("Calling get_MCMC_inputs with hash-matched hyperparams ...", flush=True)
calc, xtr, xte, x, ytr, yte, y, ypred, params, bounds = get_MCMC_inputs(
    model,
    pod_hyperparams=pod_hp,
    pod_hash="8bb97b2162397248",
    pod_cutoff=6.0,
    regularization=1e-12,
)

yt_tr = energy_1d(ytr["energy"])
yt_te = energy_1d(yte["energy"])
nat_tr = np.array([len(a) for a in xtr["energy"]], float)
nat_te = np.array([len(a) for a in xte["energy"]], float)

yp_tr = energy_1d(ypred["energy"])
if yp_tr.size != yt_tr.size:
    raw = get_prediction(calc["energy"], xtr["energy"], params["energy"])
    if isinstance(raw, tuple):
        raw = raw[0]
    yp_tr = energy_1d(raw)

raw_te = get_prediction(calc["energy"], xte["energy"], params["energy"])
if isinstance(raw_te, tuple):
    raw_te = raw_te[0]
yp_te = energy_1d(raw_te)

report_energy("train", yt_tr, yp_tr, nat_tr)
report_energy("test", yt_te, yp_te, nat_te)
print("n_params", np.asarray(params["energy"]).size, flush=True)
