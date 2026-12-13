"""Fast train/test MAE/RMSE without full get_MCMC_inputs where possible."""
from __future__ import annotations

import os
import pickle
import numpy as np

from blg_model_builder.DataLoader import load_data_for_model
from blg_model_builder.tb_models import get_acsf_hoppings_sk
from blg_model_builder.model_fit import get_prediction


def metrics(y_true, y_pred, *, nat=None, name=""):
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    print(f"{name}: MAE={mae:.6g}  RMSE={rmse:.6g}  n={y_true.size}", flush=True)
    if nat is not None:
        nat = np.asarray(nat, dtype=float).ravel()
        e = err / nat
        print(
            f"{name} per-atom: MAE={float(np.mean(np.abs(e))):.6g}  "
            f"RMSE={float(np.sqrt(np.mean(e ** 2))):.6g} eV/atom",
            flush=True,
        )
    return mae, rmse


def flat_hop(y):
    if isinstance(y, list):
        return np.concatenate([np.asarray(b, dtype=float).ravel() for b in y])
    return np.asarray(y, dtype=float).ravel()


def acsf_sk():
    print("\n=== ACSF_hoppings_sk_M_9_W_6 ===", flush=True)
    xtr, xte, x, ytr, yte, y = load_data_for_model(
        "ACSF_hoppings_sk", M=9, W=6, data_split_seed=42
    )
    d = np.load("best_fit_params/ACSF_hoppings_sk_M_9_W_6_best_fit_params.npz", allow_pickle=True)
    params = np.asarray(d["params"], dtype=float)
    print("n_params", params.size, flush=True)

    def pred(xlist):
        return flat_hop(get_prediction(get_acsf_hoppings_sk, xlist, params))

    metrics(flat_hop(ytr["hopping"]), pred(xtr["hopping"]), name="train")
    metrics(flat_hop(yte["hopping"]), pred(xte["hopping"]), name="test")

    # also report cached ypred if present
    if "ypred_bestfit" in d.files:
        try:
            yp = flat_hop(d["ypred_bestfit"])
            yt = flat_hop(ytr["hopping"])
            if yp.size == yt.size:
                metrics(yt, yp, name="train(cached ypred)")
        except Exception as e:
            print("cached ypred skip", e, flush=True)


def pod_from_ensemble_and_calc():
    print("\n=== POD_energy_POD_index_15_8bb97b2162397248 ===", flush=True)
    model = "POD_energy_POD_index_15_8bb97b2162397248"
    # Prefer a mid/high-T ensemble that exists; use mean for reference, but also
    # evaluate best-fit params via get_MCMC_inputs calculator_only=False carefully.
    pkls = sorted(
        __import__("glob").glob(f"ensembles/{model}/{model}_ensemble_T_*.pkl")
    )
    print("n ensembles", len(pkls), flush=True)
    if not pkls:
        raise SystemExit("no POD ensembles")

    # Use T closest to 0.1 or first available for structure of y; best-fit eval below
    path = pkls[0]
    for p in pkls:
        if "_T_0.1.pkl" in p or p.endswith("_T_0.1.pkl"):
            path = p
            break
    print("loading", path, flush=True)
    with open(path, "rb") as f:
        ens = pickle.load(f)

    def energy_1d(y):
        if isinstance(y, list):
            return np.asarray([float(np.asarray(v).ravel()[0]) for v in y], dtype=float)
        return np.asarray(y, dtype=float).ravel()

    # Test errors from ensemble mean (not best-fit) — printed separately
    yp = ens.get("ypred_samples_test") or ens.get("ypred_samples")
    yd = ens.get("ydata_test") or ens.get("ydata")
    xd = ens.get("xdata_test") or ens.get("xdata")
    Y = np.asarray(yp["energy"], dtype=float)
    yte = energy_1d(yd["energy"])
    mu = Y.mean(axis=0) if Y.ndim == 2 else Y
    nat_te = None
    if isinstance(xd, dict) and isinstance(xd.get("energy"), list) and len(xd["energy"]) == yte.size:
        nat_te = np.array([len(a) for a in xd["energy"]], dtype=float)
    print("ensemble-mean on TEST split (for reference):", flush=True)
    metrics(yte, mu[: yte.size], nat=nat_te, name="test(ensemble-mean)")

    # Best-fit evaluation via calculator
    print("Evaluating best-fit with get_MCMC_inputs ...", flush=True)
    from blg_model_builder.get_MCMC_inputs import get_MCMC_inputs

    calc, xtr, xte, x, ytr, yte_d, y, ypred, params, bounds = get_MCMC_inputs(model)
    yt_tr = energy_1d(ytr["energy"])
    yt_te = energy_1d(yte_d["energy"])
    nat_tr = np.array([len(a) for a in xtr["energy"]], dtype=float)
    nat_te = np.array([len(a) for a in xte["energy"]], dtype=float)

    # train from cache or recompute
    yp_tr = None
    if "energy" in ypred:
        try:
            yp_tr = energy_1d(ypred["energy"])
            if yp_tr.size != yt_tr.size:
                yp_tr = None
        except Exception:
            yp_tr = None
    if yp_tr is None:
        raw = get_prediction(calc["energy"], xtr["energy"], params["energy"])
        if isinstance(raw, tuple):
            raw = raw[0]
        yp_tr = energy_1d(raw)
    raw_te = get_prediction(calc["energy"], xte["energy"], params["energy"])
    if isinstance(raw_te, tuple):
        raw_te = raw_te[0]
    yp_te = energy_1d(raw_te)

    print("best-fit:", flush=True)
    metrics(yt_tr, yp_tr, nat=nat_tr, name="train")
    metrics(yt_te, yp_te, nat=nat_te, name="test")


if __name__ == "__main__":
    acsf_sk()
    pod_from_ensemble_and_calc()
