import numpy as np
from blg_model_builder.DataLoader import load_data_for_model

bf = "best_fit_params/POD_energy_61_reg1e-12_8bb97b2162397248_best_fit_params.npz"
d = np.load(bf, allow_pickle=True)
print("files", d.files)
params = np.asarray(d["params"], dtype=float)
print("params", params.shape)
yp = d["ypred_bestfit"]
print("ypred type", type(yp), "shape", np.shape(yp), "dtype", getattr(yp, "dtype", None))
yp = np.asarray(yp, dtype=float).ravel()
print("ypred size", yp.size)

xtr, xte, x, ytr, yte, y = load_data_for_model("POD_energy", supercells=1)
yt_tr = np.asarray(ytr["energy"], dtype=float).ravel()
yt_te = np.asarray(yte["energy"], dtype=float).ravel()
yt_all = np.asarray(y["energy"], dtype=float).ravel()
nat_tr = np.array([len(a) for a in xtr["energy"]], float)
nat_te = np.array([len(a) for a in xte["energy"]], float)
nat_all = np.array([len(a) for a in x["energy"]], float)
print("sizes train/test/all", yt_tr.size, yt_te.size, yt_all.size)

# try match ypred to train / all / test
for name, yt, nat in [("train", yt_tr, nat_tr), ("test", yt_te, nat_te), ("all", yt_all, nat_all)]:
    if yp.size != yt.size:
        print(name, "size mismatch", yp.size, yt.size)
        continue
    err = yp - yt
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    e = err / nat
    print(f"cached ypred vs {name}: MAE={mae:.6g} RMSE={rmse:.6g}  per-atom MAE={float(np.mean(np.abs(e))):.6g} RMSE={float(np.sqrt(np.mean(e**2))):.6g}")
