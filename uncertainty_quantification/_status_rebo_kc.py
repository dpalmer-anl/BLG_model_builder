"""Check REBO+KC best-fit / ensembles / running MCMC."""
import glob
import os

model = "REBO+Kolmogorov_Crespi"
print("cwd", os.getcwd())
bf = sorted(glob.glob("best_fit_params/*REBO*")) + sorted(glob.glob("best_fit_params/*Kolmogorov*"))
print("best_fit matches:")
for p in bf:
    print(" ", p)
ens = sorted(glob.glob(f"ensembles/{model}/*.pkl"))
print(f"ensembles ({len(ens)}):")
for p in ens:
    print(" ", os.path.basename(p))
n = 0
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode().replace("\0", " ")
    except Exception:
        continue
    if "run_MCMC.py" in cmd and "REBO" in cmd:
        n += 1
        print("running", pid, cmd[:140])
print("n_rebo_mcmc", n)
