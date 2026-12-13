import os, glob
log = "uncertainty_quantification/_run_letb_mcmc_extra.log"
ens = "uncertainty_quantification/ensembles/LETB"
# paths relative to repo - script run from uq dir via conda
log = "_run_letb_mcmc_extra.log"
ens = "ensembles/LETB"
print("log lines", sum(1 for _ in open(log)) if os.path.isfile(log) else 0)
print("ensembles for 3,4,5,7,10,15:")
for tw in (3, 4, 5, 7, 10, 15, "3.0", "4.0", "5.0", "7.0", "10.0", "15.0"):
    matches = glob.glob(f"{ens}/LETB_ensemble_T_{tw}.pkl")
    if matches:
        print(" ", matches[0])
n = 0
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode().replace("\0", " ")
    except Exception:
        continue
    if "run_MCMC.py -m LETB" in cmd:
        n += 1
        print("running", pid, cmd[:100])
print("n_mcmc", n)
if os.path.isfile(log):
    print("--- log tail ---")
    lines = open(log).read().splitlines()
    print("\n".join(lines[-15:]))
