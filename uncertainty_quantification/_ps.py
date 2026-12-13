import os
print("procs:")
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().decode().replace("\0", " ")
    except Exception:
        continue
    if "train_test_errors" in cmd or "run_MCMC" in cmd:
        print(pid, cmd[:160])
