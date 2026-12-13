import glob, os
patterns = [
    "best_fit_params/*8bb97b*",
    "best_fit_params/*POD*15*",
    "best_fit_params/*ACSF_hoppings_sk_M_9_W_6*",
    "best_fit_params/ACSF_hoppings_sk*",
]
for p in patterns:
    hits = sorted(glob.glob(p))
    print(p, len(hits))
    for h in hits[:15]:
        print(" ", h)
