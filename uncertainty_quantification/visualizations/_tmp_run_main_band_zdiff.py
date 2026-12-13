#!/usr/bin/env python3
"""One-off: occupied flat-band width z/Δ for main POD15 M9W6 config."""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
UQ_DIR = HERE.parent
sys.path.insert(0, str(HERE))
os.chdir(UQ_DIR)

from plot_tblg_bands import (  # noqa: E402
    DEFAULT_ARPES_BANDWIDTH_CSV,
    REPO_ROOT,
    BandConfigGroup,
    _RE_THETA_DIR,
    collect_per_sample_observables,
    compute_twist_band_metrics,
    group_npz_files,
    load_arpes_bandwidth_csv,
    parse_theta_from_dir,
    plot_twist_angle_summaries,
    stack_ensemble,
)


def main() -> int:
    cfg = BandConfigGroup(
        model_name="POD_energy_POD_index_15_8bb97b2162397248",
        temperature_label="0.1",
        tb_label="ACSF_hoppings_sk_M_9_W_6_tbT0.25",
        config_dir=Path(
            "bands/propagation/POD_energy_POD_index_15_8bb97b2162397248/"
            "T0.1/ACSF_hoppings_sk_M_9_W_6_tbT0.25"
        ),
    )
    arpes_path = Path(DEFAULT_ARPES_BANDWIDTH_CSV)
    if not arpes_path.is_file():
        arpes_path = REPO_ROOT / "data" / arpes_path.name
    arpes = load_arpes_bandwidth_csv(arpes_path)
    print(f"ARPES points: {len(arpes)}", flush=True)

    stats = []
    theta_dirs = sorted(
        (
            d for d in cfg.config_dir.iterdir()
            if d.is_dir() and _RE_THETA_DIR.match(d.name)
        ),
        key=lambda d: parse_theta_from_dir(d) or 0.0,
    )
    for theta_dir in theta_dirs:
        theta = parse_theta_from_dir(theta_dir)
        npz = sorted(theta_dir.glob("sample*.npz")) or sorted(theta_dir.glob("*.npz"))
        groups = group_npz_files(npz)
        if not groups:
            print(f"  θ={theta:g}°  no groups", flush=True)
            continue
        members = max(groups.values(), key=len)
        data = stack_ensemble(members)
        if data is None:
            print(f"  θ={theta:g}°  stack failed", flush=True)
            continue
        st = compute_twist_band_metrics(data, theta_deg=float(theta))
        stats.append(st)
        print(
            f"  θ={theta:g}°  n={data['n_loaded']}  "
            f"ΔE_occ={st.occupied_bandwidth_mean:.4f}"
            f"±{st.occupied_bandwidth_std:.4f} eV",
            flush=True,
        )

    thetas, vf, bw = collect_per_sample_observables(cfg)
    plot_twist_angle_summaries(
        cfg,
        stats,
        dpi=150,
        thetas=thetas,
        v_f_samples=vf,
        bandwidth_samples=bw,
        arpes_points=arpes,
    )
    print("done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
