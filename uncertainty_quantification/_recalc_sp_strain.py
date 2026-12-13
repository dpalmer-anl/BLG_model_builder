#!/usr/bin/env python3
"""Recalculate SP-averaged γ_max, s_xy, s_yx; checkpoint CSV/plots per θ."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

UQ = Path(__file__).resolve().parent
os.chdir(UQ)
sys.path.insert(0, str(UQ))

from visualizations.plot_tblg_cross_section_ensemble import (
    DEFAULT_FMAX_MAX,
    discover_ensemble_groups,
    expand_trajectory_path_patterns,
    read_initial_and_relaxed_frames,
    _passes_fmax_gate,
)
from visualizations.plot_tblg_strain_fields_twist import (
    SMOOTH_SIGMA,
    AngleStrainStats,
    METRIC_KEYS,
    build_stacking_field,
    region_averaged_strain,
    smooth_vector_field,
    strain_fields,
    write_metrics_csv,
    write_strain_figures,
    _mean_std,
)


def _sp_strain_one(args) -> Optional[Tuple[float, float, float]]:
    traj_path, theta_deg, fmax_max, smooth_sigma = args
    try:
        initial, relaxed = read_initial_and_relaxed_frames(Path(traj_path))
        if not _passes_fmax_gate(relaxed, Path(traj_path), fmax_max=fmax_max):
            return None
        field = build_stacking_field(
            initial, relaxed, float(theta_deg), compute_twist=False
        )
        xy = field.xy
        cell_xy = field.cell_xy
        u_rec = field.u_inter - field.u_inter_init
        Minv = np.linalg.inv(field.M)
        f = (Minv @ u_rec.T).T
        f -= np.round(f)
        u_rec = (field.M @ f.T).T
        u_s = smooth_vector_field(xy, u_rec, cell_xy, sigma=smooth_sigma)
        strain = strain_fields(xy, u_s, cell_xy)
        st = region_averaged_strain(xy, field.labels, cell_xy, strain, field.M)
        return st["gamma_max"], st["s_xy"], st["s_yx"]
    except Exception as exc:
        print(f"  skip {traj_path}: {exc}", flush=True)
        return None


def load_existing_csv(path: Path) -> Dict[float, AngleStrainStats]:
    out: Dict[float, AngleStrainStats] = {}
    if not path.is_file():
        return out
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            th = float(row["theta_deg"])
            st = AngleStrainStats(theta=th, n=int(float(row.get("n", 0))))
            for k, v in row.items():
                if k in ("theta_deg", "n"):
                    continue
                if k.endswith("_mean"):
                    st.mean[k[: -len("_mean")]] = float(v)
                elif k.endswith("_std"):
                    st.std[k[: -len("_std")]] = float(v)
            out[th] = st
    return out


def main() -> int:
    traj_root = (
        "trajectories/relaxation/POD_energy_POD_index_15_8bb97b2162397248"
    )
    # Single worker avoids WSL OOM / BrokenProcessPool.
    n_workers = 1
    max_samples = 40
    if "--max-samples" in sys.argv:
        i = sys.argv.index("--max-samples")
        max_samples = int(sys.argv[i + 1])
    if "--all-samples" in sys.argv:
        max_samples = None

    roots = expand_trajectory_path_patterns([traj_root], base_dir=UQ)
    groups = sorted(discover_ensemble_groups(roots), key=lambda g: g.twist_angle)
    if not groups:
        print("No ensembles found", file=sys.stderr)
        return 1

    out_dir = groups[0].directory.parent
    csv_path = out_dir / "strain_field_metrics_vs_twist.csv"
    existing = load_existing_csv(csv_path)
    stats_by_theta: Dict[float, AngleStrainStats] = dict(existing)

    for g in groups:
        paths = list(g.trajectory_paths)
        if max_samples is not None:
            paths = paths[: int(max_samples)]
        theta = float(g.twist_angle)
        prior = stats_by_theta.get(theta)
        # Resume: skip θ already finished at this sample budget
        if (
            prior is not None
            and max_samples is not None
            and int(prior.n) >= int(max_samples)
            and np.isfinite(prior.mean.get("gamma_max", np.nan))
        ):
            print(
                f"θ={theta:g}°  skip (already n={prior.n})",
                flush=True,
            )
            continue
        print(
            f"θ={theta:g}°  {len(paths)} traj(s)  SP-strain "
            f"(sequential) …",
            flush=True,
        )
        gammas: List[float] = []
        sxys: List[float] = []
        syxs: List[float] = []
        for i, p in enumerate(paths):
            r = _sp_strain_one(
                (str(p), theta, float(DEFAULT_FMAX_MAX), float(SMOOTH_SIGMA))
            )
            if r is not None:
                gammas.append(r[0])
                sxys.append(r[1])
                syxs.append(r[2])
            if (i + 1) % 10 == 0 or (i + 1) == len(paths):
                print(
                    f"    {i+1}/{len(paths)}  kept={len(gammas)}",
                    flush=True,
                )

        st = stats_by_theta.get(theta, AngleStrainStats(theta=theta))
        n_strain = len(gammas)
        st.n = max(int(st.n), n_strain) if st.mean else n_strain
        # Prefer strain-sample count for this recalculation
        st.n = n_strain
        for key, vals in (
            ("gamma_max", gammas),
            ("s_xy", sxys),
            ("s_yx", syxs),
        ):
            mean, std, n = _mean_std(vals)
            st.mean[key] = mean
            st.std[key] = std
            print(f"    {key}: {mean:.6g} ± {std:.6g}  (n={n})", flush=True)
        # Ensure other metric keys exist
        for k in METRIC_KEYS:
            st.mean.setdefault(k, float("nan"))
            st.std.setdefault(k, float("nan"))
        stats_by_theta[theta] = st

        stats_list = sorted(stats_by_theta.values(), key=lambda s: s.theta)
        write_metrics_csv(stats_list, csv_path)
        write_strain_figures(stats_list, out_dir, dpi=150)
        print(f"  checkpoint → {csv_path.name}", flush=True)

    print("Done.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
