#!/usr/bin/env python3
"""Where z_i in exp(-i p_z z_i) comes from, and how much its spread matters."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from ase.io import read as ase_read

HERE = Path(__file__).resolve().parent
UQ = HERE.parent
os.chdir(UQ)
sys.path.insert(0, str(UQ))

MEAN = UQ / "bands/arpes_band_gap/mean_relaxed_theta2.88.xyz"
SAMPLE = sorted(
    (UQ / "trajectories/relaxation/POD_energy_POD_index_15_8bb97b2162397248"
        / "T0.1/theta2.88deg").glob("*_sample0000.traj")
)[0]
PZ = 5.0


def report(name, atoms):
    pos = np.asarray(atoms.get_positions(), dtype=float)
    z = pos[:, 2]                      # <-- this is exactly what the code uses
    cell_z = float(np.asarray(atoms.get_cell())[2, 2])
    zmid = 0.5 * (z.min() + z.max())
    bot, top = z[z < zmid], z[z >= zmid]
    print(f"\n=== {name} ===")
    print(f"  natoms={len(z)}  cell_z={cell_z:.3f} A  (slab + vacuum)")
    print(f"  z range          : {z.min():.4f} .. {z.max():.4f} A")
    print(f"  slab centre      : {z.mean():.4f} A   "
          f"(arbitrary: a global shift cancels in |A|^2)")
    for lab, zl in (("bottom", bot), ("top", top)):
        print(f"  {lab:6s}: n={len(zl):4d}  mean={zl.mean():.4f}  "
              f"min={zl.min():.4f}  max={zl.max():.4f}  "
              f"std={zl.std():.4f}  peak-to-peak={np.ptp(zl):.4f} A")
    c = float(top.mean() - bot.mean())
    print(f"  interlayer spacing c = {c:.4f} A")
    print(f"  --- phases at p_z = {PZ:g} A^-1 ---")
    print(f"  interlayer phase  p_z*c            = {PZ*c:8.3f} rad "
          f"= {np.degrees(PZ*c) % 360:6.1f} deg (mod 360)")
    for lab, zl in (("bottom", bot), ("top", top)):
        print(f"  corrugation phase p_z*ptp({lab:6s}) = "
              f"{PZ*np.ptp(zl):8.3f} rad = {np.degrees(PZ*np.ptp(zl)):6.1f} deg")
    # How coherent is each layer's phase factor?  |<e^{-i pz z}>| over the layer.
    for lab, zl in (("bottom", bot), ("top", top)):
        coh = abs(np.mean(np.exp(-1j * PZ * (zl - zl.mean()))))
        print(f"  layer coherence   |<e^-i pz dz>| {lab:6s} = {coh:.4f}  "
              f"(1.0 = perfectly flat layer)")


def main() -> None:
    report("mean relaxed structure (used for the ARPES runs)",
           ase_read(str(MEAN), index=-1))
    report(f"single sample: {SAMPLE.name}", ase_read(str(SAMPLE), index=-1))


if __name__ == "__main__":
    main()
