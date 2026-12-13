#!/usr/bin/env python3
"""
REBO + Kolmogorov–Crespi (full) TBLG relaxation via LAMMPS CG.

Mirrors ``twisted-graphene-geometry-optimization/models/full_kc_scripts``:

* ``pair_style hybrid/overlay kolmogorov/crespi/full 10.0 0 rebo``
* ``CH.rebo`` (intralayer) + ``CH_taper.txt`` (interlayer KC)
* ``atom_style full`` with layer molecule IDs and **two atom types**
  (type 1 = bottom, type 2 = top), as in ``minimize_in.md``

Optimizer (this module): ``min_style cg`` with ``min_modify norm max``,
``etol = 0``, ``ftol = 1e-4`` so convergence is max per-atom |F| ≤ 1e-4 eV/Å.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io.trajectory import Trajectory

HERE = Path(__file__).resolve().parent
DEFAULT_POT_DIR = HERE / "potentials" / "rebo_kc"
DEFAULT_REBO = DEFAULT_POT_DIR / "CH.rebo"
DEFAULT_KC = DEFAULT_POT_DIR / "CH_taper.txt"

DEFAULT_ETOL = 0.0
DEFAULT_FTOL = 1e-4
DEFAULT_MAXITER = 20_000
DEFAULT_MAXEVAL = 20_000


def tag_layers_for_rebo_kc(atoms: Atoms) -> Atoms:
    """
    Assign mol-id and LAMMPS types by z midplane (bottom=1, top=2).

    Same convention as ``full_kc_scripts/minimize_in.md``.
    """
    out = atoms.copy()
    pos = np.asarray(out.get_positions(wrap=False), dtype=float)
    z = pos[:, 2]
    mid = 0.5 * (float(z.min()) + float(z.max()))
    top = z > mid
    mol = np.ones(len(out), dtype=np.int32)
    mol[top] = 2
    types = np.ones(len(out), dtype=np.int32)
    types[top] = 2
    out.set_array("mol-id", mol)
    out.set_array("type", types)
    masses = np.full(len(out), 12.01, dtype=float)
    masses[top] = 12.02
    out.set_masses(masses)
    return out


def _write_data_file(atoms: Atoms, path: Path) -> None:
    tagged = tag_layers_for_rebo_kc(atoms)
    from blg_model_builder.lammpsdata import write_lammps_data

    with open(path, "w", encoding="ascii") as fd:
        write_lammps_data(
            fd,
            tagged,
            atom_style="full",
            masses=True,
            bonds=False,
            velocities=False,
        )


def relax_rebo_kc(
    atoms: Atoms,
    *,
    traj_path: Path,
    rebo_file: Path = DEFAULT_REBO,
    kc_file: Path = DEFAULT_KC,
    etol: float = DEFAULT_ETOL,
    ftol: float = DEFAULT_FTOL,
    maxiter: int = DEFAULT_MAXITER,
    maxeval: int = DEFAULT_MAXEVAL,
    log_path: Optional[Path] = None,
    kc_cutoff: float = 10.0,
    work_dir: Optional[Path] = None,
    n_passes: int = 40,
    require_ftol: bool = False,
) -> Atoms:
    """
    LAMMPS CG minimize with REBO+KC.

    Writes a two-frame ASE traj (initial, relaxed) with forces on the final frame.
    Restarts minimization up to ``n_passes`` times.  If CG stalls above ``ftol``,
    switches to ``min_style fire`` then back to CG.  With ``require_ftol=True``,
    raises if the final max per-atom force still exceeds ``ftol``.
    """
    from lammps import lammps

    rebo_file = Path(rebo_file).resolve()
    kc_file = Path(kc_file).resolve()
    if not rebo_file.is_file():
        raise FileNotFoundError(rebo_file)
    if not kc_file.is_file():
        raise FileNotFoundError(kc_file)

    traj_path = Path(traj_path)
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path is None:
        log_path = traj_path.with_suffix(".log")
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    initial = tag_layers_for_rebo_kc(atoms)
    own_tmpdir = work_dir is None
    tmp = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="rebo_kc_"))
    tmp.mkdir(parents=True, exist_ok=True)
    data_path = tmp / "tblg.data"
    _write_data_file(initial, data_path)

    data_s = str(data_path)
    rebo_s = str(rebo_file)
    kc_s = str(kc_file)
    log_s = str(log_path)

    lmp = lammps(cmdargs=["-screen", "none", "-log", log_s])
    try:
        cmds = [
            "units metal",
            "atom_style full",
            "atom_modify sort 0 0.0",
            f"read_data {data_s}",
            "group bottom type 1",
            "group top type 2",
            "set group bottom mol 1",
            "set group top mol 2",
            "mass 1 12.0100",
            "mass 2 12.0200",
            f"pair_style hybrid/overlay kolmogorov/crespi/full {kc_cutoff:g} 0 rebo",
            f"pair_coeff * * rebo {rebo_s} C C",
            f"pair_coeff * * kolmogorov/crespi/full {kc_s} C C",
            "neighbor 2.0 bin",
            "neigh_modify delay 0 every 1 check yes one 10000",
            "thermo_style custom step pe ke etotal press fmax fnorm",
            "thermo 10",
            "min_style cg",
            "min_modify norm max",
        ]
        for c in cmds:
            lmp.command(c)

        ftol = float(ftol)
        maxiter = int(maxiter)
        maxeval = int(maxeval)
        n_passes = max(1, int(n_passes))
        fmax = float("inf")
        prev = float("inf")
        style = "cg"
        stall = 0
        for i_pass in range(n_passes):
            lmp.command(f"minimize {float(etol)} {ftol} {maxiter} {maxeval}")
            lmp.command("run 0")
            # LAMMPS thermo ``fmax`` is a scalar component maximum.  The
            # requested convergence criterion is the maximum *per-atom force
            # norm*, which can be larger by up to sqrt(3).  Measure that
            # physical criterion directly before deciding to stop or switch
            # minimizers.
            force_now = lmp.gather_atoms("f", 1, 3)
            force_now = np.ctypeslib.as_array(force_now).reshape(int(lmp.get_natoms()), 3)
            fmax = float(np.max(np.linalg.norm(force_now, axis=1)))
            print(
                f"  REBO+KC {style} pass {i_pass + 1}: fmax={fmax:.6e} eV/Å",
                flush=True,
            )
            if fmax <= ftol * 1.01:
                break
            # Stall detection: switch CG ↔ FIRE to escape flat regions.
            if abs(fmax - prev) < 1e-12 * max(1.0, abs(prev)) or abs(fmax - prev) < 1e-10:
                stall += 1
            else:
                stall = 0
            prev = fmax
            if stall >= 2:
                style = "fire" if style == "cg" else "cg"
                lmp.command(f"min_style {style}")
                if style == "cg":
                    lmp.command("min_modify norm max")
                stall = 0
                print(f"  REBO+KC switching to min_style {style}", flush=True)

        energy = float(lmp.get_thermo("pe"))
        natoms = int(lmp.get_natoms())
        x = lmp.gather_atoms("x", 1, 3)
        pos = np.ctypeslib.as_array(x).reshape(natoms, 3).copy()
        fx = lmp.gather_atoms("f", 1, 3)
        forces = np.ctypeslib.as_array(fx).reshape(natoms, 3).copy()
        fmax = float(np.max(np.linalg.norm(forces, axis=1)))
    finally:
        lmp.close()

    relaxed = initial.copy()
    relaxed.set_positions(pos)
    relaxed.info["energy"] = energy
    relaxed.info["total_energy"] = energy
    relaxed.info["relaxation_status"] = "OK" if fmax <= ftol * 1.01 else "FTOL_NOT_MET"
    relaxed.info["relax_backend"] = "lammps"
    relaxed.info["lammps_min_style"] = "cg+fire"
    relaxed.info["frame"] = "relaxed"
    relaxed.info["fmax"] = float(fmax)
    relaxed.info["ftol"] = float(ftol)
    relaxed.calc = SinglePointCalculator(relaxed, energy=energy, forces=forces)
    print(
        f"  REBO+KC done: E={energy:.6f}  E/atom={energy / natoms:.6f}  "
        f"fmax={fmax:.6e} eV/Å  (ftol={ftol:.0e})",
        flush=True,
    )
    if require_ftol and fmax > ftol * 1.01:
        raise RuntimeError(
            f"REBO+KC relaxation did not reach ftol={ftol:g} eV/Å "
            f"(final fmax={fmax:.6e} eV/Å)"
        )

    init_frame = initial.copy()
    init_frame.info["frame"] = "initial"
    init_frame.calc = None
    with Trajectory(str(traj_path), "w") as traj:
        traj.write(init_frame)
        traj.write(relaxed)

    if own_tmpdir:
        pass
    return relaxed


def potential_energy_rebo_kc(
    atoms: Atoms,
    *,
    rebo_file: Path = DEFAULT_REBO,
    kc_file: Path = DEFAULT_KC,
    kc_cutoff: float = 10.0,
    log_path: Optional[Path] = None,
    work_dir: Optional[Path] = None,
) -> float:
    """Single-point total energy (eV) with REBO+KC (no minimization)."""
    from lammps import lammps

    rebo_file = Path(rebo_file).resolve()
    kc_file = Path(kc_file).resolve()
    if not rebo_file.is_file():
        raise FileNotFoundError(rebo_file)
    if not kc_file.is_file():
        raise FileNotFoundError(kc_file)

    own_tmpdir = work_dir is None
    tmp = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="rebo_kc_e_"))
    tmp.mkdir(parents=True, exist_ok=True)
    data_path = tmp / "struct.data"
    _write_data_file(atoms, data_path)

    if log_path is None:
        log_path = tmp / "energy.log"
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    lmp = lammps(cmdargs=["-screen", "none", "-log", str(log_path)])
    try:
        for c in (
            "units metal",
            "atom_style full",
            "atom_modify sort 0 0.0",
            f"read_data {data_path}",
            "group bottom type 1",
            "group top type 2",
            "set group bottom mol 1",
            "set group top mol 2",
            "mass 1 12.0100",
            "mass 2 12.0200",
            f"pair_style hybrid/overlay kolmogorov/crespi/full {kc_cutoff:g} 0 rebo",
            f"pair_coeff * * rebo {rebo_file} C C",
            f"pair_coeff * * kolmogorov/crespi/full {kc_file} C C",
            "neighbor 2.0 bin",
            "neigh_modify delay 0 every 1 check yes one 10000",
            "thermo_style custom step pe",
            "thermo 1",
            "run 0",
        ):
            lmp.command(c)
        energy = float(lmp.get_thermo("pe"))
    finally:
        lmp.close()
        if own_tmpdir:
            try:
                for child in tmp.iterdir():
                    child.unlink(missing_ok=True)
                tmp.rmdir()
            except OSError:
                pass
    return energy


def evaluate_rebo_kc_energies(
    atoms_list,
    *,
    rebo_file: Path = DEFAULT_REBO,
    kc_file: Path = DEFAULT_KC,
    kc_cutoff: float = 10.0,
) -> np.ndarray:
    """Total energies (eV) for a sequence of ASE structures."""
    out = np.empty(len(atoms_list), dtype=float)
    with tempfile.TemporaryDirectory(prefix="rebo_kc_batch_") as td:
        td_path = Path(td)
        for i, atoms in enumerate(atoms_list):
            out[i] = potential_energy_rebo_kc(
                atoms,
                rebo_file=rebo_file,
                kc_file=kc_file,
                kc_cutoff=kc_cutoff,
                work_dir=td_path / f"frame_{i:04d}",
            )
            if (i + 1) % 25 == 0 or i + 1 == len(atoms_list):
                print(
                    f"  REBO+KC energies: {i + 1}/{len(atoms_list)}",
                    flush=True,
                )
    return out


def smoke_test_rebo_kc(
    rebo_file: Path = DEFAULT_REBO,
    kc_file: Path = DEFAULT_KC,
) -> float:
    """Energy on a tiny AB bilayer; raises if REBO/KC are unavailable."""
    a = 2.46
    cell = np.array(
        [[a, 0.0, 0.0], [-a / 2, a * np.sqrt(3) / 2, 0.0], [0.0, 0.0, 40.0]]
    )
    bas = np.array([[0.0, 0.0], [0.0, a / np.sqrt(3)]])
    pos = []
    for dz in (0.0, 3.4):
        for b in bas:
            pos.append([b[0], b[1], 20.0 + dz])
    atoms = Atoms("C4", positions=pos, cell=cell, pbc=True)
    return potential_energy_rebo_kc(atoms, rebo_file=rebo_file, kc_file=kc_file)


if __name__ == "__main__":
    os.chdir(HERE)
    print("smoke E", smoke_test_rebo_kc())
