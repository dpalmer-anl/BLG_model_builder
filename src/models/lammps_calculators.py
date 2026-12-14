"""
lammps_calculators.py — ASE-compatible calculators using the LAMMPS Python module.

Classes
-------
LammpsCalculatorBase              structure I/O, single-point / batch evaluation, relaxation
PODLammpsCalculator               POD machine-learned potential (``pair_style pod``)
TersoffLammpsCalculator           Tersoff (intralayer)
KolmogorovCrespiLammpsCalculator  Kolmogorov-Crespi interlayer (``kolmogorov/crespi/full``)
DRIPLammpsCalculator              DRIP interlayer (``drip``)
TersoffKCLammpsCalculator         ``hybrid/overlay`` Tersoff + KC
TersoffDRIPLammpsCalculator       ``hybrid/overlay`` Tersoff + DRIP
ReboKCLammpsCalculator            ``hybrid/overlay`` REBO + KC
ReboDRIPLammpsCalculator          ``hybrid/overlay`` REBO + DRIP

Any calculator can carry a fixed continuum LJ 9-3 hBN substrate
(:mod:`~blg_model_builder.models.lj_continuum`); enable it with
``enable_lj_continuum()`` or the ``lj_continuum=True`` constructor argument of the
POD and REBO calculators.

Parameter vectors
-----------------
Every classical calculator takes one **flat** vector in ``set_parameters``::

    Tersoff                  [Tersoff(14), E0]
    KC / DRIP                [KC(8) | DRIP(8), E0]
    Tersoff+KC / +DRIP       [KC(8) | DRIP(8), Tersoff(14), E0]
    REBO+KC / +DRIP          [KC(8) | DRIP(8), REBO C-C(7), E0]

The trailing ``E0`` is a per-atom energy offset: it is never written to a potential
file and is added to the LAMMPS energy as ``E0 * n_atoms``.  It is optional when
calling ``set_parameters``.

All LAMMPS output (screen + log) is suppressed; see :func:`_make_lammps_instance`.

Batch evaluation
----------------
::

    calc.prepare_batch(atoms_list)            # write data files once
    energies, forces_list = calc.evaluate_batch(atoms_list, params)

Call ``prepare_batch`` once at the start of a fit or MCMC run.  The data files
are reused for every ``evaluate_batch`` call; only the potential-parameter files
are rewritten when ``set_parameters`` is called.

Relaxation
----------
::

    relaxed = calc.relax_structure(atoms, relax_backend='lammps')  # LAMMPS CG (default)
    relaxed = calc.relax_structure(atoms, relax_backend='lammps', min_style='fire')
    relaxed = calc.relax_structure(atoms, relax_backend='ase')     # ASE FIRE

LAMMPS Python module
--------------------
Build LAMMPS with the ML-POD package and install its Python wrapper
(``make install-python`` or ``cmake --install`` + ``pip install``) so that
``from lammps import lammps`` works.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from blg_model_builder.models import lj_continuum
from blg_model_builder.paths import DATA_DIR
from blg_model_builder.models.potentials import (
    ase_to_lammps,
    lammps_molecule_ids_from_atoms,
    lammps_positions_to_ase,
    lammps_to_ase_forces,
    pod_hyperparams_to_str,
    _FIRE_RELAX_DEFAULT_ETOL,
    _FIRE_RELAX_DEFAULT_FTOL,
    _FIRE_RELAX_DEFAULT_MAXITER,
    _FIRE_RELAX_DEFAULT_MAXEVAL,
    _LAMMPS_FIRE_TMIN,
    _LAMMPS_FIRE_TMAX,
    _annotate_relax_energies,
    _normalize_relax_backend,
    _relax_structure_ase,
    _reraise_relax_failed,
)

# ``-log none`` becomes an empty filename on some LAMMPS builds
# ("Unable to open logfile ''"), so log to the OS null device instead.
_NULL_DEVICE = "/dev/null" if os.name != "nt" else "NUL"


# ═══════════════════════════════════════════════════════════════════════════════
#  LAMMPS instance factory
# ═══════════════════════════════════════════════════════════════════════════════

def _make_lammps_instance(comm=None):
    """Create a LAMMPS instance with all output suppressed.

    Parameters
    ----------
    comm
        Optional MPI communicator.  Default ``None`` uses ``MPI.COMM_SELF`` so
        each rank owns an independent single-process LAMMPS world (safe for
        ensemble / schwimmbad pools where ranks do independent work).

        Pass ``MPI.COMM_WORLD`` (or another multi-rank communicator) when a
        *single* minimize / force evaluation should be domain-decomposed across
        ranks (e.g. best-fit TBLG relax under ``srun -n 16``).  Every rank that
        shares that communicator must issue the same LAMMPS commands.
    """
    from lammps import lammps  # noqa: PLC0415

    cmdargs = ["-screen", "none", "-log", _NULL_DEVICE]
    try:
        from mpi4py import MPI  # noqa: PLC0415

        use_comm = MPI.COMM_SELF if comm is None else comm
        return lammps(comm=use_comm, cmdargs=cmdargs)
    except (ImportError, TypeError):
        # mpi4py unavailable (serial/OpenMP-only build) or this LAMMPS version
        # does not accept the comm kwarg — fall back to the default communicator.
        return lammps(cmdargs=cmdargs)


# ═══════════════════════════════════════════════════════════════════════════════
#  Input file writers
# ═══════════════════════════════════════════════════════════════════════════════

def _write_pod_coeff_file(path: str, coeffs) -> None:
    """Write a POD coefficient file (EAPOD format expected by LAMMPS)."""
    arr = np.asarray(coeffs, dtype=np.float64)
    lines = [f"model_coefficients: {arr.size} 0 0"]
    lines += [f"{v:.15g}" for v in arr.tolist()]
    Path(path).write_text("\n".join(lines) + "\n")


def _write_tersoff_file(path: str, params, elements: Sequence[str]) -> None:
    """Write a single-element Tersoff file.

    One line: ``e e e  m gamma lambda3 c d costheta0 n beta lambda2 B R D lambda1 A``
    (14 parameters).
    """
    e = elements[0]
    param_str = " ".join(f"{v:.15g}" for v in params)
    Path(path).write_text(
        f"# Tersoff potential parameters (auto-generated)\n\n{e} {e} {e} {param_str}\n"
    )


def _write_kc_file(path: str, params, elements: Sequence[str], cutoff: float = 14.0) -> None:
    """Write a ``kolmogorov/crespi/full`` file: ``e e  z0 C0 C2 C4 C delta lambda A S rcut``.

    *params* are the 8 fitted values ``[z0, C0, C2, C4, C, delta, lambda, A]``; the
    taper scale ``S`` is fixed at 1.
    """
    p = list(params)
    if len(p) != 8:
        raise ValueError(f"KC params: expected 8 values, got {len(p)}")
    e = elements[0]
    vals = " ".join(f"{v:.15g}" for v in p + [1.0, cutoff])
    Path(path).write_text(f"# KC Full potential parameters (auto-generated)\n\n{e} {e} {vals}\n")


def _write_drip_file(
    path: str,
    params,
    elements: Sequence[str],
    cutoff: float = 14.0,
    rhocut: float = 3.0,
    ncut: float = 3.0,
) -> None:
    """Write a ``drip`` file: ``e e  C0 C2 C4 C delta lambda A z0 B eta rhocut rcut ncut``.

    *params* are the 8 fitted values ``[C0, C2, C4, C, delta, lambda, A, z0]``;
    ``B`` and ``eta`` are fixed at 0.
    """
    p = list(params)
    if len(p) != 8:
        raise ValueError(f"DRIP params: expected 8 values, got {len(p)}")
    e = elements[0]
    vals = " ".join(f"{v:.15g}" for v in p + [0.0, 0.0, rhocut, cutoff, ncut])
    Path(path).write_text(f"# DRIP potential parameters (auto-generated)\n\n{e} {e} {vals}\n")


# Fitted REBO C-C scalars: the lines of ``CH.rebo`` that carry these keys are patched
# in place; the spline tables and every other line are copied unchanged.
REBO_FIT_KEYS: Tuple[str, ...] = (
    "Q_CC", "alpha_CC", "A_CC", "BIJc_CC1", "BIJc_CC2", "Beta_CC1", "Beta_CC2",
)
DEFAULT_REBO_TEMPLATE = DATA_DIR / "potentials" / "CH.rebo"
# Fixed-width value column so an in-place patch never changes the byte offsets.
_REBO_VALUE_WIDTH = 28


def _rebo_value_line(value: float, key: str) -> str:
    return f"{float(value):.15g}".ljust(_REBO_VALUE_WIDTH) + key + "\n"


def _rebo_fit_line_indices(lines: Sequence[str]) -> Dict[str, int]:
    """Index of the first line carrying each key of :data:`REBO_FIT_KEYS`."""
    indices: Dict[str, int] = {}
    for i, line in enumerate(lines):
        for key in REBO_FIT_KEYS:
            if key not in indices and key in line:
                indices[key] = i
                break
        if len(indices) == len(REBO_FIT_KEYS):
            break
    missing = [k for k in REBO_FIT_KEYS if k not in indices]
    if missing:
        raise ValueError(f"REBO template is missing keys: {missing}")
    return indices


def read_rebo_fit_params(path: "str | Path" = DEFAULT_REBO_TEMPLATE) -> List[float]:
    """The 7 fitted REBO C-C scalars (:data:`REBO_FIT_KEYS`) of a ``CH.rebo`` file."""
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.readlines()
    return [float(lines[i].split()[0]) for i in _rebo_fit_line_indices(lines).values()]


def tag_bilayer_rebo_types(atoms):
    """Copy of *atoms* with LAMMPS type and ``mol-id`` 1 (bottom) / 2 (top) from the z midplane."""
    out = atoms.copy()
    z = np.asarray(out.get_positions(wrap=False), dtype=float)[:, 2]
    top = z > 0.5 * (float(z.min()) + float(z.max()))
    layer = np.where(top, 2, 1).astype(np.int32)
    out.set_array("mol-id", layer)
    out.set_array("type", layer.copy())
    # Distinct masses make ASE's data writer keep the two carbon types apart.
    out.set_masses(np.where(top, 12.02, 12.01))
    return out


def _write_lammps_structure(
    path: str,
    atoms,
    atom_style: str = "atomic",
    layer_tags: Optional[List[int]] = None,
    specorder: Optional[List[str]] = None,
) -> None:
    """Write an ``ase.Atoms`` object to a LAMMPS data file.

    ``atom_style='full'`` (KC, DRIP) stores molecule IDs (layer labels) from
    :func:`~blg_model_builder.models.potentials.lammps_molecule_ids_from_atoms`.
    """
    from blg_model_builder.models.lammps_data import write_lammps_data  # noqa: PLC0415

    if atom_style == "full":
        mol_ids = lammps_molecule_ids_from_atoms(atoms, layer_tags)
        atoms = atoms.copy()
        atoms.set_array("mol-id", mol_ids.astype(int))

    with open(path, "w") as fh:
        write_lammps_data(
            fh,
            atoms,
            atom_style=atom_style,
            masses=True,
            velocities=False,
            atom_type_labels=False,
            units="metal",
            specorder=specorder,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  LAMMPS array helpers (gather / scatter)
# ═══════════════════════════════════════════════════════════════════════════════

def _extract_compute_atom_array(lmp, compute_id: str, n_atoms: int) -> np.ndarray:
    """Return a per-atom LAMMPS compute array as an ``(n_atoms, n_cols)`` copy."""
    try:
        from lammps import LMP_STYLE_ATOM, LMP_TYPE_ARRAY
    except ImportError:
        LMP_STYLE_ATOM, LMP_TYPE_ARRAY = 1, 2

    if not (hasattr(lmp, "numpy") and hasattr(lmp.numpy, "extract_compute")):
        raise RuntimeError(
            "The LAMMPS Python module lacks numpy support (lmp.numpy.extract_compute)."
        )
    arr = np.asarray(
        lmp.numpy.extract_compute(compute_id, LMP_STYLE_ATOM, LMP_TYPE_ARRAY),
        dtype=np.float64,
    )

    if arr.ndim == 1:
        if arr.size % n_atoms != 0:
            raise RuntimeError(
                f"compute {compute_id!r} length {arr.size} not divisible "
                f"by n_atoms={n_atoms}"
            )
        arr = arr.reshape(n_atoms, arr.size // n_atoms)
    elif arr.ndim == 2:
        if arr.shape[0] != n_atoms and arr.shape[1] == n_atoms:
            arr = arr.T
    else:
        raise RuntimeError(
            f"compute {compute_id!r} returned ndim={arr.ndim} array"
        )
    if arr.shape[0] != n_atoms:
        raise RuntimeError(
            f"compute {compute_id!r} returned shape {arr.shape}, "
            f"expected n_atoms={n_atoms}"
        )
    # LAMMPS numpy extract_compute is a view into LAMMPS-owned memory.
    # Copy before the caller uncomputes / clears, or later numpy ops segfault.
    return np.array(arr, dtype=np.float64, copy=True)


def _gather_forces(lmp, N: int) -> np.ndarray:
    """Gather forces from LAMMPS (LAMMPS metal frame) → (N, 3) ndarray."""
    f_c = lmp.gather_atoms("f", 1, 3)
    return np.frombuffer(f_c, dtype=np.float64).reshape(N, 3).copy()


def _gather_positions(lmp, N: int) -> np.ndarray:
    """Gather atom positions from LAMMPS (LAMMPS frame) → (N, 3) ndarray."""
    x_c = lmp.gather_atoms("x", 1, 3)
    return np.frombuffer(x_c, dtype=np.float64).reshape(N, 3).copy()


def _scatter_positions(lmp, pos_lammps: np.ndarray) -> None:
    """Scatter positions (LAMMPS frame, (N,3)) into a running LAMMPS instance."""
    x_flat = np.ascontiguousarray(pos_lammps, dtype=np.float64).flatten()
    x_c = (ctypes.c_double * len(x_flat))(*x_flat)
    lmp.scatter_atoms("x", 1, 3, x_c)


# ═══════════════════════════════════════════════════════════════════════════════
#  Base calculator
# ═══════════════════════════════════════════════════════════════════════════════

class LammpsCalculatorBase:
    """Base class for LAMMPS Python-module backed ASE calculators.

    Subclasses must implement:

    * ``_write_potential_files(tmp_dir)``  write potential parameter files to *tmp_dir*
    * ``_pair_style_commands(tmp_dir)``    return list of LAMMPS commands
                                           (``pair_style``, ``pair_coeff``, …)
    * ``set_parameters(params)``           update the parameters (used by
                                           :meth:`evaluate_batch`)

    and may override ``_atom_style`` (``"full"`` for KC / DRIP: layers are
    molecules), ``_prepare_atoms_for_structure_file`` (e.g. two atom types),
    ``_structure_specorder`` and ``_neigh_modify_command``.
    """

    implemented_properties = ["energy", "forces"]

    def __init__(self) -> None:
        self._tmpdir: str = tempfile.mkdtemp(prefix="lammps_calc_")
        self._lmp = None
        # None → COMM_SELF (independent per-rank LAMMPS).  Set to COMM_WORLD
        # via :meth:`set_lammps_comm` for multi-rank force/minimize parallelization.
        self._lammps_comm = None
        self._last_cell: Optional[np.ndarray] = None
        self._last_natoms: Optional[int] = None
        self._batch_files: Optional[List[str]] = None
        self._batch_atoms: Optional[list] = None
        self.results: Dict = {}
        # Energy shift added to every LAMMPS energy (constant, or per atom when
        # ``_shift_per_atom``).  Never written to a potential file.
        self._shift: float = 0.0
        self._shift_per_atom: bool = False
        # 0-based layer index per atom for ``atom_style full`` (None: from ``mol-id`` / z).
        self._layer_tags: Optional[List[int]] = None
        # Continuum LJ 9-3 substrate parameters, or None (see enable_lj_continuum).
        self._lj: Optional[Dict[str, float]] = None

    def enable_lj_continuum(
        self,
        eps: Optional[float] = None,
        sigma: Optional[float] = None,
        density: Optional[float] = None,
        substrate_z: Optional[float] = None,
    ) -> None:
        """Add the fixed continuum LJ 9-3 hBN substrate (defaults: :mod:`.lj_continuum`)."""
        self._lj = {
            "eps": float(lj_continuum.LJ_SUBSTRATE_EPS if eps is None else eps),
            "sigma": float(lj_continuum.LJ_SUBSTRATE_SIGMA if sigma is None else sigma),
            "density": float(lj_continuum.LJ_SUBSTRATE_Q if density is None else density),
            "substrate_z": float(
                lj_continuum.LJ_SUBSTRATE_SH if substrate_z is None else substrate_z
            ),
        }
        self._last_cell = None

    @property
    def has_lj_continuum(self) -> bool:
        return self._lj is not None

    def _energy_offset(self, n_atoms: int) -> float:
        """Shift added to the LAMMPS potential energy of a structure with *n_atoms* atoms."""
        return self._shift * n_atoms if self._shift_per_atom else self._shift

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def __del__(self) -> None:
        self.close()
        try:
            shutil.rmtree(self._tmpdir, ignore_errors=True)
        except Exception:
            pass

    def close(self) -> None:
        """Finalize and release the internal LAMMPS instance."""
        if self._lmp is not None:
            try:
                self._lmp.close()
            except Exception:
                pass
            self._lmp = None

    def set_lammps_comm(self, comm) -> None:
        """Set the MPI communicator used for the next LAMMPS instance.

        Must be called before the first force/energy/relax call (or after
        :meth:`close`).  Pass ``mpi4py.MPI.COMM_WORLD`` so one minimize is
        parallelized across ranks; leave unset (default) for ``COMM_SELF``.
        """
        if self._lmp is not None:
            self.close()
        self._lammps_comm = comm
        self._last_cell = None
        self._last_natoms = None

    def _get_lmp(self):
        if self._lmp is None:
            self._lmp = _make_lammps_instance(comm=self._lammps_comm)
        return self._lmp

    # ── Subclass interface ─────────────────────────────────────────────────────

    def _write_potential_files(self, tmp_dir: str) -> None:
        raise NotImplementedError

    def _pair_style_commands(self, tmp_dir: str) -> List[str]:
        raise NotImplementedError

    def set_parameters(self, params) -> None:
        raise NotImplementedError

    def _atom_style(self) -> str:
        return "atomic"

    def _structure_specorder(self, atoms) -> Optional[List[str]]:
        """Optional explicit LAMMPS atom-type element order for structure files."""
        return None

    def _prepare_atoms_for_structure_file(self, atoms):
        """Return *atoms* (possibly copied / tagged) before a data file is written."""
        return atoms

    def _neigh_modify_command(self) -> str:
        return "neigh_modify delay 0 every 1 check yes"

    def _potential_commands(self) -> List[str]:
        """``pair_style`` / ``pair_coeff`` lines plus the optional continuum LJ substrate."""
        cmds = list(self._pair_style_commands(self._tmpdir))
        if self._lj is not None:
            cmds.extend(lj_continuum.continuum_lj_commands(**self._lj))
        return cmds

    def _write_structure(self, path: str, atoms) -> None:
        atoms_w = self._prepare_atoms_for_structure_file(atoms)
        _write_lammps_structure(
            path,
            atoms_w,
            atom_style=self._atom_style(),
            layer_tags=self._layer_tags,
            specorder=self._structure_specorder(atoms_w),
        )

    # ── Geometry helpers ───────────────────────────────────────────────────────

    def _boundary_str(self, atoms) -> str:
        return " ".join("p" if pb else "s" for pb in atoms.get_pbc())

    def _needs_full_setup(self, atoms) -> bool:
        """True when cell or atom count changed since last full setup."""
        if self._last_cell is None or self._last_natoms is None:
            return True
        if self._last_natoms != len(atoms):
            return True
        return not np.allclose(atoms.get_cell(), self._last_cell, atol=1e-10)

    # ── LAMMPS setup ───────────────────────────────────────────────────────────

    def _load_structure(self, lmp, data_file: str, atoms) -> None:
        """Reset *lmp*, read *data_file* and define the potential."""
        lmp.command("clear")
        lmp.command("units metal")
        lmp.command(f"atom_style {self._atom_style()}")
        lmp.command("atom_modify map array")
        lmp.command(f"boundary {self._boundary_str(atoms)}")
        lmp.command("newton on")
        lmp.command(f"read_data {data_file}")
        lmp.command("neighbor 0.3 bin")
        lmp.command(self._neigh_modify_command())
        for cmd in self._potential_commands():
            lmp.command(cmd)

    def _setup_lammps(self, atoms) -> None:
        """Full LAMMPS setup: write and read the structure file, configure the potential."""
        struct_path = os.path.join(self._tmpdir, "structure.lmp")
        self._write_structure(struct_path, atoms)
        self._load_structure(self._get_lmp(), struct_path, atoms)
        self._last_cell = np.array(atoms.get_cell())
        self._last_natoms = len(atoms)

    def _inject_positions(self, atoms) -> None:
        """Inject new positions into LAMMPS without full re-setup.

        Valid only when the cell and atom count are unchanged (e.g. during ASE
        FIRE relaxation).  Uses ``scatter_atoms`` in the LAMMPS metal frame.
        """
        pos_lammps, _, _, _ = ase_to_lammps(atoms)
        _scatter_positions(self._get_lmp(), pos_lammps)

    def _run_and_collect(self, atoms) -> Dict:
        """Execute ``run 0`` and return ``{"energy": float, "forces": ndarray}``."""
        lmp = self._get_lmp()
        lmp.command("run 0")
        pe = float(lmp.get_thermo("pe")) + self._energy_offset(len(atoms))
        N = lmp.get_natoms()
        forces_lammps = _gather_forces(lmp, N)
        forces = lammps_to_ase_forces(forces_lammps, atoms)
        return {"energy": pe, "forces": forces}

    # ── Public ASE-compatible API ──────────────────────────────────────────────

    def calculate(
        self,
        atoms=None,
        properties=("energy", "forces"),
        system_changes=None,
    ) -> Dict:
        """Compute energy and forces for *atoms*.

        Returns
        -------
        dict with keys ``"energy"`` (float, eV) and ``"forces"`` (ndarray, eV/Å).
        """
        if atoms is None:
            raise ValueError("atoms must be provided")
        if self._needs_full_setup(atoms):
            self._setup_lammps(atoms)
        else:
            self._inject_positions(atoms)
        self.results = self._run_and_collect(atoms)
        return self.results

    def get_potential_energy(self, atoms=None, force_consistent=None) -> float:
        return self.calculate(atoms)["energy"]

    def get_forces(self, atoms=None) -> np.ndarray:
        return self.calculate(atoms)["forces"]

    # ── Batch evaluation ───────────────────────────────────────────────────────

    def prepare_batch(
        self,
        atoms_list,
        batch_dir: Optional[str] = None,
    ) -> None:
        """Pre-write LAMMPS data files for all training/evaluation configurations.

        Call **once** at the start of an MCMC run or potential fitting.  The
        data files on disk remain valid as long as the atomic structures do not
        change; only the potential-parameter files are rewritten on each
        ``set_parameters`` call.

        Parameters
        ----------
        atoms_list : sequence of ase.Atoms
        batch_dir : str, optional
            Directory to write data files.  Defaults to a ``batch/`` sub-folder
            of the calculator's temporary directory.
        """
        if batch_dir is None:
            batch_dir = os.path.join(self._tmpdir, "batch")
        os.makedirs(batch_dir, exist_ok=True)
        files: List[str] = []
        for i, atoms in enumerate(atoms_list):
            p = os.path.join(batch_dir, f"config_{i:05d}.lmp")
            self._write_structure(p, atoms)
            files.append(p)
        self._batch_files = files
        self._batch_atoms = list(atoms_list)

    def evaluate_batch(
        self,
        atoms_list=None,
        params=None,
    ):
        """Evaluate energies and forces for all configurations in the batch.

        Parameters
        ----------
        atoms_list : sequence of ase.Atoms, optional
            If *None*, the list stored by the most recent :meth:`prepare_batch`
            call is used.
        params : optional
            If provided, calls ``self.set_parameters(params)`` first.

        Returns
        -------
        energies : np.ndarray, shape (N,)
            Total potential energies in eV.
        forces_list : list[np.ndarray]
            Per-configuration forces in the ASE frame, each shape (natoms, 3)
            in eV/Å.
        """
        if params is not None:
            self.set_parameters(params)

        if atoms_list is None:
            atoms_list = self._batch_atoms
        if atoms_list is None:
            raise RuntimeError(
                "prepare_batch() must be called before evaluate_batch() "
                "when atoms_list is not supplied."
            )
        if self._batch_files is None:
            self.prepare_batch(atoms_list)

        lmp = self._get_lmp()
        n = len(atoms_list)
        energies = np.zeros(n, dtype=np.float64)
        forces_list: List[Optional[np.ndarray]] = [None] * n
        for i, (atoms, data_file) in enumerate(zip(atoms_list, self._batch_files)):
            try:
                self._load_structure(lmp, data_file, atoms)
                lmp.command("run 0")
                energies[i] = lmp.get_thermo("pe") + self._energy_offset(len(atoms))
                N = lmp.get_natoms()
                forces_lammps = _gather_forces(lmp, N)
                forces_list[i] = lammps_to_ase_forces(forces_lammps, atoms)
            except Exception:
                # Unphysical parameters (e.g. MCMC proposals) can make LAMMPS
                # fail on individual configs.  Return NaN so the caller can
                # assign a large penalty instead of aborting.
                energies[i] = np.nan
                forces_list[i] = np.full((len(atoms), 3), np.nan)
                # Reset the LAMMPS instance so subsequent configs can still run.
                self._lmp = None
                lmp = self._get_lmp()

        # Invalidate single-structure cache so next calculate() does full setup.
        self._last_cell = None
        self._last_natoms = None

        return energies, forces_list

    # ── Relaxation ────────────────────────────────────────────────────────────

    def relax_structure(
        self,
        atoms,
        etol: float = _FIRE_RELAX_DEFAULT_ETOL,
        ftol: float = _FIRE_RELAX_DEFAULT_FTOL,
        maxiter: int = _FIRE_RELAX_DEFAULT_MAXITER,
        maxeval: int = _FIRE_RELAX_DEFAULT_MAXEVAL,
        relax_backend: str = "lammps",
        relax_fire_kwargs: Optional[Dict[str, Any]] = None,
        *,
        fire_tmin: float = _LAMMPS_FIRE_TMIN,
        fire_tmax: float = _LAMMPS_FIRE_TMAX,
        dump_path: Optional[str] = None,
        log_path: Optional[str] = None,
        dump_every: int = 100,
        min_style: str = "cg",
    ):
        """Relax the atomic geometry and return a new ``Atoms`` at the minimum.

        Parameters
        ----------
        relax_backend : ``'lammps'`` (default) or ``'ase'``
            ``'lammps'``: LAMMPS ``minimize`` (see ``min_style``).
            ``'ase'``:    ASE optimizer (calls ``calculate``
                          iteratively; uses position injection for speed).
        etol, ftol, maxiter, maxeval
            Passed to LAMMPS ``minimize etol ftol maxiter maxeval``, or
            ``fmax=ftol, steps=maxiter`` for the ASE backend.

            **Force tolerance equivalence (ASE vs LAMMPS):** ASE stops when
            ``max_i ||F_i|| ≤ fmax``.  LAMMPS default ``minimize`` treats
            ``ftol`` as the 2-norm of the *full* 3N force vector
            (``min_modify norm two``), which is *not* the same criterion.
            This method sets ``min_modify norm max`` so that LAMMPS ``ftol``
            matches ASE ``fmax``: stop when the largest per-atom force length
            is below ``ftol``.  Pass the same numeric value for ASE ``--relax-ftol``
            / ``fmax`` and LAMMPS ``ftol``.
        relax_fire_kwargs : dict, optional
            Extra keyword arguments forwarded to the ASE optimizer
            (only used when ``relax_backend='ase'``).
        fire_tmin, fire_tmax
            Caps for LAMMPS FIRE adaptive timestep (``min_modify tmin/tmax``).
            Defaults are conservative to avoid ``Lost atoms`` on bilayer cells.
            Ignored when ``min_style`` is not ``fire``.
        dump_path : str, optional
            If set (LAMMPS backend), write a minimize trajectory with
            ``dump ... custom N`` to this file (``N`` from ``dump_every``).
        log_path : str, optional
            If set (LAMMPS backend), redirect LAMMPS ``log`` output to this file
            for the duration of the minimize.
        dump_every : int
            Dump interval in force evaluations when ``dump_path`` is set.
            Default 100 (avoid multi‑GB dumps / MPI I/O stalls from every-feval
            dumping on large TBLG cells). Use 1 for a dense trajectory.
        min_style : ``'cg'`` (default) or ``'fire'``
            LAMMPS ``min_style`` for the ``lammps`` backend.
        """
        backend = _normalize_relax_backend(relax_backend)
        style = str(min_style).strip().lower()
        if backend == "lammps" and style not in ("fire", "cg"):
            raise ValueError(
                f"min_style must be 'fire' or 'cg', got {min_style!r}"
            )

        if backend == "ase":
            out = atoms.copy()
            e = _relax_structure_ase(
                self, out,
                fmax=ftol,
                steps=maxiter,
                fire_kwargs=relax_fire_kwargs,
            )
            self._last_cell = None
            self._last_natoms = None
            _annotate_relax_energies(self, out, e)
            out.info["relax_backend"] = "ase"
            return out

        # LAMMPS minimize (FIRE or CG)
        out = atoms.copy()
        dump_id = "blg_relax_dump"
        log_active = False
        dump_active = False
        dump_n = max(1, int(dump_every))

        def _teardown_dump_log() -> None:
            """Stop the minimize dump / log so later calculate() calls stay silent."""
            nonlocal dump_active, log_active
            lmp = self._lmp
            if lmp is None:
                return
            if dump_active:
                try:
                    lmp.command(f"undump {dump_id}")
                except Exception:
                    pass
                dump_active = False
            if log_active:
                try:
                    lmp.command(f"log {_NULL_DEVICE}")
                except Exception:
                    pass
                log_active = False

        try:
            self._setup_lammps(out)
            lmp = self._get_lmp()

            if log_path:
                Path(log_path).parent.mkdir(parents=True, exist_ok=True)
                # Switch away from the constructor's /dev/null log.
                lmp.command(f"log {log_path}")
                log_active = True
            if dump_path:
                Path(dump_path).parent.mkdir(parents=True, exist_ok=True)
                # Throttled dump: every-feval dumps on large TBLG cells create
                # multi-GB files and hang on undump / NFS/Lustre flush under MPI.
                # Omit dump_modify sort (global id sort stalls multi-rank I/O).
                lmp.command(
                    f"dump {dump_id} all custom {dump_n} {dump_path} "
                    f"id type x y z fx fy fz"
                )
                dump_active = True
            lmp.command(
                "thermo_style custom step pe ke etotal press fmax fnorm"
            )
            # Match dump cadence so thermo/log stay small with dense minimizations.
            lmp.command(f"thermo {dump_n if dump_path else 10}")
            lmp.command(f"min_style {style}")
            # norm max: ftol ≡ ASE fmax (max over atoms of ||F_i||), not the
            # default global ||F||_2 of the 3N force vector.
            if style == "fire":
                # Cap FIRE timestep: default LAMMPS tmax is large enough to eject
                # atoms from bilayer relaxations (Lost atoms).
                lmp.command(
                    f"min_modify tmin {float(fire_tmin)} tmax {float(fire_tmax)} "
                    f"norm max"
                )
            else:
                # Cap the CG line-search step (default dmax=0.1 Å) so twisted
                # bilayers cannot collapse layers within a few steps.
                lmp.command("min_modify norm max dmax 0.05")
            lmp.command(f"minimize {etol} {ftol} {maxiter} {maxeval}")
            # Close dump/log *before* run 0 so the post-min force eval does not
            # append another (sorted) snapshot or prolong I/O teardown.
            _teardown_dump_log()
            # A `run 0` after minimize ensures energy + forces are available.
            lmp.command("run 0")
            energy = float(lmp.get_thermo("pe"))
            N = lmp.get_natoms()
            pos_lammps = _gather_positions(lmp, N)
            pos_ase = lammps_positions_to_ase(pos_lammps, out)
        except Exception as exc:
            _reraise_relax_failed(
                f"{type(self).__name__}.relax_structure (LAMMPS {style.upper()})",
                self, out, exc,
            )
        finally:
            _teardown_dump_log()

        out.set_positions(pos_ase)
        out.calc = self
        self._last_cell = None
        self._last_natoms = None
        _annotate_relax_energies(self, out, energy)
        out.info["relax_backend"] = "lammps"
        out.info["lammps_min_style"] = style
        if dump_path:
            out.info["lammps_dump_path"] = str(dump_path)
            out.info["lammps_dump_every"] = int(dump_n)
        if log_path:
            out.info["lammps_log_path"] = str(log_path)
        return out


# ═══════════════════════════════════════════════════════════════════════════════
#  POD calculator
# ═══════════════════════════════════════════════════════════════════════════════

class PODLammpsCalculator(LammpsCalculatorBase):
    """POD machine-learning potential via the LAMMPS Python module.

    Parameters
    ----------
    hyperparams : dict
        POD descriptor hyperparameters (keys as in
        :func:`~blg_model_builder.models.potentials.pod_hyperparams_to_str`).
    params : array-like
        Linear POD coefficients, length = ``ncoeff_from_params(hyperparams)``.
    elements : list[str], optional
        Chemical symbols in LAMMPS type order (default ``["C"]``).
    cutoff : float
        Descriptor cutoff ``rcut`` in Å (default 5.0).
    lj_continuum : bool or dict
        Add the fixed continuum LJ 9-3 hBN substrate (``POD+LJ_continuum``);
        a dict overrides ``eps`` / ``sigma`` / ``density`` / ``substrate_z``.
    """

    def __init__(
        self,
        hyperparams: Dict,
        params,
        elements: Optional[List[str]] = None,
        cutoff: float = 5.0,
        lj_continuum: "bool | Dict[str, float]" = False,
    ) -> None:
        super().__init__()
        self._elements      = list(elements or ["C"])
        self._hyperparams   = dict(hyperparams)
        self._params        = np.asarray(params, dtype=np.float64)
        self._cutoff        = float(cutoff)
        if lj_continuum:
            self.enable_lj_continuum(**(lj_continuum if isinstance(lj_continuum, dict) else {}))
        # Set by :meth:`compute_pod_descriptors`.
        self._batch_descriptors: Optional[np.ndarray] = None
        self._write_potential_files(self._tmpdir)

    def _write_potential_files(self, tmp_dir: str) -> None:
        Path(tmp_dir, "pod_param.pod").write_text(
            pod_hyperparams_to_str(self._hyperparams, self._cutoff, self._elements)
        )
        _write_pod_coeff_file(
            os.path.join(tmp_dir, "pod_coeff.pod"),
            self._params,
        )

    def _pair_style_commands(self, tmp_dir: str) -> List[str]:
        pf    = os.path.join(tmp_dir, "pod_param.pod")
        cf    = os.path.join(tmp_dir, "pod_coeff.pod")
        elems = " ".join(self._elements)
        return [
            "pair_style pod",
            f"pair_coeff * * {pf} {cf} {elems}",
        ]

    def set_parameters(self, params) -> None:
        """Replace the POD coefficients (rewrites the coefficient file)."""
        self._params = np.asarray(params, dtype=np.float64)
        self._write_potential_files(self._tmpdir)
        self._last_cell = None

    def get_parameters(self) -> np.ndarray:
        return self._params.copy()

    @property
    def ncoeff(self) -> int:
        """Number of POD coefficients (= number of global descriptors)."""
        return len(self._params)

    def compute_pod_descriptors(
        self,
        atoms_list=None,
        *,
        verbose: bool = False,
    ) -> np.ndarray:
        """Precompute global POD descriptors for a batch of structures.

        POD is linear in the coefficients: ``E = c · D`` where
        ``D_α = Σ_i D_{i,α}`` is the globally summed descriptor α.  Setting
        ``c = e_k`` (unit vector) gives ``E = D_k``, so one ``evaluate_batch``
        pass per descriptor index yields the full descriptor matrix.

        Parameters
        ----------
        atoms_list : sequence of ase.Atoms, optional
            Structures to describe.  Defaults to the list from the most recent
            :meth:`prepare_batch` call.
        verbose : bool
            Print progress while extracting descriptors.

        Returns
        -------
        descriptors : ndarray, shape ``(n_struct, n_desc)``
            Also stored as ``self._batch_descriptors``.  On return the
            calculator's coefficients are the last unit vector; call
            :meth:`set_parameters` before evaluating energies again.
        """
        if atoms_list is None:
            atoms_list = self._batch_atoms
        if atoms_list is None:
            raise RuntimeError(
                "prepare_batch() must be called before compute_pod_descriptors() "
                "when atoms_list is not supplied."
            )

        self.prepare_batch(atoms_list)
        n_struct = len(atoms_list)
        n_desc = self.ncoeff
        descriptors = np.zeros((n_struct, n_desc), dtype=np.float64)
        # E = c . D holds for the POD term only: leave out the substrate term.
        lj_saved, self._lj = self._lj, None

        if verbose:
            print(
                f"[PODLammpsCalculator] Computing descriptors for {n_struct} "
                f"structures, n_desc={n_desc}.",
                flush=True,
            )

        try:
            for k in range(n_desc):
                if verbose and (k % max(1, n_desc // 10) == 0 or k == n_desc - 1):
                    print(f"  POD descriptor {k + 1}/{n_desc} ...", flush=True)
                c = np.zeros(n_desc, dtype=np.float64)
                c[k] = 1.0
                self.set_parameters(c)
                energies, _ = self.evaluate_batch()
                descriptors[:, k] = energies
        finally:
            self._lj = lj_saved

        self._batch_descriptors = descriptors
        if verbose:
            print("[PODLammpsCalculator] Descriptor precomputation done.", flush=True)
        return descriptors

    def compute_pod_atom_descriptors(
        self,
        atoms,
        *,
        compute_id: str = "pod_atom_desc",
    ) -> np.ndarray:
        """Per-atom POD descriptors for one structure via ``compute pod/atom``.

        One LAMMPS evaluation returns the full descriptor matrix
        ``D[i, α]`` for every atom *i* and descriptor *α*.

        Parameters
        ----------
        atoms : ase.Atoms
        compute_id : str
            LAMMPS compute ID (uncomputed after extraction).

        Returns
        -------
        descriptors : ndarray, shape ``(n_atoms, n_desc)``
        """
        self._setup_lammps(atoms)
        lmp = self._get_lmp()
        n_atoms = int(len(atoms))
        pf = os.path.join(self._tmpdir, "pod_param.pod")
        cf = os.path.join(self._tmpdir, "pod_coeff.pod")
        elems = " ".join(self._elements)
        try:
            try:
                lmp.command(f"uncompute {compute_id}")
            except Exception:
                pass
            lmp.command(f"compute {compute_id} all pod/atom {pf} {cf} {elems}")
            lmp.command("run 0")
            return _extract_compute_atom_array(lmp, compute_id, n_atoms)
        finally:
            try:
                lmp.command(f"uncompute {compute_id}")
            except Exception:
                pass

    def compute_pod_atom_descriptors_batch(
        self,
        atoms_list,
        *,
        verbose: bool = False,
    ) -> np.ndarray:
        """Stack per-atom POD descriptors over a list of structures.

        Returns
        -------
        descriptors : ndarray, shape ``(Σ n_atoms, n_desc)``
        """
        if not atoms_list:
            return np.empty((0, int(self.ncoeff)), dtype=np.float64)

        chunks = []
        n_struct = len(atoms_list)
        if verbose:
            print(
                f"[PODLammpsCalculator] Computing per-atom descriptors for "
                f"{n_struct} structures, n_desc={self.ncoeff}.",
                flush=True,
            )
        for i, atoms in enumerate(atoms_list):
            if verbose and (i % max(1, n_struct // 10) == 0 or i == n_struct - 1):
                print(
                    f"  structure {i + 1}/{n_struct}  N={len(atoms)}",
                    flush=True,
                )
            chunks.append(self.compute_pod_atom_descriptors(atoms))
        out = np.vstack(chunks)
        if verbose:
            print(
                f"[PODLammpsCalculator] Per-atom descriptor matrix {out.shape}.",
                flush=True,
            )
        return out

    @staticmethod
    def energy_from_descriptors(params, descriptors) -> np.ndarray:
        """Total potential energy from precomputed descriptors and coefficients.

        For each structure ``s``, ``E[s] = Σ_α params[α] * descriptors[s, α]``.
        This matches :meth:`get_potential_energy` / :meth:`evaluate_batch` for
        the same parameters when ``descriptors`` were built with
        :meth:`compute_pod_descriptors`.

        Parameters
        ----------
        params : array-like, shape ``(n_desc,)``
        descriptors : array-like
            Shape ``(n_desc,)`` for one structure or ``(n_struct, n_desc)`` for a
            batch.

        Returns
        -------
        float or ndarray
            Scalar energy for a 1-D descriptor vector; 1-D array of energies
            for a batch matrix.
        """
        p = np.asarray(params, dtype=np.float64).ravel()
        D = np.asarray(descriptors, dtype=np.float64)
        if D.ndim == 1:
            if p.shape[0] != D.shape[0]:
                raise ValueError(
                    f"params length {p.shape[0]} != descriptor length {D.shape[0]}"
                )
            return float(np.dot(p, D))
        if D.ndim == 2:
            if p.shape[0] != D.shape[1]:
                raise ValueError(
                    f"params length {p.shape[0]} != n_desc {D.shape[1]}"
                )
            return D @ p
        raise ValueError(
            f"descriptors must be 1-D or 2-D, got shape {D.shape}"
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Classical potentials: Tersoff, KC, DRIP, REBO and their hybrids
# ═══════════════════════════════════════════════════════════════════════════════

class _ClassicalCalculator(LammpsCalculatorBase):
    """Calculator whose parameters are named blocks followed by a per-atom offset ``E0``.

    ``_LAYOUT`` lists ``(block name, n_params)`` in flat-vector order;
    :meth:`set_parameters` takes the flat vector ``[block_1, block_2, ..., E0]``
    (E0 optional) or the blocks as keyword arguments.
    """

    _LAYOUT: Tuple[Tuple[str, int], ...] = ()

    def __init__(self) -> None:
        super().__init__()
        # The last parameter is a per-atom offset E0 (total offset E0 * n_atoms).
        self._shift_per_atom = True

    def _neigh_modify_command(self) -> str:
        # Long interlayer cutoffs (10-20 Å) exceed the default neighbor page size;
        # a truncated list shows up as "magnitude of the normal vector is zero".
        return "neigh_modify delay 0 every 1 check yes one 10000 page 2000000"

    @classmethod
    def n_physical_params(cls) -> int:
        """Number of potential parameters (without the trailing shift)."""
        return sum(n for _, n in cls._LAYOUT)

    def _init_parameters(self, params=None, *, shift: float = 0.0, **blocks) -> None:
        """Set the initial parameters without writing files (call before ``_write_...``)."""
        self._blocks: Dict[str, List[float]] = {}
        self._shift = float(shift)
        self._assign_parameters(params, shift=None, blocks=blocks)

    def _assign_parameters(self, params, shift, blocks) -> None:
        blocks = dict(blocks)
        if params is not None:
            p = np.asarray(params, dtype=np.float64).ravel()
            n = self.n_physical_params()
            if p.size == n + 1:
                shift = float(p[-1]) if shift is None else shift
                p = p[:n]
            elif p.size != n:
                raise ValueError(
                    f"{type(self).__name__}: expected {n} or {n + 1} parameters, got {p.size}"
                )
            offset = 0
            for name, k in self._LAYOUT:
                blocks.setdefault(name, p[offset:offset + k])
                offset += k
        for name, vals in blocks.items():
            vals = [float(v) for v in np.asarray(vals, dtype=np.float64).ravel()]
            n = dict(self._LAYOUT)[name]
            if name == "drip" and len(vals) == 10:  # legacy [..., z0, B, eta]
                vals = vals[:8]
            if len(vals) != n:
                raise ValueError(
                    f"{type(self).__name__}: block {name!r} needs {n} values, got {len(vals)}"
                )
            self._blocks[name] = vals
        missing = [name for name, _ in self._LAYOUT if name not in self._blocks]
        if missing:
            raise ValueError(f"{type(self).__name__}: missing parameter blocks {missing}")
        if shift is not None:
            self._shift = float(shift)

    def set_parameters(self, params=None, *, shift: Optional[float] = None, **blocks) -> None:
        """Update the parameters and rewrite the potential files.

        Parameters
        ----------
        params : array-like, optional
            Flat vector ``[block_1, ..., block_k, E0?]`` (see the module docstring).
        shift : float, optional
            Per-atom offset ``E0`` (overrides a trailing element of ``params``).
        **blocks
            Individual blocks by name (``tersoff``, ``kc``, ``drip``, ``rebo``).
        """
        self._assign_parameters(params, shift, blocks)
        self._write_potential_files(self._tmpdir)
        self._last_cell = None

    def get_parameters(self) -> np.ndarray:
        """Flat parameter vector ``[block_1, ..., block_k, E0]``."""
        flat: List[float] = []
        for name, _ in self._LAYOUT:
            flat.extend(self._blocks[name])
        flat.append(self._shift)
        return np.asarray(flat, dtype=np.float64)


class TersoffLammpsCalculator(_ClassicalCalculator):
    """Tersoff potential (``pair_style tersoff``).

    ``params`` = 14 Tersoff values ``[m, gamma, lambda3, c, d, costheta0, n, beta,
    lambda2, B, R, D, lambda1, A]`` plus an optional per-atom offset ``E0``.
    """

    _LAYOUT = (("tersoff", 14),)
    N_FITTED_PARAMS = 14

    def __init__(self, params, elements: Optional[List[str]] = None) -> None:
        super().__init__()
        self._elements = list(elements or ["C"])
        self._init_parameters(params)
        self._write_potential_files(self._tmpdir)

    def _write_potential_files(self, tmp_dir: str) -> None:
        _write_tersoff_file(
            os.path.join(tmp_dir, "potential.tersoff"), self._blocks["tersoff"], self._elements
        )

    def _pair_style_commands(self, tmp_dir: str) -> List[str]:
        f = os.path.join(tmp_dir, "potential.tersoff")
        return ["pair_style tersoff", f"pair_coeff * * {f} {' '.join(self._elements)}"]


class KolmogorovCrespiLammpsCalculator(_ClassicalCalculator):
    """Kolmogorov-Crespi Full interlayer potential (``kolmogorov/crespi/full``).

    Uses ``atom_style full``; molecule IDs (1 = bottom, 2 = top layer) tell KC which
    pairs are interlayer.  ``params`` = ``[z0, C0, C2, C4, C, delta, lambda, A]`` plus
    an optional per-atom offset ``E0``.
    """

    _LAYOUT = (("kc", 8),)
    N_FITTED_PARAMS = 8

    def __init__(
        self,
        params,
        cutoff: float = 14.0,
        elements: Optional[List[str]] = None,
        layer_tags: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self._elements = list(elements or ["C"])
        self._cutoff = float(cutoff)
        self._layer_tags = layer_tags
        self._init_parameters(params)
        self._write_potential_files(self._tmpdir)

    def _atom_style(self) -> str:
        return "full"

    def _write_potential_files(self, tmp_dir: str) -> None:
        _write_kc_file(
            os.path.join(tmp_dir, "potential.KC"), self._blocks["kc"], self._elements, self._cutoff
        )

    def _pair_style_commands(self, tmp_dir: str) -> List[str]:
        f = os.path.join(tmp_dir, "potential.KC")
        return [
            f"pair_style hybrid/overlay kolmogorov/crespi/full {self._cutoff} 1",
            f"pair_coeff * * kolmogorov/crespi/full {f} {' '.join(self._elements)}",
        ]

    def set_cutoff(self, cutoff: float) -> None:
        self._cutoff = float(cutoff)
        self._write_potential_files(self._tmpdir)
        self._last_cell = None

    def get_cutoff(self) -> float:
        return self._cutoff


class DRIPLammpsCalculator(_ClassicalCalculator):
    """DRIP interlayer potential (``pair_style drip``); layers are molecules.

    ``params`` = ``[C0, C2, C4, C, delta, lambda, A, z0]`` plus an optional energy
    offset ``E0``; ``B`` and ``eta`` are fixed at 0.
    """

    _LAYOUT = (("drip", 8),)
    N_FITTED_PARAMS = 8

    def __init__(
        self,
        params,
        cutoff: float = 14.0,
        layer_tags: Optional[List[int]] = None,
        rhocut: float = 3.0,
        ncut: float = 3.0,
        elements: Optional[List[str]] = None,
    ) -> None:
        super().__init__()
        self._elements = list(elements or ["C"])
        self._cutoff = float(cutoff)
        self._rhocut = float(rhocut)
        self._ncut = float(ncut)
        self._layer_tags = layer_tags
        p = list(np.asarray(params, dtype=np.float64).ravel())
        if len(p) in (10, 11):  # legacy [..., z0, B, eta] (+ shift)
            p = p[:8] + ([p[-1]] if len(p) == 11 else [])
        self._init_parameters(p)
        self._write_potential_files(self._tmpdir)

    def _atom_style(self) -> str:
        return "full"

    def _write_potential_files(self, tmp_dir: str) -> None:
        _write_drip_file(
            os.path.join(tmp_dir, "potential.drip"), self._blocks["drip"], self._elements,
            cutoff=self._cutoff, rhocut=self._rhocut, ncut=self._ncut,
        )

    def _pair_style_commands(self, tmp_dir: str) -> List[str]:
        f = os.path.join(tmp_dir, "potential.drip")
        return [
            "pair_style hybrid/overlay drip",
            f"pair_coeff * * drip {f} {' '.join(self._elements)}",
        ]

    def set_cutoff(self, cutoff: float) -> None:
        self._cutoff = float(cutoff)
        self._write_potential_files(self._tmpdir)
        self._last_cell = None

    def get_cutoff(self) -> float:
        return self._cutoff


class TersoffKCLammpsCalculator(_ClassicalCalculator):
    """Tersoff (intralayer) + KC (interlayer), ``pair_style hybrid/overlay``.

    Flat parameters ``[KC(8), Tersoff(14), E0]``.
    """

    _LAYOUT = (("kc", 8), ("tersoff", 14))
    N_KC_PARAMS = 8
    N_TERSOFF_PARAMS = 14

    def __init__(
        self,
        tersoff_params,
        kc_params,
        kc_cutoff: float = 14.0,
        elements: Optional[List[str]] = None,
        shift: float = 0.0,
        layer_tags: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        self._elements = list(elements or ["C"])
        self._kc_cutoff = float(kc_cutoff)
        self._layer_tags = layer_tags
        self._init_parameters(tersoff=tersoff_params, kc=kc_params, shift=shift)
        self._write_potential_files(self._tmpdir)

    def _atom_style(self) -> str:
        return "full"

    def _write_potential_files(self, tmp_dir: str) -> None:
        _write_tersoff_file(
            os.path.join(tmp_dir, "tersoff.tersoff"), self._blocks["tersoff"], self._elements
        )
        _write_kc_file(
            os.path.join(tmp_dir, "kc.KC"), self._blocks["kc"], self._elements, self._kc_cutoff
        )

    def _pair_style_commands(self, tmp_dir: str) -> List[str]:
        tf = os.path.join(tmp_dir, "tersoff.tersoff")
        kf = os.path.join(tmp_dir, "kc.KC")
        elems = " ".join(self._elements)
        return [
            f"pair_style hybrid/overlay tersoff kolmogorov/crespi/full {self._kc_cutoff} 1",
            f"pair_coeff * * tersoff {tf} {elems}",
            f"pair_coeff * * kolmogorov/crespi/full {kf} {elems}",
        ]


class TersoffDRIPLammpsCalculator(_ClassicalCalculator):
    """Tersoff (intralayer) + DRIP (interlayer), ``pair_style hybrid/overlay``.

    Flat parameters ``[DRIP(8), Tersoff(14), E0]``.
    """

    _LAYOUT = (("drip", 8), ("tersoff", 14))
    N_FITTED_PARAMS = 8
    N_TERSOFF_PARAMS = 14

    def __init__(
        self,
        tersoff_params,
        drip_params,
        cutoff: float = 14.0,
        layer_tags: Optional[List[int]] = None,
        rhocut: float = 3.0,
        ncut: float = 3.0,
        elements: Optional[List[str]] = None,
        shift: float = 0.0,
    ) -> None:
        super().__init__()
        self._elements = list(elements or ["C"])
        self._cutoff = float(cutoff)
        self._rhocut = float(rhocut)
        self._ncut = float(ncut)
        self._layer_tags = layer_tags
        self._init_parameters(tersoff=tersoff_params, drip=drip_params, shift=shift)
        self._write_potential_files(self._tmpdir)

    def _atom_style(self) -> str:
        return "full"

    def _write_potential_files(self, tmp_dir: str) -> None:
        _write_tersoff_file(
            os.path.join(tmp_dir, "tersoff.tersoff"), self._blocks["tersoff"], self._elements
        )
        _write_drip_file(
            os.path.join(tmp_dir, "drip.drip"), self._blocks["drip"], self._elements,
            cutoff=self._cutoff, rhocut=self._rhocut, ncut=self._ncut,
        )

    def _pair_style_commands(self, tmp_dir: str) -> List[str]:
        tf = os.path.join(tmp_dir, "tersoff.tersoff")
        df = os.path.join(tmp_dir, "drip.drip")
        elems = " ".join(self._elements)
        return [
            "pair_style hybrid/overlay tersoff zero 0.1 drip",
            f"pair_coeff * * tersoff {tf} {elems}",
            "pair_coeff * * zero",
            f"pair_coeff * * drip {df} {elems}",
        ]


class _ReboInterlayerCalculator(_ClassicalCalculator):
    """REBO (intralayer) + an interlayer potential, ``pair_style hybrid/overlay``.

    The REBO term is read from a ``CH.rebo`` template
    (:data:`DEFAULT_REBO_TEMPLATE`); only the 7 C-C scalars in
    :data:`REBO_FIT_KEYS` are fitted (patched in place in a working copy).
    The structure file uses two carbon atom types (bottom / top layer by z midplane)
    plus molecule IDs, as REBO and the interlayer potential both need.

    Flat parameters ``[interlayer(8), REBO(7), E0]`` where the shift ``E0`` is a
    per-atom energy offset (the total offset is ``E0 * n_atoms``).

    Subclasses define ``_LAYOUT`` and :meth:`_interlayer_commands`.
    """

    N_REBO_PARAMS = len(REBO_FIT_KEYS)

    def __init__(
        self,
        rebo_params,
        interlayer_params,
        *,
        cutoff: float,
        elements: Optional[List[str]] = None,
        shift: float = 0.0,
        rebo_template: "str | Path | None" = None,
        lj_continuum: "bool | Dict[str, float]" = False,
    ) -> None:
        super().__init__()
        self._elements = list(elements or ["C"])
        self._cutoff = float(cutoff)
        self._shift_per_atom = True
        interlayer_name = self._LAYOUT[0][0]
        self._init_parameters(shift=shift, rebo=rebo_params, **{interlayer_name: interlayer_params})
        template = Path(rebo_template or DEFAULT_REBO_TEMPLATE)
        if not template.is_file():
            raise FileNotFoundError(f"REBO template not found: {template}")
        with open(template, "r", encoding="utf-8", errors="replace") as fh:
            lines = fh.readlines()
        # Write the whole template once with fixed-width fit lines; afterwards
        # only those lines are patched in place.
        indices = _rebo_fit_line_indices(lines)
        for key, val in zip(REBO_FIT_KEYS, self._blocks["rebo"]):
            lines[indices[key]] = _rebo_value_line(val, key)
        self._rebo_path = os.path.join(self._tmpdir, "CH.rebo")
        Path(self._rebo_path).write_text("".join(lines), encoding="utf-8")
        self._rebo_offsets = self._rebo_byte_offsets(lines, indices)
        self._interlayer_path = os.path.join(self._tmpdir, "interlayer.param")
        self._write_potential_files(self._tmpdir)
        if lj_continuum:
            self.enable_lj_continuum(**(lj_continuum if isinstance(lj_continuum, dict) else {}))

    @staticmethod
    def _rebo_byte_offsets(lines: Sequence[str], indices: Dict[str, int]) -> Dict[str, Tuple[int, int]]:
        by_line = {idx: key for key, idx in indices.items()}
        offsets: Dict[str, Tuple[int, int]] = {}
        pos = 0
        for i, line in enumerate(lines):
            raw = line.encode("utf-8")
            if i in by_line:
                offsets[by_line[i]] = (pos, len(raw))
            pos += len(raw)
        return offsets

    def _atom_style(self) -> str:
        return "full"

    def _prepare_atoms_for_structure_file(self, atoms):
        return tag_bilayer_rebo_types(atoms)

    def _write_interlayer_file(self) -> None:
        raise NotImplementedError

    def _interlayer_commands(self) -> List[str]:
        raise NotImplementedError

    def _write_potential_files(self, tmp_dir: str) -> None:
        """Patch the REBO fit lines in place and rewrite the (tiny) interlayer file."""
        with open(self._rebo_path, "r+b") as fh:
            for key, val in zip(REBO_FIT_KEYS, self._blocks["rebo"]):
                start, length = self._rebo_offsets[key]
                raw = _rebo_value_line(val, key).encode("utf-8")
                if len(raw) != length:
                    raise RuntimeError(f"REBO in-place patch of {key} changed the line length")
                fh.seek(start)
                fh.write(raw)
        self._write_interlayer_file()

    def _pair_style_commands(self, tmp_dir: str) -> List[str]:
        # Both atom types are carbon.
        types = " ".join([self._elements[0]] * 2)
        return self._interlayer_commands() + [f"pair_coeff * * rebo {self._rebo_path} {types}"]


class ReboKCLammpsCalculator(_ReboInterlayerCalculator):
    """REBO + KC, ``pair_style hybrid/overlay kolmogorov/crespi/full {cutoff} {tap} rebo``.

    Flat parameters ``[KC(8), REBO(7), E0]``.
    """

    _LAYOUT = (("kc", 8), ("rebo", 7))
    N_KC_PARAMS = 8

    def __init__(
        self,
        rebo_params,
        kc_params,
        kc_cutoff: float = 10.0,
        kc_tap_flag: int = 0,
        elements: Optional[List[str]] = None,
        shift: float = 0.0,
        rebo_template: "str | Path | None" = None,
        lj_continuum: "bool | Dict[str, float]" = False,
    ) -> None:
        self._kc_tap_flag = int(kc_tap_flag)
        super().__init__(
            rebo_params, kc_params, cutoff=kc_cutoff, elements=elements, shift=shift,
            rebo_template=rebo_template, lj_continuum=lj_continuum,
        )

    def _write_interlayer_file(self) -> None:
        _write_kc_file(self._interlayer_path, self._blocks["kc"], self._elements, self._cutoff)

    def _interlayer_commands(self) -> List[str]:
        types = " ".join([self._elements[0]] * 2)
        return [
            f"pair_style hybrid/overlay kolmogorov/crespi/full {self._cutoff:g} "
            f"{self._kc_tap_flag} rebo",
            f"pair_coeff * * kolmogorov/crespi/full {self._interlayer_path} {types}",
        ]


class ReboDRIPLammpsCalculator(_ReboInterlayerCalculator):
    """REBO + DRIP, ``pair_style hybrid/overlay drip rebo``.

    Flat parameters ``[DRIP(8), REBO(7), E0]``.
    """

    _LAYOUT = (("drip", 8), ("rebo", 7))
    N_DRIP_PARAMS = 8

    def __init__(
        self,
        rebo_params,
        drip_params,
        drip_cutoff: float = 14.0,
        rhocut: float = 3.0,
        ncut: float = 3.0,
        elements: Optional[List[str]] = None,
        shift: float = 0.0,
        rebo_template: "str | Path | None" = None,
        lj_continuum: "bool | Dict[str, float]" = False,
    ) -> None:
        self._rhocut = float(rhocut)
        self._ncut = float(ncut)
        super().__init__(
            rebo_params, drip_params, cutoff=drip_cutoff, elements=elements, shift=shift,
            rebo_template=rebo_template, lj_continuum=lj_continuum,
        )

    def _write_interlayer_file(self) -> None:
        _write_drip_file(
            self._interlayer_path, self._blocks["drip"], self._elements,
            cutoff=self._cutoff, rhocut=self._rhocut, ncut=self._ncut,
        )

    def _interlayer_commands(self) -> List[str]:
        types = " ".join([self._elements[0]] * 2)
        return [
            "pair_style hybrid/overlay drip rebo",
            f"pair_coeff * * drip {self._interlayer_path} {types}",
        ]

class PODLJContinuumSubstrateLammpsCalculator(PODLammpsCalculator):
    """POD + fixed continuum LJ 9-3 hBN substrate (``PODLammpsCalculator(lj_continuum=True)``)."""

    def __init__(self, hyperparams, params, elements=None, cutoff: float = 5.0, **lj_kwargs) -> None:
        super().__init__(hyperparams, params, elements=elements, cutoff=cutoff,
                         lj_continuum=dict(lj_kwargs) or True)