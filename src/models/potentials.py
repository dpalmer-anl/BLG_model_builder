"""
potentials.py — POD parameter helpers, ASE <-> LAMMPS conversions and relaxation.

Support code for the LAMMPS-backed POD calculator in
:mod:`blg_model_builder.models.lammps_calculators` and for the fitting / UQ workflows.

POD helpers
    ncoeff_from_params(params)                  number of POD coefficients
    pod_hyperparams_to_str(hp, cutoff, elems)   content of a ``.pod`` descriptor file
    default_lammps_exec()                       LAMMPS executable used for ``fitpod``

Geometry conversion (ASE Cartesian frame <-> LAMMPS ``metal`` prism frame)
    ase_to_lammps(atoms)
    lammps_to_ase_forces(forces, atoms)
    lammps_positions_to_ase(positions, atoms)

Relaxation
    Importing this module adds ``Atoms.relax_structure(...)`` to
    :class:`ase.Atoms`; it delegates to ``atoms.calc.relax_structure(atoms, ...)``.

Layer labels
    lammps_molecule_ids_from_atoms(atoms)       molecule IDs (layer index) for ``atom_style full``

Calculators
    The LAMMPS-backed calculators (``PODLammpsCalculator`` and the classical
    Tersoff / KC / DRIP / REBO calculators) are re-exported from
    :mod:`~blg_model_builder.models.lammps_calculators`.
"""

from __future__ import annotations

import os
import shutil
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from ase.calculators.lammps import Prism, convert


# ═════════════════════════════════════════════════════════════════════════════
#  POD ncoeff computation
# ═════════════════════════════════════════════════════════════════════════════

_DABF3 = list(range(13))
_DABF4 = [0,1,2,2,3,3,3,4,4,4,4,5,5,5,5,5,6,6,6,6,6,6,6]
_NB    = [1, 2, 4, 7, 11, 16, 23]


def _crossindices_count(dabf1, nabf1, nrbf1, nebf1,
                        dabf2, nabf2, nrbf2, nebf2,
                        dabf12, nrbf12) -> int:
    """Python port of EAPOD::crossindices (count-only overload)."""
    n = 0
    for i1 in range(nebf1):
        for j1 in range(nrbf1):
            for k1 in range(nabf1):
                m1 = k1 + j1 * nabf1
                a1 = dabf1[k1]
                for i2 in range(nebf2):
                    for j2 in range(nrbf2):
                        for k2 in range(nabf2):
                            m2 = k2 + j2 * nabf2
                            a2 = dabf2[k2]
                            if (m2 >= m1 and i2 >= i1
                                    and a1 + a2 <= dabf12
                                    and j1 + j2 < nrbf12):
                                n += 1
    return n


def ncoeff_from_params(params: Dict) -> int:
    """
    Compute the total number of POD coefficients from a hyperparameter dict.

    The dict keys match keywords in a .pod descriptor file:

        species                                 list[str]  (required)
        onebody                                 int        default 1
        twobody_number_radial_basis_functions   int        default 0
        threebody_number_radial_basis_functions int        default 0
        threebody_angular_degree                int        default 4
        fourbody_number_radial_basis_functions  int        default 0
        fourbody_angular_degree                 int        default 3
        fivebody_number_radial_basis_functions  int        default 0
        fivebody_angular_degree                 int        default 3
        sixbody_number_radial_basis_functions   int        default 0
        sixbody_angular_degree                  int        default 2
        sevenbody_number_radial_basis_functions int        default 0
        sevenbody_angular_degree                int        default 2
    """
    sp = params.get("species", ["C"])
    if isinstance(sp, str):
        sp = sp.split()
    Ne = len(sp)
    if Ne == 0:
        raise ValueError("params must contain 'species' with at least one element")

    onebody = int(params.get("onebody", 1))
    nrbf2   = int(params.get("twobody_number_radial_basis_functions",   0))
    nrbf3   = int(params.get("threebody_number_radial_basis_functions", 0))
    P3      = int(params.get("threebody_angular_degree",                4))
    nrbf4   = int(params.get("fourbody_number_radial_basis_functions",  0))
    P4      = int(params.get("fourbody_angular_degree",                 3))
    nrbf33  = int(params.get("fivebody_number_radial_basis_functions",  0))
    P33     = int(params.get("fivebody_angular_degree",                 3))
    nrbf34  = int(params.get("sixbody_number_radial_basis_functions",   0))
    P34     = int(params.get("sixbody_angular_degree",                  2))
    nrbf44  = int(params.get("sevenbody_number_radial_basis_functions", 0))
    P44     = int(params.get("sevenbody_angular_degree",                2))

    nabf3  = P3  + 1
    nabf4  = _NB[P4]

    nebf3 = Ne * (Ne + 1) // 2
    nebf4 = Ne * (Ne + 1) * (Ne + 2) // 6

    nl1 = onebody * Ne
    nl2 = nrbf2 * Ne
    nl3 = nabf3 * nrbf3 * nebf3
    nl4 = nabf4 * nrbf4 * nebf4

    dabf3 = _DABF3[:nabf3]
    dabf4 = _DABF4[:nabf4]

    nld33 = nld34 = nld44 = 0
    if nrbf33 > 0:
        nld33 = _crossindices_count(
            dabf3, nabf3, nrbf3, nebf3,
            dabf3, nabf3, nrbf3, nebf3, P33, nrbf33)
    if nrbf34 > 0:
        nld34 = _crossindices_count(
            dabf3, nabf3, nrbf3, nebf3,
            dabf4, nabf4, nrbf4, nebf4, P34, nrbf34)
    if nrbf44 > 0:
        nld44 = _crossindices_count(
            dabf4, nabf4, nrbf4, nebf4,
            dabf4, nabf4, nrbf4, nebf4, P44, nrbf44)

    Mdesc = nl2 + nl3 + nl4 + nld33 + nld34 + nld44
    nCoeffPerElement = nl1 + Mdesc
    return nCoeffPerElement * Ne


def pod_hyperparams_to_str(hyperparams: Dict, cutoff: float, elements: List[str]) -> str:
    """Return the content of a LAMMPS ``.pod`` descriptor file.

    ``hyperparams`` must contain the basis-size keys written below
    (``bessel_polynomial_degree``, ``twobody_number_radial_basis_functions``, ...);
    ``cutoff`` is the descriptor cutoff ``rcut`` in Å.
    """
    hp = hyperparams
    lines = [
        "species " + " ".join(elements),
        "pbc 1 1 1",
        "rin 1.0",
        f"rcut {cutoff}",
        f"bessel_polynomial_degree {hp['bessel_polynomial_degree']}",
        f"inverse_polynomial_degree {hp['inverse_polynomial_degree']}",
        f"twobody_number_radial_basis_functions "
            f"{hp['twobody_number_radial_basis_functions']}",
        f"threebody_number_radial_basis_functions "
            f"{hp['threebody_number_radial_basis_functions']}",
        f"threebody_angular_degree {hp['threebody_angular_degree']}",
        f"fourbody_number_radial_basis_functions "
            f"{hp['fourbody_number_radial_basis_functions']}",
        f"fourbody_angular_degree {hp['fourbody_angular_degree']}",
        f"fivebody_number_radial_basis_functions "
            f"{hp['fivebody_number_radial_basis_functions']}",
        f"fivebody_angular_degree {hp['fivebody_angular_degree']}",
        f"sixbody_number_radial_basis_functions "
            f"{hp['sixbody_number_radial_basis_functions']}",
        f"sixbody_angular_degree {hp['sixbody_angular_degree']}",
        f"sevenbody_number_radial_basis_functions "
            f"{hp['sevenbody_number_radial_basis_functions']}",
        f"sevenbody_angular_degree {hp['sevenbody_angular_degree']}",
    ]
    return "\n".join(lines) + "\n"


def default_lammps_exec() -> str:
    """LAMMPS executable used for POD fitting: $LAMMPS_EXEC, else `lmp` on PATH, else 'lmp'."""
    return os.environ.get("LAMMPS_EXEC") or shutil.which("lmp") or "lmp"


# ═════════════════════════════════════════════════════════════════════════════
#  ASE ↔ LAMMPS geometry conversion
# ═════════════════════════════════════════════════════════════════════════════

_LAMMPS_UNITS = "metal"


def _prism_for_atoms(atoms, reduce_cell: bool = False) -> Prism:
    """
    Same cell handling as :func:`ase.io.lammpsdata.write_lammps_data`:
    ASE :class:`~ase.calculators.lammps.Prism` (QR decomposition + optional skew flips).
    """
    cell = np.asarray(atoms.get_cell(), dtype=np.float64)
    pbc  = tuple(bool(x) for x in atoms.get_pbc())
    try:
        return Prism(cell, pbc=pbc, reduce_cell=reduce_cell)
    except TypeError:
        return Prism(cell, pbc=pbc)


def lammps_molecule_ids_from_atoms(
    atoms,
    layer_tags: Optional[List[int]] = None,
) -> np.ndarray:
    """Per-atom LAMMPS molecule IDs (layer labels) for ``atom_style full``.

    Priority:

    1. ``layer_tags`` (0-based layer index per atom), stored as ``tag + 1``;
    2. the ``mol-id`` array of *atoms*, if present;
    3. inferred from the z midplane: ``1 + (z > z_mid)``.
    """
    n = len(atoms)
    if layer_tags is not None:
        out = np.asarray(layer_tags, dtype=np.int32).ravel()
        if out.shape[0] != n:
            raise ValueError("layer_tags must have one entry per atom")
        return out + 1
    if atoms.has("mol-id"):
        mid = np.asarray(atoms.get_array("mol-id"), dtype=np.int32).ravel()
        if mid.shape[0] != n:
            raise ValueError('atoms array "mol-id" must have length len(atoms)')
        return mid
    pos = np.asarray(atoms.get_positions(wrap=False), dtype=float)
    z_mid = 0.5 * (pos[:, 2].min() + pos[:, 2].max())
    return (pos[:, 2] > z_mid).astype(np.int32) + 1


def ase_to_lammps(atoms, element_order: Optional[List[str]] = None):
    """
    Convert an ``ase.Atoms`` object to arrays in the LAMMPS metal frame.

    Returns
    -------
    pos_lammps : ndarray (N, 3)   positions in Å (LAMMPS Prism frame)
    types      : ndarray (N,)     1-based atom type indices
    lammps_cell: ndarray (6,)     [xhi, yhi, zhi, xy, xz, yz] in Å
    element_order : list[str]     element symbols in type-index order
    """
    prism = _prism_for_atoms(atoms, reduce_cell=False)
    lammps_cell = np.asarray(prism.lammps_cell, dtype=np.float64)
    pos_ase = np.asarray(atoms.get_positions(wrap=False), dtype=np.float64)
    pos_lammps = prism.vector_to_lammps(pos_ase, wrap=False)
    pos_lammps = convert(pos_lammps, "distance", "ASE", _LAMMPS_UNITS)

    symbols = atoms.get_chemical_symbols()
    if element_order is None:
        seen: List[str] = []
        for s in symbols:
            if s not in seen:
                seen.append(s)
        element_order = seen

    type_map = {s: i + 1 for i, s in enumerate(element_order)}
    types = np.array([type_map[s] for s in symbols], dtype=np.int32)

    return pos_lammps.astype(np.float64), types, lammps_cell, element_order


def lammps_to_ase_forces(forces_lammps: np.ndarray, atoms) -> np.ndarray:
    """Map LAMMPS-metal forces to the original ASE Cartesian frame (inverse Prism)."""
    prism = _prism_for_atoms(atoms)
    f = convert(
        np.asarray(forces_lammps, dtype=np.float64),
        "force",
        _LAMMPS_UNITS,
        "ASE",
    )
    return np.asarray(prism.vector_to_ase(f, wrap=False), dtype=np.float64)


def lammps_positions_to_ase(pos_lammps: np.ndarray, atoms) -> np.ndarray:
    """Map LAMMPS-frame coordinates to ASE Cartesian Å, inverting :func:`ase_to_lammps`."""
    prism = _prism_for_atoms(atoms)
    r = convert(
        np.asarray(pos_lammps, dtype=np.float64),
        "distance",
        _LAMMPS_UNITS,
        "ASE",
    )
    return np.asarray(prism.vector_to_ase(r, wrap=False), dtype=np.float64)


# ═════════════════════════════════════════════════════════════════════════════
#  Relaxation helpers
# ═════════════════════════════════════════════════════════════════════════════

# Default ``minimize etol ftol maxiter maxeval`` (ASE backend: fmax=ftol, steps=maxiter).
_FIRE_RELAX_DEFAULT_ETOL = 1e-4
_FIRE_RELAX_DEFAULT_FTOL = 1e-5
_FIRE_RELAX_DEFAULT_MAXITER = 1000
_FIRE_RELAX_DEFAULT_MAXEVAL = 10000

# LAMMPS ``min_style fire`` adaptive timestep caps (metal units).
# The default ``tmax`` (~10) takes steps large enough to lose atoms on TBLG;
# keep these conservative (Å-scale steps).
_LAMMPS_FIRE_TMIN = 0.0005
_LAMMPS_FIRE_TMAX = 0.01

# ASE FIRE defaults — small maxstep required for POD TBLG stability.
_ASE_FIRE_DT = 0.05
_ASE_FIRE_MAXSTEP = 0.01
_ASE_FIRE_DTMAX = 0.01
_ASE_FIRE_DOWNHILL_CHECK = False


def _annotate_relax_energies(calc, out, energy_fire: float) -> None:
    """Store FIRE endpoint energy and a single-point re-evaluation on ``out``."""
    out.info["lammps_fire_relax_energy"] = float(energy_fire)
    e_sp = calc.get_potential_energy(out)
    out.info["lammps_pe_singlepoint"] = float(e_sp)
    out.info["lammps_fire_vs_singlepoint_de"] = float(abs(e_sp - float(energy_fire)))


def _normalize_relax_backend(relax_backend: str) -> str:
    b = relax_backend.strip().lower()
    if b in ("ase", "lammps"):
        return b
    raise ValueError(
        f"relax_backend must be 'ase' or 'lammps', got {relax_backend!r}"
    )


def _relaxation_diagnostics_message(calc, atoms) -> str:
    """Human-readable snapshot for failed relaxations."""
    lines: List[str] = []
    if atoms is not None:
        try:
            pos = atoms.get_positions()
            n = len(atoms)
            z = pos[:, 2]
            lines.append(
                f"Structure: N={n} atoms, z span [{float(z.min()):.4f}, {float(z.max()):.4f}] Å"
            )
            if n >= 2 and n <= 500:
                d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
                iu = np.triu_indices(n, k=1)
                dmin = float(d[iu].min())
                lines.append(
                    f"Min pairwise distance (raw Cartesian, no MIC): {dmin:.4f} Å"
                )
        except Exception as ex:
            lines.append(f"(Could not summarize positions: {ex})")

    res = getattr(calc, "results", None)
    if isinstance(res, dict) and res.get("energy") is not None:
        lines.append(f"Cached calculator.results energy: {float(res['energy']):.10f} eV")
        if res.get("forces") is not None:
            f = np.asarray(res["forces"], dtype=float)
            fn = np.linalg.norm(f, axis=1)
            lines.append(
                f"Cached forces: fmax={float(fn.max()):.6e} eV/Å, "
                f"mean|F|={float(fn.mean()):.6e} eV/Å"
            )
    else:
        lines.append("No cached calculator.results.")

    if atoms is not None:
        lines.append("Fresh calculate() at current Atoms (may repeat the same error):")
        try:
            r2 = calc.calculate(atoms)
            e2 = r2.get("energy")
            f2 = np.asarray(r2.get("forces", [[]]))
            lines.append(f"  energy={e2:.10f} eV")
            if f2.size:
                fn2 = np.linalg.norm(f2, axis=1)
                lines.append(
                    f"  fmax={float(fn2.max()):.6e} eV/Å, "
                    f"mean|F|={float(fn2.mean()):.6e} eV/Å"
                )
        except Exception as ex2:
            lines.append(f"  (re-evaluation also failed: {ex2})")

    return "\n".join(lines)


def _reraise_relax_failed(label: str, calc, atoms, exc: Exception) -> None:
    diagnostics = _relaxation_diagnostics_message(calc, atoms)
    msg = (
        f"Relaxation failed in {label}\n"
        f"Original error ({type(exc).__name__}): {exc}\n\n"
        f"--- diagnostics ---\n{diagnostics}"
    )
    print(msg, file=sys.stderr)
    raise RuntimeError(msg) from exc


def _relax_structure_ase(
    calc,
    out,
    *,
    fmax: float,
    steps: int,
    fire_kwargs: Optional[Dict[str, Any]] = None,
) -> float:
    """
    Relax ``out`` with ASE :class:`~ase.optimize.FIRE` using ``calc``.

    Uses conservative defaults (small dt, maxstep) for stability on twisted
    bilayers; override via ``fire_kwargs``.
    """
    from ase.optimize import FIRE  # noqa: PLC0415

    kw: Dict[str, Any] = dict(
        logfile=None,
        dt=_ASE_FIRE_DT,
        maxstep=_ASE_FIRE_MAXSTEP,
        dtmax=_ASE_FIRE_DTMAX,
        downhill_check=_ASE_FIRE_DOWNHILL_CHECK,
    )
    if fire_kwargs:
        kw.update(fire_kwargs)

    out.calc = calc
    dyn = FIRE(out, **kw)
    try:
        dyn.run(fmax=fmax, steps=steps)
    except Exception as exc:
        _reraise_relax_failed(
            f"{type(calc).__name__}.relax_structure (ASE FIRE)",
            calc,
            out,
            exc,
        )
    return float(calc.get_potential_energy(out))


# ═════════════════════════════════════════════════════════════════════════════
#  Calculator re-exports
# ═════════════════════════════════════════════════════════════════════════════

# Resolved lazily because ``lammps_interface`` imports helpers from this module.
# Maps exported name -> attribute of ``lammps_interface``.
_LAMMPS_EXPORTS = {
    "LammpsCalculatorBase": "LammpsCalculatorBase",
    "PODLammpsCalculator": "PODLammpsCalculator",
    "PODASECalculator": "PODLammpsCalculator",
    "PODLJContinuumSubstrateLammpsCalculator": "PODLJContinuumSubstrateLammpsCalculator",
    "TersoffLammpsCalculator": "TersoffLammpsCalculator",
    "KolmogorovCrespiLammpsCalculator": "KolmogorovCrespiLammpsCalculator",
    "DRIPLammpsCalculator": "DRIPLammpsCalculator",
    "TersoffKCLammpsCalculator": "TersoffKCLammpsCalculator",
    "TersoffDRIPLammpsCalculator": "TersoffDRIPLammpsCalculator",
    "ReboKCLammpsCalculator": "ReboKCLammpsCalculator",
    "ReboDRIPLammpsCalculator": "ReboDRIPLammpsCalculator",
}


def __getattr__(name: str):
    if name not in _LAMMPS_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from blg_model_builder.models import lammps_calculators  # noqa: PLC0415

    val = getattr(lammps_calculators, _LAMMPS_EXPORTS[name])
    globals()[name] = val
    return val


# ═════════════════════════════════════════════════════════════════════════════
#  Atoms.relax_structure() convenience method
# ═════════════════════════════════════════════════════════════════════════════

def _atoms_relax_structure(
    self,
    etol: float = _FIRE_RELAX_DEFAULT_ETOL,
    ftol: float = _FIRE_RELAX_DEFAULT_FTOL,
    maxiter: int = _FIRE_RELAX_DEFAULT_MAXITER,
    maxeval: int = _FIRE_RELAX_DEFAULT_MAXEVAL,
    *,
    relax_backend: str = "ase",
    relax_fire_kwargs: Optional[Dict[str, Any]] = None,
):
    """Relax ``self`` with ``self.calc.relax_structure`` and return the relaxed copy."""
    if self.calc is None:
        raise ValueError("Atoms.calc must be set before relax_structure()")
    relax_fn = getattr(self.calc, "relax_structure", None)
    if relax_fn is None:
        raise TypeError(
            f"Calculator {type(self.calc).__name__} does not implement relax_structure()"
        )
    return relax_fn(
        self,
        etol=etol,
        ftol=ftol,
        maxiter=maxiter,
        maxeval=maxeval,
        relax_backend=relax_backend,
        relax_fire_kwargs=relax_fire_kwargs,
    )


def _patch_ase_atoms_relax_structure() -> None:
    from ase import Atoms  # noqa: PLC0415

    if getattr(Atoms, "_blg_relax_structure_patched", False):
        return
    Atoms.relax_structure = _atoms_relax_structure  # type: ignore[method-assign]
    Atoms._blg_relax_structure_patched = True  # type: ignore[attr-defined]


_patch_ase_atoms_relax_structure()
