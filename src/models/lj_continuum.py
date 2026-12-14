"""Continuum Lennard-Jones 9-3 model of a bulk hBN substrate.

Graphene on a semi-infinite hBN half-space is represented by the Steele form
of the integrated LJ 12-6 interaction (9-3 potential).  The substrate occupies
``z < substrate_z``; every carbon atom at height ``z`` feels::

    E(z) = (4/3) pi eps sigma^3 q [ (1/15) (r)^-9 - (1/2) (r)^-3 ],   r = (z - substrate_z) / sigma

with the hBN number density ``q = 0.077495 A^-3``.  ``eps`` and ``sigma`` are
fitted so a graphene sheet above the plane has equilibrium height
``z_eq = 3.35 A`` and binding energy ``E_bind = 0.0415 eV / C atom``.

The term is applied inside LAMMPS with ``fix addforce ... energy`` (see
:func:`continuum_lj_commands`) and is **fixed**: UQ ensembles vary only the
carbon-carbon potential coefficients.
"""
from __future__ import annotations

from typing import List

import numpy as np

# σ from force = 0 at z_eq; ε from E_bind (see the module docstring).
LJ_SUBSTRATE_Z_EQ = 3.35  # Å
LJ_SUBSTRATE_E_BIND = 0.0415  # eV / C atom
LJ_SUBSTRATE_EPS = 0.0040806808  # eV
LJ_SUBSTRATE_SIGMA = 3.90272672  # Å
LJ_SUBSTRATE_Q = 0.077495  # Å^-3 (hBN bulk number density)
LJ_SUBSTRATE_SH = 0.0  # Å (substrate plane height)


def place_atoms_on_lj_substrate(
    atoms,
    *,
    z_eq: float = LJ_SUBSTRATE_Z_EQ,
    substrate_z: float = LJ_SUBSTRATE_SH,
):
    """Shift ``atoms`` so the bottom-layer mean *z* sits at ``substrate_z + z_eq``.

    Returns the same atoms object (modified in place) for chaining.
    """
    pos = np.asarray(atoms.get_positions(wrap=False), dtype=float).copy()
    z = pos[:, 2]
    zmid = float(np.median(z))
    bottom = z < zmid
    if not np.any(bottom):
        bottom = z <= zmid
    pos[:, 2] += float(substrate_z + z_eq) - float(np.mean(z[bottom]))
    atoms.set_positions(pos)
    return atoms


def continuum_lj_energy(
    z: float,
    *,
    eps: float = LJ_SUBSTRATE_EPS,
    sigma: float = LJ_SUBSTRATE_SIGMA,
    density: float = LJ_SUBSTRATE_Q,
    substrate_z: float = LJ_SUBSTRATE_SH,
) -> float:
    """Continuum LJ 9-3 energy (eV) of one atom at height ``z``."""
    r = (float(z) - float(substrate_z)) / float(sigma)
    bracket = (1.0 / 15.0) * r ** (-9) - 0.5 * r ** (-3)
    return (4.0 * np.pi / 3.0) * float(eps) * float(sigma) ** 3 * float(density) * bracket


def continuum_lj_commands(
    eps: float = LJ_SUBSTRATE_EPS,
    sigma: float = LJ_SUBSTRATE_SIGMA,
    density: float = LJ_SUBSTRATE_Q,
    substrate_z: float = LJ_SUBSTRATE_SH,
) -> List[str]:
    """LAMMPS commands that add the continuum LJ 9-3 energy and force to every atom."""
    sh = substrate_z
    e_expr = (
        f"(4/3*PI*{eps}*({sigma})^3*{density}"
        f"*(1/15*((z-{sh})/{sigma})^(-9)-1/2*((z-{sh})/{sigma})^(-3)))"
    )
    f_expr = (
        f"(-4/3*PI*{eps}*({sigma})^3*{density}"
        f"*(-9/15*1/{sigma}*((z-{sh})/{sigma})^(-10)"
        f"+3/2*1/{sigma}*((z-{sh})/{sigma})^(-4)))"
    )
    return [
        f"variable        EaddC atom {e_expr}",
        f"variable        faddC atom {f_expr}",
        "fix             addEC all addforce 0.0 0.0 v_faddC energy v_EaddC",
        "fix_modify      addEC energy yes",
    ]
