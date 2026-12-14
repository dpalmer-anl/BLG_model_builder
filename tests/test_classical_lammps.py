"""Classical LAMMPS potentials: analytic forces vs finite differences, parameter round trips.

``pytest -m slow``; needs the LAMMPS Python module (``blg_uq`` env).
"""
import numpy as np
import pytest

pytestmark = pytest.mark.slow
pytest.importorskip("lammps")

from blg_model_builder.data.geom_tools import get_bilayer_atoms  # noqa: E402
from blg_model_builder.models.baseline_models import build_calculator  # noqa: E402
from blg_model_builder.fitting.model_inputs import _initial_classical_params  # noqa: E402

MODELS = [
    "Kolmogorov_Crespi", "DRIP", "Tersoff+DRIP", "REBO+Kolmogorov_Crespi", "REBO+DRIP",
    "REBO+Kolmogorov_Crespi+LJ_continuum", "REBO+DRIP+LJ_continuum",
]


def _calc(name):
    base = name.replace("+LJ_continuum", "")
    p0, _ = _initial_classical_params(base)
    return build_calculator(name, p0)


@pytest.mark.parametrize("name", MODELS)
def test_forces_match_finite_differences(name):
    atoms = get_bilayer_atoms(3.5, 0.0, sc=3).copy()
    calc = _calc(name)
    try:
        atoms.calc = calc
        res = calc.calculate(atoms)
        forces = np.asarray(res["forces"])
        assert np.isfinite(res["energy"]) and np.all(np.isfinite(forces))
        pos = atoms.get_positions().copy()
        d = 5e-4
        for i in (0, 20):
            for ax in range(3):
                pp = pos.copy(); pp[i, ax] += d; atoms.set_positions(pp)
                e_plus = calc.get_potential_energy(atoms)
                pp[i, ax] -= 2 * d; atoms.set_positions(pp)
                e_minus = calc.get_potential_energy(atoms)
                assert abs(forces[i, ax] + (e_plus - e_minus) / (2 * d)) < 5e-4
    finally:
        calc.close()


def test_energy_shift_is_per_atom():
    """E0 (last entry of the flat vector) shifts the energy by E0 * n_atoms."""
    p0, _ = _initial_classical_params("REBO+DRIP")
    p1 = np.array(p0, dtype=float); p1[-1] += 1.5
    atoms = get_bilayer_atoms(3.5, 0.0, sc=1).copy()
    calc = build_calculator("REBO+DRIP", p0)
    try:
        e0 = calc.get_potential_energy(atoms)
        calc.set_parameters(p1)
        e1 = calc.get_potential_energy(atoms)
    finally:
        calc.close()
    assert e1 - e0 == pytest.approx(1.5 * len(atoms), abs=1e-6)