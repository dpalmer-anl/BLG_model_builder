"""LAMMPS-backed POD model (``pytest -m slow``).

Needs the LAMMPS Python module and a LAMMPS executable with the POD package
(``lmp`` on ``PATH`` or ``LAMMPS_EXEC``).
"""
import shutil

import numpy as np
import pytest
from ase.calculators.singlepoint import SinglePointCalculator

from blg_model_builder.models.potentials import default_lammps_exec

pytestmark = pytest.mark.slow

pytest.importorskip("lammps")
if shutil.which(default_lammps_exec()) is None:
    pytest.skip("LAMMPS executable not found (set LAMMPS_EXEC)", allow_module_level=True)

N_TRAIN = 12
POD_HYPERPARAMS = {
    "species": ["C"],
    "bessel_polynomial_degree": 4,
    "inverse_polynomial_degree": 8,
    "twobody_number_radial_basis_functions": 4,
    "threebody_number_radial_basis_functions": 3,
    "threebody_angular_degree": 3,
    "fourbody_number_radial_basis_functions": 0,
    "fourbody_angular_degree": 0,
    "fivebody_number_radial_basis_functions": 0,
    "fivebody_angular_degree": 0,
    "sixbody_number_radial_basis_functions": 0,
    "sixbody_angular_degree": 0,
    "sevenbody_number_radial_basis_functions": 0,
    "sevenbody_angular_degree": 0,
}
CUTOFF = 6.0


def test_pod_fit_and_energy_evaluation():
    """fitpod on a few DFT frames, then evaluate the fitted potential through LAMMPS."""
    from blg_model_builder.data.loader import load_energy_data
    from blg_model_builder.fitting.model_fit import fit_pod
    from blg_model_builder.models.lammps_calculators import PODLammpsCalculator
    from blg_model_builder.models.potentials import pod_hyperparams_to_str

    atoms_list, energies, forces = load_energy_data(
        "interlayer", supercells=1, level_of_theory="rVV10"
    )
    # Spread the training frames over the whole data set.
    idx = np.linspace(0, len(atoms_list) - 1, N_TRAIN).astype(int)
    atoms_list = [atoms_list[i] for i in idx]
    reference = np.asarray(energies)[idx]
    for atoms, e, f in zip(atoms_list, reference, [forces[i] for i in idx]):
        atoms.calc = SinglePointCalculator(atoms, energy=float(e), forces=np.asarray(f))

    coeffs = fit_pod(pod_hyperparams_to_str(POD_HYPERPARAMS, CUTOFF, ["C"]), atoms_list)
    assert np.all(np.isfinite(coeffs))

    calc = PODLammpsCalculator(POD_HYPERPARAMS, coeffs, elements=["C"], cutoff=CUTOFF)
    predicted = np.array([calc.get_potential_energy(a) for a in atoms_list])
    assert np.all(np.isfinite(predicted))
    assert np.corrcoef(predicted, reference)[0, 1] > 0.9
