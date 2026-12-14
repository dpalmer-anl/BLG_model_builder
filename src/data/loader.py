"""
DataLoader.py - Training data loading and train/test splitting.

Loads the reference data used to fit the supported models:

* ``ACSF_hoppings_sk`` -- DFT tight-binding hoppings (``data/hoppings/*.hdf5``),
  converted to Slater-Koster ACSF descriptors.
* ``MK``, ``LETB``, ``LETB_interlayer``, ``LETB_intralayer_NN_val_<n>`` -- the same DFT
  hoppings with the geometric descriptors of the Moon-Koshino / LETB models
  (:mod:`blg_model_builder.models.tb_models`).
* ``POD_energy`` and the classical potentials -- bilayer-graphene total energies
  and forces.

:func:`load_data_for_model` is the entry point used by the fitting / MCMC code.
"""

import glob

import ase
import ase.io
import h5py
import numpy as np
import pandas as pd
from ase.calculators.singlepoint import SinglePointCalculator

from blg_model_builder.data.geom_tools import get_bilayer_atoms
from blg_model_builder.models.baseline_models import (
    is_classical_model,
    parse_baseline_name,
    uses_intralayer_data,
)
from blg_model_builder.paths import DATA_DIR
from blg_model_builder.models.registry import canonical_name, is_hopping_model
from blg_model_builder.models.tb_descriptors import (
    get_acsf_sk_hopping_descriptors,
    get_letb_hopping_descriptors,
    letb_interlayer_descriptors_array,
    letb_intralayer_descriptors_array,
)

TEST_SIZE = 0.2
DEFAULT_DATA_SPLIT_SEED = 42
# Seeds the global NumPy RNG on import (historical behaviour that downstream
# scripts rely on for reproducibility); the train/test split itself uses its
# own ``RandomState``.
np.random.seed(DEFAULT_DATA_SPLIT_SEED)

# Interlayer extxyz datasets selectable through ``level_of_theory``.
_INTERLAYER_EXTXYZ = {
    "rVV10": "strained_bilayer_graphene_rVV10.xyz",
    "MBD": "bilayer_graphene_MBD.xyz",
}

# ---------------------------------------------------------------------------
# Train/test split utility
# ---------------------------------------------------------------------------

def train_test_split(xdata, ydata, seed=None):
    """Split xdata and ydata into train/test using a single random split.

    Uses one canonical split so that xdata[k][i] and ydata[k][i] stay aligned
    across all keys (essential when forces must match structures).

    Parameters
    ----------
    seed : int or None
        RNG seed for the split. ``None`` uses :data:`DEFAULT_DATA_SPLIT_SEED` (42).
    """
    xdata_train, xdata_test = {}, {}
    ydata_train, ydata_test = {}, {}

    ydata_keys = list(ydata.keys())
    xdata_keys = list(xdata.keys())

    # Use a single canonical length and split for all keys
    n_total = len(xdata[xdata_keys[0]])
    for k in list(xdata_keys[1:]) + ydata_keys:
        other_len = len(ydata[k]) if k in ydata else len(xdata[k])
        if other_len != n_total:
            raise ValueError(
                f"train_test_split: key '{k}' has length {other_len}, expected {n_total}. "
                "All keys must have the same length for aligned train/test split."
            )

    split_seed = DEFAULT_DATA_SPLIT_SEED if seed is None else int(seed)
    rng = np.random.RandomState(split_seed)
    n_select = int(n_total * TEST_SIZE)
    selected = rng.choice(n_total, size=n_select, replace=False)
    not_selected = np.setdiff1d(np.arange(n_total), selected)

    for xkey in xdata_keys:
        if isinstance(xdata[xkey], list):
            xdata_train[xkey] = [xdata[xkey][ns] for ns in not_selected]
            xdata_test[xkey] = [xdata[xkey][s] for s in selected]
        else:
            xdata_train[xkey] = xdata[xkey][not_selected]
            xdata_test[xkey] = xdata[xkey][selected]

    for ykey in ydata_keys:
        if isinstance(ydata[ykey], list):
            ydata_train[ykey] = [ydata[ykey][i] for i in not_selected]
            ydata_test[ykey] = [ydata[ykey][i] for i in selected]
        else:
            ydata_train[ykey] = ydata[ykey][not_selected]
            ydata_test[ykey] = ydata[ykey][selected]

    return (xdata_train, xdata_test, ydata_train, ydata_test)

# ---------------------------------------------------------------------------
# Low-level data loaders
# ---------------------------------------------------------------------------

def _as_repeat_tuple(supercells):
    """Normalize supercell spec to a 3-tuple for Atoms.repeat()."""
    if isinstance(supercells, (tuple, list, np.ndarray)):
        if len(supercells) != 3:
            raise ValueError(f"supercells must be an int or a length-3 tuple, got {supercells!r}")
        return tuple(int(x) for x in supercells)
    return (int(supercells), int(supercells), 1)


def _make_supercell_with_tiled_sp(primitive_atoms, supercells):
    """Repeat atoms while scaling E and tiling forces periodically.

    Parameters
    ----------
    primitive_atoms : ase.Atoms
        Must have a single-point energy; forces optional.
    supercells : int or (int, int, int)
        Repeat factors for (a, b, c).

    Returns
    -------
    supercell_atoms : ase.Atoms
        Repeated atoms with a SinglePointCalculator attached.
    scaled_energy : float
    tiled_forces : np.ndarray
        Shape (n_super, 3). Zeros if primitive forces unavailable.
    """
    rep = _as_repeat_tuple(supercells)
    prim = primitive_atoms
    n_prim = len(prim)
    if n_prim == 0:
        raise ValueError("primitive_atoms has zero atoms; cannot build supercell")

    # Extract reference properties from the primitive BEFORE repeating.
    energy_prim = float(prim.get_potential_energy())
    try:
        forces_prim = np.asarray(prim.get_forces(), dtype=float)
    except Exception:
        forces_prim = None

    supercell_atoms = prim.repeat(rep)
    n_super = len(supercell_atoms)
    if n_super % n_prim != 0:
        raise ValueError(
            f"Supercell atom count ({n_super}) not divisible by primitive count ({n_prim}); "
            f"repeat factors were {rep}"
        )
    mult = n_super // n_prim

    scaled_energy = energy_prim * mult
    if forces_prim is None:
        tiled_forces = np.zeros((n_super, 3), dtype=float)
    else:
        if forces_prim.shape != (n_prim, 3):
            raise ValueError(f"Expected primitive forces shape {(n_prim, 3)}, got {forces_prim.shape}")
        # ASE repeat order replicates the atom list in blocks; tiling matches that ordering.
        tiled_forces = np.tile(forces_prim, (mult, 1))

    supercell_atoms.calc = SinglePointCalculator(supercell_atoms, energy=scaled_energy, forces=tiled_forces)
    return supercell_atoms, scaled_energy, tiled_forces


def _set_layer_mol_ids(atoms, dtype=np.int8):
    """Tag atoms above the mean height as layer 2 (``mol-id`` array), others as layer 1."""
    z = atoms.positions[:, 2]
    mol_id = np.ones(len(atoms), dtype=dtype)
    mol_id[z > np.mean(z)] = 2
    atoms.set_array("mol-id", mol_id)
    return mol_id


def load_hopping_data(hopping_type="all"):
    """Load DFT tight-binding hoppings from ``data/hoppings/*.hdf5``.

    Parameters
    ----------
    hopping_type : {"all", "interlayer", "intralayer"}
        Keep all hoppings, or only those between / within layers.

    Returns
    -------
    dict
        Keys ``'hopping'``, ``'atoms'``, ``'i'``, ``'j'``, ``'di'``, ``'dj'``,
        ``'disp'``; each value is a list with one entry per structure.
    """
    if hopping_type not in ("all", "interlayer", "intralayer"):
        raise ValueError(
            f"hopping_type must be 'all', 'interlayer' or 'intralayer', got {hopping_type!r}"
        )
    out = {key: [] for key in ("hopping", "atoms", "i", "j", "di", "dj", "disp")}
    for f in glob.glob(str(DATA_DIR / "hoppings" / "*.hdf5")):
        with h5py.File(f, "r") as hdf:
            lattice_vectors = np.array(hdf["lattice_vectors"][:])
            atomic_basis = np.array(hdf["atomic_basis"][:])
            atoms = ase.Atoms(
                "C" * np.shape(atomic_basis)[0], positions=atomic_basis, cell=lattice_vectors,
            )
            # In-plane periodic so descriptors see 2nd/3rd-neighbour in-plane hoppings
            # through periodic images; non-periodic out of plane (bilayer).
            atoms.pbc = [True, True, False]
            mol_id = _set_layer_mol_ids(atoms, dtype=np.int64)

            tb_hamiltonian = hdf["tb_hamiltonian"]
            tij = np.array(tb_hamiltonian["tij"][:])
            di = np.array(tb_hamiltonian["displacementi"][:])
            dj = np.array(tb_hamiltonian["displacementj"][:])
            ai = np.array(tb_hamiltonian["atomi"][:])
            aj = np.array(tb_hamiltonian["atomj"][:])
        displacement_vector = (
            di[:, np.newaxis] * lattice_vectors[0]
            + dj[:, np.newaxis] * lattice_vectors[1]
            + atomic_basis[aj] - atomic_basis[ai]
        )

        if hopping_type == "interlayer":
            keep = mol_id[ai] != mol_id[aj]
        elif hopping_type == "intralayer":
            keep = mol_id[ai] == mol_id[aj]
        else:
            keep = slice(None)
        out["atoms"].append(atoms)
        out["hopping"].append(tij[keep])
        out["i"].append(ai[keep])
        out["j"].append(aj[keep])
        out["di"].append(di[keep])
        out["dj"].append(dj[keep])
        out["disp"].append(np.squeeze(displacement_vector[keep, :]))
    return out


def load_energy_data(int_type="interlayer", supercells=1, level_of_theory="rVV10"):
    """Load bilayer-graphene energy training data (atoms list, energies, forces).

    Parameters
    ----------
    int_type : str
        ``"interlayer"`` (strained bilayer; all models but ``Tersoff``) or
        ``"intralayer"`` (strained monolayer, ``Tersoff``; rVV10 only, energies
        shifted so the minimum is zero, ``mol-id`` all 1).
    supercells : int or tuple
        Repeat factors applied to every structure (see
        :func:`_make_supercell_with_tiled_sp`).
    level_of_theory : str
        Reference data set:

        - ``"rVV10"`` -- strained bilayer DFT energies and forces (default),
          ``data/strained_bilayer_graphene_rVV10.xyz``.
        - ``"MBD"`` -- bilayer DFT+MBD energies and forces,
          ``data/bilayer_graphene_MBD.xyz``.
        - ``"QMC"`` -- QMC binding-energy curves from ``data/qmc.csv`` (no forces;
          energies shifted so the minimum is zero).

    Returns
    -------
    atoms_list : list of ase.Atoms
        Each structure carries a ``mol-id`` array (1 = bottom, 2 = top layer).
    energies : np.ndarray
        Total energy per structure (eV).
    forces : list of ndarray
        One ``(n_atoms, 3)`` array per configuration (zeros if unavailable).
    """
    if int_type == "intralayer":
        if level_of_theory != "rVV10":
            raise ValueError(
                f"intralayer data is only available for level_of_theory='rVV10', "
                f"got {level_of_theory!r}"
            )
        primitives = ase.io.read(
            DATA_DIR / "strained_monolayer_graphene_rVV10.xyz", format="extxyz", index=":",
        )
        atoms_list, energies, forces = [], np.zeros(len(primitives)), []
        for i, prim in enumerate(primitives):
            atoms, E, F = _make_supercell_with_tiled_sp(prim, supercells)
            atoms.set_array("mol-id", np.ones(len(atoms), dtype=np.int8))
            atoms_list.append(atoms)
            energies[i] = E
            forces.append(F)
        energies -= np.min(energies)
        return atoms_list, energies, forces
    if int_type != "interlayer":
        raise ValueError(f"int_type must be 'interlayer' or 'intralayer', got {int_type!r}")

    if level_of_theory in _INTERLAYER_EXTXYZ:
        primitives = ase.io.read(
            DATA_DIR / _INTERLAYER_EXTXYZ[level_of_theory], format="extxyz", index=":",
        )
        atoms_list = []
        energies = np.zeros(len(primitives))
        forces = []
        for i, prim in enumerate(primitives):
            atoms, E, F = _make_supercell_with_tiled_sp(prim, supercells)
            _set_layer_mol_ids(atoms)
            atoms_list.append(atoms)
            energies[i] = E
            forces.append(F)
        return atoms_list, energies, forces

    if level_of_theory == "QMC":
        qmc_df = pd.read_csv(DATA_DIR / "qmc.csv")
        atoms_list = []
        energies = []
        # Stacking label in qmc.csv -> ``disregistry`` argument of get_bilayer_atoms.
        disregistry = {"AB": 0, "SP": 0.16667, "Mid": 0.5, "AA": 0.66667}
        for stacking, dis in disregistry.items():
            d_stack = qmc_df.loc[qmc_df["stacking"] == stacking, :]
            for _, row in d_stack.iterrows():
                atoms = get_bilayer_atoms(row["d"], dis, sc=supercells)
                _set_layer_mol_ids(atoms, dtype=np.int64)
                atoms_list.append(atoms)
                energies.append(row["energy"] * len(atoms))
        energies = np.array(energies)
        energies -= np.min(energies)
        n_cfg = len(atoms_list)
        n_atoms = len(atoms_list[0]) if n_cfg > 0 else 0
        forces = np.zeros((n_cfg, n_atoms, 3))
        return atoms_list, energies, forces

    raise ValueError(
        f"level_of_theory must be 'rVV10', 'MBD', or 'QMC'; got {level_of_theory!r}",
    )


def _displacement_to_di_dj(disp, pos_i, pos_j, cell):
    """Recover (di, dj) from displacement vector: disp = di*cell[0] + dj*cell[1] + (pos_j - pos_i)."""
    residual = disp - (pos_j - pos_i)
    A = np.column_stack([cell[0], cell[1]])
    di_dj, _, _, _ = np.linalg.lstsq(A, residual, rcond=None)
    return int(round(di_dj[0])), int(round(di_dj[1]))


def _ydata_hopping_aligned_to_acsf_order(
    atoms,
    pair_i,
    pair_j,
    pair_v,
    ref_i,
    ref_j,
    ref_di,
    ref_dj,
    ref_tij,
):
    """Map reference TB hoppings to ACSF descriptor row order.

    For each descriptor row ``r`` (pair ``(pair_i[r], pair_j[r])`` with bond
    vector ``pair_v[r]``), recover ``(di, dj)`` from the bond vector and look up
    ``tij`` for key ``(pair_i[r], pair_j[r], di, dj)``, matching ``load_hopping_data``.

    Returns
    -------
    y_row : ndarray, shape (n_pairs,)
        ``tij`` where a matching reference pair exists, else ``nan``.
    mask : ndarray, dtype bool
        ``True`` where a reference hop was found (finite ``y_row``).
    """
    pos = np.asarray(atoms.get_positions(), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    pair_i = np.asarray(pair_i, dtype=np.int64).reshape(-1)
    pair_j = np.asarray(pair_j, dtype=np.int64).reshape(-1)
    pair_v = np.asarray(pair_v, dtype=float).reshape(-1, 3)

    ref_i = np.asarray(ref_i, dtype=np.int64).reshape(-1)
    ref_j = np.asarray(ref_j, dtype=np.int64).reshape(-1)
    ref_di = np.asarray(ref_di, dtype=np.int64).reshape(-1)
    ref_dj = np.asarray(ref_dj, dtype=np.int64).reshape(-1)
    ref_tij = np.asarray(ref_tij, dtype=float).reshape(-1)

    ref_map = {}
    for p in range(ref_i.size):
        key = (int(ref_i[p]), int(ref_j[p]), int(ref_di[p]), int(ref_dj[p]))
        ref_map[key] = float(ref_tij[p])

    n_pairs = pair_i.size
    y_row = np.full(n_pairs, np.nan, dtype=np.float64)
    for r in range(n_pairs):
        di, dj = _displacement_to_di_dj(
            pair_v[r],
            pos[pair_i[r]],
            pos[pair_j[r]],
            cell,
        )
        key = (int(pair_i[r]), int(pair_j[r]), di, dj)
        if key in ref_map:
            y_row[r] = ref_map[key]
    mask = np.isfinite(y_row)
    return y_row, mask

# ---------------------------------------------------------------------------
# Top-level dispatcher
# ---------------------------------------------------------------------------

def _load_acsf_sk_hopping_data(M, W, r_cut, use_envelope):
    """SK-ACSF descriptors and aligned DFT hoppings, one block per structure.

    Returns ``(xdata, ydata)`` with ``xdata["hopping"]`` (descriptor blocks of
    shape ``(n_pairs, 2 * n_feat)``), ``xdata["hopping_dist"]`` (bond lengths)
    and ``ydata["hopping"]`` (reference hoppings). Pairs without a reference
    hopping are dropped.
    """
    hopping_data = load_hopping_data(hopping_type="all")
    xdata = {"hopping": [], "hopping_dist": []}
    ydata = {"hopping": []}
    for k, atoms in enumerate(hopping_data["atoms"]):
        dsc_sk, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(
            atoms, M=M, W=W, r_cut=r_cut, use_envelope=use_envelope
        )
        y_row, mask = _ydata_hopping_aligned_to_acsf_order(
            atoms,
            pair_i,
            pair_j,
            pair_v,
            hopping_data["i"][k],
            hopping_data["j"][k],
            hopping_data["di"][k],
            hopping_data["dj"][k],
            hopping_data["hopping"][k],
        )
        pv = np.asarray(pair_v, dtype=float)
        xdata["hopping"].append(dsc_sk[mask])
        xdata["hopping_dist"].append(np.linalg.norm(pv[mask], axis=1))
        ydata["hopping"].append(y_row[mask])
    return xdata, ydata


def _load_pair_hopping_data(hopping_type, descriptor_fn):
    """Hopping data whose descriptors depend only on the reference pair list.

    ``descriptor_fn(atoms, disp, i, j, di, dj, hopping)`` returns
    ``(descriptors, hopping, keep)`` for one structure, where ``keep`` (a slice or
    boolean mask over the pairs) selects the pairs the descriptors and returned
    ``hopping`` belong to.  One block per ``data/hoppings`` file.
    """
    hopping_data = load_hopping_data(hopping_type=hopping_type)
    xdata = {"hopping": [], "hopping_dist": []}
    ydata = {"hopping": []}
    for k, atoms in enumerate(hopping_data["atoms"]):
        disp = np.asarray(hopping_data["disp"][k], dtype=float).reshape(-1, 3)
        dsc, y, keep = descriptor_fn(
            atoms, disp, hopping_data["i"][k], hopping_data["j"][k],
            hopping_data["di"][k], hopping_data["dj"][k],
            np.asarray(hopping_data["hopping"][k], dtype=float),
        )
        xdata["hopping"].append(dsc)
        xdata["hopping_dist"].append(np.linalg.norm(disp[keep], axis=1))
        ydata["hopping"].append(y)
    return xdata, ydata


def _load_mk_data():
    """Moon-Koshino: bond vectors of every DFT hopping (intra- and interlayer)."""
    return _load_pair_hopping_data(
        "all", lambda atoms, disp, i, j, di, dj, t: (disp, t, slice(None)),
    )


def _load_letb_interlayer_data():
    """LETB interlayer: ``[d, theta_12, theta_21]`` of every interlayer DFT hopping."""
    def descriptors(atoms, disp, i, j, di, dj, t):
        dsc = letb_interlayer_descriptors_array(
            np.asarray(atoms.get_cell(), dtype=float), disp,
            np.asarray(atoms.positions, dtype=float), di, dj, i, j,
        )
        return dsc, t, slice(None)
    return _load_pair_hopping_data("interlayer", descriptors)


def _load_letb_intralayer_data(nn_val):
    """LETB intralayer: shell-``nn_val`` descriptors of the matching intralayer DFT hoppings."""
    def descriptors(atoms, disp, i, j, di, dj, t):
        dsc, ix = letb_intralayer_descriptors_array(
            np.asarray(atoms.get_cell(), dtype=float), disp,
            np.asarray(atoms.positions, dtype=float), di, dj, i, j, nn_val,
        )
        return dsc, t[ix], ix
    return _load_pair_hopping_data("intralayer", descriptors)


def _load_letb_data(r_cut):
    """Combined LETB: descriptors from the atoms, aligned to the DFT hoppings.

    Each ``xdata["hopping"]`` block is the descriptor dict of
    :func:`get_letb_hopping_descriptors` with a boolean ``pair_mask`` selecting the
    pairs that have a reference hopping.
    """
    hopping_data = load_hopping_data(hopping_type="all")
    xdata = {"hopping": [], "hopping_dist": []}
    ydata = {"hopping": []}
    for k, atoms in enumerate(hopping_data["atoms"]):
        dsc, (pair_i, pair_j, pair_v) = get_letb_hopping_descriptors(atoms, cutoff=r_cut)
        y_row, mask = _ydata_hopping_aligned_to_acsf_order(
            atoms, pair_i, pair_j, pair_v,
            hopping_data["i"][k], hopping_data["j"][k],
            hopping_data["di"][k], hopping_data["dj"][k], hopping_data["hopping"][k],
        )
        dsc_masked = dict(dsc)
        dsc_masked["pair_mask"] = np.asarray(mask, dtype=bool)
        xdata["hopping"].append(dsc_masked)
        xdata["hopping_dist"].append(np.linalg.norm(np.asarray(pair_v, dtype=float)[mask], axis=1))
        ydata["hopping"].append(y_row[mask])
    return xdata, ydata


def _load_tb_hopping_data(tb_name, r_cut):
    """Dispatch for the non-ACSF hopping models (canonical names, see the registry)."""
    if tb_name == "MK":
        return _load_mk_data()
    if tb_name == "LETB":
        return _load_letb_data(r_cut)
    if tb_name == "LETB_interlayer":
        return _load_letb_interlayer_data()
    if tb_name.startswith("LETB_intralayer_NN_val_"):
        return _load_letb_intralayer_data(int(tb_name.rsplit("_", 1)[1]))
    raise ValueError(f"No hopping data loader for model {tb_name!r}")


def load_data_for_model(model_name, supercells=1, level_of_theory="rVV10", **kwargs):
    """Load the train/test/full data dicts for a given model name.

    Parameters
    ----------
    model_name : str
        ``"ACSF_hoppings_sk..."`` (e.g. ``ACSF_hoppings_sk_M_10_W_6``), a
        Moon-Koshino / LETB hopping model (``MK``, ``LETB``, ``LETB_interlayer``,
        ``LETB_intralayer_NN_val_<n>``), ``"POD_energy..."`` or a classical model
        (``Tersoff``, ``REBO+Kolmogorov_Crespi`` ...); only the name is used to pick
        the data set.
    supercells : int or tuple
        Supercell repeat factors for the energy data set.
    level_of_theory : str
        Energy reference for ``POD_energy``: ``"rVV10"`` (default), ``"MBD"``
        or ``"QMC"`` (see :func:`load_energy_data`).
    **kwargs
        ACSF descriptor settings for ``ACSF_hoppings_sk``: ``acsf_M`` / ``M``
        (default 10), ``acsf_W`` / ``W`` (default 3), ``acsf_r_cut`` / ``r_cut``
        (default 6.0), ``acsf_use_envelope`` / ``use_envelope`` (default True).
        ``data_split_seed`` (int, default 42) controls the train/test split.
        ``r_cut`` (default 6.0 Å) is the neighbour cutoff of the combined ``LETB``
        descriptors and ``nn_val`` selects the shell of a bare ``LETB_intralayer``.
        Other keys are ignored, so the full fitting keyword dict can be passed.

    Returns
    -------
    xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata : dict
        Hopping models: x keys ``"hopping"`` (one descriptor block per
        ``data/hoppings`` structure), ``"hopping_dist"`` (bond lengths); y key
        ``"hopping"`` (reference hoppings, one array per structure).
        ``POD_energy``: x key ``"energy"`` (list of ``ase.Atoms``); y keys
        ``"energy"`` (total energies) and ``"forces"`` (list of ``(n_atoms, 3)``).
    """
    split_seed = int(kwargs.get("data_split_seed", DEFAULT_DATA_SPLIT_SEED))

    if model_name.startswith("ACSF_hoppings_sk"):
        xdata, ydata = _load_acsf_sk_hopping_data(
            M=int(kwargs.get("acsf_M", kwargs.get("M", 10))),
            W=int(kwargs.get("acsf_W", kwargs.get("W", 3))),
            r_cut=float(kwargs.get("acsf_r_cut", kwargs.get("r_cut", 6.0))),
            use_envelope=bool(kwargs.get("acsf_use_envelope", kwargs.get("use_envelope", True))),
        )
    elif not model_name.startswith("POD_energy") and not is_classical_model(model_name) \
            and is_hopping_model(model_name):
        tb_name = canonical_name(model_name, {"nn_val": kwargs.get("nn_val")})
        xdata, ydata = _load_tb_hopping_data(tb_name, float(kwargs.get("r_cut", 6.0)))
    elif model_name.startswith("POD_energy") or is_classical_model(model_name):
        # Classical models are fitted to the interlayer data, except plain Tersoff
        # (strained monolayer).
        spec = parse_baseline_name(model_name)
        int_type = "intralayer" if spec and uses_intralayer_data(spec.ensemble_name) else "interlayer"
        atoms_list, energies, forces = load_energy_data(
            int_type, supercells, level_of_theory=level_of_theory,
        )
        xdata = {"energy": atoms_list}
        ydata = {"energy": energies, "forces": [np.asarray(f) for f in forces]}
    else:
        raise ValueError(f"Unknown model_name '{model_name}' for data loading")

    if level_of_theory == "QMC" and is_classical_model(model_name):
        # Too few QMC points to split (as for the original classical-model fits).
        return xdata, xdata, xdata, ydata, ydata, ydata
    xdata_train, xdata_test, ydata_train, ydata_test = train_test_split(
        xdata, ydata, seed=split_seed
    )
    return xdata_train, xdata_test, xdata, ydata_train, ydata_test, ydata
