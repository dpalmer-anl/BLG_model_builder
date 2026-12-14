"""
Tight-binding hopping models and reciprocal-space helpers.

Supported hopping models:

* ``ACSF_hoppings_sk`` -- a linear model on the Slater-Koster-split ACSF
  descriptors of
  :func:`blg_model_builder.models.tb_descriptors.get_acsf_sk_hopping_descriptors`.
  Model names encode the descriptor size, e.g. ``ACSF_hoppings_sk_M_10_W_6``.
* ``MK`` -- the 3-parameter Moon-Koshino bilayer-graphene hopping
  (:func:`mk_hopping`), a function of the bond vector only.
* ``LETB_interlayer`` (10 parameters), ``LETB_intralayer_NN_val_<1|2|3>``
  (2 / 4 / 4 parameters, one nearest-neighbour shell each) and ``LETB`` (all of
  them, 20 parameters) -- the local-environment tight-binding model of
  Fang & Kaxiras, Phys. Rev. B 93, 235153 (2016), with descriptors from
  :mod:`blg_model_builder.models.tb_descriptors`.

Importing this module registers the models in
:mod:`blg_model_builder.models.registry`.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union

import numpy as np

# xp = cupy when a GPU is present, numpy otherwise (used for hopping evaluation).
try:
    import cupy as xp
    _GPU: bool = bool(xp.cuda.is_available())
except (ImportError, Exception):
    _GPU = False
if not _GPU:
    xp = np


# ── TB model classes ─────────────────────────────────────────────────────────

class TBModelBase(ABC):
    """Base class for tight-binding hopping models.

    Mirrors the ``get_parameters`` / ``set_parameters`` pattern of the LAMMPS
    calculators.  Instances are callable as ``model(descriptors, params=None)``.
    """

    base_name: str = ""
    fit_kind: str = "generic"
    param_bound: float = 1e4

    def __init__(self, hyperparameters: Optional[Dict[str, Any]] = None):
        self.hyperparameters: Dict[str, Any] = dict(hyperparameters or {})
        self._params: Optional[np.ndarray] = None

    @property
    def canonical_name(self) -> str:
        return self.base_name

    def set_parameters(self, params: Union[np.ndarray, list, tuple]) -> None:
        self._params = np.asarray(params, dtype=float)

    def get_parameters(self) -> np.ndarray:
        if self._params is None:
            raise ValueError(f"{self.base_name}: parameters not set")
        return np.asarray(self._params, dtype=float).copy()

    def __call__(self, descriptors, params=None):
        """Evaluate hoppings with *params* (defaults to the stored parameters)."""
        p = self._params if params is None else params
        return self.evaluate(descriptors, p)

    @abstractmethod
    def evaluate(self, descriptors, params) -> np.ndarray:
        """Compute hopping amplitudes from descriptors and parameters."""

    def default_bounds(self, n_params: int) -> np.ndarray:
        """Uniform ``[-param_bound, param_bound]`` box for every parameter."""
        b = float(self.param_bound)
        return np.array([[-b, b]] * n_params, dtype=float)

    def cache_basename(self) -> str:
        return f"{self.base_name}_best_fit_params"

    def descriptors(self, atoms, **kwargs):
        """Compute descriptors for *atoms* (subclasses may override)."""
        raise NotImplementedError(f"{self.base_name} does not implement descriptors()")

    #: ``True`` when :meth:`hopping_pairs` lists every bond in both directions
    #: (so a Bloch Hamiltonian is ``H_k = (H + H†) / 2``); ``False`` for a half
    #: neighbour list (``H_k = H + H†``).
    directed_pairs: bool = True

    def hopping_pairs(self, atoms, params, *, r_cut: float = 6.0, **kwargs):
        """Hoppings of *atoms* for the parameter vector *params*.

        Returns
        -------
        hoppings : ndarray, shape (n_pairs,)
        pair_i, pair_j : ndarray of int, shape (n_pairs,)
            Atom indices of every pair.
        pair_v : ndarray, shape (n_pairs, 3)
            Bond vector ``r_j + R - r_i`` (including the lattice shift ``R``).
        """
        raise NotImplementedError(f"{self.base_name} does not implement hopping_pairs()")


class ACSFHoppingSKModel(TBModelBase):
    """Linear hopping model on Slater-Koster-split ACSF descriptors.

    Hyperparameters: ``M`` (radial basis size), ``W`` (angular powers),
    ``r_cut`` (Å) and ``use_envelope``; see
    :func:`blg_model_builder.models.tb_descriptors.get_acsf_sk_hopping_descriptors`.
    """

    base_name = "ACSF_hoppings_sk"
    fit_kind = "acsf_linear"

    def __init__(self, hyperparameters: Optional[Dict[str, Any]] = None):
        super().__init__(hyperparameters)
        self.M = int(self.hyperparameters.get("M", 10))
        self.W = int(self.hyperparameters.get("W", 3))
        self.r_cut = float(self.hyperparameters.get("r_cut", 6.0))
        self.use_envelope = bool(self.hyperparameters.get("use_envelope", True))

    @property
    def canonical_name(self) -> str:
        return f"{self.base_name}_M_{self.M}_W_{self.W}"

    def cache_basename(self) -> str:
        return f"{self.base_name}_M_{self.M}_W_{self.W}_best_fit_params"

    def evaluate(self, descriptors, params) -> np.ndarray:
        return get_acsf_hoppings_sk(descriptors, params)

    def descriptors(self, atoms, **kwargs):
        from blg_model_builder.models.tb_descriptors import get_acsf_sk_hopping_descriptors
        kw = dict(
            M=self.M, W=self.W, r_cut=self.r_cut, use_envelope=self.use_envelope,
        )
        kw.update(kwargs)
        return get_acsf_sk_hopping_descriptors(atoms, **kw)

    directed_pairs = False  # half neighbour list

    def hopping_pairs(self, atoms, params, *, r_cut: Optional[float] = None, **kwargs):
        kw = dict(M=self.M, W=self.W, r_cut=self.r_cut if r_cut is None else float(r_cut),
                  use_envelope=self.use_envelope)
        kw.update(kwargs)
        from blg_model_builder.models.tb_descriptors import get_acsf_sk_hopping_descriptors
        dsc, (pair_i, pair_j, pair_v) = get_acsf_sk_hopping_descriptors(atoms, **kw)
        return get_acsf_hoppings_sk(dsc, params), pair_i, pair_j, pair_v


class MKHoppingModel(TBModelBase):
    """Moon-Koshino hopping (3 parameters ``[a, b, c]``), see :func:`mk_hopping`.

    Descriptors are the bond vectors ``(n_pairs, 3)``.
    """

    base_name = "MK"
    fit_kind = "generic"

    def evaluate(self, descriptors, params) -> np.ndarray:
        return mk_hopping(descriptors, params)

    def descriptors(self, atoms, *, r_cut: float = 6.0, **kwargs):
        from blg_model_builder.models.tb_descriptors import get_disp
        disp, i, j, _, _ = get_disp(atoms, cutoff=r_cut, type="all")
        return disp, (i, j, disp)

    def hopping_pairs(self, atoms, params, *, r_cut: float = 6.0, **kwargs):
        disp, (i, j, v) = self.descriptors(atoms, r_cut=r_cut)
        return self.evaluate(disp, params), i, j, v


class LETBInterlayerModel(TBModelBase):
    """LETB interlayer hopping (10 parameters), see :func:`letb_interlayer`.

    Descriptors are ``[d, theta_12, theta_21]`` rows of interlayer pairs.
    """

    base_name = "LETB_interlayer"
    fit_kind = "generic"

    def evaluate(self, descriptors, params) -> np.ndarray:
        return letb_interlayer(descriptors, params)

    def descriptors(self, atoms, *, r_cut: float = 6.0, **kwargs):
        from blg_model_builder.models.tb_descriptors import get_disp, letb_interlayer_descriptors_array
        disp, i, j, di, dj = get_disp(atoms, cutoff=r_cut, type="interlayer")
        dsc = letb_interlayer_descriptors_array(atoms.get_cell(), disp, atoms.positions, di, dj, i, j)
        return dsc, (i, j, disp)

    def hopping_pairs(self, atoms, params, *, r_cut: float = 6.0, **kwargs):
        dsc, (i, j, v) = self.descriptors(atoms, r_cut=r_cut)
        return self.evaluate(dsc, params), i, j, v


class LETBIntralayerModel(TBModelBase):
    """LETB intralayer hopping of one neighbour shell (``nn_val`` = 1, 2 or 3).

    ``nn_val = 1``: 2 parameters, ``2``: 4 parameters, ``3``: 4 parameters
    (see :func:`letb_intralayer_t01` ...).
    """

    base_name = "LETB_intralayer"
    fit_kind = "generic"

    def __init__(self, hyperparameters: Optional[Dict[str, Any]] = None):
        super().__init__(hyperparameters)
        self.nn_val = int(self.hyperparameters.get("nn_val", 1))
        if self.nn_val not in (1, 2, 3):
            raise ValueError(f"LETB intralayer nn_val must be 1, 2, or 3; got {self.nn_val}")

    @property
    def canonical_name(self) -> str:
        return f"{self.base_name}_NN_val_{self.nn_val}"

    def cache_basename(self) -> str:
        return f"{self.canonical_name}_best_fit_params"

    def evaluate(self, descriptors, params) -> np.ndarray:
        fn = {1: letb_intralayer_t01, 2: letb_intralayer_t02, 3: letb_intralayer_t03}[self.nn_val]
        return fn(descriptors, params)

    def descriptors(self, atoms, *, r_cut: float = 6.0, **kwargs):
        from blg_model_builder.models.tb_descriptors import get_disp, letb_intralayer_descriptors_array
        disp, i, j, di, dj = get_disp(atoms, cutoff=r_cut, type="intralayer")
        dsc, ix = letb_intralayer_descriptors_array(
            atoms.get_cell(), disp, atoms.positions, di, dj, i, j, self.nn_val,
        )
        return dsc, (i[ix], j[ix], disp[ix])

    def hopping_pairs(self, atoms, params, *, r_cut: float = 6.0, **kwargs):
        dsc, (i, j, v) = self.descriptors(atoms, r_cut=r_cut)
        return self.evaluate(dsc, params), i, j, v


class LETBHoppingModel(TBModelBase):
    """Combined LETB intralayer (shells 1-3) + interlayer hopping (20 parameters).

    Parameters are ``[t01 (2), t02 (4), t03 (4), interlayer (10)]``; descriptors
    come from :func:`blg_model_builder.models.tb_descriptors.get_letb_hopping_descriptors`.
    """

    base_name = "LETB"
    fit_kind = "generic"

    def evaluate(self, descriptors, params) -> np.ndarray:
        return get_letb_hoppings(descriptors, params)

    def descriptors(self, atoms, *, r_cut: float = 6.0, **kwargs):
        from blg_model_builder.models.tb_descriptors import get_letb_hopping_descriptors
        return get_letb_hopping_descriptors(atoms, cutoff=r_cut)

    def hopping_pairs(self, atoms, params, *, r_cut: float = 6.0, **kwargs):
        dsc, (i, j, v) = self.descriptors(atoms, r_cut=r_cut)
        return self.evaluate(dsc, params), i, j, v


def create_tb_model(model_name: str, hyperparameters: Optional[Dict[str, Any]] = None) -> TBModelBase:
    """Build a TB model instance from a model name such as ``ACSF_hoppings_sk_M_10_W_6``."""
    from blg_model_builder.models.registry import make_hyperparams, resolve_model_spec
    spec = resolve_model_spec(model_name)
    if spec.tb_factory is None:
        raise ValueError(f"Model {model_name!r} has no TB factory")
    hp = make_hyperparams(model_name, **(hyperparameters or {}))
    return spec.tb_factory(hp)


def get_tb_callable(model_name: str, hyperparameters: Optional[Dict[str, Any]] = None):
    """Return a ``(descriptors, params) -> hoppings`` callable for UQ scripts."""
    return create_tb_model(model_name, hyperparameters)


# ── ACSF hoppings ────────────────────────────────────────────────────────────

def get_acsf_hoppings_sk(descriptors, params):
    """
    Evaluate the linear ACSF-SK hopping model, ``hopping = descriptors @ params``.

    Parameters
    ----------
    descriptors : ndarray, shape (n_pairs, n_features)
        Output of ``get_acsf_sk_hopping_descriptors``.
    params : ndarray, shape (n_features,)
        Linear model weights.

    Returns
    -------
    hoppings : ndarray, shape (n_pairs,)
        CuPy array when a GPU is in use, NumPy otherwise.

    Raises
    ------
    ValueError
        If the feature dimension of *descriptors* and *params* disagree.
    """
    descriptors_sk = xp.asarray(descriptors, dtype=xp.float64)
    params = xp.asarray(params, dtype=xp.float64)

    n_feat_d = descriptors_sk.shape[1] if descriptors_sk.ndim == 2 else descriptors_sk.shape[0]
    n_feat_p = params.shape[0]
    if n_feat_d != n_feat_p:
        raise ValueError(
            f"Feature dimension mismatch: descriptors has {n_feat_d} features "
            f"but params has leading dimension {n_feat_p}."
        )

    return descriptors_sk @ params


# ── Moon-Koshino ─────────────────────────────────────────────────────────────

MK_N_PARAMS = 3
_MK_A0 = 1.42  # in-plane C-C distance (Å)
_MK_D0 = 3.35  # interlayer distance (Å)


def mk_hopping(descriptors, parameters):
    """Moon-Koshino hopping (Moon & Koshino, Phys. Rev. B 85, 195458 (2012)).

    ``t(r) = V_pp-pi (1 - n²) + V_pp-sigma n²`` with ``n = z / |r|``,
    ``V_pp-pi = a exp(-b (r - a0))`` and ``V_pp-sigma = c exp(-b (r - d0))``,
    ``a0 = 1.42`` Å, ``d0 = 3.35`` Å.

    Parameters
    ----------
    descriptors : ndarray, shape (n_pairs, 3)
        Bond vectors in Å.
    parameters : array_like, shape (3,)
        ``[a, b, c]`` (``a`` and ``c`` in eV, ``b`` in 1/Å).
    """
    descriptors = np.asarray(descriptors, dtype=float)
    r = np.linalg.norm(descriptors, axis=1)
    a, b, c = np.asarray(parameters, dtype=float).ravel()
    n = descriptors[:, 2] / r
    v_p = a * np.exp(-b * (r - _MK_A0))
    v_s = c * np.exp(-b * (r - _MK_D0))
    return v_p * (1 - n ** 2) + v_s * n ** 2


# ── LETB ─────────────────────────────────────────────────────────────────────

LETB_N_PARAMS = 20  # t01 (2) + t02 (4) + t03 (4) + interlayer (10)
_LETB_INTER_A0 = 4.649  # distance scale of the interlayer functions (Å)


def letb_intralayer_t01(descriptors, t01_params):
    """First-neighbour hopping ``p0 + p1 a``; descriptors ``[a]`` (or a 1-D array of ``a``)."""
    a = np.asarray(descriptors, dtype=float)
    if a.ndim == 2:
        a = a[:, 0]
    return a * t01_params[1] + t01_params[0]


def letb_intralayer_t02(descriptors, t02_params):
    """Second-neighbour hopping ``p0 + [h1, h2, b] . p[1:]``."""
    return np.dot(np.asarray(descriptors, dtype=float), t02_params[1:]) + t02_params[0]


def letb_intralayer_t03(descriptors, t03_params):
    """Third-neighbour hopping ``p0 + [c, h, l] . p[1:]``."""
    return np.dot(np.asarray(descriptors, dtype=float), t03_params[1:]) + t03_params[0]


def letb_intralayer(descriptors, parameters):
    """Intralayer LETB hoppings of all pairs of one structure.

    Parameters
    ----------
    descriptors : tuple
        ``(t01, t02, t03, distances)`` from
        :func:`blg_model_builder.models.tb_descriptors.letb_intralayer_descriptors`.
    parameters : array_like, shape (10,) or dict
        ``[t01 (2), t02 (4), t03 (4)]`` or ``{"t01": ..., "t02": ..., "t03": ...}``.

    Returns
    -------
    ndarray, shape (n_pairs,)
        Hoppings of the pairs in the three shells; all other pairs are zero.
    """
    if isinstance(parameters, dict):
        t01_params, t02_params, t03_params = (parameters[k] for k in ("t01", "t02", "t03"))
    else:
        parameters = np.asarray(parameters, dtype=float).ravel()
        t01_params, t02_params, t03_params = parameters[:2], parameters[2:6], parameters[6:]

    from blg_model_builder.models.tb_descriptors import letb_intralayer_shells

    t01, t02, t03, distances = descriptors
    ix1, ix2, ix3 = letb_intralayer_shells(distances)
    stack = lambda t: np.vstack([np.asarray(t[key]) for key in t]).T  # noqa: E731
    hoppings = np.zeros(len(distances))
    hoppings[ix1] = letb_intralayer_t01(np.asarray(t01["a"]), t01_params)
    hoppings[ix2] = letb_intralayer_t02(stack(t02), t02_params)
    hoppings[ix3] = letb_intralayer_t03(stack(t03), t03_params)
    return hoppings


def letb_interlayer(descriptors, parameters):
    """Interlayer LETB hopping of Fang & Kaxiras, Phys. Rev. B 93, 235153 (2016).

    ``t = v0(r) + v3(r) [cos 3 th12 + cos 3 th21] + v6(r) [cos 6 th12 + cos 6 th21]``
    with ``r`` the bond length in units of 4.649 Å.

    Parameters
    ----------
    descriptors : ndarray, shape (n_pairs, 3) or dict
        Rows ``[d, theta_12, theta_21]`` (``d`` in Å, angles in rad), or a dict with
        the keys ``d``, ``theta_12``, ``theta_21``.
    parameters : array_like, shape (10,)
        ``[a0, b0, c0, a3, b3, c3, a6, b6, c6, d6]``.
    """
    a0, b0, c0, a3, b3, c3, a6, b6, c6, d6 = np.asarray(parameters, dtype=float).ravel()
    if isinstance(descriptors, dict):
        r, theta12, theta21 = descriptors["d"], descriptors["theta_12"], descriptors["theta_21"]
    else:
        descriptors = np.asarray(descriptors, dtype=float)
        r, theta12, theta21 = descriptors[:, 0], descriptors[:, 1], descriptors[:, 2]
    r = np.asarray(r) / _LETB_INTER_A0
    v0 = a0 * np.exp(-b0 * r ** 2) * np.cos(c0 * r)
    v3 = a3 * r ** 2 * np.exp(-b3 * (r - c3) ** 2)
    v6 = a6 * np.exp(-b6 * (r - c6) ** 2) * np.sin(d6 * r)
    return (
        v0
        + v3 * (np.cos(3 * theta12) + np.cos(3 * theta21))
        + v6 * (np.cos(6 * theta12) + np.cos(6 * theta21))
    )


def get_letb_hoppings(descriptors, parameters):
    """Full LETB hopping model (intralayer shells + interlayer) of one structure.

    Parameters
    ----------
    descriptors : dict
        Output of ``get_letb_hopping_descriptors`` (optionally with ``pair_mask``);
        keys ``intra`` (for :func:`letb_intralayer`) and ``inter`` (for
        :func:`letb_interlayer`).
    parameters : array_like, shape (20,)
        ``[t01 (2), t02 (4), t03 (4), interlayer (10)]``.

    Returns
    -------
    ndarray, shape (n_pairs,)
        Intralayer hoppings followed by interlayer hoppings; if
        ``descriptors["pair_mask"]`` is present only the masked entries are returned
        (pairs with a reference hopping).
    """
    params = np.asarray(parameters, dtype=float).ravel()
    if params.size != LETB_N_PARAMS:
        raise ValueError(
            f"LETB expects {LETB_N_PARAMS} parameters (t01=2, t02=4, t03=4, inter=10); "
            f"got {params.size}."
        )
    if not isinstance(descriptors, dict):
        raise TypeError(
            "get_letb_hoppings expects the descriptor dict of get_letb_hopping_descriptors"
        )
    hop_intra = np.asarray(letb_intralayer(descriptors["intra"], params[:10]), dtype=float)
    hop_inter = np.asarray(letb_interlayer(descriptors["inter"], params[10:]), dtype=float)
    hoppings = np.concatenate([hop_intra.ravel(), hop_inter.ravel()])

    pair_mask = descriptors.get("pair_mask")
    if pair_mask is not None:
        pair_mask = np.asarray(pair_mask, dtype=bool).ravel()
        if pair_mask.size != hoppings.size:
            raise ValueError(
                f"LETB pair_mask length {pair_mask.size} != hoppings length {hoppings.size}"
            )
        hoppings = hoppings[pair_mask]
    return hoppings


# ── Reciprocal-space helpers ─────────────────────────────────────────────────

def get_recip_cell(cell):
    """Reciprocal lattice vectors of a real-space cell.

    Parameters
    ----------
    cell : ndarray, shape (3, 3)
        Real-space cell whose **columns** are the lattice vectors
        (i.e. pass ``atoms.cell.T``).

    Returns
    -------
    ndarray, shape (3, 3)
        Reciprocal cell whose **rows** are ``b_1, b_2, b_3`` (including the
        factor 2π), so Cartesian k-points are ``k_reduced @ recip_cell``.
    """
    a1 = cell[:, 0]
    a2 = cell[:, 1]
    a3 = cell[:, 2]

    volume = np.dot(a1, np.cross(a2, a3))

    b1 = 2 * np.pi * np.cross(a2, a3) / volume
    b2 = 2 * np.pi * np.cross(a3, a1) / volume
    b3 = 2 * np.pi * np.cross(a1, a2) / volume

    return np.array([b1, b2, b3])


def k_uniform_mesh(mesh_size):
    """Uniform Γ-centred k-point mesh in reduced coordinates.

    Parameters
    ----------
    mesh_size : sequence of 3 ints
        Number of k-points along each reciprocal lattice vector.

    Returns
    -------
    ndarray, shape (prod(mesh_size), 3)
        Reduced k-points ``(i/n1, j/n2, k/n3)`` for ``0 <= i < n1`` etc.,
        ordered with the last index varying fastest.  Always contains Γ.
    """
    mesh_size = tuple(int(n) for n in mesh_size)
    k_vec = np.mgrid[0:mesh_size[0], 0:mesh_size[1], 0:mesh_size[2]].astype(float)
    k_vec /= np.array(mesh_size, dtype=float)[:, np.newaxis, np.newaxis, np.newaxis]
    return k_vec.reshape(3, -1).T


def k_path(sym_pts, nk):
    """Piecewise-linear k-path through high-symmetry points.

    Parameters
    ----------
    sym_pts : array_like, shape (n_nodes, 3)
        High-symmetry points ("nodes") in reduced coordinates.
    nk : int
        Approximate total number of k-points; each of the ``n_nodes - 1``
        segments gets ``nk // (n_nodes - 1)`` points (start included, end
        excluded) and the final node is appended.

    Returns
    -------
    kvec : ndarray, shape (n_k, 3)
        k-points along the path in reduced coordinates.
    k_dist : ndarray, shape (n_k,)
        Accumulated path length at each k-point (in reduced coordinates),
        for use as the x axis of a band-structure plot.
    k_node : ndarray, shape (n_nodes,)
        Accumulated path length at each node.
    """
    k_list = np.array(sym_pts)
    n_nodes = k_list.shape[0]

    mesh_step = nk // (n_nodes - 1)
    step = np.arange(0, mesh_step, 1) / mesh_step

    kvec = np.zeros((0, 3))
    knode = np.zeros(n_nodes)
    for i in range(n_nodes - 1):
        n1 = k_list[i, :]
        n2 = k_list[i + 1, :]
        segment = np.outer((n2 - n1), step).T + n1
        knode[i + 1] = np.linalg.norm(n2 - n1) + knode[i]
        kvec = np.vstack((kvec, segment))
    kvec = np.vstack((kvec, k_list[-1, :]))

    k_dist = np.zeros(np.shape(kvec)[0])
    for i in range(1, np.shape(kvec)[0]):
        k_dist[i] = np.linalg.norm(kvec[i, :] - kvec[i - 1, :]) + k_dist[i - 1]

    return kvec, k_dist, knode


# ── Register TB models in the central registry ───────────────────────────────

# ``LETB_intralayer[_NN_val_<n>]`` and the legacy ``intralayer_LETB[_NN_val_<n>]``.
_LETB_INTRA_RE = re.compile(
    r"(?:LETB_intralayer|intralayer_LETB)(?:[_\-]NN[_\-]val[_\-](?P<nn>\d))?", re.IGNORECASE,
)

def _register_tb_models() -> None:
    from blg_model_builder.models.registry import (
        ModelSpec,
        _acsf_cache_basename,
        _acsf_load_data_name,
        _acsf_make_hyperparams,
        _parse_acsf_mw,
        register,
    )

    register(ModelSpec(
        name="ACSF_hoppings_sk",
        kind="hopping",
        fit_kind="acsf_linear",
        match=lambda n: n.startswith("ACSF_hoppings_sk"),
        parse_name=_parse_acsf_mw,
        make_hyperparams=_acsf_make_hyperparams,
        cache_basename=_acsf_cache_basename,
        load_data_name=_acsf_load_data_name,
        tb_factory=ACSFHoppingSKModel,
        description="ACSF hopping with SK physics baked into descriptors",
    ))

    # Fixed-form hopping models: canonical name == cache stem == data-set name.
    def _simple(name, pattern, model_cls, description, parse=None):
        rx = re.compile(pattern, re.IGNORECASE)
        register(ModelSpec(
            name=name,
            kind="hopping",
            fit_kind="generic",
            match=lambda n: rx.fullmatch(n.strip()) is not None,
            parse_name=parse or (lambda n: (name, {})),
            make_hyperparams=lambda hp: {},
            cache_basename=lambda n, hp: f"{name}_best_fit_params",
            load_data_name=lambda n, hp: name,
            tb_factory=model_cls,
            description=description,
        ))

    _simple("MK", r"MK", MKHoppingModel, "Moon-Koshino hopping (3 parameters)")
    _simple("LETB", r"LETB(_hoppings)?", LETBHoppingModel,
            "LETB intralayer (shells 1-3) + interlayer hopping (20 parameters)")
    _simple("LETB_interlayer", r"(LETB_interlayer|interlayer_LETB)", LETBInterlayerModel,
            "LETB interlayer hopping (10 parameters)")

    def _parse_letb_intralayer(n: str):
        m = _LETB_INTRA_RE.fullmatch(n.strip())
        nn = m.group("nn") if m else None
        return "LETB_intralayer", ({} if nn is None else {"nn_val": int(nn)})

    def _letb_intralayer_hp(hp: Dict[str, Any]) -> Dict[str, Any]:
        if hp.get("nn_val") is None:
            raise ValueError(
                "LETB intralayer models need the neighbour shell: use the name "
                "LETB_intralayer_NN_val_<1|2|3> or pass --nn-val <1|2|3>."
            )
        nn = int(hp["nn_val"])
        if nn not in (1, 2, 3):
            raise ValueError(f"LETB intralayer nn_val must be 1, 2, or 3; got {nn}")
        return {"nn_val": nn}

    register(ModelSpec(
        name="LETB_intralayer",
        kind="hopping",
        fit_kind="generic",
        match=lambda n: _LETB_INTRA_RE.fullmatch(n.strip()) is not None,
        parse_name=_parse_letb_intralayer,
        make_hyperparams=_letb_intralayer_hp,
        cache_basename=lambda n, hp: f"LETB_intralayer_NN_val_{_letb_intralayer_hp(hp)['nn_val']}_best_fit_params",
        load_data_name=lambda n, hp: f"LETB_intralayer_NN_val_{_letb_intralayer_hp(hp)['nn_val']}",
        tb_factory=LETBIntralayerModel,
        description="LETB intralayer hopping of one neighbour shell (nn_val 1/2/3)",
    ))


_register_tb_models()
