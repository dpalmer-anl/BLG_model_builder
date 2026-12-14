"""Classical (non-POD) interatomic-potential models and their naming conventions.

The classical models are fitted to the same bilayer-graphene DFT data as
``POD_energy`` and can be used in every workflow stage (fit, sample, analysis):

==============================  ===========================================  =====================
Model name                      Potential (LAMMPS)                           Flat parameter vector
==============================  ===========================================  =====================
``Tersoff``                     ``tersoff`` (intralayer data)                ``[Tersoff(14), E0]``
``Kolmogorov_Crespi``           ``kolmogorov/crespi/full``                   ``[KC(8), E0]``
``DRIP``                        ``drip``                                     ``[DRIP(8), E0]``
``Tersoff+Kolmogorov_Crespi``   ``hybrid/overlay tersoff kolmogorov/...``    ``[KC(8), Tersoff(14), E0]``
``Tersoff+DRIP``                ``hybrid/overlay tersoff zero drip``         ``[DRIP(8), Tersoff(14), E0]``
``REBO+Kolmogorov_Crespi``      ``hybrid/overlay kolmogorov/... rebo``       ``[KC(8), REBO(7), E0]``
``REBO+DRIP``                   ``hybrid/overlay drip rebo``                 ``[DRIP(8), REBO(7), E0]``
==============================  ===========================================  =====================

The last parameter ``E0`` is a per-atom energy offset (total offset ``E0 * n_atoms``; the\nDFT energies are absolute and the training structures have 2-76 atoms).  It is never written\nto a potential file.\n\nAdding ``+LJ_continuum`` (``REBO+Kolmogorov_Crespi+LJ_continuum``,
``REBO+DRIP+LJ_continuum``, ``POD+LJ_continuum``) puts the bilayer on a fixed
continuum Lennard-Jones 9-3 hBN substrate (:mod:`blg_model_builder.models.lj_continuum`).
The substrate has no fitted parameters and is not part of the bilayer-in-vacuum
training data, so a ``+LJ_continuum`` model **shares the ensemble of its base model**:
fit and sample the base model (``REBO+Kolmogorov_Crespi``; ``POD_energy`` for
``POD+LJ_continuum``) and pass the ``+LJ_continuum`` name to the analysis steps.
The fit and sampling steps accept the ``+LJ_continuum`` names too and resolve them to
the base model.

Names are case-insensitive and ``KC`` / ``-`` are accepted for
``Kolmogorov_Crespi`` / ``_`` (``REBO+KOLMOGOROV-CRESPI+LJ-CONTINUUM``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

LJ_SUFFIX = "+LJ_continuum"

# Parameter-block sizes (see lammps_calculators).
N_TERSOFF, N_KC, N_DRIP, N_REBO = 14, 8, 8, 7

#: Base models whose parameters are listed in the table above.
CLASSICAL_BASE_MODELS: Tuple[str, ...] = (
    "Tersoff",
    "Kolmogorov_Crespi",
    "DRIP",
    "Tersoff+Kolmogorov_Crespi",
    "Tersoff+DRIP",
    "REBO+Kolmogorov_Crespi",
    "REBO+DRIP",
)

#: Models that put the bilayer on the fixed continuum LJ substrate.
LJ_CONTINUUM_MODELS: Tuple[str, ...] = (
    "POD+LJ_continuum",
    "REBO+Kolmogorov_Crespi+LJ_continuum",
    "REBO+DRIP+LJ_continuum",
)

_TOKEN_ALIASES = {
    "tersoff": "Tersoff",
    "rebo": "REBO",
    "kc": "Kolmogorov_Crespi",
    "kolmogorov_crespi": "Kolmogorov_Crespi",
    "drip": "DRIP",
    "lj_continuum": "LJ_continuum",
    "pod": "POD",
}

# Optional suffix of POD ensemble folders: ``_POD_index_<i>_<hash>`` / ``_M_<m>_W_<w>``.
_POD_SUFFIX_RE = re.compile(r"(_POD_index_\d+_[0-9a-fA-F]+|_[Mm][_-]\d+[_-][Ww][_-]\d+)$")


@dataclass(frozen=True)
class BaselineSpec:
    """Parsed classical / LJ-substrate model name."""

    #: Canonical full name (e.g. ``REBO+Kolmogorov_Crespi+LJ_continuum``).
    name: str
    #: Fit / ensemble model: ``REBO+Kolmogorov_Crespi``, or ``POD_energy[suffix]`` for POD.
    ensemble_name: str
    #: ``"classical"`` or ``"pod"``.
    kind: str
    #: True when the fixed continuum LJ substrate is added.
    lj_continuum: bool
    #: Components of the classical base, e.g. ``("REBO", "DRIP")`` (``("POD",)`` for POD).
    components: Tuple[str, ...]


def parse_baseline_name(name: str) -> Optional[BaselineSpec]:
    """Parse a classical / LJ-substrate model name; ``None`` for any other name."""
    raw = str(name).strip()
    if not raw:
        return None
    suffix = ""
    m = _POD_SUFFIX_RE.search(raw)
    body = raw
    if m and raw.lower().startswith("pod+"):
        suffix, body = m.group(1), raw[: m.start()]
    tokens: List[str] = []
    for tok in body.split("+"):
        key = tok.strip().lower().replace("-", "_")
        if key not in _TOKEN_ALIASES:
            return None
        tokens.append(_TOKEN_ALIASES[key])
    lj = tokens[-1] == "LJ_continuum" if tokens else False
    comps = tuple(t for t in tokens if t != "LJ_continuum")
    if not comps:
        return None
    if comps == ("POD",):
        if not lj:
            return None
        base = "POD_energy" + suffix
        return BaselineSpec(
            name="POD" + LJ_SUFFIX + suffix, ensemble_name=base,
            kind="pod", lj_continuum=True, components=comps,
        )
    if suffix:
        return None
    base = "+".join(comps)
    if base not in CLASSICAL_BASE_MODELS:
        return None
    return BaselineSpec(
        name=base + (LJ_SUFFIX if lj else ""), ensemble_name=base,
        kind="classical", lj_continuum=lj, components=comps,
    )


def canonical_model_name(name: str) -> str:
    """Canonical spelling of a classical / LJ model name; other names are returned unchanged."""
    spec = parse_baseline_name(name)
    return spec.name if spec is not None else str(name).strip()


def is_classical_model(name: str) -> bool:
    """True for the LAMMPS classical models (with or without ``+LJ_continuum``)."""
    spec = parse_baseline_name(name)
    return spec is not None and spec.kind == "classical"


def is_lj_continuum_model(name: str) -> bool:
    """True when *name* adds the fixed continuum LJ substrate."""
    spec = parse_baseline_name(name)
    return spec is not None and spec.lj_continuum


def ensemble_model_name(name: str) -> str:
    """Name of the model whose ensemble / fit serves *name* (drops ``+LJ_continuum``)."""
    spec = parse_baseline_name(name)
    return spec.ensemble_name if spec is not None else str(name).strip()


def default_supercells(base_name: str) -> int:
    """Default supercell multiplier of the training structures for a classical base model.

    Tersoff+KC / Tersoff+DRIP use 2x2 interlayer supercells so the long KC / DRIP
    cutoff sees enough neighbours; all other models use the primitive cell.
    """
    return 2 if base_name in ("Tersoff+Kolmogorov_Crespi", "Tersoff+DRIP") else 1


def default_interlayer_cutoff(base_name: str) -> float:
    """Default interlayer cutoff (Å): 10 for REBO+KC, 14 otherwise.

    (The original Tersoff+KC used 20 Å, which makes ``kolmogorov/crespi/full`` fail with a
    zero layer-normal on a few of the 256-atom training structures.)
    """
    if base_name == "REBO+Kolmogorov_Crespi":
        return 10.0
    return 14.0


def uses_intralayer_data(base_name: str) -> bool:
    """Only plain ``Tersoff`` is fitted to the strained-monolayer data."""
    return base_name == "Tersoff"


def has_per_atom_shift(base_name: str) -> bool:
    """True: every classical model carries a per-atom energy offset ``E0``."""
    return True


def n_physical_params(base_name: str) -> int:
    """Number of potential parameters of a base model (without the shift)."""
    sizes = {"Tersoff": N_TERSOFF, "Kolmogorov_Crespi": N_KC, "DRIP": N_DRIP, "REBO": N_REBO}
    return sum(sizes[c] for c in base_name.split("+"))


def param_layout(base_name: str) -> List[Tuple[str, int]]:
    """``[(block, n)]`` of the flat vector (the trailing shift is not listed)."""
    inter = {"Kolmogorov_Crespi": ("kc", N_KC), "DRIP": ("drip", N_DRIP)}
    spec = parse_baseline_name(base_name)
    comps = spec.components if spec is not None else tuple(base_name.split("+"))
    if comps == ("Tersoff",):
        return [("tersoff", N_TERSOFF)]
    if comps in (("Kolmogorov_Crespi",), ("DRIP",)):
        return [inter[comps[0]]]
    if comps[0] == "Tersoff":
        return [inter[comps[1]], ("tersoff", N_TERSOFF)]
    return [inter[comps[1]], ("rebo", N_REBO)]


def interlayer_block(base_name: str) -> Optional[str]:
    """Name of the interlayer block (``"kc"`` / ``"drip"``) of a base model, if any."""
    for name, _ in param_layout(base_name):
        if name in ("kc", "drip"):
            return name
    return None


def build_calculator(
    name: str,
    params,
    *,
    lj_continuum: Optional[bool] = None,
    **kwargs: Any,
):
    """Construct the LAMMPS calculator of a classical / LJ-substrate model.

    Parameters
    ----------
    name : str
        Model name (see module docstring); aliases are accepted.
    params : array-like
        Flat parameter vector ``[blocks..., shift]`` (the shift may be omitted) for
        classical models, or the POD coefficients for ``POD+LJ_continuum`` (the
        ``hyperparams`` keyword is then required).
    lj_continuum : bool, optional
        Override whether the substrate is added (default: from the name).
    **kwargs
        Forwarded to the calculator (``elements``, ``cutoff`` ...).
    """
    from blg_model_builder.models import lammps_calculators as lc  # noqa: PLC0415

    spec = parse_baseline_name(name)
    if spec is None:
        raise ValueError(f"Not a classical / LJ-continuum model name: {name!r}")
    lj = spec.lj_continuum if lj_continuum is None else bool(lj_continuum)
    p = np.asarray(params, dtype=float).ravel()
    if spec.kind == "pod":
        hyperparams = kwargs.pop("hyperparams")
        return lc.PODLammpsCalculator(hyperparams, p, lj_continuum=lj, **kwargs)

    base = spec.ensemble_name
    n = n_physical_params(base)
    if p.size == n:
        p = np.append(p, 0.0)
    if p.size != n + 1:
        raise ValueError(f"{base}: expected {n} (+1 shift) parameters, got {p.size}")
    shift = float(p[-1])
    blocks: Dict[str, np.ndarray] = {}
    off = 0
    for block, k in param_layout(base):
        blocks[block] = p[off:off + k]
        off += k
    elements = kwargs.pop("elements", ["C"])
    cutoff = kwargs.pop("cutoff", default_interlayer_cutoff(base))

    if base == "Tersoff":
        calc = lc.TersoffLammpsCalculator(np.append(blocks["tersoff"], shift), elements=elements)
    elif base == "Kolmogorov_Crespi":
        calc = lc.KolmogorovCrespiLammpsCalculator(
            np.append(blocks["kc"], shift), cutoff=cutoff, elements=elements)
    elif base == "DRIP":
        calc = lc.DRIPLammpsCalculator(
            np.append(blocks["drip"], shift), cutoff=cutoff, elements=elements)
    elif base == "Tersoff+Kolmogorov_Crespi":
        calc = lc.TersoffKCLammpsCalculator(
            blocks["tersoff"], blocks["kc"], kc_cutoff=cutoff, elements=elements, shift=shift)
    elif base == "Tersoff+DRIP":
        calc = lc.TersoffDRIPLammpsCalculator(
            blocks["tersoff"], blocks["drip"], cutoff=cutoff, elements=elements, shift=shift)
    elif base == "REBO+Kolmogorov_Crespi":
        calc = lc.ReboKCLammpsCalculator(
            blocks["rebo"], blocks["kc"], kc_cutoff=cutoff, elements=elements, shift=shift)
    elif base == "REBO+DRIP":
        calc = lc.ReboDRIPLammpsCalculator(
            blocks["rebo"], blocks["drip"], drip_cutoff=cutoff, elements=elements, shift=shift)
    else:  # pragma: no cover
        raise ValueError(f"Unhandled base model {base!r}")
    if lj:
        calc.enable_lj_continuum()
    return calc
