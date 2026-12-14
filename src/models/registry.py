"""
Central registry of model names, hyperparameter schemas and cache naming.

A :class:`ModelSpec` describes how a model-name string (for example
``ACSF_hoppings_sk_M_10_W_6``) is parsed into hyperparameters, which data set
it loads and which best-fit cache file it uses, so that the workflow scripts
do not need their own ``if model_name == ...`` chains.

Specs are registered by the module that implements the model:
:mod:`blg_model_builder.models.tb_models` registers the tight-binding hopping models
``ACSF_hoppings_sk``, ``MK``, ``LETB``, ``LETB_interlayer`` and ``LETB_intralayer``
on import (see :func:`ensure_tb_models_registered`).
The ``ACSF_*`` helpers below are the schema functions of the ACSF model.
"""
from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

ModelKind = Literal["hopping", "energy"]
FitKind = Literal["acsf_linear", "pod", "generic"]

_ACSF_SK_BASE = "ACSF_hoppings_sk"
_ACSF_SK_MW_RE = re.compile(r"(?i)acsf[_\-]hoppings[_\-]sk[_\-]m[_\-](\d+)[_\-]w[_\-](\d+)")


@dataclass
class ModelSpec:
    """Metadata and factory hooks for one registered model."""

    name: str
    kind: ModelKind
    fit_kind: FitKind
    match: Callable[[str], bool]
    parse_name: Callable[[str], Tuple[str, Dict[str, Any]]]
    make_hyperparams: Callable[..., Dict[str, Any]]
    cache_basename: Callable[[str, Dict[str, Any]], str]
    load_data_name: Callable[[str, Dict[str, Any]], str]
    # Builds a TB model instance from hyperparameters (hopping models only).
    tb_factory: Optional[Callable[[Dict[str, Any]], Any]] = None
    description: str = ""


_REGISTRY: Dict[str, ModelSpec] = {}
_ORDERED: List[ModelSpec] = []


def register(spec: ModelSpec) -> ModelSpec:
    """Register a model spec (first match wins for ``resolve_model_spec``)."""
    _REGISTRY[spec.name] = spec
    if spec not in _ORDERED:
        _ORDERED.append(spec)
    return spec


def list_registered_models() -> List[str]:
    """Names of all registered models, in registration order."""
    return [s.name for s in _ORDERED]


def resolve_model_spec(model_name: str) -> ModelSpec:
    """Return the first registered spec whose ``match`` accepts *model_name*."""
    for spec in _ORDERED:
        if spec.match(model_name):
            return spec
    raise ValueError(f"Unknown model_name {model_name!r}; registered: {list_registered_models()}")


def parse_model_name(model_name: str) -> Tuple[str, Dict[str, Any]]:
    """Canonical base name + hyperparameter dict parsed from *model_name*."""
    spec = resolve_model_spec(model_name)
    return spec.parse_name(model_name)


def make_hyperparams(model_name: str, **overrides: Any) -> Dict[str, Any]:
    """Build validated hyperparameters for *model_name* with optional overrides."""
    spec = resolve_model_spec(model_name)
    _, hp = spec.parse_name(model_name)
    hp.update(overrides)
    return spec.make_hyperparams(hp)


def load_data_model_name(model_name: str, hyperparameters: Optional[Dict[str, Any]] = None) -> str:
    """Name passed to :func:`DataLoader.load_data_for_model`."""
    spec = resolve_model_spec(model_name)
    _, parsed = spec.parse_name(model_name)
    hp = {**parsed, **(hyperparameters or {})}
    return spec.load_data_name(model_name, hp)


def canonical_name(model_name: str, hyperparameters: Optional[Dict[str, Any]] = None) -> str:
    """Canonical ensemble / data-set name of a registered model.

    Settings encoded in *model_name* (``_M_10_W_6``, ``_NN_val_2``) take
    priority over *hyperparameters*, which only fill in what the name lacks
    (e.g. ``nn_val`` for a bare ``LETB_intralayer``).
    """
    spec = resolve_model_spec(model_name)
    _, parsed = spec.parse_name(model_name)
    return spec.load_data_name(model_name, {**(hyperparameters or {}), **parsed})


def cache_basename(model_name: str, hyperparameters: Optional[Dict[str, Any]] = None) -> str:
    """Best-fit cache file stem (without ``.npz``) for *model_name*."""
    spec = resolve_model_spec(model_name)
    _, parsed = spec.parse_name(model_name)
    hp = {**parsed, **(hyperparameters or {})}
    return spec.cache_basename(model_name, hp)


# ── ACSF_hoppings_sk schema helpers ──────────────────────────────────────────

def _parse_acsf_mw(model_name: str) -> Tuple[str, Dict[str, Any]]:
    """Parse ``ACSF_hoppings_sk[_M_<M>_W_<W>]`` into the base name and ``{"M", "W"}``."""
    m = _ACSF_SK_MW_RE.search(model_name.replace(" ", "_"))
    if m:
        return _ACSF_SK_BASE, {"M": int(m.group(1)), "W": int(m.group(2))}
    return _ACSF_SK_BASE, {}


def _acsf_make_hyperparams(hp: Dict[str, Any]) -> Dict[str, Any]:
    """ACSF descriptor hyperparameters; ``acsf_*`` keys take priority over bare ones."""
    return {
        "M": int(hp.get("acsf_M", hp.get("M", 10))),
        "W": int(hp.get("acsf_W", hp.get("W", 3))),
        "r_cut": float(hp.get("acsf_r_cut", hp.get("r_cut", 6.0))),
        "use_envelope": bool(hp.get("acsf_use_envelope", hp.get("use_envelope", True))),
    }


def _acsf_cache_basename(model_name: str, hp: Dict[str, Any]) -> str:
    return f"{_ACSF_SK_BASE}_M_{int(hp.get('M', 10))}_W_{int(hp.get('W', 3))}_best_fit_params"


def _acsf_load_data_name(model_name: str, hp: Dict[str, Any]) -> str:
    return f"{_ACSF_SK_BASE}_M_{int(hp.get('M', 10))}_W_{int(hp.get('W', 3))}"


def ensure_tb_models_registered() -> None:
    """Import :mod:`blg_model_builder.models.tb_models`, which registers the TB models."""
    importlib.import_module("blg_model_builder.models.tb_models")


def is_hopping_model(model_name: str) -> bool:
    """True if *model_name* is a registered tight-binding hopping model.

    Accepts the full ensemble names (``ACSF_hoppings_sk_M_10_W_6``, ``MK``,
    ``LETB``, ``LETB_interlayer``, ``LETB_intralayer_NN_val_<n>``) and the bare
    ``LETB_intralayer`` / legacy ``intralayer_LETB...`` / ``interlayer_LETB`` names.
    """
    ensure_tb_models_registered()
    try:
        return resolve_model_spec(str(model_name)).kind == "hopping"
    except ValueError:
        return False
