"""
Shared CLI model-name handling for BLG UQ workflow scripts.

Users can pass the exact folder name under ``ensembles/``
(e.g. ``ACSF_hoppings_sk_M_12_W_1``, ``POD_energy_POD_index_9_<hash>``) to
any entry point.  Bare base names are expanded only when the name does not
already encode the corresponding tags:

* ``ACSF_hoppings_sk`` -> ``ACSF_hoppings_sk_M_<M>_W_<W>`` (``-M`` / ``-W``);
* ``MK``, ``LETB`` and ``LETB_interlayer`` are used as they are;
  ``LETB_intralayer`` -> ``LETB_intralayer_NN_val_<n>`` with ``--nn-val <n>``
  (the legacy spellings ``interlayer_LETB`` and ``intralayer_LETB_NN_val_<n>`` map to
  the same names);
* ``POD_energy`` -> ``POD_energy_POD_index_<i>_<hash>`` with ``--POD-index``,
  otherwise ``POD_energy_M_<M>_W_<W>``;
* classical potentials (``Tersoff``, ``Kolmogorov_Crespi``, ``DRIP``, ``Tersoff+DRIP``,
  ``REBO+Kolmogorov_Crespi`` ...; see :mod:`blg_model_builder.models.baseline_models`)
  are used as they are.  ``+LJ_continuum`` names (``POD+LJ_continuum``,
  ``REBO+DRIP+LJ_continuum``) resolve to the ensemble of their base model, because the
  fixed substrate has no fitted parameters.

Also normalises common flag aliases so ``--models`` / ``--model`` /
``--model_name`` / ``-m`` select the model instead of being mis-parsed as
hyperparameters, and ``--tb-models`` aliases ``--tb-model``.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Sequence

from blg_model_builder.cli.hyperparams import collect_hyperparams
from blg_model_builder.models.baseline_models import parse_baseline_name
from blg_model_builder.models.registry import canonical_name, is_hopping_model

__all__ = [
    "RESERVED_CLI_KEYS",
    "add_energy_models_arg",
    "add_model_name_arg",
    "add_tb_model_arg",
    "collect_workflow_hyperparams",
    "expand_ensemble_model_name",
    "is_full_ensemble_name",
]

# Keys that select models on the CLI — never forward to get_model_inputs kwargs.
RESERVED_CLI_KEYS = frozenset(
    {
        "model",
        "model_name",
        "models",
        "tb_model",
        "tb_models",
    }
)

_MW_IN_NAME = re.compile(r"[_\-]M[_\-](\d+)[_\-]W[_\-](\d+)", re.I)
_POD_INDEX_IN_NAME = re.compile(r"POD_index_\d+_", re.I)

_BARE_EXPANDABLE = frozenset({"ACSF_hoppings_sk", "POD_energy"})
# Non-ACSF hopping models (MK, LETB*) are mapped to their canonical name by the registry.
_LETB_BARE_INTRALAYER = re.compile(r"(?:LETB_intralayer|intralayer_LETB)", re.I)


def is_full_ensemble_name(name: str) -> bool:
    """True when *name* already looks like an ``ensembles/<name>/`` folder."""
    n = str(name).strip()
    if not n:
        return False
    spec = parse_baseline_name(n)
    if spec is not None:
        return spec.kind == "classical"
    if _POD_INDEX_IN_NAME.search(n):
        return True
    if n.startswith(("ACSF_hoppings_sk", "POD_energy")) and _MW_IN_NAME.search(n):
        return True
    if _LETB_BARE_INTRALAYER.fullmatch(n):
        return False
    return n not in _BARE_EXPANDABLE


def expand_ensemble_model_name(
    model_name: str,
    args,
    mcmc_kw: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Map a CLI model name to the canonical ``ensembles/<name>/`` folder name.

    *args* must provide ``M`` and ``W`` and may provide ``pod_index``.  If
    *mcmc_kw* already contains the ``pod_hash`` of the selected POD row it is
    reused instead of re-reading the hyperparameter-search CSV.  Names that
    already encode M/W or a POD index are returned unchanged.
    """
    name = str(model_name).strip()
    spec = parse_baseline_name(name)
    if spec is not None:
        # Classical models keep their name; ``+LJ_continuum`` shares the base ensemble.
        name = spec.ensemble_name
    if not name.startswith(("ACSF_hoppings_sk", "POD_energy")) and is_hopping_model(name):
        # MK / LETB*: canonical name (aliases and --nn-val resolved by the registry).
        return canonical_name(name, {"nn_val": (mcmc_kw or {}).get("nn_val")})
    if is_full_ensemble_name(name):
        return name

    pod_index = getattr(args, "pod_index", None)
    if name == "POD_energy" and pod_index is not None:
        pod_hash = (mcmc_kw or {}).get("pod_hash")
        if not pod_hash:
            from blg_model_builder.fitting.pod_selection import pod_hyperparams_for_index

            _, _, pod_hash = pod_hyperparams_for_index(int(pod_index))
        return f"{name}_POD_index_{int(pod_index)}_{pod_hash}"
    return f"{name}_M_{int(args.M)}_W_{int(args.W)}"


def collect_workflow_hyperparams(
    args,
    unknown: Optional[Sequence[str]] = None,
    *,
    extra_reserved: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Like :func:`collect_hyperparams` but drop model-selection CLI keys."""
    hp = collect_hyperparams(args, unknown)
    reserved = set(RESERVED_CLI_KEYS)
    if extra_reserved:
        reserved.update(extra_reserved)
    for key in reserved:
        hp.pop(key, None)
    return hp


def add_model_name_arg(
    parser, *, default: str = "ACSF_hoppings_sk", required: bool = False,
) -> None:
    """Register ``-m`` / ``--model_name`` / ``--models`` (single model)."""
    kwargs: Dict[str, Any] = dict(
        type=str,
        default=default,
        dest="model_name",
        help=(
            "Model name — use the exact ``ensembles/<name>/`` folder name "
            "(e.g. ACSF_hoppings_sk_M_12_W_1) or a bare base name "
            "(ACSF_hoppings_sk with -M / -W, POD_energy with --POD-index), a "
            "tight-binding baseline (MK, LETB, LETB_interlayer, "
            "LETB_intralayer_NN_val_<1|2|3> or LETB_intralayer with --nn-val), or a "
            "classical potential (Tersoff, Kolmogorov_Crespi, DRIP, Tersoff+DRIP, "
            "REBO+Kolmogorov_Crespi, REBO+DRIP ...).  "
            "``--models`` and ``--model`` are aliases for ``-m``."
        ),
    )
    if required:
        kwargs["required"] = True
        kwargs.pop("default", None)
    parser.add_argument("-m", "--model_name", "--models", "--model", **kwargs)


def add_energy_models_arg(parser, *, required: bool = True) -> None:
    """Register ``--models`` for scripts that accept one or more ensemble patterns."""
    parser.add_argument(
        "--models",
        nargs="+",
        required=required,
        help=(
            "One or more model folder names under ``--ensemble-dir``; glob "
            "wildcards supported.  Use exact names from ``ensembles/`` "
            "(e.g. POD_energy_POD_index_9_<hash>, ACSF_hoppings_sk_M_12_W_1)."
        ),
    )


def add_tb_model_arg(parser, *, default: str) -> None:
    """Register ``--tb-model`` / ``--tb-models`` for band-structure propagation."""
    parser.add_argument(
        "--tb-model",
        "--tb-models",
        default=default,
        dest="tb_model",
        help=(
            "Hopping ensemble model — exact ``ensembles/<name>/`` folder "
            "name (e.g. ACSF_hoppings_sk_M_12_W_1, MK, LETB, LETB_interlayer, "
            "LETB_intralayer_NN_val_1).  "
            "``--tb-models`` is an alias for ``--tb-model``."
        ),
    )
