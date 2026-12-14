"""Classical-potential model names, parameter layouts and ensemble-name resolution (fast, no LAMMPS)."""
import pytest

from blg_model_builder.cli.model_names import expand_ensemble_model_name
from blg_model_builder.models.baseline_models import (
    CLASSICAL_BASE_MODELS,
    canonical_model_name,
    default_supercells,
    ensemble_model_name,
    is_classical_model,
    is_lj_continuum_model,
    n_physical_params,
    uses_intralayer_data,
)

ALL = list(CLASSICAL_BASE_MODELS)


def test_all_seven_base_models_registered():
    assert set(ALL) >= {
        "Tersoff", "Kolmogorov_Crespi", "DRIP", "Tersoff+Kolmogorov_Crespi",
        "Tersoff+DRIP", "REBO+Kolmogorov_Crespi", "REBO+DRIP",
    }


@pytest.mark.parametrize(
    "alias, canonical",
    [
        ("tersoff", "Tersoff"),
        ("KC", "Kolmogorov_Crespi"),
        ("REBO+KOLMOGOROV-CRESPI", "REBO+Kolmogorov_Crespi"),
        ("rebo+drip", "REBO+DRIP"),
        ("TERSOFF+KOLMOGOROV-CRESPI", "Tersoff+Kolmogorov_Crespi"),
        ("tersoff+drip", "Tersoff+DRIP"),
    ],
)
def test_aliases(alias, canonical):
    assert is_classical_model(alias)
    assert canonical_model_name(alias) == canonical


@pytest.mark.parametrize("base", ["REBO+KOLMOGOROV-CRESPI", "REBO+DRIP"])
def test_lj_variants_share_base_ensemble(base):
    name = base + "+LJ_continuum"
    assert is_classical_model(name) and is_lj_continuum_model(name)
    assert not is_lj_continuum_model(base)
    assert ensemble_model_name(name) == canonical_model_name(base)


def test_pod_lj_continuum_is_not_classical():
    assert not is_classical_model("POD_energy_POD_index_3_abc")
    assert is_lj_continuum_model("POD+LJ_continuum_POD_index_15_abc")


@pytest.mark.parametrize(
    "name, n",
    [("Tersoff", 14), ("Kolmogorov_Crespi", 8), ("DRIP", 8), ("REBO+Kolmogorov_Crespi", 15),
     ("REBO+DRIP", 15), ("Tersoff+Kolmogorov_Crespi", 22), ("Tersoff+DRIP", 22)],
)
def test_parameter_counts(name, n):
    assert n_physical_params(name) == n


def test_data_selection_and_supercells():
    assert uses_intralayer_data("Tersoff")
    assert not uses_intralayer_data("REBO+DRIP")
    assert default_supercells("Tersoff+DRIP") == 2
    assert default_supercells("REBO+DRIP") == 1


def test_expand_ensemble_name_for_lj_models():
    import argparse

    ns = argparse.Namespace(pod_index=None)
    assert expand_ensemble_model_name("REBO+DRIP+LJ_continuum", ns) == "REBO+DRIP"