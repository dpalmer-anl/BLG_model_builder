#!/usr/bin/env python3
"""Re-apply the TBLG acceptance criteria to a POD hyperparameter-search CSV.

Recomputes the per-angle separation flags and ``meets_all_criteria`` with the
current ``SEP_MIN`` / ``SEP_MAX`` / ``TBLG_THETAS`` of
:mod:`blg_model_builder.fitting.pod_search` (e.g. after changing the
separation band), without refitting or relaxing anything.

Usage::

    python reevaluate_csv_criteria.py                 # update the shipped CSV in place
    python reevaluate_csv_criteria.py in.csv -o out.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

from blg_model_builder.fitting import pod_search as search
from blg_model_builder.paths import POD_SEARCH_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "csv",
        nargs="?",
        type=Path,
        default=POD_SEARCH_DIR / "pod_hyperparam_search.csv",
        help="Search results CSV (default: %(default)s).",
    )
    parser.add_argument(
        "-o", "--output",
        type=Path,
        default=None,
        help="Write the updated CSV here instead of overwriting the input.",
    )
    args = parser.parse_args()

    out_path = args.output or args.csv
    n_ok, n_total = search.reevaluate_meets_all_criteria_csv(args.csv, out_path)
    print(f"Updated {out_path}: {n_ok}/{n_total} meet_all_criteria")
    print(
        f"  Criteria: [{search.SEP_MIN}, {search.SEP_MAX}] Å for AB, AA, min/max "
        "layer sep; AB < AA; converged; no LAMMPS error"
    )


if __name__ == "__main__":
    main()
