"""Summarize the last 250,000 draws of five Raf-removed cold chains.

Write overview.csv (one row per population and one pooled row) and a trace
plot of the first beta=1 chain. Swaps are not counted as local acceptances.
"""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import arviz as az
import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[5]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from examples.gclm.protein_data.remove_protein.parallel_likelihood_informed.run_parallel_likelihood_informed import (  # noqa: E402
    DATA_PATH, EXPERIMENT_ID, POPULATION_SEEDS,
)
from examples.gclm.protein_data.settings import get_simulation_case  # noqa: E402
from plots.gclm.protein_data.parallel_chains.overview.overview import (  # noqa: E402
    read_cold_chain,
)
from plots.gclm.protein_data.overview.overview import (  # noqa: E402
    QUANTITIES, add_totals, diagnostic_value, empty_totals, plot_trace,
    summary_row,
)


HERE = Path(__file__).resolve().parent
RUNS = CODE_ROOT / "examples/gclm/protein_data/remove_protein/parallel_likelihood_informed/runs"


def tail_totals(path, trace, discarded):
    """Summarize retained draws after discarding an initial part of the CSV."""
    retained = {name: values[discarded:] for name, values in trace.items()}
    totals = empty_totals()
    totals["draws"] = len(retained[QUANTITIES[0]])
    values = np.column_stack([retained[name] for name in QUANTITIES])
    totals["sums"] = values.sum(axis=0)
    totals["squares"] = np.square(values).sum(axis=0)

    # Keep the header (row 0); skip only the earlier sampled states.
    for chunk in pd.read_csv(
        path,
        usecols=["cold_local_accepted", "graph_changed"],
        skiprows=range(1, discarded + 1),
        chunksize=100_000,
    ):
        totals["accepted"] += int(chunk["cold_local_accepted"].sum())
        totals["graph_changed"] += int(chunk["graph_changed"].sum())
    return totals, retained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--last-draws", type=int, default=250_000,
        help="Number of final retained draws to analyze per chain (default: 250000)",
    )
    parser.add_argument(
        "--csv-only", action="store_true",
        help="Regenerate overview.csv without replacing trace_plots.pdf",
    )
    args = parser.parse_args()
    if args.last_draws < 2:
        parser.error("--last-draws must be at least 2")

    case = replace(get_simulation_case("simple_li"), id=EXPERIMENT_ID,
                   data_path=DATA_PATH)
    data = pd.read_csv(case.data_path)
    n_observations, p = data.shape
    if p != 10 or "Raf" in data.columns:
        raise ValueError("Expected ten preprocessed protein columns without Raf")

    rows = []
    pooled = empty_totals()
    traces = []
    run_length = None
    for chain_number, seed in enumerate(POPULATION_SEEDS, start=1):
        path = RUNS / f"chain_{chain_number:02d}" / "cold_chain.csv.gz"
        full_totals, full_trace, burn_in, iterations = read_cold_chain(
            path, case, chain_number, seed, n_observations, p,
        )
        if run_length is None:
            run_length = (burn_in, iterations)
        elif run_length != (burn_in, iterations):
            raise ValueError(f"Populations have different run lengths: {path}")
        if args.last_draws > full_totals["draws"]:
            raise ValueError(f"Requested more retained draws than available in {path}")
        discarded = full_totals["draws"] - args.last_draws
        totals, trace = tail_totals(path, full_trace, discarded)
        add_totals(pooled, totals)
        actual_case = replace(case, burn_in=burn_in + discarded,
                              iterations=iterations)
        row = summary_row(actual_case, chain_number, seed, totals,
                          n_observations, p)
        for name in QUANTITIES:
            row[f"ess_bulk_{name}"] = diagnostic_value(
                az.ess(trace[name][None, :], method="bulk")
            )
        rows.append(row)
        traces.append(trace)
        print(f"Loaded cold chain {chain_number}/{len(POPULATION_SEEDS)}",
              flush=True)

    pooled_row = summary_row(actual_case, "pooled", "", pooled,
                             n_observations, p)
    for name in QUANTITIES:
        values = np.stack([trace[name] for trace in traces])
        pooled_row[f"ess_bulk_{name}"] = diagnostic_value(
            az.ess(values, method="bulk")
        )
        pooled_row[f"rhat_rank_{name}"] = diagnostic_value(
            az.rhat(values, method="rank")
        )
    rows.append(pooled_row)

    with (HERE / "overview.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.csv_only:
        plot_trace(traces[0], HERE / "trace_plots.pdf")
        plot_trace(traces[2], HERE / "trace_plots_chain_3.pdf")
        plot_trace(traces[3], HERE / "trace_plots_chain_4.pdf")
    print(f"Saved {HERE / 'overview.csv'}" +
          ("" if args.csv_only else f" and {HERE / 'trace_plots.pdf'}, {HERE / 'trace_plots_chain_3.pdf'}, {HERE / 'trace_plots_chain_4.pdf'}"),
          flush=True)


if __name__ == "__main__":
    main()
