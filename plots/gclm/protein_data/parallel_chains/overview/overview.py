"""Summarize the five beta=1 parallel-tempering chains and plot the first.

The output matches the protein-data overview: five chain rows and a pooled row
in overview.csv, plus a three-panel trace_plots.pdf. The acceptance rate counts
local proposals at the cold temperature; swaps are not local proposals.
"""

import csv
from dataclasses import replace
import gzip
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

from examples.gclm.protein_data.parallel_chains.run_parallel_chains import (  # noqa: E402
    EXPERIMENT_ID, POPULATION_SEEDS,
)
from examples.gclm.protein_data.settings import get_simulation_case  # noqa: E402
from plots.gclm.protein_data.overview.overview import (  # noqa: E402
    QUANTITIES, add_totals, diagnostic_value, empty_totals, plot_trace,
    summary_row,
)


HERE = Path(__file__).resolve().parent
RUNS = CODE_ROOT / "examples/gclm/protein_data/parallel_chains/runs"
READ_COLUMNS = list(QUANTITIES) + [
    "iteration", "cold_local_accepted", "graph_changed",
]


def read_cold_chain(path, case, chain_number, seed, n, p):
    """Read one complete cold trajectory, checking its identity and iterations."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing completed population: {path}")
    with gzip.open(path, "rt", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        first = next(reader, None)
        if first is None or not set(READ_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"Missing cold-chain columns in {path}")
    expected_metadata = {
        "configuration_id": case.id,
        "n": str(n),
        "p": str(p),
        "inference_graph_space": case.prior.graph_space,
        "lambda_p": format(case.prior.lambda_p, ".17g"),
        "adaptive_margin": str(int(case.proposal.adaptive_margin)),
        "cycle_moves": str(int(case.proposal.cycle_moves)),
        "chain_number": str(chain_number),
        "chain_seed": str(seed),
    }
    if any(first.get(name) != value for name, value in expected_metadata.items()):
        raise ValueError(f"Cold-chain metadata do not match settings: {path}")

    history_path = path.with_name("temperature_history.csv.gz")
    with gzip.open(history_path, "rt", newline="", encoding="utf-8") as file:
        first_history = next(csv.DictReader(file), None)
    if (first_history is None or first_history["temperature_slot"] != "1"
            or float(first_history["beta"]) != 1.0):
        raise ValueError(f"Cold temperature is not beta=1 in {history_path}")

    first_iteration = int(first["iteration"])
    if first_iteration < 1:
        raise ValueError(f"Invalid first iteration in {path}")
    totals = empty_totals()
    trace_parts = {name: [] for name in QUANTITIES}
    next_iteration = first_iteration
    for chunk in pd.read_csv(path, usecols=READ_COLUMNS, chunksize=100_000):
        iterations = chunk["iteration"].to_numpy(dtype=np.int64)
        expected = np.arange(next_iteration, next_iteration + len(chunk))
        if not np.array_equal(iterations, expected):
            raise ValueError(f"Nonconsecutive retained iterations in {path}")
        next_iteration += len(chunk)

        values = chunk[list(QUANTITIES)].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite trace value in {path}")
        totals["draws"] += len(chunk)
        totals["sums"] += values.sum(axis=0)
        totals["squares"] += np.square(values).sum(axis=0)
        totals["accepted"] += int(chunk["cold_local_accepted"].sum())
        totals["graph_changed"] += int(chunk["graph_changed"].sum())
        for index, name in enumerate(QUANTITIES):
            trace_parts[name].append(values[:, index].copy())
    if totals["draws"] < 2:
        raise ValueError(f"Too few retained draws in {path}")
    return (
        totals,
        {name: np.concatenate(parts) for name, parts in trace_parts.items()},
        first_iteration - 1,
        next_iteration - 1,
    )


def main():
    case = replace(get_simulation_case("simple_base"), id=EXPERIMENT_ID)
    n_observations, p = pd.read_csv(case.data_path).shape
    if p != 11:
        raise ValueError("Expected the original eleven-protein dataset")

    rows = []
    pooled = empty_totals()
    traces = []
    run_length = None
    for chain_number, seed in enumerate(POPULATION_SEEDS, start=1):
        path = RUNS / f"chain_{chain_number:02d}" / "cold_chain.csv.gz"
        totals, trace, burn_in, iterations = read_cold_chain(
            path, case, chain_number, seed, n_observations, p,
        )
        if run_length is None:
            run_length = (burn_in, iterations)
        elif run_length != (burn_in, iterations):
            raise ValueError(f"Populations have different run lengths: {path}")
        add_totals(pooled, totals)
        actual_case = replace(case, burn_in=burn_in, iterations=iterations)
        row = summary_row(actual_case, chain_number, seed, totals, n_observations, p)
        for name in QUANTITIES:
            row[f"ess_bulk_{name}"] = diagnostic_value(
                az.ess(trace[name][None, :], method="bulk")
            )
        rows.append(row)
        traces.append(trace)
        print(f"Loaded cold chain {chain_number}/{len(POPULATION_SEEDS)}", flush=True)

    pooled_row = summary_row(actual_case, "pooled", "", pooled, n_observations, p)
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
    plot_trace(traces[0], HERE / "trace_plots.pdf")
    print(f"Saved {HERE / 'overview.csv'} and {HERE / 'trace_plots.pdf'}", flush=True)


if __name__ == "__main__":
    main()
