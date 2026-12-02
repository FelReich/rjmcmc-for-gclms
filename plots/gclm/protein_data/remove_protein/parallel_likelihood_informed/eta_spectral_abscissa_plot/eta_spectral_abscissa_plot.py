"""Trace and diagnose phi(H), eta, and phi(H) + eta in the cold chains.

As in the adjacent overview, use the final 250,000 retained draws from each
population. ESS is ArviZ bulk ESS; rank-normalized R-hat compares all five
independent cold chains and is therefore reported only in the pooled row.
"""

import csv
import gzip
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import arviz as az
import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[6]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from examples.gclm.protein_data.remove_protein.parallel_likelihood_informed.run_parallel_likelihood_informed import (  # noqa: E402
    EXPERIMENT_ID, POPULATION_SEEDS,
)


HERE = Path(__file__).resolve().parent
RUNS = CODE_ROOT / "examples/gclm/protein_data/remove_protein/parallel_likelihood_informed/runs"
LAST_DRAWS = 250_000
PLOT_CHAINS = (1, 3, 4)
QUANTITIES = {
    "phi_H": ("phi_H", r"Spectral abscissa $\phi(H)$"),
    "eta": ("eta", r"Stability margin $\eta$"),
    "phi_H_plus_eta": ("stability_shift", r"$\phi(H)+\eta$"),
}
READ_COLUMNS = ["iteration", "phi_H", "eta", "stability_shift"]


def read_chain(chain_number, seed):
    """Read one complete cold CSV and return its last LAST_DRAWS rows."""
    path = RUNS / f"chain_{chain_number:02d}" / "cold_chain.csv.gz"
    with gzip.open(path, "rt", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        first = next(reader, None)
        if first is None or not set(READ_COLUMNS).issubset(reader.fieldnames):
            raise ValueError(f"Missing cold-chain data in {path}")
    if (first["configuration_id"] != EXPERIMENT_ID
            or first["chain_number"] != str(chain_number)
            or first["chain_seed"] != str(seed)
            or first["inference_graph_space"] != "simple"):
        raise ValueError(f"Cold-chain metadata do not match settings: {path}")

    history = path.with_name("temperature_history.csv.gz")
    with gzip.open(history, "rt", newline="", encoding="utf-8") as file:
        first_history = next(csv.DictReader(file), None)
    if (first_history is None or first_history["temperature_slot"] != "1"
            or float(first_history["beta"]) != 1.0):
        raise ValueError(f"Expected a beta=1 cold chain in {path}")

    parts = []
    next_iteration = int(first["iteration"])
    for chunk in pd.read_csv(path, usecols=READ_COLUMNS, chunksize=100_000):
        iterations = chunk["iteration"].to_numpy(dtype=np.int64)
        if not np.array_equal(
            iterations, np.arange(next_iteration, next_iteration + len(chunk))
        ):
            raise ValueError(f"Nonconsecutive retained iterations in {path}")
        next_iteration += len(chunk)
        values = chunk[["phi_H", "eta", "stability_shift"]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite diagnostic values in {path}")
        if not np.allclose(values[:, 2], values[:, 0] + values[:, 1],
                           rtol=1e-12, atol=1e-12):
            raise ValueError(f"Stored stability shift disagrees with phi(H) + eta in {path}")
        parts.append(values)

    if not parts or sum(len(part) for part in parts) < LAST_DRAWS:
        raise ValueError(f"Fewer than {LAST_DRAWS:,} retained draws in {path}")
    return np.concatenate(parts)[-LAST_DRAWS:]


def plot_trace(values, chain_number):
    """Use the same three-panel trace style as the adjacent overview."""
    figure, axes = plt.subplots(3, 1, figsize=(9, 7), sharex=True,
                                constrained_layout=True)
    x = np.arange(1, len(values) + 1)
    for axis, (name, (_, ylabel)) in zip(axes, QUANTITIES.items()):
        column = tuple(QUANTITIES).index(name)
        axis.plot(x, values[:, column], color="#245b8f", linewidth=0.4,
                  rasterized=True)
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
    axes[-1].set_xlim(0, len(x))
    axes[-1].set_xlabel("Iteration within final 250,000 retained draws")
    output = HERE / f"trace_chain_{chain_number}.pdf"
    figure.savefig(output, dpi=180)
    plt.close(figure)
    print(f"Saved {output}")


def finite_value(value):
    """Leave unavailable diagnostics blank in the CSV."""
    value = float(value)
    return value if np.isfinite(value) else ""


def main():
    traces = []
    rows = []
    quantity_names = tuple(QUANTITIES)
    for chain_number, seed in enumerate(POPULATION_SEEDS, start=1):
        values = read_chain(chain_number, seed)
        traces.append(values)
        row = {"chain": chain_number, "chain_seed": seed,
               "retained_draws": len(values)}
        for column, name in enumerate(quantity_names):
            row[f"ess_bulk_{name}"] = finite_value(
                az.ess(values[None, :, column], method="bulk")
            )
            row[f"rhat_rank_{name}"] = ""
        rows.append(row)
        if chain_number in PLOT_CHAINS:
            plot_trace(values, chain_number)
        print(f"Loaded cold chain {chain_number}/{len(POPULATION_SEEDS)}",
              flush=True)

    pooled = np.stack(traces)
    row = {"chain": "pooled", "chain_seed": "",
           "retained_draws": pooled.shape[0] * pooled.shape[1]}
    for column, name in enumerate(quantity_names):
        row[f"ess_bulk_{name}"] = finite_value(
            az.ess(pooled[:, :, column], method="bulk")
        )
        row[f"rhat_rank_{name}"] = finite_value(
            az.rhat(pooled[:, :, column], method="rank")
        )
    rows.append(row)

    output = HERE / "diagnostics.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
