"""Reproduce the graph-level comparisons in thesis Section 4.3.5.

Use only the last 250,000 draws of each of the five beta=1 (cold) chains.
The saved graph bitmasks encode directed edges in row-major order, omitting
self-loops. This script reads existing files and prints results; it writes none.
"""

from collections import Counter, deque
from pathlib import Path
import sys

import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[6]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from examples.gclm.protein_data.remove_protein.parallel_likelihood_informed.run_parallel_likelihood_informed import (  # noqa: E402
    DATA_PATH, EXPERIMENT_ID, POPULATION_SEEDS,
)
from examples.gclm.protein_data.settings import get_simulation_case  # noqa: E402
from plots.gclm.protein_data.lasso_and_ground_truth.lasso_and_ground_truth import (  # noqa: E402
    CONSENSUS_EDGES, LASSO_EDGES,
)


RUNS = (CODE_ROOT / "examples/gclm/protein_data/remove_protein"
        / "parallel_likelihood_informed/runs")
LAST_DRAWS = 250_000
CHUNK_SIZE = 50_000
READ_COLUMNS = [
    "configuration_id", "n", "p", "inference_graph_space", "lambda_p",
    "adaptive_margin", "cycle_moves", "chain_number", "chain_seed",
    "iteration", "graph_bitmask",
]


def ordered_edges(p):
    return tuple((i, j) for i in range(p) for j in range(p) if i != j)


def edges_in_graph(bitmask, edges):
    return {edge for index, edge in enumerate(edges) if bitmask & (1 << index)}


def formatted_edges(edges, names):
    return ", ".join(f"{names[i]} -> {names[j]}" for i, j in sorted(edges)) or "(none)"


def formatted_connections(connections, names):
    pairs = sorted(tuple(sorted(pair)) for pair in connections)
    return ", ".join(f"{names[i]} - {names[j]}" for i, j in pairs) or "(none)"


def map_graph(counts):
    """Use the same deterministic tie-break as the existing MAP plot."""
    return max(counts.items(), key=lambda item: (item[1], -item[0]))


def read_cold_chain(chain_number, seed, case, n, p):
    """Count complete graphs in the final window, without loading all columns."""
    path = RUNS / f"chain_{chain_number:02d}" / "cold_chain.csv.gz"
    history = path.with_name("temperature_history.csv.gz")
    first_history = pd.read_csv(history, nrows=1)
    if (first_history.empty or first_history.loc[0, "temperature_slot"] != 1
            or first_history.loc[0, "beta"] != 1.0):
        raise ValueError(f"Expected a beta=1 cold trajectory in {path}")

    recent = deque(maxlen=LAST_DRAWS)
    rows_read = 0
    max_bitmask = 1 << (p * (p - 1))
    for chunk in pd.read_csv(
        path, usecols=READ_COLUMNS, dtype={"graph_bitmask": str},
        chunksize=CHUNK_SIZE,
    ):
        expected_iterations = case.burn_in + 1 + np.arange(
            rows_read, rows_read + len(chunk)
        )
        if (
            not chunk["configuration_id"].eq(EXPERIMENT_ID).all()
            or not chunk["n"].eq(n).all()
            or not chunk["p"].eq(p).all()
            or not chunk["inference_graph_space"].eq("simple").all()
            or not chunk["lambda_p"].eq(case.prior.lambda_p).all()
            or not chunk["adaptive_margin"].eq(0).all()
            or not chunk["cycle_moves"].eq(0).all()
            or not chunk["chain_number"].eq(chain_number).all()
            or not chunk["chain_seed"].eq(seed).all()
            or not np.array_equal(chunk["iteration"].to_numpy(), expected_iterations)
        ):
            raise ValueError(f"Cold-chain metadata or iterations disagree: {path}")
        masks = [int(value) for value in chunk["graph_bitmask"]]
        if any(mask < 0 or mask >= max_bitmask for mask in masks):
            raise ValueError(f"Invalid graph bitmask in {path}")
        recent.extend(masks)
        rows_read += len(chunk)

    expected_rows = case.iterations - case.burn_in
    if rows_read != expected_rows or len(recent) != LAST_DRAWS:
        raise ValueError(
            f"Expected {expected_rows:,} retained draws and {LAST_DRAWS:,} "
            f"final draws in {path}; got {rows_read:,}"
        )
    return Counter(recent)


def edge_visits(counts, edge_index):
    bit = 1 << edge_index
    return sum(visits for mask, visits in counts.items() if mask & bit)


def print_graph(label, mask, visits, total, edges, names):
    graph_edges = edges_in_graph(mask, edges)
    print(f"{label}: {visits:,}/{total:,} = {visits / total:.4%}")
    print(f"  {len(graph_edges)} edges: {formatted_edges(graph_edges, names)}")

def main():
    case = get_simulation_case("simple_li")
    names = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
    n = len(pd.read_csv(DATA_PATH, usecols=[names[0]]))
    p = len(names)
    if p != 10 or "Raf" in names or case.thinning != 1:
        raise ValueError("Expected the unthinned, ten-protein experiment without Raf")
    edges = ordered_edges(p)

    counts_by_chain = []
    pooled = Counter()
    for chain_number, seed in enumerate(POPULATION_SEEDS, start=1):
        counts = read_cold_chain(chain_number, seed, case, n, p)
        counts_by_chain.append(counts)
        pooled.update(counts)
        print(f"Read chain {chain_number}/{len(POPULATION_SEEDS)}", flush=True)

    total = sum(pooled.values())
    chain_maps = [map_graph(counts) for counts in counts_by_chain]
    pooled_mask, pooled_visits = map_graph(pooled)
    print(f"\nLast {LAST_DRAWS:,} cold draws from each of "
          f"{len(counts_by_chain)} chains ({total:,} pooled draws)")
    print(f"Final full-run iterations: {case.iterations - LAST_DRAWS + 1:,}"
          f"-{case.iterations:,}")
    for chain_number, (mask, visits) in enumerate(chain_maps, start=1):
        print_graph(f"Chain {chain_number} MAP", mask, visits,
                    LAST_DRAWS, edges, names)
    print_graph("Pooled MAP", pooled_mask, pooled_visits, total, edges, names)

    print("\nPooled MAP frequency within each chain:")
    for chain_number, counts in enumerate(counts_by_chain, start=1):
        visits = counts[pooled_mask]
        print(f"  Chain {chain_number}: {visits:,}/{LAST_DRAWS:,} "
              f"= {visits / LAST_DRAWS:.4%}")

    chain_one_mask, _ = chain_maps[0]
    print(f"Chain 1 MAP pooled frequency: {pooled[chain_one_mask]:,}/{total:,} "
          f"= {pooled[chain_one_mask] / total:.4%}")

    mek = names.index("Mek")
    akt = names.index("Akt")
    mek_edges = [edge for edge in edges if mek in edge]
    mek_frequencies = sorted(
        ((edge_visits(pooled, edges.index(edge)), edge) for edge in mek_edges),
        reverse=True,
    )
    akt_mek_visits = edge_visits(pooled, edges.index((akt, mek)))
    largest_visits, largest_edge = mek_frequencies[0]
    print("\nEdges incident to Mek:")
    print(f"  Highest pooled inclusion: {formatted_edges({largest_edge}, names)}; "
          f"{largest_visits:,}/{total:,} = {largest_visits / total:.4%}")
    print(f"  Akt -> Mek: {akt_mek_visits:,}/{total:,} "
          f"= {akt_mek_visits / total:.4%}")
    print(f"  Mek degree in pooled MAP: "
          f"{sum(mek in edge for edge in edges_in_graph(pooled_mask, edges))}")


if __name__ == "__main__":
    main()
