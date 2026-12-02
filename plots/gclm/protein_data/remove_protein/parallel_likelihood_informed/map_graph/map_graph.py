"""Plot the MAP graph from the last 250,000 cold draws of five populations."""

from collections import Counter, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[6]
HERE = Path(__file__).resolve().parent
PROTEIN_DATA = CODE_ROOT / "examples/gclm/protein_data/remove_protein"
RUNS = PROTEIN_DATA / "parallel_likelihood_informed/runs"
DATA = PROTEIN_DATA / "preprocessed_remove_protein.csv"
OUTPUT = HERE / "map_graph.pdf"
N_CHAINS = 5
LAST_DRAWS = 250_000
EXPERIMENT_ID = "simple_li_remove_raf_parallel_tempering"


def map_graph(p):
    """Count complete graph identities in each cold chain's final window."""
    counts = Counter()
    total = 0
    draws_per_chain = None
    columns = [
        "configuration_id", "p", "inference_graph_space", "chain_number",
        "iteration", "graph_bitmask",
    ]
    for chain_number in range(1, N_CHAINS + 1):
        path = RUNS / f"chain_{chain_number:02d}" / "cold_chain.csv.gz"
        chain_draws = 0
        previous_iteration = None
        recent = deque(maxlen=LAST_DRAWS)
        for chunk in pd.read_csv(
            path, usecols=columns, dtype={"graph_bitmask": str}, chunksize=50_000,
        ):
            if (not chunk["configuration_id"].eq(EXPERIMENT_ID).all()
                    or not chunk["p"].eq(p).all()
                    or not chunk["inference_graph_space"].eq("simple").all()
                    or not chunk["chain_number"].eq(chain_number).all()):
                raise ValueError(f"Unexpected chain metadata in {path}")
            iterations = chunk["iteration"].to_numpy()
            if (previous_iteration is not None
                    and iterations[0] != previous_iteration + 1):
                raise ValueError(f"Nonconsecutive iterations in {path}")
            if not np.all(np.diff(iterations) == 1):
                raise ValueError(f"Nonconsecutive iterations in {path}")
            previous_iteration = int(iterations[-1])
            # Ten vertices have 90 possible directed edges; their bitmasks
            # exceed int64, so count them as Python integers.
            recent.extend(int(mask) for mask in chunk["graph_bitmask"])
            chain_draws += len(chunk)
        if chain_draws < LAST_DRAWS:
            raise ValueError(f"{path} has fewer than {LAST_DRAWS:,} retained draws")
        if draws_per_chain is None:
            draws_per_chain = chain_draws
        elif chain_draws != draws_per_chain:
            raise ValueError("The five cold chains have different retained lengths")
        counts.update(recent)
        total += len(recent)

    bitmask, visits = max(counts.items(), key=lambda item: (item[1], -item[0]))
    if bitmask < 0 or bitmask >= 1 << (p * (p - 1)):
        raise ValueError("Invalid graph bitmask")
    ordered_edges = ((i, j) for i in range(p) for j in range(p) if i != j)
    edges = [edge for index, edge in enumerate(ordered_edges)
             if bitmask & (1 << index)]
    return edges, visits, total, draws_per_chain


def main():
    protein_names = pd.read_csv(DATA, nrows=0).columns.tolist()
    p = len(protein_names)
    if p != 10:
        raise ValueError("Expected ten proteins after removing Raf")
    edges, visits, total, draws_per_chain = map_graph(p)

    graph = nx.DiGraph()
    graph.add_nodes_from(protein_names)
    graph.add_edges_from((protein_names[i], protein_names[j]) for i, j in edges)
    angles = np.pi / 2 - 2 * np.pi * np.arange(p) / p
    positions = {
        name: (np.cos(angle), np.sin(angle))
        for name, angle in zip(protein_names, angles)
    }

    figure, axis = plt.subplots(figsize=(6.5, 6.5))
    nx.draw_networkx_edges(
        graph, positions, ax=axis, arrows=True, arrowstyle="-|>",
        arrowsize=20, node_size=1450, width=1.8, edge_color="#245b8f",
    )
    nx.draw_networkx_nodes(
        graph, positions, ax=axis, node_size=1450, node_color="white",
        edgecolors="#25313d", linewidths=1.5,
    )
    nx.draw_networkx_labels(graph, positions, ax=axis, font_size=10)
    axis.set_aspect("equal")
    axis.set_xlim(-1.15, 1.15)
    axis.set_ylim(-1.15, 1.15)
    axis.axis("off")
    figure.tight_layout()
    figure.savefig(OUTPUT, bbox_inches="tight")
    plt.close(figure)

    print(f"Pooled the last {LAST_DRAWS:,} of {draws_per_chain:,} retained "
          f"draws from each of {N_CHAINS} cold chains ({total:,} analyzed).")
    print(f"MAP edges: {[(protein_names[i], protein_names[j]) for i, j in edges]}")
    print(f"Estimated posterior probability: {visits:,}/{total:,} "
          f"= {visits / total:.6%}")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
