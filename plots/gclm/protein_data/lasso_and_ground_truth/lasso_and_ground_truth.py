"""Redraw the two 11-protein networks in Dettling et al. (2024), Figure 6.

These are the published edge sets, not graphs refitted to this repository's data.
Source: https://proceedings.mlr.press/v236/dettling24a/dettling24a.pdf#page=13
"""

from math import cos, pi, sin
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx


HERE = Path(__file__).resolve().parent
# Clockwise order matches the two panels of Figure 6.
PROTEINS = (
    "Mek", "Plcg", "PIP2", "PIP3", "Erk", "Akt", "PKA", "PKC",
    "P38", "Jnk", "Raf",
)

# Figure 6a: Direct Lyapunov Lasso with EBIC gamma = 1 (dataset 7).
LASSO_EDGES = (
    ("Raf", "Mek"), ("Mek", "Raf"),
    ("Plcg", "Mek"),
    ("PIP3", "Plcg"), ("Plcg", "PIP3"),
    ("PIP3", "PIP2"),
    ("PIP3", "PKA"),
    ("PKA", "Akt"), ("Akt", "PKA"),
    ("Akt", "Erk"), ("Erk", "Akt"),
    ("Akt", "Raf"),
    ("Mek", "P38"), ("P38", "Mek"),
    ("PKC", "P38"), ("P38", "PKC"),
    ("Jnk", "PKC"),
)

# Figure 6b: Sachs et al. consensus network, as drawn by Dettling et al.
CONSENSUS_EDGES = (
    ("Raf", "Mek"), ("Mek", "Erk"),
    ("Plcg", "PIP2"), ("Plcg", "PKC"),
    ("PIP2", "PKC"),
    ("PIP3", "Plcg"), ("PIP3", "PIP2"),
    ("PIP3", "Akt"), ("PIP3", "PKA"),
    ("PKC", "PIP3"),
    ("PKA", "Raf"), ("PKA", "Mek"),
    ("PKA", "Erk"), ("PKA", "Akt"),
    ("PKA", "P38"), ("PKA", "Jnk"),
    ("PKC", "Raf"), ("PKC", "Mek"),
    ("PKC", "P38"), ("PKC", "Jnk"),
)


def draw_graph(edges, filename):
    """Use the circular MAP-graph style, separating reciprocal arrows."""
    graph = nx.DiGraph()
    graph.add_nodes_from(PROTEINS)
    graph.add_edges_from(edges)
    positions = {
        name: (cos(pi / 2 - 2 * pi * index / len(PROTEINS)),
               sin(pi / 2 - 2 * pi * index / len(PROTEINS)))
        for index, name in enumerate(PROTEINS)
    }

    figure, axis = plt.subplots(figsize=(6.5, 6.5))
    reciprocal = [edge for edge in edges if (edge[1], edge[0]) in graph.edges]
    single = [edge for edge in edges if (edge[1], edge[0]) not in graph.edges]
    for edgelist, connectionstyle in (
        (single, "arc3,rad=0"),
        (reciprocal, "arc3,rad=0.18"),
    ):
        if edgelist:
            nx.draw_networkx_edges(
                graph, positions, edgelist=edgelist, ax=axis, arrows=True,
                arrowstyle="-|>", arrowsize=20, node_size=1450, width=1.8,
                edge_color="#245b8f", connectionstyle=connectionstyle,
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
    figure.savefig(HERE / filename, bbox_inches="tight")
    plt.close(figure)


def main():
    proteins = set(PROTEINS)
    for edges, expected in ((LASSO_EDGES, 17), (CONSENSUS_EDGES, 20)):
        if (len(edges) != expected or len(set(edges)) != expected
                or any(source not in proteins or target not in proteins or source == target
                       for source, target in edges)):
            raise ValueError("The transcribed Figure 6 edge list is invalid")
    draw_graph(LASSO_EDGES, "lasso_graph.pdf")
    draw_graph(CONSENSUS_EDGES, "ground_truth_graph.pdf")


if __name__ == "__main__":
    main()
