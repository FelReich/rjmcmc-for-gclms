"""Reproduce the G8 orientation and matrix comparisons in thesis Section 4.1.4."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[5]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from examples.gclm.simulation_study.settings import get_simulation_case  # noqa: E402


RUNS = CODE_ROOT / "examples/gclm/simulation_study/runs"
SCALARS = ("eta", "phi_H", "stability_shift", "log_likelihood")
ORIENTATIONS = ("2->5 only", "5->2 only")
CHUNK_SIZE = 50_000


def empty_totals(p):
    return {
        label: {
            "draws": 0,
            "scalars": np.zeros(len(SCALARS)),
            "M": np.zeros((p, p)),
            "Sigma": np.zeros((p, p)),
        }
        for label in ORIENTATIONS
    }


def read_chain(case, chain_number, *, matrices):
    """Accumulate conditional sums without loading a whole chain into memory."""
    p = case.generating_model.p
    path = RUNS / case.id / f"chain_{chain_number:02d}.csv"
    m_columns = [f"M_{i}_{j}" for i in range(p) for j in range(p)]
    sigma_columns = [f"Sigma_{i}_{j}" for i in range(p) for j in range(p)]
    columns = [
        "configuration_id", "generating_model", "n", "inference_graph_space",
        "lambda_p", "adaptive_margin", "cycle_moves", "chain_number",
        "chain_seed", "dataset_seed", "iteration", "edge_1_4", "edge_4_1",
        *SCALARS,
    ]
    if matrices:
        columns += m_columns + sigma_columns

    totals = empty_totals(p)
    rows_read = 0
    for chunk in pd.read_csv(path, usecols=columns, chunksize=CHUNK_SIZE):
        size = len(chunk)
        expected_iterations = case.burn_in + 1 + case.thinning * np.arange(
            rows_read, rows_read + size
        )
        if (
            not (chunk["configuration_id"] == case.id).all()
            or not (chunk["generating_model"] == "G8").all()
            or not (chunk["n"] == case.n).all()
            or not (chunk["inference_graph_space"] == case.prior.graph_space).all()
            or not (chunk["lambda_p"] == case.prior.lambda_p).all()
            or not (chunk["adaptive_margin"] == 0).all()
            or not (chunk["cycle_moves"] == 0).all()
            or not (chunk["chain_number"] == chain_number).all()
            or not (chunk["chain_seed"] == case.chain_seeds[chain_number - 1]).all()
            or not (chunk["dataset_seed"] == case.generating_model.dataset_seed).all()
            or not np.array_equal(chunk["iteration"].to_numpy(), expected_iterations)
        ):
            raise ValueError(f"Chain metadata or iteration range disagrees: {path}")

        edges = chunk[["edge_1_4", "edge_4_1"]].to_numpy()
        if not np.isin(edges, (0, 1)).all():
            raise ValueError(f"Invalid 2-5 edge indicators: {path}")
        forward = (edges[:, 0] == 1) & (edges[:, 1] == 0)
        reverse = (edges[:, 0] == 0) & (edges[:, 1] == 1)
        if case.prior.graph_space == "simple" and np.any(
            (edges[:, 0] == 1) & (edges[:, 1] == 1)
        ):
            raise ValueError(f"Reciprocal 2-5 pair in a simple graph: {path}")

        scalar_values = chunk[list(SCALARS)].to_numpy(dtype=float)
        if not np.isfinite(scalar_values).all():
            raise ValueError(f"Non-finite scalar values: {path}")
        if not np.allclose(
            scalar_values[:, 0] + scalar_values[:, 1], scalar_values[:, 2],
            rtol=1e-10, atol=1e-10,
        ):
            raise ValueError(f"Stored spectral shift disagrees with phi(H)+eta: {path}")
        if matrices:
            m_values = chunk[m_columns].to_numpy(dtype=float)
            sigma_values = chunk[sigma_columns].to_numpy(dtype=float)
            if not np.isfinite(m_values).all() or not np.isfinite(sigma_values).all():
                raise ValueError(f"Non-finite matrix entries: {path}")

        for label, mask in zip(ORIENTATIONS, (forward, reverse)):
            selected = int(mask.sum())
            totals[label]["draws"] += selected
            if selected:
                totals[label]["scalars"] += scalar_values[mask].sum(axis=0)
                if matrices:
                    totals[label]["M"] += m_values[mask].sum(axis=0).reshape(p, p)
                    totals[label]["Sigma"] += sigma_values[mask].sum(axis=0).reshape(p, p)
        rows_read += size

    expected_rows = (case.iterations - case.burn_in + case.thinning - 1) // case.thinning
    if rows_read != expected_rows:
        raise ValueError(f"Expected {expected_rows} retained draws, got {rows_read}: {path}")
    if any(totals[label]["draws"] == 0 for label in ORIENTATIONS):
        raise ValueError(f"Both orientations need observations: {path}")
    return totals


def print_means(label, totals):
    print(label)
    for orientation in ORIENTATIONS:
        draws = totals[orientation]["draws"]
        means = totals[orientation]["scalars"] / draws
        print(
            f"  {orientation}: {draws:,} draws; "
            f"mean eta={means[0]:.6f}, mean phi(H)={means[1]:.6f}, "
            f"mean phi(H)+eta={means[2]:.6f}, "
            f"mean total log-likelihood={means[3]:.6f}"
        )


def print_matrix_comparison(first_chain):
    forward = first_chain[ORIENTATIONS[0]]
    reverse = first_chain[ORIENTATIONS[1]]
    for name in ("M", "Sigma"):
        forward_mean = forward[name] / forward["draws"]
        reverse_mean = reverse[name] / reverse["draws"]
        distance = np.linalg.norm(reverse_mean - forward_mean, ord="fro")
        reference_norm = np.linalg.norm(forward_mean, ord="fro")
        print(
            f"  {name}: ||mean_reverse - mean_forward||_F={distance:.6f}; "
            f"||mean_forward||_F={reference_norm:.6f}; "
            f"relative distance={100 * distance / reference_norm:.2f}%"
        )


def main():
    for space in ("general", "simple"):
        case = get_simulation_case(f"G8_n800_lambda5_{space}_base")
        pooled = empty_totals(case.generating_model.p)
        first_chain = None
        for chain_number in range(1, len(case.chain_seeds) + 1):
            chain = read_chain(case, chain_number, matrices=chain_number == 1)
            if chain_number == 1:
                first_chain = chain
            for orientation in ORIENTATIONS:
                pooled[orientation]["draws"] += chain[orientation]["draws"]
                pooled[orientation]["scalars"] += chain[orientation]["scalars"]

        print(f"\nG8, n=800, lambda_P=5, {space} graph space")
        print_means("Pooled over five chains:", pooled)
        print_means("First chain:", first_chain)
        print("First-chain conditional-mean matrix distances (2->5 only is reference):")
        print_matrix_comparison(first_chain)


if __name__ == "__main__":
    main()
