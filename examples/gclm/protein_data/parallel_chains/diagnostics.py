"""Postprocess independent cold trajectories and temperature histories.

Run after the populations complete. ESS is ArviZ bulk ESS and R-hat is its
rank-normalized split/folded statistic; only independent beta=1 populations
are combined. Temperature graph frequencies use saved history checkpoints.
"""

import argparse
import csv
import gzip
from pathlib import Path
import sys

import arviz as az
import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[4]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from examples.gclm.protein_data.parallel_chains.run_parallel_chains import (  # noqa: E402
    EXPERIMENT_ID, HERE,
)
from examples.gclm.protein_data.parallel_chains.parallel_tempering import (  # noqa: E402
    validate_betas,
)


QUANTITIES = ("k", "eta", "phi_H", "stability_shift", "log_likelihood")


def read_chain_info(folder):
    """Read the run identifiers already stored in each cold-chain CSV."""
    with gzip.open(folder / "cold_chain.csv.gz", "rt", newline="", encoding="utf-8") as file:
        first = next(csv.DictReader(file), None)
    if first is None:
        raise ValueError(f"Empty cold chain in {folder}")
    info = {name: first[name] for name in (
        "configuration_id", "n", "p", "inference_graph_space", "lambda_p",
        "adaptive_margin", "cycle_moves",
    )}
    info["population_number"] = int(first["chain_number"])
    info["population_seed"] = int(first["chain_seed"])
    info["first_iteration"] = int(first["iteration"])
    if (info["configuration_id"] != EXPERIMENT_ID
            or folder.name != f"chain_{info['population_number']:02d}"):
        raise ValueError(f"Wrong experiment or population number in {folder}")
    return info


def read_betas(folder):
    """Read the ordered temperature ladder from its first saved checkpoint."""
    with gzip.open(folder / "temperature_history.csv.gz", "rt", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        first = next(reader, None)
        if first is None:
            raise ValueError(f"Empty temperature history in {folder}")
        iteration = first["iteration"]
        rows = [first]
        for row in reader:
            if row["iteration"] != iteration:
                break
            rows.append(row)
    if [int(row["temperature_slot"]) for row in rows] != list(range(1, len(rows) + 1)):
        raise ValueError(f"Invalid temperature slots in {folder}")
    return validate_betas(float(row["beta"]) for row in rows)


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sum_tables(folders, filename, key_columns):
    totals = {}
    for folder in folders:
        with (folder / filename).open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = tuple(row[column] for column in key_columns)
                if key not in totals:
                    totals[key] = dict(row)
                else:
                    entry = totals[key]
                    for column in ("proposed", "accepted", "changes"):
                        if column in row:
                            entry[column] = int(entry[column]) + int(row[column])
    rows = list(totals.values())
    for row in rows:
        if "proposed" in row:
            proposed = int(row["proposed"])
            row["acceptance_rate"] = (
                int(row["accepted"]) / proposed if proposed else ""
            )
    return sorted(rows, key=lambda row: tuple(row[col] for col in key_columns))


def edge_run_rows(path, p, population_number, expected_draws):
    names = [f"edge_{i}_{j}" for i in range(p) for j in range(p) if i != j]
    frame = pd.read_csv(path, usecols=names)
    if len(frame) != expected_draws:
        raise ValueError(f"Wrong retained draw count in {path}")
    rows = []
    for name in names:
        mask = frame[name].to_numpy(dtype=bool)
        boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        starts, ends = boundaries[::2], boundaries[1::2]
        if len(starts):
            index = int(np.argmax(ends - starts))
            longest = int(ends[index] - starts[index])
            start = int(starts[index] + 1)
            end = int(ends[index])
        else:
            longest, start, end = 0, "", ""
        rows.append({
            "population": population_number, "edge": name.removeprefix("edge_"),
            "inclusion_probability": float(mask.mean()),
            "longest_presence_run": longest,
            "run_start_retained": start, "run_end_retained": end,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", default="runs",
                        help="Directory name inside parallel_chains")
    args = parser.parse_args()
    if args.results_dir in (".", "..") or Path(args.results_dir).name != args.results_dir:
        parser.error("results-dir must be a single directory name")
    root = HERE / args.results_dir
    folders = sorted(root.glob("chain_[0-9][0-9]"))
    if not folders:
        raise FileNotFoundError(f"No completed population directories under {root}")
    infos = [read_chain_info(folder) for folder in folders]
    reference = infos[0]
    common_keys = (
        "configuration_id", "n", "p", "inference_graph_space", "lambda_p",
        "adaptive_margin", "cycle_moves", "first_iteration",
    )
    if any(
        any(info[key] != reference[key] for key in common_keys)
        for info in infos[1:]
    ):
        raise ValueError("Population CSV identifiers or burn-in lengths differ")
    if len({info["population_seed"] for info in infos}) != len(infos):
        raise ValueError("Population seeds are not distinct")
    ladders = [read_betas(folder) for folder in folders]
    if any(ladder != ladders[0] for ladder in ladders[1:]):
        raise ValueError("Population temperature ladders differ")

    output = root / "diagnostics"
    output.mkdir(exist_ok=True)
    write_csv(output / "swap_acceptance.csv", sum_tables(
        folders, "swap_summary.csv", ("period", "left_slot", "right_slot")
    ))
    write_csv(output / "move_acceptance.csv", sum_tables(
        folders, "move_acceptance.csv", ("period", "temperature_slot", "move_type")
    ))
    write_csv(output / "graph_changes.csv", sum_tables(
        folders, "graph_changes.csv", ("period", "temperature_slot", "source")
    ))

    round_rows = []
    for folder, info in zip(folders, infos):
        with (folder / "round_trips.csv").open(newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                round_rows.append({"population": info["population_number"], **row})
    write_csv(output / "round_trips.csv", round_rows)

    frequency = {}
    for folder in folders:
        history = pd.read_csv(folder / "temperature_history.csv.gz",
                              usecols=["period", "temperature_slot", "beta", "k"])
        retained = history.loc[history["period"] == "retained"]
        for (slot, beta, k), count in retained.groupby(
            ["temperature_slot", "beta", "k"]
        ).size().items():
            key = (int(slot), float(beta), int(k))
            frequency[key] = frequency.get(key, 0) + int(count)
    by_slot = {}
    for (slot, _, _), count in frequency.items():
        by_slot[slot] = by_slot.get(slot, 0) + count
    write_csv(output / "graph_size_by_temperature.csv", [
        {"temperature_slot": slot, "beta": beta, "k": k, "count": count,
         "frequency": count / by_slot[slot]}
        for (slot, beta, k), count in sorted(frequency.items())
    ])

    expected = None
    traces = {name: [] for name in QUANTITIES}
    orientation_rows = []
    for folder, info in zip(folders, infos):
        number = info["population_number"]
        path = folder / "cold_chain.csv.gz"
        frame = pd.read_csv(path, usecols=list(QUANTITIES) + ["iteration"])
        iterations = frame["iteration"].to_numpy(dtype=np.int64)
        if expected is None:
            expected = len(iterations)
        if (len(iterations) != expected or expected < 1
                or iterations[0] != reference["first_iteration"]
                or not np.all(np.diff(iterations) == 1)):
            raise ValueError(f"Cold-chain length or iteration range is wrong: {path}")
        for name in QUANTITIES:
            values = frame[name].to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite {name} in {path}")
            traces[name].append(values)
        orientation_rows.extend(edge_run_rows(
            path, int(reference["p"]), number, expected,
        ))
        print(f"Loaded {folder.name}", flush=True)
    write_csv(output / "cold_edge_orientation_runs.csv", sorted(
        orientation_rows, key=lambda row: -row["longest_presence_run"]
    ))

    diagnostics = []
    for name in QUANTITIES:
        values = np.stack(traces[name])
        diagnostics.append({
            "quantity": name,
            "independent_cold_populations": len(folders),
            "draws_per_population": expected,
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),
            "bulk_ess": float(az.ess(values, method="bulk")),
            "rank_normalized_rhat": (
                float(az.rhat(values, method="rank")) if len(folders) >= 2 else ""
            ),
        })
    write_csv(output / "cold_diagnostics.csv", diagnostics)
    print(f"Saved diagnostic summaries in {output}", flush=True)


if __name__ == "__main__":
    main()
