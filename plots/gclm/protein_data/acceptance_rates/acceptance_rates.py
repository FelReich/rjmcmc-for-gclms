"""Write per-move acceptance rates for the five saved protein-data cases.

Rates use the 500,000 retained iterations of each chain, except that the
parallel-tempered case uses only its final 250,000 retained iterations. For
parallel tempering, count local proposals at beta=1 (accepted swaps are not 
included in these move acceptance rates).
"""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
PROTEIN = CODE_ROOT / "examples/gclm/protein_data"
N_CHAINS = 5
FIRST_ITERATION = 500_001
RETAINED_DRAWS = 500_000
PARALLEL_LAST_DRAWS = 250_000
BASE_MOVES = ("mean", "contrast", "margin", "coefficient", "reversal",
              "birth", "death")
CYCLE_MOVES = ("cycle_birth", "cycle_death")
CASES = (
    "general_cycle",
    "simple_base",
    "simple_li",
    "simple_li_remove_protein",
    "simple_li_remove_protein_parallel_chains",
)


def source(case, chain_number):
    """Return the saved chain and its expected configuration ID."""
    chain = f"chain_{chain_number:02d}"
    if case in ("general_cycle", "simple_base", "simple_li"):
        return PROTEIN / "runs" / case / f"{chain}.csv.gz", case
    if case == "simple_li_remove_protein":
        return (PROTEIN / "remove_protein/runs" / f"{chain}.csv.gz",
                "simple_li_remove_raf")
    return (PROTEIN / "remove_protein/parallel_likelihood_informed/runs"
            / chain / "cold_chain.csv.gz",
            "simple_li_remove_raf_parallel_tempering")


def check_chain(path, case_id, chain_number):
    """Check that the source is the intended retained chain."""
    with gzip.open(path, "rt", newline="", encoding="utf-8") as file:
        first = next(csv.DictReader(file), None)
    if (first is None or first.get("configuration_id") != case_id
            or first.get("chain_number") != str(chain_number)
            or first.get("iteration") != str(FIRST_ITERATION)):
        raise ValueError(f"Unexpected chain identity or first iteration: {path}")


def count_standard(path, moves):
    """Count proposals and acceptances in a retained non-tempered chain."""
    counts = {move: [0, 0] for move in moves}
    next_iteration = FIRST_ITERATION
    for chunk in pd.read_csv(
        path, usecols=["iteration", "move_type", "accepted"], chunksize=100_000,
    ):
        iterations = chunk["iteration"].to_numpy(dtype=np.int64)
        if not np.array_equal(
            iterations, np.arange(next_iteration, next_iteration + len(chunk))
        ):
            raise ValueError(f"Nonconsecutive retained iterations: {path}")
        next_iteration += len(chunk)
        if not chunk["move_type"].isin(moves).all():
            raise ValueError(f"Unexpected move type: {path}")
        if not chunk["accepted"].isin((0, 1)).all():
            raise ValueError(f"Invalid acceptance indicator: {path}")
        for move, group in chunk.groupby("move_type"):
            counts[move][0] += len(group)
            counts[move][1] += int(group["accepted"].sum())
    return counts


def count_parallel(path, moves):
    """Count beta=1 local moves in the final retained window."""
    counts = {move: [0, 0] for move in moves}
    discarded = RETAINED_DRAWS - PARALLEL_LAST_DRAWS
    next_iteration = FIRST_ITERATION + discarded
    for chunk in pd.read_csv(
        path, usecols=["iteration", "cold_local_move", "cold_local_accepted"],
        skiprows=range(1, discarded + 1), chunksize=100_000,
    ):
        iterations = chunk["iteration"].to_numpy(dtype=np.int64)
        if not np.array_equal(
            iterations, np.arange(next_iteration, next_iteration + len(chunk))
        ):
            raise ValueError(f"Nonconsecutive retained iterations: {path}")
        next_iteration += len(chunk)
        if not chunk["cold_local_move"].isin(moves).all():
            raise ValueError(f"Unexpected cold local move type: {path}")
        if not chunk["cold_local_accepted"].isin((0, 1)).all():
            raise ValueError(f"Invalid cold local acceptance indicator: {path}")
        for move, group in chunk.groupby("cold_local_move"):
            counts[move][0] += len(group)
            counts[move][1] += int(group["cold_local_accepted"].sum())
    if next_iteration != FIRST_ITERATION + RETAINED_DRAWS:
        raise ValueError(f"Expected {PARALLEL_LAST_DRAWS} final retained draws: {path}")
    return counts


def rows_for_chain(case, label, counts, moves):
    """Yield move rows followed by the overall local-move acceptance row."""
    for move in (*moves, "overall"):
        if move == "overall":
            proposed = sum(counts[name][0] for name in moves)
            accepted = sum(counts[name][1] for name in moves)
        else:
            proposed, accepted = counts[move]
        yield {
            "case": case,
            "chain": label,
            "move_type": move,
            "proposed": proposed,
            "accepted": accepted,
            "acceptance_rate": accepted / proposed if proposed else "",
        }


def process_case(case):
    moves = BASE_MOVES + (CYCLE_MOVES if case == "general_cycle" else ())
    pooled = {move: [0, 0] for move in moves}
    rows = []
    for chain_number in range(1, N_CHAINS + 1):
        path, case_id = source(case, chain_number)
        check_chain(path, case_id, chain_number)
        counts = (count_parallel(path, moves)
                  if case == "simple_li_remove_protein_parallel_chains"
                  else count_standard(path, moves))
        expected = (PARALLEL_LAST_DRAWS if case == "simple_li_remove_protein_parallel_chains"
                    else RETAINED_DRAWS)
        if sum(counts[move][0] for move in moves) != expected:
            raise ValueError(f"Expected {expected} retained proposals: {path}")
        for move in moves:
            proposed, accepted = counts[move]
            if not 0 <= accepted <= proposed:
                raise ValueError(f"Invalid acceptance counts for {move}: {path}")
            pooled[move][0] += proposed
            pooled[move][1] += accepted
        rows.extend(rows_for_chain(case, chain_number, counts, moves))
        print(f"{case}: counted chain {chain_number}/{N_CHAINS}", flush=True)
    rows.extend(rows_for_chain(case, "pooled", pooled, moves))

    output = HERE / f"{case}.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES,
                        help="Generate only one case (default: all five)")
    args = parser.parse_args()
    for case in CASES:
        if args.case is None or args.case == case:
            process_case(case)


if __name__ == "__main__":
    main()
