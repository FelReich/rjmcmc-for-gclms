"""Run five independent parallel-tempered populations on standardized Sachs data.

The default is 1,000,000 local updates per temperature and 500,000 burn-in
updates. A 40,000-update pilot can be selected with command-line options.
Only the beta=1 slot is a posterior chain. Each population is written first
to a temporary directory and published after all its outputs are complete.
In the cold CSV, move_type is "swap" when an exchange replaces the cold state;
the simultaneous local move is retained in the cold_local_* columns.
"""

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import gzip
import os
from pathlib import Path
import sys
from time import perf_counter

CODE_ROOT = Path(__file__).resolve().parents[4]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from examples.gclm.protein_data.parallel_chains.parallel_tempering import (  # noqa: E402
    ParallelTemperingPopulation, validate_betas,
)
from examples.gclm.protein_data.run_protein_data import (  # noqa: E402
    columns, load_data, make_row,
)
from examples.gclm.protein_data.settings import get_simulation_case  # noqa: E402
from examples.gclm.gclm import GCLMPriorConfig, GCLMProposalConfig  # noqa: E402
from examples.gclm.simulation_study.run_simulation_study import edge_order  # noqa: E402


HERE = Path(__file__).resolve().parent
BETAS = (1.0, 0.98, 0.95, 0.90, 0.80, 0.70, 0.60)
SWAP_INTERVAL = 10
HISTORY_INTERVAL = 100
N_ITERATIONS = 1_000_000
BURN_IN = 500_000
POPULATION_SEEDS = (2026112601, 2026112602, 2026112603, 2026112604, 2026112605)
N_POPULATIONS = len(POPULATION_SEEDS)
EXPERIMENT_ID = "sachs_simple_parallel_tempering_v1"
EXTRA_COLD_COLUMNS = (
    "particle_id", "cold_local_move", "cold_local_accepted",
    "cold_local_graph_changed", "cold_exchange_accepted",
    "cold_exchange_graph_changed",
)


def write_summary(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def run_population(number, seed, observations, case, config, results_root):
    name = f"chain_{number:02d}"
    destination = results_root / name
    temporary = results_root / f".{name}.partial"
    if destination.exists() or temporary.exists():
        raise FileExistsError(
            f"{destination} or its partial directory exists; choose a fresh output "
            "directory or inspect the existing result before restarting"
        )
    temporary.mkdir(parents=True)
    prior = GCLMPriorConfig(**case.prior.as_kwargs())
    proposal = GCLMProposalConfig(**case.proposal.as_kwargs())
    population = ParallelTemperingPopulation(
        observations, prior, proposal, config["betas"],
        config["swap_interval"], seed,
    )
    n_slots = len(population.betas)
    edges = edge_order(observations.shape[1])
    move_counts = defaultdict(lambda: [0, 0])
    swap_counts = defaultdict(lambda: [0, 0])
    graph_counts = defaultdict(int)
    cold_path = temporary / "cold_chain.csv.gz"
    history_path = temporary / "temperature_history.csv.gz"
    swaps_path = temporary / "swap_history.csv.gz"
    with (gzip.open(cold_path, "wt", newline="", encoding="utf-8", compresslevel=1)
          as cold_file,
          gzip.open(history_path, "wt", newline="", encoding="utf-8", compresslevel=1)
          as history_file,
          gzip.open(swaps_path, "wt", newline="", encoding="utf-8", compresslevel=1)
          as swaps_file):
        cold_writer = csv.writer(cold_file, lineterminator="\n")
        history_writer = csv.writer(history_file, lineterminator="\n")
        swaps_writer = csv.writer(swaps_file, lineterminator="\n")
        cold_writer.writerow(columns(observations.shape[1]) + list(EXTRA_COLD_COLUMNS))
        history_writer.writerow([
            "iteration", "period", "temperature_slot", "beta", "particle_id",
            "k", "eta", "phi_H", "log_likelihood", "graph_bitmask",
        ])
        swaps_writer.writerow([
            "iteration", "period", "left_slot", "right_slot", "beta_left",
            "beta_right", "accepted", "log_ratio", "left_identity_before",
            "right_identity_before", "left_log_likelihood",
            "right_log_likelihood",
        ])

        for iteration in range(1, config["iterations"] + 1):
            period = "burn_in" if iteration <= config["burn_in"] else "retained"
            (local_outcomes, local_changed, swaps, exchange_changed,
             cold_graph_before, cold_graph_after_local) = population.step(iteration)
            for slot, ((move, accepted), changed) in enumerate(zip(
                local_outcomes, local_changed
            )):
                move_counts[period, slot, move][0] += 1
                move_counts[period, slot, move][1] += int(accepted)
                graph_counts[period, slot, "local"] += int(changed)
                graph_counts[period, slot, "exchange"] += int(exchange_changed[slot])

            for event in swaps:
                left, right = event.left_slot, event.right_slot
                swap_counts[period, left, right][0] += 1
                swap_counts[period, left, right][1] += int(event.accepted)
                swaps_writer.writerow([
                    iteration, period, left + 1, right + 1,
                    population.betas[left], population.betas[right],
                    int(event.accepted), event.log_ratio,
                    event.left_identity_before, event.right_identity_before,
                    event.left_log_likelihood, event.right_log_likelihood,
                ])

            if iteration % config["history_interval"] == 0 or iteration == config["iterations"]:
                for slot, sampler in enumerate(population.samplers):
                    state = sampler.state
                    calculation = sampler.calculations.drift(state)
                    bitmask = sum(1 << j for j, edge in enumerate(edges)
                                  if edge in state.graph.edges)
                    history_writer.writerow([
                        iteration, period, slot + 1, population.betas[slot],
                        population.identities[slot], state.graph.k, state.eta,
                        calculation.spectral_abscissa,
                        sampler.calculations.log_likelihood(state), bitmask,
                    ])

            if iteration > config["burn_in"]:
                cold = population.samplers[0]
                cold_swap = any(event.accepted and event.left_slot == 0 for event in swaps)
                local_move, local_accepted = local_outcomes[0]
                reported_move = "swap" if cold_swap else local_move
                reported_accepted = cold_swap or local_accepted
                row = make_row(
                    case, number, seed, iteration, reported_move,
                    reported_accepted, cold_graph_before, cold.state,
                    cold.calculations, edges,
                )
                row += [
                    population.identities[0], local_move, int(local_accepted),
                    int(cold_graph_before != cold_graph_after_local),
                    int(cold_swap), int(exchange_changed[0]),
                ]
                cold_writer.writerow(row)

    write_summary(temporary / "move_acceptance.csv", [
        "period", "temperature_slot", "beta", "move_type", "proposed",
        "accepted", "acceptance_rate",
    ], [
        (period, slot + 1, population.betas[slot], move,
         move_counts[period, slot, move][0], move_counts[period, slot, move][1],
         (move_counts[period, slot, move][1] / move_counts[period, slot, move][0]
          if move_counts[period, slot, move][0] else ""))
        for period in ("burn_in", "retained")
        for slot in range(n_slots)
        for move, _ in case.proposal.move_weights
    ])
    write_summary(temporary / "swap_summary.csv", [
        "period", "left_slot", "right_slot", "beta_left", "beta_right",
        "proposed", "accepted", "acceptance_rate",
    ], [
        (period, left + 1, left + 2, population.betas[left], population.betas[left + 1],
         swap_counts[period, left, left + 1][0],
         swap_counts[period, left, left + 1][1],
         (swap_counts[period, left, left + 1][1]
          / swap_counts[period, left, left + 1][0]
          if swap_counts[period, left, left + 1][0] else ""))
        for period in ("burn_in", "retained")
        for left in range(n_slots - 1)
    ])
    write_summary(temporary / "graph_changes.csv", [
        "period", "temperature_slot", "beta", "source", "changes",
    ], [
        (period, slot + 1, population.betas[slot], source, count)
        for (period, slot, source), count in sorted(graph_counts.items())
    ])
    write_summary(temporary / "round_trips.csv", [
        "particle_id", "cold_visits_including_initial", "hot_visits_including_initial",
        "completed_cold_hot_cold_round_trips", "current_stage",
    ], [
        (identity, population.cold_visits[identity], population.hot_visits[identity],
         population.round_trips[identity], population.round_trip_stage[identity])
        for identity in range(n_slots)
    ])
    os.replace(temporary, destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=N_ITERATIONS)
    parser.add_argument("--burn-in", type=int, default=BURN_IN)
    parser.add_argument("--betas", type=float, nargs="+", default=BETAS)
    parser.add_argument("--swap-interval", type=int, default=SWAP_INTERVAL)
    parser.add_argument("--history-interval", type=int, default=HISTORY_INTERVAL)
    parser.add_argument("--population", type=int, choices=range(1, N_POPULATIONS + 1),
                        help="Run one of the five populations (default: all five)")
    parser.add_argument("--output-dir", default="runs",
                        help="A directory name inside parallel_chains")
    args = parser.parse_args()
    if not 0 <= args.burn_in < args.iterations:
        parser.error("Require 0 <= burn-in < iterations")
    if args.swap_interval < 1 or args.history_interval < 1:
        parser.error("Intervals must be positive")
    if args.output_dir in (".", "..") or Path(args.output_dir).name != args.output_dir:
        parser.error("output-dir must be a single directory name")
    betas = validate_betas(args.betas)
    baseline = get_simulation_case("simple_base")
    if (baseline.prior.graph_space != "simple" or baseline.proposal.cycle_moves
            or baseline.proposal.adaptive_margin
            or baseline.proposal.likelihood_informed):
        raise ValueError("The simple baseline settings unexpectedly enable extensions")
    baseline = replace(baseline, id=EXPERIMENT_ID)
    names, observations = load_data(baseline.data_path)
    if len(names) != 11:
        raise ValueError("Expected the original 11-protein standardized dataset")
    config = {
        "iterations": args.iterations,
        "burn_in": args.burn_in,
        "betas": betas,
        "swap_interval": args.swap_interval,
        "history_interval": args.history_interval,
    }
    results_root = HERE / args.output_dir
    results_root.mkdir(exist_ok=True)
    selected = ([args.population] if args.population is not None
                else range(1, N_POPULATIONS + 1))
    started = perf_counter()
    for number in selected:
        seed = POPULATION_SEEDS[number - 1]
        print(f"[{number}/{N_POPULATIONS}] Running population (seed {seed})", flush=True)
        destination = run_population(
            number, seed, observations, baseline, config, results_root,
        )
        print(f"[{number}/{N_POPULATIONS}] Saved {destination}", flush=True)
    print(f"Done in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
