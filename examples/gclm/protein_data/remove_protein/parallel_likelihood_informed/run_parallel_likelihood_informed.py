"""Run five independent, likelihood-informed tempered populations without Raf.

Each population has seven replicas at the established beta ladder. Only the
beta=1 cold trajectory is a posterior chain. Outputs follow the existing
parallel-chains CSV layout, with one directory per population under runs/.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from time import perf_counter


CODE_ROOT = Path(__file__).resolve().parents[5]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from examples.gclm.protein_data.parallel_chains.run_parallel_chains import (  # noqa: E402
    BETAS, BURN_IN, HISTORY_INTERVAL, N_ITERATIONS, SWAP_INTERVAL,
    run_population,
)
from examples.gclm.protein_data.parallel_chains.parallel_tempering import (  # noqa: E402
    validate_betas,
)
from examples.gclm.protein_data.run_protein_data import load_data  # noqa: E402
from examples.gclm.protein_data.settings import get_simulation_case  # noqa: E402


HERE = Path(__file__).resolve().parent
DATA_PATH = HERE.parent / "preprocessed_remove_protein.csv"
EXPERIMENT_ID = "simple_li_remove_raf_parallel_tempering"
POPULATION_SEEDS = (2026112611, 2026112612, 2026112613, 2026112614, 2026112615)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, choices=range(1, 6),
                        help="Run one population (default: all five)")
    parser.add_argument("--iterations", type=int, default=N_ITERATIONS)
    parser.add_argument("--burn-in", type=int, default=BURN_IN)
    parser.add_argument("--output-dir", default="runs",
                        help="Directory name inside parallel_likelihood_informed")
    args = parser.parse_args()
    if not 0 <= args.burn_in < args.iterations:
        parser.error("Require 0 <= burn-in < iterations")
    if (args.output_dir in (".", "..")
            or Path(args.output_dir).name != args.output_dir):
        parser.error("output-dir must be a single directory name")

    case = replace(
        get_simulation_case("simple_li"),
        id=EXPERIMENT_ID,
        data_path=DATA_PATH,
        iterations=args.iterations,
        burn_in=args.burn_in,
    )
    if (case.prior.graph_space != "simple" or not case.proposal.likelihood_informed
            or case.proposal.cycle_moves or case.proposal.adaptive_margin):
        raise ValueError("Expected the unmodified simple_li prior and proposal settings")
    names, observations = load_data(case.data_path)
    if len(names) != 10 or "Raf" in names:
        raise ValueError("Expected ten standardized protein columns without Raf")

    config = {
        "iterations": case.iterations,
        "burn_in": case.burn_in,
        "betas": validate_betas(BETAS),
        "swap_interval": SWAP_INTERVAL,
        "history_interval": HISTORY_INTERVAL,
    }
    runs = HERE / args.output_dir
    runs.mkdir(exist_ok=True)
    selected = ([args.population] if args.population is not None else range(1, 6))
    started = perf_counter()
    for number in selected:
        seed = POPULATION_SEEDS[number - 1]
        print(f"[{number}/5] Running {EXPERIMENT_ID} (seed {seed})", flush=True)
        destination = run_population(
            number, seed, observations, case, config, runs,
        )
        print(f"[{number}/5] Saved {destination}", flush=True)
    print(f"Done in {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
