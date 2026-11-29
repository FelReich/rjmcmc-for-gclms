"""Population orchestration for likelihood-tempered GCLM RJMCMC.

Each slot has a fixed inverse temperature and its own GCLM sampler/cache.
Local updates precede alternating even/odd adjacent-slot exchanges. Particle
identities follow complete states through swaps; they are not posterior chains.
"""

from dataclasses import dataclass

import numpy as np

from examples.gclm.gclm import GCLM, GCLMCalculations
from examples.gclm.simulation_study.run_simulation_study import MOVE_CLASSES


def validate_betas(betas):
    """Return a valid, strictly decreasing ladder beginning at one."""
    raw = tuple(betas)
    if any(isinstance(value, (bool, np.bool_)) for value in raw):
        raise ValueError("betas must be positive real numbers, not booleans")
    values = tuple(float(value) for value in raw)
    if (len(values) < 2 or not np.all(np.isfinite(values))
            or values[0] != 1.0 or any(value <= 0 for value in values)
            or any(left <= right for left, right in zip(values, values[1:]))):
        raise ValueError("betas must start at 1 and decrease strictly to positive values")
    return values


def swap_log_ratio(beta_left, beta_right, log_likelihood_left,
                   log_likelihood_right):
    """Log of the untruncated complete-state exchange Metropolis ratio."""
    return (beta_left - beta_right) * (
        log_likelihood_right - log_likelihood_left
    )


def exchange_states(left, right, beta_left, beta_right, rng):
    """Attempt a symmetric swap, refreshing both drift caches if accepted."""
    log_left = left.calculations.log_likelihood(left.state)
    log_right = right.calculations.log_likelihood(right.state)
    ratio = swap_log_ratio(beta_left, beta_right, log_left, log_right)
    accepted = bool(-rng.exponential() < ratio)
    if accepted:
        left.state, right.state = right.state, left.state
        # The cache of each temperature slot must now describe its new state.
        left.calculations.finish_proposal(False, left.state)
        right.calculations.finish_proposal(False, right.state)
    return accepted, ratio, log_left, log_right


@dataclass(frozen=True)
class SwapEvent:
    iteration: int
    left_slot: int
    right_slot: int
    accepted: bool
    log_ratio: float
    left_identity_before: int
    right_identity_before: int
    left_log_likelihood: float
    right_log_likelihood: float


class ParallelTemperingPopulation:
    """One independent population of GCLM samplers at fixed temperatures."""

    def __init__(self, observations, prior, proposal, betas, swap_interval, seed):
        self.betas = validate_betas(betas)
        if isinstance(swap_interval, bool) or not isinstance(
            swap_interval, (int, np.integer)
        ) or swap_interval < 1:
            raise ValueError("swap_interval must be a positive integer")
        self.swap_interval = int(swap_interval)
        child_seeds = np.random.SeedSequence(seed).spawn(len(self.betas) + 1)
        self.exchange_rng = np.random.default_rng(child_seeds[-1])
        local_seeds = child_seeds[:-1]
        self.samplers = []
        for beta, local_seed in zip(self.betas, local_seeds):
            calculations = GCLMCalculations(observations)
            moves = {
                name: MOVE_CLASSES[name](calculations, prior, proposal, beta=beta)
                for name in proposal.move_weights
            }
            self.samplers.append(GCLM(
                moves, calculations, prior, proposal, seed=local_seed,
            ))
        self.identities = list(range(len(self.betas)))
        self.swap_round = 0
        # 0: waiting for cold; 1: cold visited, seeking hot;
        # 2: hot visited, seeking a return to cold.
        self.round_trip_stage = [1] + [0] * (len(self.betas) - 1)
        self.round_trips = [0] * len(self.betas)
        self.cold_visits = [int(i == 0) for i in range(len(self.betas))]
        self.hot_visits = [int(i == len(self.betas) - 1) for i in range(len(self.betas))]

    def _record_identity_visit(self, identity, slot):
        if slot == 0:
            self.cold_visits[identity] += 1
            if self.round_trip_stage[identity] == 0:
                self.round_trip_stage[identity] = 1
            elif self.round_trip_stage[identity] == 2:
                self.round_trips[identity] += 1
                self.round_trip_stage[identity] = 1
        elif slot == len(self.betas) - 1:
            self.hot_visits[identity] += 1
            if self.round_trip_stage[identity] == 1:
                self.round_trip_stage[identity] = 2

    def step(self, iteration):
        """One local update per slot, then one alternating swap sweep if due."""
        before_cold_graph = self.samplers[0].state.graph
        before_graphs = [sampler.state.graph for sampler in self.samplers]
        local_outcomes = [sampler.step()[1:] for sampler in self.samplers]
        after_local_graphs = [sampler.state.graph for sampler in self.samplers]
        local_changed = [old != new for old, new in zip(
            before_graphs, after_local_graphs
        )]
        swaps = []
        exchange_changed = [False] * len(self.betas)
        if iteration % self.swap_interval == 0:
            for left_slot in range(self.swap_round % 2, len(self.betas) - 1, 2):
                right_slot = left_slot + 1
                left = self.samplers[left_slot]
                right = self.samplers[right_slot]
                left_identity = self.identities[left_slot]
                right_identity = self.identities[right_slot]
                old_left_graph, old_right_graph = left.state.graph, right.state.graph
                accepted, ratio, log_left, log_right = exchange_states(
                    left, right, self.betas[left_slot], self.betas[right_slot],
                    self.exchange_rng,
                )
                swaps.append(SwapEvent(
                    iteration, left_slot, right_slot, accepted, ratio,
                    left_identity, right_identity, log_left, log_right,
                ))
                if accepted:
                    self.identities[left_slot], self.identities[right_slot] = (
                        right_identity, left_identity
                    )
                    exchange_changed[left_slot] = old_left_graph != left.state.graph
                    exchange_changed[right_slot] = old_right_graph != right.state.graph
                    self._record_identity_visit(right_identity, left_slot)
                    self._record_identity_visit(left_identity, right_slot)
            self.swap_round += 1
        return (local_outcomes, local_changed, swaps, exchange_changed,
                before_cold_graph, after_local_graphs[0])
