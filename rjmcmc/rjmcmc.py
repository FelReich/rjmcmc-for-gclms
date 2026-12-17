from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class Proposal:
    """A proposed state, its reverse move, and move-specific auxiliary values."""

    state: object
    reverse_move: str
    u: object = None


class BaseMove(ABC):
    """Base class for moves used by BaseRJMCMC.

    Each move constructs its own proposal and uses its own simplified
    acceptance probability, including the forward and reverse move-choice
    probabilities supplied by BaseRJMCMC.
    """

    def available(self, state):
        """Whether this move can be selected from state."""
        return True

    @abstractmethod
    def propose(self, state, rng: np.random.Generator) -> Proposal:
        """Return a new proposal state and auxiliary values without changing state."""

    @abstractmethod
    def acceptance(
        self,
        state,
        proposal: Proposal,
        forward_probability: float,
        reverse_probability: float,
        rng: np.random.Generator,
    ) -> bool:
        """Return whether the move is accepted according to its acceptance rule."""


class BaseRJMCMC:
    """Base class for the RJMCMC sampler."""

    def __init__(self, moves, move_weights, seed=None):
        if not moves:
            raise ValueError("Give at least one move")
        if not callable(move_weights):
            self._check_move_weights(moves, move_weights)

        self.moves = moves
        self.move_weights = move_weights
        self.rng = np.random.default_rng(seed)
        self.states = None
        self.move_outcomes = None

    @staticmethod
    def _check_move_weights(moves, weights):
        if set(moves) != set(weights):
            raise ValueError("Give every move exactly one weight")
        if any(not np.isfinite(weight) or weight < 0 for weight in weights.values()):
            raise ValueError("Move weights must be finite and non-negative")
        if not any(weight > 0 for weight in weights.values()):
            raise ValueError("At least one move must have a positive weight")

    def move_probabilities(self, state):
        """Normalize fixed or state-dependent weights over available moves."""
        weights = (
            self.move_weights(state)
            if callable(self.move_weights)
            else self.move_weights
        )
        self._check_move_weights(self.moves, weights)
        available = {
            name: weights[name]
            for name, move in self.moves.items()
            if weights[name] > 0 and move.available(state)
        }
        if not available:
            raise ValueError("No positive-weight moves available for this state")

        total = sum(available.values())
        return {name: weight / total for name, weight in available.items()}

    def step(self, state):
        # Normalize the weights of moves available from the current state.
        probabilities = self.move_probabilities(state)
        names = list(probabilities)

        # Select one move using given probabilities.
        chosen = self.rng.choice(
            names, p=[probabilities[name] for name in names]
        )

        # Construct the proposed state and any auxiliary variables according
        # to the selected move.
        move = self.moves[chosen]
        proposal = move.propose(state, self.rng)

        # The reverse move is selected from the proposed state, where the
        # available moves and their probabilities may differ.
        reverse_move = self.moves.get(proposal.reverse_move)
        # Reject the proposal if the reverse move is not available.
        if reverse_move is None or not reverse_move.available(proposal.state):
            return state, chosen, False
        reverse_probability = self.move_probabilities(proposal.state).get(
            proposal.reverse_move, 0.0
        )
        # Reject the proposal if the probability of selecting the reverse
        # move at the proposed state is 0.
        if reverse_probability == 0:
            return state, chosen, False

        # Determine whether the proposal is accepted.
        accepted = move.acceptance(
            state,
            proposal,
            probabilities[chosen],
            reverse_probability,
            self.rng,
        )
        if not isinstance(accepted, (bool, np.bool_)):
            raise TypeError("Move.acceptance must return a boolean")
        return (proposal.state if accepted else state), chosen, bool(accepted)

    def run(self, initial_state, n_steps):
        """Run the chain and record states and move outcomes."""
        if not isinstance(n_steps, (int, np.integer)) or n_steps < 0:
            raise ValueError("n_steps must be a non-negative integer")
        state = initial_state
        states = [state]
        moves = []

        for _ in range(n_steps):
            state, name, accepted = self.step(state)
            states.append(state)
            moves.append((name, accepted))

        self.states = states
        self.move_outcomes = moves
        return states, moves

    def _check_burn_in(self, burn_in):
        if self.move_outcomes is None:
            raise RuntimeError("Run the chain before evaluating it")
        if (
            not isinstance(burn_in, (int, np.integer))
            or burn_in < 0
            or burn_in >= len(self.move_outcomes)
        ):
            raise ValueError("burn_in input is not supported")

    def acceptance_rate(self, burn_in=0):
        """Return overall and per-move acceptance rates after burn-in."""
        self._check_burn_in(burn_in)
        outcomes = self.move_outcomes[burn_in:]
        overall = sum(accepted for _, accepted in outcomes) / len(outcomes)
        by_move = {}
        for name in self.moves:
            selected = [accepted for move, accepted in outcomes if move == name]
            by_move[name] = sum(selected) / len(selected) if selected else None
        return {"overall": overall, "by_move": by_move}
