import numpy as np


def _trace_values(states, statistic=None):
    """Return finite scalar trace values, using change-point count k by default."""
    if states is None:
        raise RuntimeError("Run the chain before evaluating it")
    # Unless a statistic is given use model indicator k.
    if statistic is None:
        if all(hasattr(state, "k") for state in states):
            values = [state.k for state in states]
        elif all(np.isscalar(state) for state in states):
            values = states
        else:
            raise ValueError("Provide a scalar statistic(state) for these states")
    else:
        values = [statistic(state) for state in states]
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError(
            "The trace statistic must be a finite scalar for each state"
        )
    return values


def trace_plot(sampler, statistic=None, burn_in=0, save_path=None, label=None):
    """Plot the change-point model index k, or a supplied scalar statistic."""
    sampler._check_burn_in(burn_in)
    values = _trace_values(sampler.states, statistic)

    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(9, 3.5))
    axis.plot(np.arange(len(values)), values, linewidth=0.7)
    if burn_in:
        axis.axvline(burn_in, color="tab:red", linestyle="--", label="Burn-in")
        axis.legend()
    default_label = (
        "Model index k"
        if statistic is None and hasattr(sampler.states[0], "k")
        else "Statistic"
    )
    axis.set(xlabel="Iteration", ylabel=label or default_label)
    figure.tight_layout()
    if save_path is not None:
        figure.savefig(save_path)
    return figure


def two_way_anova(chains, statistic, models=None, burn_in=0, model_index=None):
    """Brooks-Giudici comparisons; skip chain[0] and burn_in updates, using k by default."""
    if not callable(statistic):
        raise TypeError("statistic must be a scalar function of state")
    if model_index is not None and not callable(model_index):
        raise TypeError("model_index must be a function of state")
    if not isinstance(burn_in, (int, np.integer)) or burn_in < 0:
        raise ValueError("burn_in must be a non-negative integer")

    chains = [list(chain) for chain in chains]
    if len(chains) < 2:
        raise ValueError("Two-way ANOVA requires at least two chains")
    if len({len(chain) for chain in chains}) != 1:
        raise ValueError("All chains must have equal-length state histories")
    retained = [chain[burn_in + 1:] for chain in chains]
    if not retained[0]:
        raise ValueError("At least one draw must remain after burn-in")

    observed = []
    for chain in retained:
        cells = {}
        for state in chain:
            if model_index is None:
                if not hasattr(state, "k"):
                    raise ValueError("Provide model_index for states without k")
                label = state.k
            else:
                label = model_index(state)
            value = np.asarray(statistic(state), dtype=float)
            if value.ndim != 0 or not np.isfinite(value):
                raise ValueError("statistic must return a finite scalar")
            cells.setdefault(label, []).append(float(value))
        observed.append(cells)

    if models is None:
        chosen = [
            label for label, values in observed[0].items()
            if all(len(chain.get(label, ())) >= 2 for chain in observed)
        ]
    else:
        chosen = list(dict.fromkeys(models))
    if len(chosen) < 2:
        raise ValueError("At least two eligible models are required")
    for chain in observed:
        if any(len(chain.get(label, ())) < 2 for label in chosen):
            raise ValueError(
                "Every chosen model needs at least two draws in every chain"
            )

    # Include excluded models and zero counts so the selection is auditable.
    observed_models = list(dict.fromkeys(
        label for chain in observed for label in chain
    ))
    visit_counts = {
        i: {label: len(chain.get(label, ())) for label in observed_models}
        for i, chain in enumerate(observed, start=1)
    }

    n_chains = len(observed)
    n_models = len(chosen)
    cells = [
        {label: np.asarray(chain[label]) for label in chosen}
        for chain in observed
    ]
    chain_draws = [np.concatenate(list(chain.values())) for chain in cells]
    model_draws = {
        label: np.concatenate([chain[label] for chain in cells])
        for label in chosen
    }
    all_draws = np.concatenate(chain_draws)
    grand_mean = float(all_draws.mean())
    chain_means = [float(draws.mean()) for draws in chain_draws]
    model_means = {
        label: float(draws.mean()) for label, draws in model_draws.items()
    }
    cell_means = [
        {label: float(draws.mean()) for label, draws in chain.items()}
        for chain in cells
    ]

    # K(i,k), K_i, and K_k count only draws in the chosen models.
    cell_counts = [
        {label: len(draws) for label, draws in chain.items()}
        for chain in cells
    ]
    chain_counts = [len(draws) for draws in chain_draws]
    model_counts = {label: len(draws) for label, draws in model_draws.items()}

    # W_m and W_c use the corrected denominators in the supplied theory.
    v_hat = float(np.var(all_draws, ddof=1))
    b_m = sum(
        (model_means[label] - grand_mean) ** 2 for label in chosen
    ) / (n_models - 1)
    w_m = sum(
        np.sum((model_draws[label] - model_means[label]) ** 2)
        / (model_counts[label] - 1)
        for label in chosen
    ) / n_models
    w_c = sum(
        np.sum((draws - mean) ** 2) / (len(draws) - 1)
        for draws, mean in zip(chain_draws, chain_means)
    ) / n_chains
    b_m_w_c = sum(
        sum((means[label] - chain_mean) ** 2 for label in chosen)
        / (n_models - 1)
        for means, chain_mean in zip(cell_means, chain_means)
    ) / n_chains
    w_m_w_c = sum(
        np.var(chain[label], ddof=1)
        for chain in cells for label in chosen
    ) / (n_chains * n_models)

    def ratio(numerator, denominator):
        if denominator == 0:
            return float("inf") if numerator > 0 else None
        return float(numerator / denominator)

    return {
        "selected_models": tuple(chosen),
        "visit_counts": visit_counts,
        "models": tuple(chosen),
        "n_chains": n_chains,
        "retained_draws_per_chain": len(retained[0]),
        "counts": {
            "chain_model": cell_counts,
            "chain": chain_counts,
            "model": model_counts,
        },
        "means": {
            "overall": grand_mean,
            "chain": chain_means,
            "model": model_means,
            "chain_model": cell_means,
        },
        "V_hat": v_hat,
        "B_m": float(b_m),
        "W_m": float(w_m),
        "W_c": float(w_c),
        "B_m_W_c": float(b_m_w_c),
        "W_m_W_c": float(w_m_w_c),
        "ratios": {
            "V_hat_over_W_c": ratio(v_hat, w_c),
            "W_m_over_W_m_W_c": ratio(w_m, w_m_w_c),
            "B_m_over_B_m_W_c": ratio(b_m, b_m_w_c),
        },
    }
