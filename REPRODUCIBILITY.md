# Reproducibility

We provide instructions on how to reproduce the figures and numerical results presented in the bachelor's thesis *Reversible Jump MCMC for Graphical Continuous Lyapunov Models*.
For this purpose, we follow the structure of the thesis and specify the corresponding experiment and evaluation scripts for each of the results.

All commands are to be run from the repository root.
For the required Python dependencies and general instructions, see [README.md](README.md).
As noted there, the generated GCLM chain files are not included in the repository and must therefore be regenerated before executing the corresponding evaluation scripts.
Also, note that some of the experiment scripts check whether the corresponding chain files already exist and do not rerun the sampler if this is the case.
To rerun these experiments from scratch, the existing chain files must first be moved or removed.
Finally, we emphasize that although random seeds are fixed throughout the numerical experiments, exact reproduction of the MCMC trajectories may depend on the Python version, dependency versions and underlying numerical libraries.
Exact reproducibility was verified for all five chains of one simulation configuration within the original computational environment.
However, reproduction on a different machine yielded different MCMC outputs even when matching the Python and direct dependency versions.

## Chapter 2 — multiple change-point model

The input is [`data/coal_disasters.csv`](data/coal_disasters.csv), which includes 191 event days on `[0, 40907]`.
As mentioned in [README.md](README.md), it is the coal dataset distributed with [Green's Cpt program](https://people.maths.bris.ac.uk/~mapjg/Cpt/).
The considered [model](examples/multiple_change_point_model/multiple_change_point_model.py) and [moves](examples/multiple_change_point_model/multiple_change_point_model_moves.py) use the parameters `alpha=1`, `beta=200`, `lambda_P=3`, and `kmax=30`, corresponding to those used by [Green (1995)](https://doi.org/10.1093/biomet/82.4.711).
The [runner](examples/multiple_change_point_model/example_run/example_run.py) generates five baseline chains with seeds `20261022`–`20261026` and initial `k=0,1,2,3,4`, as well as an additional chain with `lambda_P=4`, seed `20261027`, and initial `k=2`.
Each chain is run for 44,000 iterations, including a burn-in period of 4,000 iterations, with no thinning.
The baseline and alternative chains are stored in [`example_run_base.csv`](examples/multiple_change_point_model/example_run/example_run_base.csv) and [`example_run_different_prior.csv`](examples/multiple_change_point_model/example_run/example_run_different_prior.csv).
For this example, we have also included [`example_run_metadata.json`](examples/multiple_change_point_model/example_run/example_run_metadata.json), which records the experiment settings and a hash of the dataset to facilitate the comparison with Green's original implementation.
Most figure scripts load the chain CSVs through [`common.py`](plots/multiple_change_point_model_plots/common.py).

Generate the illustration of the data and the six chains once:

```bash
python3 plots/multiple_change_point_model_plots/recorded_disaster_times/recorded_disaster_times.py
python3 examples/multiple_change_point_model/example_run/example_run.py
```

To reproduce the corresponding figures and numerical summaries, run (each script saves their output in their respective directories):

```bash
python3 plots/multiple_change_point_model_plots/trace_k/trace_k.py
python3 plots/multiple_change_point_model_plots/trace_expected_disasters/trace_expected_disasters.py
python3 plots/multiple_change_point_model_plots/autocorrelation_and_ess/autocorrelation_and_ess.py
python3 plots/multiple_change_point_model_plots/convergence_diagnostics/convergence_diagnostics.py
python3 plots/multiple_change_point_model_plots/convergence_diagnostics/convergence_diagnostics_table.py
python3 plots/multiple_change_point_model_plots/convergence_diagnostics/convergence_diagnostics_1-6_1-7.py
python3 plots/multiple_change_point_model_plots/acceptance_rate/acceptance_rate.py
python3 plots/multiple_change_point_model_plots/posterior_k/posterior_k.py
python3 plots/multiple_change_point_model_plots/change_point_density/change_point_density.py
python3 plots/multiple_change_point_model_plots/intensity_density/intensity_density.py
python3 plots/multiple_change_point_model_plots/prior_sensitivity/prior_sensitivity.py
```

The following table maps the figures in Section 2.4 of the thesis to the corresponding evaluation scripts and their output files.

| Thesis figure | Script | Output |
| --- | --- | --- |
| Figure 2.1 | [`recorded_disaster_times.py`](plots/multiple_change_point_model_plots/recorded_disaster_times/recorded_disaster_times.py) | [`recorded_disaster_times.pdf`](plots/multiple_change_point_model_plots/recorded_disaster_times/recorded_disaster_times.pdf) |
| Figure 2.2 | [`trace_k.py`](plots/multiple_change_point_model_plots/trace_k/trace_k.py) | [`trace_k.pdf`](plots/multiple_change_point_model_plots/trace_k/trace_k.pdf) |
| Figure 2.3 | [`trace_expected_disasters.py`](plots/multiple_change_point_model_plots/trace_expected_disasters/trace_expected_disasters.py) | [`trace_expected_disasters.pdf`](plots/multiple_change_point_model_plots/trace_expected_disasters/trace_expected_disasters.pdf) |
| Figure 2.4 | [`autocorrelation_and_ess.py`](plots/multiple_change_point_model_plots/autocorrelation_and_ess/autocorrelation_and_ess.py) | [`autocorrelation_and_ess.pdf`](plots/multiple_change_point_model_plots/autocorrelation_and_ess/autocorrelation_and_ess.pdf) |
| Figure 2.5 | [`convergence_diagnostics.py`](plots/multiple_change_point_model_plots/convergence_diagnostics/convergence_diagnostics.py) | [`convergence_diagnostics.pdf`](plots/multiple_change_point_model_plots/convergence_diagnostics/convergence_diagnostics.pdf) |
| Figure 2.6 | [`convergence_diagnostics_table.py`](plots/multiple_change_point_model_plots/convergence_diagnostics/convergence_diagnostics_table.py) | [`convergence_diagnostics_table.pdf`](plots/multiple_change_point_model_plots/convergence_diagnostics/convergence_diagnostics_table.pdf) |
| Figure 2.7 | [`acceptance_rate.py`](plots/multiple_change_point_model_plots/acceptance_rate/acceptance_rate.py) | [`acceptance_rate.pdf`](plots/multiple_change_point_model_plots/acceptance_rate/acceptance_rate.pdf) |
| Figure 2.8a | [`posterior_k.py`](plots/multiple_change_point_model_plots/posterior_k/posterior_k.py) | [`posterior_k.pdf`](plots/multiple_change_point_model_plots/posterior_k/posterior_k.pdf) |
| Figure 2.8b | [`run_green.py`](plots/multiple_change_point_model_plots/green_original_code/run_green.py) | [`posterior_k_green.pdf`](plots/multiple_change_point_model_plots/green_original_code/posterior_k_green.pdf) |
| Figure 2.9a | [`change_point_density.py`](plots/multiple_change_point_model_plots/change_point_density/change_point_density.py) | [`change_point_density.pdf`](plots/multiple_change_point_model_plots/change_point_density/change_point_density.pdf) |
| Figure 2.9b | [`intensity_density.py`](plots/multiple_change_point_model_plots/intensity_density/intensity_density.py) | [`intensity_density.pdf`](plots/multiple_change_point_model_plots/intensity_density/intensity_density.pdf) |
| Figure 2.10 | [`prior_sensitivity.py`](plots/multiple_change_point_model_plots/prior_sensitivity/prior_sensitivity.py) | [`prior_sensitivity.pdf`](plots/multiple_change_point_model_plots/prior_sensitivity/prior_sensitivity.pdf) |

Figure 2.8b is obtained using Green's original Fortran/C program.
However, the original `Cpt/` source code, including `coal.dat`, is not included in this repository.
Follow the [local instructions](plots/multiple_change_point_model_plots/green_original_code/README.md) to obtain the source code and, with `gcc` and `gfortran` available, run:

```bash
python3 plots/multiple_change_point_model_plots/green_original_code/run_green.py
```
## Chapter 4 — GCLM simulation study

In [`settings.py`](examples/gclm/simulation_study/settings.py), we specify the generating graphs and their drift and covariance matrices, the datasets, prior and proposal settings, run lengths, and seeds for the corresponding RJMCMC runs.
Each `G2` case with `n=800` uses the same dataset generated with seed `2026002` (the `G2, n=50` cases use only the first 50 rows).
The `G8, n=800` dataset uses seed `2026008`.
In every case, we initialize five independent chains at the empty graph with the model parameters set to their prior centers.
Each chain is then run for 1,000,000 iterations, including a burn-in period of 500,000 iterations, with no thinning.
The resulting chains are stored as `chain_01.csv` through `chain_05.csv` in `examples/gclm/simulation_study/runs/<case-id>/`.

We use the common settings `p=5`, `C=2I`, `s_r=1`, `mu_eta=0`, `s_eta=0.5`, `tau=2`, `m_0=0`, `s_mu=5`, `sigma_r=0.2`, `sigma_eta=0.125`, `sigma_b=0.5` and `gamma=0.5`.
The seven move weights are `(1,1,1,1,5,10,10)` in mean/contrast/margin/coefficient/reversal/birth/death order.
When included, the cycle birth and death moves each have weight 5.
Both settings and move weights are also specified in the thesis.
The configurations considered in the simulation study are summarized in the following table.

| Case ID (also output folder name) | Generating case; graph space; extensions | Five chain seeds |
| --- | --- | --- |
| `G2_n800_lambda5_general_base` | `G2,n=800`; general; none | 2026000–2026004 |
| `G2_n800_lambda5_simple_base` | `G2,n=800`; simple; none | 2026005–2026009 |
| `G2_n800_lambda2_general_base` | `G2,n=800`; general; none; `lambda_P=2` | 2026010–2026014 |
| `G2_n800_lambda2_simple_base` | `G2,n=800`; simple; none; `lambda_P=2` | 2026015–2026019 |
| `G2_n50_lambda5_general_base` | `G2,n=50`; general; none | 2026020–2026024 |
| `G2_n50_lambda5_simple_base` | `G2,n=50`; simple; none | 2026025–2026029 |
| `G8_n800_lambda5_general_base` | `G8,n=800`; general; none | 2026030–2026034 |
| `G8_n800_lambda5_simple_base` | `G8,n=800`; simple; none | 2026035–2026039 |
| `G2_n800_lambda5_general_adaptive` | `G2,n=800`; general; adaptive margin | 2026040–2026044 |
| `G2_n800_lambda5_simple_adaptive` | `G2,n=800`; simple; adaptive margin | 2026045–2026049 |
| `G2_n800_lambda5_general_adaptive_cycle` | `G2,n=800`; general; adaptive margin and cycle moves | 2026050–2026054 |
| `G2_n800_lambda5_general_cycle` | `G2,n=800`; general; cycle moves only | 2026055–2026059 |

To reproduce all twelve configurations and generate the corresponding overviews, run:

```bash
python3 examples/gclm/simulation_study/run_simulation_study.py
python3 plots/gclm/simulation_study/overview/overview.py
```

Both scripts accept `--case CASE_ID` to run or evaluate one of the configurations listed in the table.
The runner does not overwrite completed chain files, so these must first be moved or removed to reproduce the corresponding runs from scratch.

For each configuration, the evaluation script generates an `overview.csv` containing numerical summaries for the five individual chains and the pooled chains, as well as a `trace_plots.pdf` containing the trace plots of the first chain.
Both files are saved in `plots/gclm/simulation_study/overview/<case-id>/`.
The numerical summaries include prior and posterior probabilities of the true graph and true graph size, posterior means, bulk ESS and rank-normalized `R-hat` for `k`, `eta` and the total log-likelihood.

To reproduce the remaining figures and numerical summaries, run the following scripts after generating the corresponding chain files:

```bash
python3 plots/gclm/simulation_study/base_case_true_graph/base_case_true_graph.py
python3 plots/gclm/simulation_study/base_case_general/base_general_map_graph/base_general_map_graph.py
python3 plots/gclm/simulation_study/base_case_simple/base_simple_map_graph/base_simple_map_graph.py
python3 plots/gclm/simulation_study/drift_comparison/drift_comparison.py
python3 plots/gclm/simulation_study/base_case_general/reciprocal_pair/reciprocal_pair.py
python3 plots/gclm/simulation_study/base_case_general/reciprocal_pair/mean_drift_covariance.py
python3 plots/gclm/simulation_study/G8/G8_true_graph/G8_true_graph.py
python3 plots/gclm/simulation_study/G8/G8_map_graph/G8_map_graph.py
python3 plots/gclm/simulation_study/G8/eta_and_orientation/eta_by_orientation.py
python3 plots/gclm/simulation_study/G8/eta_and_orientation/spectral_shift_trace.py
python3 plots/gclm/simulation_study/G8/extended_analysis/orientation_matrix_comparison.py
```

The following table maps the figures and tables in Sections 4.1 and 4.2 and the corresponding appendix figures to the evaluation scripts and their output files.

| Thesis figure/table | Script | Output |
| --- | --- | --- |
| Figure 4.1 | [`base_case_true_graph.py`](plots/gclm/simulation_study/base_case_true_graph/base_case_true_graph.py) | [`base_case_true_graph.pdf`](plots/gclm/simulation_study/base_case_true_graph/base_case_true_graph.pdf) |
| Figure 4.2 | [`base_general_map_graph.py`](plots/gclm/simulation_study/base_case_general/base_general_map_graph/base_general_map_graph.py) | [`base_general_map_graph.pdf`](plots/gclm/simulation_study/base_case_general/base_general_map_graph/base_general_map_graph.pdf) |
| Table 4.1 | See command below | Terminal output |
| Figure 4.3 | [`overview.py`](plots/gclm/simulation_study/overview/overview.py) | [`trace_plots.pdf` (general baseline)](plots/gclm/simulation_study/overview/G2_n800_lambda5_general_base/trace_plots.pdf) |
| Figure 4.4 | [`reciprocal_pair.py`](plots/gclm/simulation_study/base_case_general/reciprocal_pair/reciprocal_pair.py) | [`focused_traces.pdf`](plots/gclm/simulation_study/base_case_general/reciprocal_pair/focused_traces.pdf) |
| Figure 4.5 | [`reciprocal_pair.py`](plots/gclm/simulation_study/base_case_general/reciprocal_pair/reciprocal_pair.py) | [`regime_distributions.pdf`](plots/gclm/simulation_study/base_case_general/reciprocal_pair/regime_distributions.pdf) |
| Table 4.2 | [`mean_drift_covariance.py`](plots/gclm/simulation_study/base_case_general/reciprocal_pair/mean_drift_covariance.py) | [`mean_drift_covariance.csv`](plots/gclm/simulation_study/base_case_general/reciprocal_pair/mean_drift_covariance.csv) |
| Figure 4.6 | [`overview.py`](plots/gclm/simulation_study/overview/overview.py) | [`trace_plots.pdf` (simple baseline)](plots/gclm/simulation_study/overview/G2_n800_lambda5_simple_base/trace_plots.pdf) |
| Figure 4.7 | [`spectral_shift_trace.py`](plots/gclm/simulation_study/G8/eta_and_orientation/spectral_shift_trace.py) | [`spectral_shift_trace.pdf`](plots/gclm/simulation_study/G8/eta_and_orientation/spectral_shift_trace.pdf) |
| Table 4.3 | [`overview.py`](plots/gclm/simulation_study/overview/overview.py) | Corresponding `overview.csv` files (pooled rows) |
| Figure 4.8 | [`overview.py`](plots/gclm/simulation_study/overview/overview.py) | [`trace_plots.pdf` (general with cycle moves)](plots/gclm/simulation_study/overview/G2_n800_lambda5_general_cycle/trace_plots.pdf) |
| Figure A.1 | [`G8_true_graph.py`](plots/gclm/simulation_study/G8/G8_true_graph/G8_true_graph.py) | [`G8_true_graph.pdf`](plots/gclm/simulation_study/G8/G8_true_graph/G8_true_graph.pdf) |
| Figure A.2a | [`G8_map_graph.py`](plots/gclm/simulation_study/G8/G8_map_graph/G8_map_graph.py) | [`G8_map_graph_general.pdf`](plots/gclm/simulation_study/G8/G8_map_graph/G8_map_graph_general.pdf) |
| Figure A.2b | [`G8_map_graph.py`](plots/gclm/simulation_study/G8/G8_map_graph/G8_map_graph.py) | [`G8_map_graph_simple.pdf`](plots/gclm/simulation_study/G8/G8_map_graph/G8_map_graph_simple.pdf) |
| Figure A.3 | [`eta_by_orientation.py`](plots/gclm/simulation_study/G8/eta_and_orientation/eta_by_orientation.py) | [`eta_by_orientation.pdf`](plots/gclm/simulation_study/G8/eta_and_orientation/eta_by_orientation.pdf) |


For Table 4.1 and the cycle-only acceptance rates quoted in §4.2.3, the following read-only command prints the pooled retained proposal counts and rates:

```bash
python3 - <<'PY'
import csv
from collections import Counter
from pathlib import Path

root = Path("examples/gclm/simulation_study/runs")
for case in ("G2_n800_lambda5_general_base",
             "G2_n800_lambda5_general_cycle"):
    proposed, accepted = Counter(), Counter()
    for chain in range(1, 6):
        with (root / case / f"chain_{chain:02d}.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                move = row["move_type"]
                proposed[move] += 1
                accepted[move] += int(row["accepted"])
    print(case)
    for move in proposed:
        print(move, proposed[move], accepted[move],
              accepted[move] / proposed[move])
PY
```

The cycle-only MAP frequency of 7.17% quoted in §4.2.3 is not printed by the baseline MAP-graph plotter. Instead, it can be computed by:

```bash
python3 - <<'PY'
import csv
from collections import Counter
from pathlib import Path

root = Path('examples/gclm/simulation_study/runs/G2_n800_lambda5_general_cycle')
counts = Counter()
for chain in range(1, 6):
    with (root / f'chain_{chain:02d}.csv').open(newline='') as file:
        counts.update(int(row['graph_bitmask']) for row in csv.DictReader(file))
mask, visits = max(counts.items(), key=lambda item: (item[1], -item[0]))
print('MAP graph bitmask:', mask, 'posterior frequency:', visits / sum(counts.values()))
PY
```

Section 4.1.4 also includes a more detailed analysis of mean margins and relative Frobenius distances between mean drift and covariance matrices conditional on the orientation of the edge between vertices 2 and 5.
The corresponding values are computed and printed by [`orientation_matrix_comparison.py`](plots/gclm/simulation_study/G8/extended_analysis/orientation_matrix_comparison.py).

## Chapter 4 — protein-signaling data

The raw input is [`data/cd3cd28_u0126.csv`](data/cd3cd28_u0126.csv), with 799 observations on 11 proteins.
In [`preprocessing_protein_data.py`](examples/gclm/protein_data/preprocessing/preprocessing_protein_data.py), we center each protein column and scale it by its sample standard deviation.
The resulting dataset is saved as [`preprocessed_protein_data.csv`](examples/gclm/protein_data/preprocessing/preprocessed_protein_data.csv).

As in the simulation study, we specify the prior and proposal settings in [`settings.py`](examples/gclm/protein_data/settings.py).
The common settings are `lambda_P=7`, `s_r=2`, `mu_eta=-0.7`, `s_eta=0.5`, `tau=2.5`, `m_0=0` and `s_mu=1`.
The proposal parameters are `(sigma_r,sigma_eta,sigma_b,gamma)=(0.02,0.04,0.12,0.2)`, and the seven move weights are `(0.05,0.15,0.15,0.40,0.10,0.10,0.10)` in mean/contrast/margin/coefficient/reversal/birth/death order.
Additionally, the general-cycle case assigns an additional weight of 0.10 to each cycle move.
For each likelihood-informed case, we use [`likelihood_informed.py`](examples/gclm/likelihood_informed.py) with an inflation factor of 1.5.
As mentioned in the thesis, adaptive stability-margin proposals are not used for the protein data runs.

In each of the following three cases, we initialize five independent chains at the empty graph with the model parameters set to their prior centers.
Each chain is run for 1,000,000 iterations, including a burn-in period of 500,000 iterations, with no thinning.
The resulting chains are stored as `chain_01.csv.gz` through `chain_05.csv.gz` in `examples/gclm/protein_data/runs/<case>/`.

| Case ID (also output folder name) | Graph space / extension | Five chain seeds |
| --- | --- | --- |
| `simple_base` | Simple, baseline | 2026005–2026009 |
| `general_cycle` | General, cycle birth/death | 2026055–2026059 |
| `simple_li` | Simple, likelihood-informed birth/death/reversal | 2026010–2026014 |

To reproduce the three cases and generate the corresponding overviews and acceptance-rate summaries, run:

```bash
python3 examples/gclm/protein_data/preprocessing/preprocessing_protein_data.py
python3 examples/gclm/protein_data/run_protein_data.py
python3 plots/gclm/protein_data/overview/overview.py
python3 plots/gclm/protein_data/acceptance_rates/acceptance_rates.py --case simple_base
python3 plots/gclm/protein_data/acceptance_rates/acceptance_rates.py --case general_cycle
python3 plots/gclm/protein_data/acceptance_rates/acceptance_rates.py --case simple_li
```

Both the runner and the overview script accept `--case CASE_ID` to run or evaluate one of the configurations listed in the table.
As in the simulation study, the overview script generates an `overview.csv` containing numerical summaries for the five individual chains and the pooled chains, as well as a `trace_plots.pdf` containing the trace plots of the first chain.
Both files are saved in `plots/gclm/protein_data/overview/<case>/`.
The script [`acceptance_rates.py`](plots/gclm/protein_data/acceptance_rates/acceptance_rates.py) computes the move-specific proposal counts, acceptance counts and acceptance rates after burn-in and saves them in `plots/gclm/protein_data/acceptance_rates/<case>.csv`.


| Thesis figure/table | Script | Output |
| --- | --- | --- |
| Figure 4.9 (top) | [`overview.py`](plots/gclm/protein_data/overview/overview.py) | [`trace_plots.pdf` (general with cycle moves)](plots/gclm/protein_data/overview/general_cycle/trace_plots.pdf) |
| Figure 4.9 (bottom) | [`overview.py`](plots/gclm/protein_data/overview/overview.py) | [`trace_plots.pdf` (simple baseline)](plots/gclm/protein_data/overview/simple_base/trace_plots.pdf) |
| Table 4.4 | [`acceptance_rates.py`](plots/gclm/protein_data/acceptance_rates/acceptance_rates.py) | [`simple_base.csv`](plots/gclm/protein_data/acceptance_rates/simple_base.csv), [`general_cycle.csv`](plots/gclm/protein_data/acceptance_rates/general_cycle.csv) |
| Figure 4.10 | [`overview.py`](plots/gclm/protein_data/overview/overview.py) | [`trace_plots.pdf` (simple with likelihood-informed proposals)](plots/gclm/protein_data/overview/simple_li/trace_plots.pdf) |

Most of the numerical results discussed in Sections 4.3.2 and 4.3.3 can be found in the corresponding `overview.csv` files in [`plots/gclm/protein_data/overview/`](plots/gclm/protein_data/overview/).
The acceptance rates for the sampler with likelihood-informed proposals are provided in [`simple_li.csv`](plots/gclm/protein_data/acceptance_rates/simple_li.csv).

The example discussed in Section 4.3.2 of 421 distinct graphs and 1,635 accepted graph changes in the second chain of the simple baseline sampler, while retaining the edge Mek→Raf, can be verified using:

```bash
python3 - <<'PY'
import csv
import gzip
from pathlib import Path

data = Path('examples/gclm/protein_data/preprocessing/preprocessed_protein_data.csv')
with data.open(newline='') as file:
    names = next(csv.reader(file))
edge_column = f"edge_{names.index('Mek')}_{names.index('Raf')}"
chain = Path('examples/gclm/protein_data/runs/simple_base/chain_02.csv.gz')
graphs, changes, edge_absences = set(), 0, 0
with gzip.open(chain, 'rt', newline='') as file:
    for row in csv.DictReader(file):
        graphs.add(int(row['graph_bitmask']))
        changes += int(row['graph_changed'])
        edge_absences += 1 - int(row[edge_column])
print('distinct graphs:', len(graphs), 'accepted graph changes:', changes,
      'draws without Mek->Raf:', edge_absences)
PY
```

### Removing Raf (§4.3.4)

[`preprocessing_remove_protein.py`](examples/gclm/protein_data/remove_protein/preprocessing_remove_protein.py) removes `Raf` from the raw dataset and standardizes the remaining ten columns as before, saving the resulting dataset as [`preprocessed_remove_protein.csv`](examples/gclm/protein_data/remove_protein/preprocessed_remove_protein.csv).
In [`run_protein_data_remove_protein.py`](examples/gclm/protein_data/remove_protein/run_protein_data_remove_protein.py), we use the same prior and proposal settings and seeds (`2026010`–`2026014`) as in the `simple_li` case.
Again, we run five independent chains for 1,000,000 iterations, including a burn-in period of 500,000 iterations, with no thinning.
The resulting chains are stored as `chain_01.csv.gz` through `chain_05.csv.gz` in `examples/gclm/protein_data/remove_protein/runs/`.

To reproduce the experiment and generate the corresponding numerical summaries and trace plots, run:

```bash
python3 examples/gclm/protein_data/remove_protein/preprocessing_remove_protein.py
python3 examples/gclm/protein_data/remove_protein/run_protein_data_remove_protein.py
python3 plots/gclm/protein_data/remove_protein/overview/overview.py
```

The numerical results discussed in Section 4.3.4 can be found in [`overview.csv`](plots/gclm/protein_data/remove_protein/overview/overview.csv), and the corresponding trace plots are provided in [`trace_plots.pdf`](plots/gclm/protein_data/remove_protein/overview/trace_plots.pdf).
We can also generate the move-specific acceptance rates with:

```bash
python3 plots/gclm/protein_data/acceptance_rates/acceptance_rates.py --case simple_li_remove_protein
```

Its results are saved in [`simple_li_remove_protein.csv`](plots/gclm/protein_data/acceptance_rates/simple_li_remove_protein.csv).

### Likelihood-informed parallel tempering without Raf (§4.3.5)

In the final experiment in the thesis, we apply parallel tempering and likelihood-informed proposals to the reduced protein dataset in the simple graph space, as implemented in [`run_parallel_likelihood_informed.py`](examples/gclm/protein_data/remove_protein/parallel_likelihood_informed/run_parallel_likelihood_informed.py).
Note that the separate [parallel-chains runner](examples/gclm/protein_data/parallel_chains/run_parallel_chains.py) also applies parallel tempering to the full protein dataset.
However, this experiment is not included in the thesis.

We use the same prior and proposal settings as in the `simple_li` case and run five independent populations with seeds `2026112611`–`2026112615`.
For each population, we run seven parallel chains with tempering parameters `beta=(1,0.98,0.95,0.90,0.80,0.70,0.60)`, just as specified in the thesis.
We perform one local update per chain in each iteration and propose exchanges between adjacent chains every 10 iterations.
Each population is run for 1,000,000 iterations, with the chain corresponding to `beta=1` targeting the posterior distribution.

As in the previous experiments, the runner uses a burn-in period of 500,000 iterations and saves the remaining 500,000 iterations.
Note, however, that for the final experiment involving parallel tempering, we only use the last 250,000 iterations in the evaluation scripts, thereby effectively increasing the burn-in period to 750,000 iterations. This is consistent with the increased burn-in period reported in Section 4.3.5 of the thesis.

To reproduce the experiment and generate the corresponding figures and numerical summaries, run:

```bash
python3 examples/gclm/protein_data/remove_protein/parallel_likelihood_informed/run_parallel_likelihood_informed.py
python3 plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/overview.py --last-draws 250000
python3 plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/map_graph/map_graph.py
python3 plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/eta_spectral_abscissa_plot/eta_spectral_abscissa_plot.py
```

The output of each population is stored in `examples/gclm/protein_data/remove_protein/parallel_likelihood_informed/runs/chain_0N/`, including the posterior chain (`cold_chain.csv.gz`), tempering parameters and exchange histories, and summaries of move acceptance rates, exchange acceptance rates and graph changes.

As before, [`overview.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/overview.py) generates an `overview.csv` containing numerical summaries for the individual and pooled posterior chains, as well as the corresponding trace plots.
The script [`map_graph.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/map_graph/map_graph.py) computes the MAP graph and its posterior probability based on the five pooled posterior chains.
[`eta_spectral_abscissa_plot.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/eta_spectral_abscissa_plot/eta_spectral_abscissa_plot.py) generates the trace plots and computes the convergence diagnostics for `phi(H)`, `eta` and their sum.

| Thesis figure | Script | Output |
| --- | --- | --- |
| Figure 4.11 | [`overview.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/overview.py) | [`trace_plots.pdf`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/trace_plots.pdf) |
| Figure 4.12 | [`map_graph.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/map_graph/map_graph.py) | [`map_graph.pdf`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/map_graph/map_graph.pdf) |
| Figure 4.13 (top) | [`eta_spectral_abscissa_plot.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/eta_spectral_abscissa_plot/eta_spectral_abscissa_plot.py) | [`trace_chain_3.pdf`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/eta_spectral_abscissa_plot/trace_chain_3.pdf) |
| Figure 4.13 (bottom) | [`eta_spectral_abscissa_plot.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/eta_spectral_abscissa_plot/eta_spectral_abscissa_plot.py) | [`trace_chain_4.pdf`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/eta_spectral_abscissa_plot/trace_chain_4.pdf) |

Most of the numerical results discussed in Section 4.3.5 can be found in [`overview.csv`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/overview.csv).
The convergence diagnostics for `phi(H)`, `eta` and their sum are provided in [`diagnostics.csv`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/eta_spectral_abscissa_plot/diagnostics.csv), and the posterior probability of the MAP graph is printed by [`map_graph.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/map_graph/map_graph.py).

The numerical results in Section 4.3.5 concerning abrupt changes in `eta`, accepted exchanges and the proportion of draws with `0.75 < eta < 0.85` can be reproduced using the following command:

```bash
python3 - <<'PY'
import csv
import gzip
from pathlib import Path

root = Path('examples/gclm/protein_data/remove_protein/parallel_likelihood_informed/runs')
total_jumps = total_with_swap = 0
for chain in range(1, 6):
    jumps = with_swap = between = draws = 0
    previous_eta = None
    path = root / f'chain_{chain:02d}' / 'cold_chain.csv.gz'
    with gzip.open(path, 'rt', newline='') as file:
        for index, row in enumerate(csv.DictReader(file)):
            if index < 250_000:
                continue
            eta = float(row['eta'])
            draws += 1
            between += 0.75 < eta < 0.85
            if previous_eta is not None and abs(eta - previous_eta) > 0.1:
                jumps += 1
                with_swap += int(row['cold_exchange_accepted'])
            previous_eta = eta
    print(chain, 'draws', draws, 'large changes', jumps,
          'with accepted swap', with_swap,
          'fraction in (0.75,0.85)', between / draws)
    total_jumps += jumps
    total_with_swap += with_swap
print('pooled large changes', total_jumps, 'with accepted swap', total_with_swap)
PY
```

The runtime comparison in the remark in Section 4.3.5 is based on the observed runtimes of our experiments.
Each runner prints the elapsed time but does not save it to a separate file.
We note that although the runtimes depend on the hardware and software environment and will therefore vary when reproducing the experiments, the comparison still illustrates the difference in the order of magnitude of the computational costs.

The additional numerical results discussed in Section 4.3.5 concerning the individual MAP graphs, the frequency of the pooled MAP graph within each posterior chain and the posterior inclusion probabilities of edges incident to Mek are computed and printed by [`graph_comparison.py`](plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/graph_comparison/graph_comparison.py):

```bash
python3 plots/gclm/protein_data/remove_protein/parallel_likelihood_informed/graph_comparison/graph_comparison.py
```

Finally, the two graphs shown in Figure 4.14 are generated by [`lasso_and_ground_truth.py`](plots/gclm/protein_data/lasso_and_ground_truth/lasso_and_ground_truth.py).
We use the edge sets of the graph estimated by the Direct Lyapunov Lasso and the reference graph provided in Figure 6 of [Dettling et al. (2024)](https://proceedings.mlr.press/v236/dettling24a.html), without fitting the Lasso ourselves.
To reproduce the two figures, run:

```bash
python3 plots/gclm/protein_data/lasso_and_ground_truth/lasso_and_ground_truth.py
```

The resulting graphs are saved as [`lasso_graph.pdf`](plots/gclm/protein_data/lasso_and_ground_truth/lasso_graph.pdf) and [`ground_truth_graph.pdf`](plots/gclm/protein_data/lasso_and_ground_truth/ground_truth_graph.pdf), respectively.