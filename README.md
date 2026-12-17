# Reversible Jump MCMC for Graphical Continuous Lyapunov Models

We provide the code and corresponding output accompanying the bachelor's thesis *Reversible Jump MCMC for Graphical Continuous Lyapunov Models* by Felix Reich, written at the Technical University of Munich under the supervision of [Prof. Mathias Drton](https://www.professoren.tum.de/en/drton-mathias) and with [Dr. Junhyung Park](https://junhyung-park.github.io) as advisor.

The thesis introduces the model class of graphical continuous Lyapunov models (GCLMs) and derives the reversible jump Markov chain Monte Carlo (RJMCMC) framework with the aim of exploring its application to Bayesian model selection for GCLMs. Specifically, we specify prior distributions over the considered models, which are represented by directed graphs, and their associated model parameters, and subsequently develop an RJMCMC sampler for posterior inference. We investigate the performance of the proposed samplers through a simulation study and an application to real-world protein-signaling data, with particular emphasis on mixing behavior and graph recovery. Motivated by the observed difficulties, we further introduce several extensions to the sampler and investigate their effect on posterior exploration.

The repository contains the implementations of the samplers, the numerical experiments, and the scripts used to generate the figures and compute the diagnostics presented in the thesis. Some of the generated output files are not included in this repository due to their size but can be regenerated using the provided scripts.

## Repository structure

| Directory | Contents |
| --- | --- |
| [`rjmcmc/`](rjmcmc/) | General RJMCMC framework, including the move interface and the core sampling procedure. |
| [`examples/multiple_change_point_model/`](examples/multiple_change_point_model/) | Implementation of the multiple change-point model and corresponding RJMCMC experiments, reproducing the example studied by [Green (1995)](https://doi.org/10.1093/biomet/82.4.711). |
| [`examples/gclm/`](examples/gclm/) | Implementation of the GCLM sampler and its extensions. |
| [`examples/gclm/simulation_study/`](examples/gclm/simulation_study/) | Data-generating models, experiment settings, and scripts for running the simulation study. |
| [`examples/gclm/protein_data/`](examples/gclm/protein_data/) | Data preprocessing, experiment settings, and scripts for running the protein-signaling data experiments. |
| [`data/`](data/) | Original datasets used in the multiple change-point example and the protein-signaling data experiments. |
| [`plots/`](plots/) | Scripts for generating figures and computing numerical summaries and diagnostics, together with selected outputs. |

## Python environment

Use Python 3.10 or later. From the repository root, install the required Python dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

The dependencies are NumPy, SciPy, pandas, Matplotlib, ArviZ, and NetworkX.

## Multiple change-point example

The multiple change-point example uses the coal-disaster dataset provided in [`data/coal_disasters.csv`](data/coal_disasters.csv). To regenerate the five baseline chains and the additional chain using an alternative prior, run:

```bash
python3 examples/multiple_change_point_model/example_run/example_run.py
```

It saves the generated chains as CSV files in `examples/multiple_change_point_model/example_run/` (they are already included in the repository).

The scripts in [`plots/multiple_change_point_model_plots/`](plots/multiple_change_point_model_plots/) use the saved chains to generate figures and compute convergence diagnostics and numerical summaries.

The comparison with Green's original implementation requires separately obtained source code and Fortran/C compilers (see the corresponding [README](plots/multiple_change_point_model_plots/green_original_code/README.md)).

## GCLM sampler and simulation study

The GCLM sampler supports both general directed graphs and simple directed graphs (without directed two-cycles). In the baseline sampler, we implement seven moves: mean, contrast, margin, coefficient, reversal, birth, and death. Optional extensions include adaptive stability-margin proposals, two-cycle birth and death moves in the general graph space, and likelihood-informed coefficient proposals for between-model moves. Parallel tempering is implemented for the protein-signaling data experiments.

[`settings.py`](examples/gclm/simulation_study/settings.py) defines twelve experiment configurations for the simulation study, based on two different data-generating graphs, G2 and G8. The dataset and chain seeds are fixed, and five chains are run for each configuration. To run one of the configurations, use, for example:

```bash
python3 examples/gclm/simulation_study/run_simulation_study.py --case G2_n800_lambda5_general_base
```

Omit `--case` to run all configurations. By default, each chain is run for 1,000,000 iterations, including a burn-in period of 500,000 iterations, with no thinning.

The generated chains are saved as CSV files in `examples/gclm/simulation_study/runs/<case-id>/`, with one file per chain.

## Protein-signaling data experiments

The protein-signaling data experiments use the dataset provided in [`data/cd3cd28_u0126.csv`](data/cd3cd28_u0126.csv). We preprocess the data by centering each protein column and scaling it by its sample standard deviation. The corresponding preprocessed datasets are also included in the repository.

To reproduce the preprocessing of the full dataset and run one of the experiment configurations defined in [`protein_data/settings.py`](examples/gclm/protein_data/settings.py), run:

```bash
python3 examples/gclm/protein_data/preprocessing/preprocessing_protein_data.py
python3 examples/gclm/protein_data/run_protein_data.py --case simple_base
```

The other full-data case IDs are `simple_li` (likelihood-informed proposals) and `general_cycle` (general graphs with cycle moves). Omit `--case` to run all three configurations.

To reproduce the experiment based on the reduced dataset obtained by removing Raf, run:

```bash
python3 examples/gclm/protein_data/remove_protein/preprocessing_remove_protein.py
python3 examples/gclm/protein_data/remove_protein/run_protein_data_remove_protein.py
```

Separate scripts are provided for the parallel-tempering experiments. For each population, we run seven parallel chains with different tempering parameters. Use `--population 1` to run the first of the five independent populations, or omit it to run all five:

```bash
python3 examples/gclm/protein_data/parallel_chains/run_parallel_chains.py --population 1
python3 examples/gclm/protein_data/remove_protein/parallel_likelihood_informed/run_parallel_likelihood_informed.py --population 1
```

The experiments without parallel tempering generate one compressed CSV file per chain, saved in the respective `runs/` directories. The parallel-tempering scripts create a separate directory for each population, containing the samples from the cold chain (corresponding to the original posterior distribution), together with temperature, swap, and acceptance summaries.

By default, the chains are run for 1,000,000 iterations, including a burn-in period of 500,000 iterations. Note, however, that for the final experiment involving parallel tempering, we only use the last 250,000 iterations in the evaluation scripts in [`plots/`](plots/), thereby effectively increasing the burn-in period to 750,000 iterations.

We note that the full GCLM experiments require substantial computational time and disk space. For example, the final experiment involving parallel tempering took approximately nine hours on an Apple M1, whereas the other experiments were considerably less time-consuming.

## Figures and saved chains

The scripts in [`plots/`](plots/) read the generated chain files in [`examples/`](examples/) and produce figures and numerical summaries, saved as PDF or CSV files. With a few exceptions in the multiple change-point example, these scripts do not run MCMC themselves.

Due to their size, the generated GCLM chain files are not included in this repository. Before executing the scripts in [`plots/`](plots/) that rely on these chains, the corresponding experiment scripts described above must therefore be run. The resulting figures and numerical summaries from our runs are already included in the repository.

For detailed instructions on reproducing the figures and numerical results presented in the thesis, see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

## Datasets

The datasets used in the thesis are provided in the [`data/`](data/) directory.

- **Coal-disaster data:** The dataset used in the multiple
  change-point example, as studied by [Green (1995)](https://doi.org/10.1093/biomet/82.4.711).
  The data were obtained from [https://people.maths.bris.ac.uk/~mapjg/Cpt/](https://people.maths.bris.ac.uk/~mapjg/Cpt/).

- **Protein-signaling data:** The flow cytometry data from
  [Sachs et al. (2005)](https://doi.org/10.1126/science.1105809), used in the real-data application
  of the GCLM sampler.
  The data were obtained from [https://zenodo.org/records/7681811](https://zenodo.org/records/7681811).