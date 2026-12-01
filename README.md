# MuTGN

This branch contains the source code, experimental configurations, scripts, and baseline implementations used for the experiments reported in the paper [*MuTGN: A Multilinear Tensor-based Autoencoder for Anomaly Detection in Temporal Graphs*](https://arxiv.org/abs/2611.41244), by M. Rahmani, C. Guilloteau, and E. Bautista, submitted to the Proceedings of the VLDB Endowment (PVLDB) 2027.

The [Supplementary material PDF](Supplementary_material.pdf) contains the proofs of the computational complexity analysis, additional descriptions of the attacks, details on negative sampling and model selection, a description of the synthetic data generation process, and complete experimental performance results.

The instructions below describe how to set up the environment and independently reproduce any of the experiments reported in the paper.

## Repository structure

The repository is organized as follows:

| Path | Description |
|---|---|
| `src/MuTGN/` | MuTGN implementation, including training and testing. |
| `src/model_*/` | MuTGN variants used in the ablation study. |
| `src/DTA/`, `src/DynAnomAgg/`, `src/MADagg/`, `src/SWTF/`, `src/WINTENDED/` | Baseline implementations included as Git submodules. |
| `src/data/` | Dataset generation, cleaning, attack injection, and splitting. |
| `src/analysis/` | Analysis and evaluation utilities. |
| `configs/` | YAML configuration files which control data preparation, training, testing, and analysis. |
| `scripts/` | Shell scripts for running experimental procedures across datasets, methods, and attack scenarios. |
| `data/` | Raw, cleaned, attacked, and split datasets. |
| `models/` | Saved model checkpoints. |
| `outputs/` | Anomaly scores, evaluation metrics, and other generated results. |
| `logs/` | Training logs. |

The baseline submodules are pinned to specific commits. Each baseline has its own environment and execution instructions.

## Environment setup

The experiments were reproduced using Python 3.15.2 and the dependencies pinned in `requirements-reconstructed.txt`. A Dockerfile is provided to run MuTGN in a Podman container.

### Clone the repository

Clone the `paper` branch:

```bash
git clone --branch paper https://github.com/estbautista/MuTGN MuTGN
cd MuTGN
```

To run the baselines, initialize the Git submodules with:

```bash
git submodule update --init --recursive
```

### Build the container

From the repository root, build the MuTGN image with [Podman](https://podman.io/) (Docker can also be used):

```bash
podman build -t mutgn:paper .
```

### GPU access

To run MuTGN on an NVIDIA GPU, the host must have a working NVIDIA driver and the NVIDIA Container Toolkit configured for Podman's Container Device Interface (CDI).

GPU availability inside the container can be verified with:

```bash
podman run --rm \
  --device nvidia.com/gpu=all \
  mutgn:paper \
  python -c "import torch; print(torch.cuda.is_available())"
```

The command should print `True`. When using Docker, replace --device nvidia.com/gpu=all with --gpus all.

The experiment commands in the following sections mount the required configuration files, datasets, model checkpoints, and output directories into the container under `/app/`. On SELinux-enabled systems, the volume mounts use the `:z` option for shared container access.

The baseline submodules have their own environments and installation instructions, described in their respective repositories.

## Data preparation

The data preparation pipeline consists of cleaning the raw datasets, injecting anomalies, and splitting the resulting temporal graphs into windows.

The corresponding Python implementations are located under `src/data/`, with YAML configurations under `configs/`. Intermediate datasets are stored in `data/raw/`, `data/cleaned/`, `data/attacked/`, and `data/splitted/`.

### Cleaning

Download the [datasets](https://zenodo.org/records/7008205#.Yv_a_3bMJPZ) and place their raw CSV files under `data/raw/`, using a separate directory named after each dataset. For example, place the Wikipedia dataset csv (the file not prefixed by ml_) under `data/raw/wikipedia/`.

Dataset-specific cleaning scripts and YAML configurations are located under `src/data/cleaning/` and `configs/cleaning/`, respectively.

To clean the Wikipedia dataset, run:

```bash
podman run --rm \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:z" \
  mutgn:paper \
  python src/data/cleaning/wikipedia.py \
    --config configs/cleaning/wikipedia.yaml
```

The cleaned datasets are stored under `data/cleaned/`.

### Attack injection

After cleaning, anomalies can be injected using the scripts in `src/data/attacking/`. For example, to apply topology shuffling to Wikipedia, run:

```bash
podman run --rm \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:z" \
  mutgn:paper \
  python src/data/attacking/topology_shuffling.py \
    --config configs/attacking/topology_shuffling/wikipedia.yaml
```
To process all configured scenarios for Wikipedia, use the existing launcher:

```bash
podman run --rm \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:z" \
  mutgn:paper \
  bash scripts/attacking/wikipedia.sh
```

The launcher also processes a `noattack` scenario which leaves the data unchanged and is used for training. Equivalent launchers for the other datasets are also in `scripts/attacking/`.

### Window splitting

After attack injection, split the resulting temporal graph into windows. To split the Wikipedia dataset subject to the topology shuffling attack, run:

```bash
podman run --rm \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:z" \
  mutgn:paper \
  python src/data/splitting/splitting.py \
    --config configs/splitting/topology_shuffling/wikipedia.yaml
```

Please note that `src/data/splitting/splitting.py` also performs the negative sampling. To split all attack scenarios on Wikipedia:

```bash
podman run --rm \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:z" \
  mutgn:paper \
  bash scripts/splitting/wikipedia.sh
```

Equivalent launchers are available under `scripts/splitting/` for the remaining datasets.

The resulting window datasets are stored under `data/splitted/`. They are fed to MuTGN and the baseline implementations.

## Running MuTGN

For each dataset, MuTGN is trained on the `noattack` scenario and evaluated on the attacked scenarios. The training, testing, and evaluation procedures are controlled by YAML files under `configs/MuTGN/`.

The following example uses the Wikipedia dataset and the topology-shuffling attack. It can be adapted to other datasets and attack scenarios by selecting the corresponding configuration files. It assumes that the data preparation steps described above have been completed.

### Training

To train MuTGN on Wikipedia, run:

```bash
podman run --rm \
  --device nvidia.com/gpu=all \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:ro,z" \
  -v "$PWD/models:/app/models:z" \
  -v "$PWD/outputs:/app/outputs:z" \
  mutgn:paper \
  python -u src/MuTGN/train_shuffle.py \
    --config configs/MuTGN/train/noattack/wikipedia.yaml
```

The training configuration specifies the model hyperparameters, random seed, and checkpoint destination. Verify that the hyperparameters and seed correspond to the experiment you aim to reproduce. Trained models are saved under `models/`. The full model-selection procedure is described in a later section.

### Testing

After training, configure the test YAML file to reference the desired checkpoint and match the model dimensions used during training. To generate anomaly scores for Wikipedia under topology shuffling, run:

```bash
podman run --rm \
  --device nvidia.com/gpu=all \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:ro,z" \
  -v "$PWD/models:/app/models:ro,z" \
  -v "$PWD/outputs:/app/outputs:z" \
  mutgn:paper \
  python -u src/MuTGN/test_max.py \
    --config configs/MuTGN/test/topology_shuffling/wikipedia.yaml
```

The `test_max.py` script uses the maximum of the modified Z-scores produced by the topology and feature reconstruction channels, as described in the paper. The resulting anomaly scores are stored under `outputs/`.

### Score analysis

To compute the evaluation metrics from the generated anomaly scores, run:

```bash
podman run --rm \
  --device nvidia.com/gpu=all \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:ro,z" \
  -v "$PWD/models:/app/models:ro,z" \
  -v "$PWD/outputs:/app/outputs:z" \
  mutgn:paper \
  python -u src/analysis/score_analyzer.py \
    --config configs/MuTGN/analysis/topology_shuffling/wikipedia.yaml
```

The resulting metrics are saved under `outputs/`.

Equivalent training, testing, and analysis configurations are provided for the other datasets and attack scenarios.

## Experimental scripts

The `scripts/` directory contains Bash scripts to automate experiments across multiple configurations, datasets, attack scenarios, and random seeds.

### MuTGN

The main MuTGN launchers are located under `scripts/MuTGN/`:

| Script | Description |
|---|---|
| `model_selection_<dataset>.sh` | Trains MuTGN using the configurations under `configs/MuTGN/train/noattack/configs_<dataset>/`. |
| `shortlist_selection_<dataset>.sh` | Trains the shortlisted configurations under `configs/MuTGN/train/noattack/shortlist_<dataset>/`. |
| `launch_test_max.sh` | Runs testing and score analysis across all six datasets, five random seeds, and configured attack scenarios, using maximum Z-score fusion. |
| `set_test_config_<dataset>.sh` | Updates the test configurations with the selected model parameters, random seed, and checkpoint path. |

For example, the model-selection and shortlist experiments for Wikipedia can be launched using:

```bash
bash scripts/MuTGN/model_selection_wikipedia.sh
bash scripts/MuTGN/shortlist_selection_wikipedia.sh
```

After renaming the retained checkpoints `model_weights_seed_<seed>.pt`, the complete MuTGN testing campaign can be launched using:

```bash
bash scripts/MuTGN/launch_test_max.sh
```

The testing launcher invokes `set_test_config_<dataset>.sh` before evaluating each seed. These configuration scripts use `yq` to modify YAML files in place. They therefore require the [Mike Farah implementation of `yq`](https://github.com/mikefarah/yq) and write access to `configs/`. When running the launcher inside a container, `yq` must be installed in the image and the configuration directory must be mounted as writable.

The launchers write execution logs under `/tmp/`. When using an ephemeral container, these logs must be stored in a mounted directory if they need to be retained.

## Running the baselines

Five baseline implementations are included as Git submodules under `src/`: DTA, DynAnomAgg, MADagg, SWTF, and WINTENDED. Each baseline has its own Dockerfile, dependencies, and execution instructions.

If the submodules have not yet been initialized, run:

```bash
git submodule update --init --recursive
```

### Building the baseline containers

From the MuTGN repository root, build the baseline images:

```bash
podman build -t dta:locked ./src/DTA
podman build -t dynanomimg ./src/DynAnomAgg
podman build -t madagg:locked ./src/MADagg
podman build -t swtf:locked ./src/SWTF
podman build -t wintended:locked ./src/WINTENDED
```

Each baseline uses its own environment, independently of the MuTGN container.

### Running an experiment

The baseline experiment configurations are provided under `configs/<method>/`. The entry points differ between methods:

| Baseline | Main scripts | Input |
|---|---|---|
| DTA | `train.py`, `test.py` | Preprocessed training and test windows |
| DynAnomAgg | `src/algorithms/DynAnom/exp_DynAnom_graph_level.py` | Weighted temporal edge stream |
| MADagg | `test.py` | Temporal edge stream |
| SWTF | `test.py` | Preprocessed test windows |
| WINTENDED | `test.py` | Preprocessed test windows |

For example, to run WINTENDED on Wikipedia with the topology-shuffling attack:

```bash
podman run --rm \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:ro,z" \
  -v "$PWD/outputs:/app/outputs:z" \
  wintended:locked \
  python -u test.py \
    --config configs/WINTENDED/test/topology_shuffling/wikipedia.yaml
```

Ensure that the input and output paths in the selected YAML configuration correspond to the mounted directories. Verify that the hyperparameters correspond to the experiment you aim to reproduce, as described in the [Supplementary material PDF](Supplementary_material.pdf).

After generating the anomaly scores, evaluate them using MuTGN's score analyzer:

```bash
podman run --rm \
  -v "$PWD/configs:/app/configs:ro,z" \
  -v "$PWD/data:/app/data:ro,z" \
  -v "$PWD/outputs:/app/outputs:z" \
  mutgn:paper \
  python -u src/analysis/score_analyzer.py \
    --config configs/WINTENDED/analysis/topology_shuffling/wikipedia.yaml
```

The procedure can be adapted to the other baselines using their corresponding entry points and configurations. Refer to the README in each baseline's submodule for details about its input format, environment, and execution.

### LAD

The LAD implementation is not distributed in this repository because the upstream [LAD](https://github.com/shenyangHuang/LAD) source code does not provide a redistribution license.

To reproduce LAD's results, use the upstream LAD implementation with `difference=False` and adapt it to operate on sequences of graphs obtained by aggregating the training and testing windows. Two additional safeguards are required: assign zero singular values to zero Laplacians, and set the cosine similarity to `1` when either compared vector has negligible norm.

The explored and retained configurations are reported in the paper.

## Model selection and ablations

### Model selection

The model-selection procedure is described in the paper. For each dataset, the explored hyperparameter configurations are provided under `configs/MuTGN/train/noattack/configs_<dataset>/`.

The script `scripts/MuTGN/model_selection_<dataset>.sh` trains the configurations in this directory. The two configurations with the lowest validation losses are then evaluated over five random seeds (42, 123, 456, 789, and 2026), using the configurations under `configs/MuTGN/train/noattack/shortlist_<dataset>/` and the corresponding `shortlist_selection_<dataset>.sh` launcher.

The configuration with the lowest average validation loss is retained. The selected hyperparameters are reported in the paper, and the retained training configurations are available under `configs/MuTGN/train/noattack/`.

### Ablation experiments

The three MuTGN variants evaluated in the ablation study are:

| Variant | Implementation |
|---|---|
| No LayerNorm | `src/model_20261030_2351/` |
| No E normalization | `src/model_20260817_2315/` |
| No E sharing | `src/model_20260818_2052/` |

The reference MuTGN implementation is located under `src/MuTGN/` and corresponds to `model_20260818_2236`.

Each variant has its own configurations under `configs/<variant>/` and experimental launchers under `scripts/<variant>/`.

The ablations use the same hyperparameter configurations as the reference MuTGN model for each dataset, as described in Section 4.3 of the paper.

The corresponding `launch_training.sh` and `launch_test_max.sh` scripts execute the training and testing campaigns. The testing launchers also invoke the score analyzer to compute evaluation metrics.

## Citation and licensing

### Citation

If you use MuTGN in your research, please cite the accompanying [paper](https://arxiv.org/abs/2611.41244):

```bibtex
@misc{rahmani2026mutgn,
  title={MuTGN: A Multilinear Tensor-based Autoencoder
         for Anomaly Detection in Temporal Graphs},
  author={Rahmani, Maryam and Guilloteau, Claire
          and Bautista, Esteban},
  year={2026},
  eprint={2611.41244},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2611.41244},
  note={Submitted to the Proceedings of the VLDB Endowment (PVLDB) 2027}
}
```

### Licensing

MuTGN is distributed under the [European Union Public Licence, version 1.2 (EUPL-1.2)](LICENCE.txt).

The baseline implementations included as Git submodules are subject to their respective licenses. Refer to the corresponding repositories for licensing information, including the third-party dependencies they incorporate.
