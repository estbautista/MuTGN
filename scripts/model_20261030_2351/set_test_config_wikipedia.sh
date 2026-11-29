#!/bin/bash
set -euo pipefail

# Read seed from first argument
seed="${1:?Usage: $0 <seed>}"

dataset="wikipedia"
method="model_20261030_2351"

attack_list=(
    "noattack"
    "topology_densification_uniform"
    "topology_densification_structured"
    "topology_sparsification"
    "topology_rewiring"
    "topology_IDswap"
    "topology_shuffling"
    "topology_shift"
    "topology_persistence"
    "features_shuffling"
    "features_shift"
    "features_IDswap"
)

echo "Dataset: $dataset | Seed: $seed"

for attack in "${attack_list[@]}"; do
    config_file="configs/$method/test/$attack/$dataset.yaml"
    echo "Updating $config_file"

    METHOD="$method" DATASET="$dataset" SEED="$seed" yq -i '
        .global.seed = env(SEED) |
        .model.layer_dims = [64, 64, 16, 16] |
        .model.num_layers = 2 |
        .model.low_rank_dim = 8 |
        .loss.alpha = 0.5 |
        .test_scoring.window_size = 0 |
        .test_finetune.lr = 1e-4 |
        .test_finetune.steps = 1 |
        .paths.model_weights = "models/" + strenv(METHOD) + "/" + strenv(DATASET) + "/model_weights_seed_" + strenv(SEED) + ".pt"
    ' "$config_file"
done
