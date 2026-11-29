#!/bin/bash

dataset="lastfm"

ablation_list=(
    "model_20260820_1750"
    "model_20260820_1214"
    "model_20260819_0915"
    "model_20260814_1430"
    "model_20260820_0836"
    "model_20260819_1710"
)

echo "Dataset $dataset"

for method in "${ablation_list[@]}"; do
    config_file=configs/$method/train/noattack/$dataset.yaml
    echo $config_file
    yq -i '
        .global.seed = 42 |
        .model.layer_dims = [16, 16, 16, 1] |
        .model.num_layers = 2 |
        .model.low_rank_dim = 16 |
        .loss.alpha = 0.5 |
        .training.lr = 1e-3 |
        .training.epochs = 200 |
        .training.batch_size = 64 |
        .early_stop.patience = 5 |
        .early_stop.min_delta = 0.001 |
        .scoring_params.lr = 1e-5 |
        .scoring_params.steps = 50
    ' $config_file
done
