#!/bin/bash

dataset="wikipedia"

ablation_list=(
    #"model_20260820_1750"
    "model_20260820_1214"
    #"model_20260819_0915"
    #"model_20260814_1430"
    #"model_20260820_0836"
    #"model_20260819_1710"
)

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

echo "Dataset $dataset"

for method in "${ablation_list[@]}"; do
    for attack in "${attack_list[@]}"; do
        config_file=configs/$method/test/$attack/$dataset.yaml
        echo $config_file
        yq -i '
            .global.seed = 2026 |
            .model.layer_dims = [64, 64, 16, 16] |
            .model.num_layers = 2 |
            .model.low_rank_dim = 8 |
            .loss.alpha = 0.5 |
            .test_scoring.window_size = 0 |
            .test_finetune.lr = 1e-4 |
            .test_finetune.steps = 1
        ' $config_file
    done
done
