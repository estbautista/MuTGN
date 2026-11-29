#!/bin/bash

dataset="synthetic"

method="DynAnomAgg"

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
)

echo "Dataset $dataset"

for attack in "${attack_list[@]}"; do
    config_file=configs/$method/test/$attack/$dataset.yaml
    echo $config_file
    METHOD="$method" DATASET="$dataset" yq -i '
        .model.alpha = 0.85 

        .splitting.train_test_ratio = 0.7 |
        .splitting.window_size = 600 |
        .splitting.window_shift = 600
    ' $config_file
done

