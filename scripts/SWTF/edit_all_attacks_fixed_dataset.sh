#!/bin/bash

dataset="synthetic"

method="SWTF"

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
        .model.num_time_folds = 1 |
        .model.rank_mode_1 = 32 |
        .model.rank_mode_2 = 2 |
        .model.rank_mode_3 = 1
    ' $config_file
done

