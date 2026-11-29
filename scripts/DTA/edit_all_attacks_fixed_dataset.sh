#!/bin/bash

dataset="synthetic"

method="DTA"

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
        .paths.model_factors = "models/" + strenv(METHOD) + "/" + strenv(DATASET) + "/learned_factors_128.pkl"
    ' $config_file
done

