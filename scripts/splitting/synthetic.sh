#!/bin/bash

dataset="synthetic"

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

for attack in "${attack_list[@]}"; do

    echo "Perfoming split: $attack"
    config_file="configs/splitting/$attack/$dataset.yaml"

    python src/data/splitting/splitting.py --config $config_file
done
