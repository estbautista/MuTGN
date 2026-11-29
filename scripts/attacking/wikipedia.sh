#!/bin/bash

dataset="wikipedia"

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

    echo "Performing attack: $attack"
    config_file="configs/attacking/$attack/$dataset.yaml"

    python src/data/attacking/$attack.py --config $config_file
done

