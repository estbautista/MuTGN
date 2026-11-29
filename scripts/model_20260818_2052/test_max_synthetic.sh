#!/bin/bash

dataset="synthetic"

method="model_20260818_2052"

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

echo "--- Testing model_20260818_2052 on all attacks ---"
echo "Dataset: $dataset"

for attack in "${attack_list[@]}"; do
    echo "" 
    echo "**Attack: $attack**"
    echo ""

    test_config_file="configs/$method/test/$attack/$dataset.yaml"
    analysis_config_file="configs/$method/analysis/$attack/$dataset.yaml"

    python src/$method/test_max.py --config $test_config_file 
    python src/analysis/score_analyzer.py --config $analysis_config_file 
done

echo "--- Done ---"
