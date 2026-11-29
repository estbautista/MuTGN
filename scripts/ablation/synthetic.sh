#!/bin/bash

dataset="synthetic"

ablation_list=(
    "model_20260820_1750"
    "model_20260820_1214"
    "model_20260819_0915"
    "model_20260814_1430"
    "model_20260820_0836"
    "model_20260819_1710"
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

echo "--- Run ablation ---"
echo "Dataset: $dataset"

for method in "${ablation_list[@]}"; do
    echo "- Processing: $method"

    train_config_file="configs/$method/train/noattack/$dataset.yaml"
    python -u src/$method/train_shuffle.py --config $train_config_file > /tmp/train_${method}_${dataset}.txt

    for attack in "${attack_list[@]}"; do
        echo ""
        echo "**Attack: $attack**"
        echo ""

        test_config_file="configs/$method/test/$attack/$dataset.yaml"
        analysis_config_file="configs/$method/analysis/$attack/$dataset.yaml"
        
        python src/$method/test_max.py --config $test_config_file
        python src/analysis/score_analyzer.py --config $analysis_config_file
    done
done

echo "--- Done ---"
