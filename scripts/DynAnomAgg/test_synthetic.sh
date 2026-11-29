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

echo "--- Testing MuTGN on all attacks ---"
echo "Dataset: $dataset"

for attack in "${attack_list[@]}"; do
    echo "" 
    echo "**Attack: $attack**"
    echo ""

    test_config_file="/configs/$method/test/$attack/$dataset.yaml" 
    analysis_config_file="configs/$method/analysis/$attack/$dataset.yaml"

    podman run --rm \
        -v "$PWD/src/DynAnomAgg/src:/app/src:z" \
        -v "$PWD/configs:/configs:z" \
        -v "$PWD/outputs:/outputs:z" \
        -v "$PWD/data:/data:z" \
        dynanomagg \
        python /app/src/algorithms/DynAnom/exp_DynAnom_graph_level.py --config "$test_config_file" > /tmp/${method}_${dataset}_log.txt

    python src/analysis/score_analyzer.py --config $analysis_config_file 

done

echo "--- Done ---"
