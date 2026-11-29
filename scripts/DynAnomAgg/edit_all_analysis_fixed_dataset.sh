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
    config_file=configs/$method/analysis/$attack/$dataset.yaml
    echo $config_file
    METHOD="$method" DATASET="$dataset" ATTACK="$attack" yq -i '

        .paths.test_dir = "data/splitted/" + strenv(ATTACK) + "/" + strenv(DATASET) + "/test" |
        .paths.score_file = "outputs/" + strenv(METHOD) + "/" + strenv(ATTACK) + "/" + strenv(DATASET) + "/scores.pkl" |
        .paths.plot_file = "outputs/" + strenv(METHOD) + "/" + strenv(ATTACK) + "/" + strenv(DATASET) + "/score_plot.png" |
        .paths.metrics_file = "outputs/" + strenv(METHOD) + "/" + strenv(ATTACK) + "/" + strenv(DATASET) + "/metrics.txt"

    ' $config_file
done

