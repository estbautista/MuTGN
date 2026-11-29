#!/bin/bash
set -euo pipefail

method="model_20261030_2351"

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

dataset_list=(
    "synthetic"
    "wikipedia"
    "reddit"
    "mooc"
    "lastfm"
    "enron"
)

seed_list=(42 123 456 789 2026)

for dataset in "${dataset_list[@]}"; do
    for seed in "${seed_list[@]}"; do

        message="Test of $method on dataset $dataset for seed $seed with avg fusion" 
        logfile="/tmp/result_${method}_${dataset}_${seed}_avg.md"

        # Print on terminal AND write to logfile
        echo "$message" | tee "$logfile"

        # Update configurations, redirect output to logfile
        ./scripts/$method/set_test_config_$dataset.sh "$seed" >> "$logfile" 2>&1

        for attack in "${attack_list[@]}"; do

            # Print progress on terminal
            echo "  Running attack: $attack"

            # Write Markdown header to logfile
            printf '\n**Attack: %s**\n\n' "$attack" >> "$logfile"

            test_config_file="configs/$method/test/$attack/$dataset.yaml"
            analysis_config_file="configs/$method/analysis/$attack/$dataset.yaml"

            # Redirect stdout and stderr to logfile
            python "src/$method/test_avg.py" --config "$test_config_file" >> "$logfile" 2>&1
            python src/analysis/score_analyzer.py --config "$analysis_config_file" >> "$logfile" 2>&1

        done

        echo "Finished $dataset / $seed"
    done
done

echo "All experiments completed."
