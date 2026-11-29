#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

method="model_20260817_2315"

dataset_list=(
    "synthetic"
    "wikipedia"
    "reddit"
    "mooc"
    "lastfm"
    "enron"
)

for dataset in "${dataset_list[@]}"; do

    configs_dir="configs/$method/train/noattack/configs_$dataset"

    # Get all YAML configuration files
    config_files=("$configs_dir"/*.yaml)

    # Check whether configurations exist
    ## if ((${#config_files[@]} == 0)); then
    ##     echo "WARNING: No YAML files in $configs_dir" >&2
    ##     continue
    ## fi

    for config in "${config_files[@]}"; do
        config_id="$(basename "$config" .yaml)"
        log_file="/tmp/train_${method}_${dataset}_${config_id}.md"

        # Print progress to terminal and log
        echo "========================================" | tee "$log_file"
        echo "Dataset: $dataset | Config: $config_id" | tee -a "$log_file"
        echo "Started at: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$log_file"

        # Run training
        if python -u "src/$method/train_shuffle.py" \
            --config "$config" >> "$log_file" 2>&1; then

            echo "Finished at: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$log_file"

        else
            status=$?
            echo "FAILED: $config (exit code $status)" | tee -a "$log_file"
            exit "$status"
        fi

    done
done

echo "All training runs completed successfully."
