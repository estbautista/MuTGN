#!/bin/bash

dataset="synthetic"

method="MuTGN"

configs_dir="configs/MuTGN/train/noattack/shortlist_$dataset"


for config in "$configs_dir"/*.yaml; do

    echo "Running config: $config"

    config_id="$(basename "$config" .yaml)"
    log_file="/tmp/train_shortlist_${method}_${dataset}_${config_id}".md

    echo "Started at: $(date '+%Y-%m-%d %H:%M:%S')" > "$log_file"
    python -u src/$method/train_shuffle.py --config "$config" >> "$log_file"

done
