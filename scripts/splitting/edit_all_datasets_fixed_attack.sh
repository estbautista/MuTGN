#!/bin/bash

attack="topology_densification_uniform"

dataset_list=(
    "synthetic"
    "wikipedia"
    "reddit"
    "mooc"
    "lastfm"
    "enron"
)

echo "Attack $attack"

for dataset in "${dataset_list[@]}"; do
    config_file=configs/splitting/$attack/$dataset.yaml
    yq $config_file
done
