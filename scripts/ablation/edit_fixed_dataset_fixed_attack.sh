#!/bin/bash

dataset="enron"
attack="noattack"

ablation_list=(
    "MuTGN"
    "MuTGN_model_noquery"
    "MuTGN_model_static"
    "MuTGN_scoring_loss"
    "MuTGN_scoring_modzfixed"
    "MuTGN_scoring_zrunning"
)

echo "Dataset $dataset"

for method in "${ablation_list[@]}"; do
    config_file=configs/$method/test/$attack/$dataset.yaml
    echo $config_file
    yq -i '
        .model.layer_dims = [8, 8, 8, 8] |
        .model.num_layers = 1 |
        .model.low_rank_dim = 1 |
        .loss.alpha = 0.5 |
        .test_scoring.window_size = 150 |
        .test_finetune.lr = 3e-4 |
        .test_finetune.steps = 10
    ' $config_file
done
