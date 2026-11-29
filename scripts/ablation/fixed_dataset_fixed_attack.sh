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


echo "--- Run ablation ---"
echo "Dataset: $dataset"
echo "Attack: $attack"

for method in "${ablation_list[@]}"; do

    echo "Processing: $method"
    test_config_file="configs/$method/test/$attack/$dataset.yaml"
    analysis_config_file="configs/$method/analysis/$attack/$dataset.yaml"
    
    if [ "$method" = "MuTGN_model_static" ]; then
        python src/$method/test.py --config $test_config_file
        python src/analysis/score_analyzer.py --config $analysis_config_file
    else
        python src/$method/test_online.py --config $test_config_file
        python src/analysis/score_analyzer.py --config $analysis_config_file
    fi

done

echo "--- Done ---"
