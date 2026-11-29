#!/bin/bash

dataset="enron"

attack_list=(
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

echo "Dataset $dataset"

for attack in "${attack_list[@]}"; do

    config_file=configs/attacking/$attack/$dataset.yaml
    yq -i '
        .attack_list[0].init_time = 88732800 |
        .attack_list[0].end_time = 88819200 |

        .attack_list[1].init_time = 90288000 |
        .attack_list[1].end_time = 90374400 |

        .attack_list[2].init_time = 101692800 |
        .attack_list[2].end_time = 101779200 |

        .attack_list[3].init_time = 107913600 |
        .attack_list[3].end_time = 108000000 | 

        .attack_list[4].init_time = 108345600 |
        .attack_list[4].end_time = 108432000 

    ' $config_file

done
