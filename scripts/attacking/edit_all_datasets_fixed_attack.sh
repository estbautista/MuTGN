#!/bin/bash

attack="features_IDswap"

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
    config_file=configs/attacking/$attack/$dataset.yaml
    yq -i '
        .attack_list[0].swap_fraction = 0.2 |

        .attack_list[1].swap_fraction = 0.4 |

        .attack_list[2].swap_fraction = 0.5 |

        .attack_list[3].swap_fraction = 0.6 |

        .attack_list[4].swap_fraction = 0.8

    ' $config_file
done
