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
    config_file=configs/splitting/$attack/$dataset.yaml
    yq -i '
        .splitting.window_size = 86400 |
        .splitting.window_shift = 86400 |
        .splitting.train_test_ratio = 0.7 |

        .negative_samples_train.sample_negative_topology = True |
        .negative_samples_train.topo_neg_pos_ratio = 8 |
        .negative_samples_train.topo_edge_current = 0.33 |
        .negative_samples_train.topo_edge_history = 0.33 |
        .negative_samples_train.topo_bipartite = 0.33 |
        .negative_samples_train.topo_min_neg = 250 |

        .negative_samples_train.sample_negative_features = True |
        .negative_samples_train.feat_neg_pos_ratio = 8 |
        .negative_samples_train.feat_min_neg = 250 |


        .negative_samples_test.sample_negative_topology = True |
        .negative_samples_test.topo_neg_pos_ratio = 8 |
        .negative_samples_test.topo_edge_current = 0.33 |
        .negative_samples_test.topo_edge_history = 0.33 |
        .negative_samples_test.topo_bipartite = 0.33 |
        .negative_samples_test.topo_min_neg = 250 |

        .negative_samples_test.sample_negative_features = True |
        .negative_samples_test.feat_neg_pos_ratio = 8 |
        .negative_samples_test.feat_min_neg = 250

    ' $config_file
done
