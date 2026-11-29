import csv
import torch
from splitter.io import get_config, reset_dir, first_pass
from splitter.pipeline import split_and_save

#####################################################
# Main program
#####################################################
def compute_k_train(num_windows, train_ratio):
    return int(round(num_windows * train_ratio))


def main():
    config = get_config()

    edgelist_csv = config["paths"]["edgelist_attacked"]
    features_csv = config["paths"]["features_attacked"]
    ground_truth_csv = config["paths"]["ground_truth_intervals"]

    train_dir = config["paths"]["split_train_dir"]
    test_dir = config["paths"]["split_test_dir"]

    window_size = int(config["splitting"]["window_size"])
    window_shift = int(config["splitting"]["window_shift"])
    train_ratio = float(config["splitting"]["train_test_ratio"])

    neg_cfg_train = config["negative_samples_train"]
    neg_cfg_test = config["negative_samples_test"]

    seed = int(config["global"]["seed"])
    torch.manual_seed(seed)
    torch.sparse.check_sparse_tensor_invariants.enable()

    ground_truth_intervals = []
    with open(ground_truth_csv, "r") as f:
        for row in csv.reader(f):
            ground_truth_intervals.append((int(row[0]), int(row[1])))

    reset_dir(train_dir)
    reset_dir(test_dir)

    num_nodes, feat_dim, num_windows, src_set, dst_set = first_pass(
        edgelist_csv,
        features_csv,
        window_size,
        window_shift,
    )

    k_train = compute_k_train(num_windows, train_ratio)

    split_and_save(
        edgelist_path=edgelist_csv,
        features_path=features_csv,
        train_dir=train_dir,
        test_dir=test_dir,
        window_size=window_size,
        window_shift=window_shift,
        num_nodes=num_nodes,
        feat_dim=feat_dim,
        num_windows=num_windows,
        k_train=k_train,
        src_set=src_set,
        dst_set=dst_set,
        ground_truth_intervals=ground_truth_intervals,
        neg_cfg_train=neg_cfg_train,
        neg_cfg_test=neg_cfg_test,
    )


if __name__ == "__main__":
    main()
