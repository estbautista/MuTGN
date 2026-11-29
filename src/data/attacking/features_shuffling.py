import yaml
import argparse
import shutil
import os
import numpy as np


#####################################################
# Attack function
#####################################################
def time_shuffle_attack(
    features,
    attack_list,
    rng,
    min_attacked_nodes=1,
):
    """
    Permute timestamps of selected nodes inside user-defined
    attack windows.

    features:
        Array with columns:
            timestamp, node, feature_1, ..., feature_d
        Assumed sorted by timestamp.

    attack_list:
        Each attack is a dictionary with keys:
            init_time
            end_time
            node_fraction
        Intervals should be disjoint.

    Attack behavior:
        Defines a random permutation of the time axis spanned by the window.
        Selects a fraction of active nodes inside the attack window.
        Applies the timestamp mapping to selected nodes.
        Node identifiers and feature vectors are left unchanged.
    """

    attack_list = sorted(attack_list, key=lambda x: x["init_time"])

    # Feature info
    tt = features[:, 0].astype(int)

    out_parts = []
    cur = 0

    for attack in attack_list:
        init_time = int(attack["init_time"])
        end_time = int(attack["end_time"])
        frac = float(attack["node_fraction"])

        interval_length = end_time - init_time
        if interval_length <= 0:
            continue

        # Find slice [l, r)
        l = int(np.searchsorted(tt, init_time, side="left"))
        r = int(np.searchsorted(tt, end_time, side="left"))

        # Append untouched part before this interval
        if l > cur:
            out_parts.append(features[cur:l])

        window = features[l:r].copy()
        if len(window) == 0:
            cur = r
            continue

        # Active nodes inside the attack window
        nodes = window[:, 1].astype(int)
        unique_nodes = np.unique(nodes)

        num_nodes = len(unique_nodes)
        num_attack = max(min_attacked_nodes, int(frac * num_nodes))
        num_attack = min(num_attack, num_nodes)

        if num_attack < 1:
            out_parts.append(window)
            cur = r
            continue

        # Select attacked nodes
        attacked_nodes = rng.choice(
            unique_nodes,
            size=num_attack,
            replace=False,
        )

        attacked_mask = np.isin(nodes, attacked_nodes)

        # Random permutation of the discrete time axis
        original_times = np.arange(init_time, end_time)
        shuffled_times = rng.permutation(original_times)
        time_map = dict(zip(original_times, shuffled_times))

        # Apply timestamp mapping to attacked nodes
        attacked_times = window[attacked_mask, 0].astype(int)
        mapped_times = [time_map[t] for t in attacked_times]

        window[attacked_mask, 0] = np.array(mapped_times)

        # Restore temporal order
        window = window[np.argsort(window[:, 0], kind="stable")]

        # Store
        out_parts.append(window)

        # Update cur
        cur = r

    # Trailing data
    if cur < len(features):
        out_parts.append(features[cur:])

    return np.vstack(out_parts)

#####################################################
# Utility functions
#####################################################
def reset_dir(path):
    if os.path.exists(path):
        for name in os.listdir(path):
            p = os.path.join(path, name)
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)
    else:
        os.makedirs(path)


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    return config


#####################################################
# Main program
#####################################################
def main():

    # Read config file
    config = get_config()

    # Recover config variables
    seed                    = config["global"]["seed"]
    edgelist_clean_csv      = config["paths"]["edgelist_cleaned"]
    features_clean_csv      = config["paths"]["features_cleaned"]
    edgelist_attacked_csv   = config["paths"]["edgelist_attacked"]
    features_attacked_csv   = config["paths"]["features_attacked"]
    ground_truth_csv        = config["paths"]["ground_truth_intervals"]

    # Recover the list of attacks
    attack_list = config["attack_list"]

    # Make folders for attacked data
    reset_dir(os.path.dirname(edgelist_attacked_csv))
    reset_dir(os.path.dirname(features_attacked_csv))

    # Random seed
    rng = np.random.default_rng(seed)

    # Save the edgelist without change
    shutil.copyfile(edgelist_clean_csv, edgelist_attacked_csv)

    # Attack the features
    features = np.loadtxt(features_clean_csv, delimiter=",", dtype=float)
    features = time_shuffle_attack(
        features=features,
        attack_list=attack_list,
        rng=rng,
    )

    # Save the attacked features
    feature_dim = features.shape[1] - 2
    fmt = ["%d", "%d"] + ["%.17g"] * feature_dim

    np.savetxt(
        features_attacked_csv,
        features,
        delimiter=",",
        fmt=fmt,
    )

    # Save the ground truth attack intervals
    gt = np.array([(attack['init_time'], attack['end_time']) for attack in attack_list])
    fmt = ["%d", "%d"]
    np.savetxt(
        ground_truth_csv,
        gt,
        delimiter=",",
        fmt=fmt,
    )


if __name__ == "__main__":
    main()
