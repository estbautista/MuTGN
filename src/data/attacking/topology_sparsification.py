import yaml
import argparse
import shutil
import os
import numpy as np


#####################################################
# Attack function
#####################################################

def topology_sparsification_attack(
    edgelist,
    attack_list,
    rng,
    min_remove_edges=10,
):
    """
    Sparsify a temporal graph edgelist during user-defined attack windows.

    edgelist:
        Array with columns:
            source, destination, timestamp, weight
        Assumed sorted by timestamp.

    attack_list:
        Each attack is a dictionary with keys:
            init_time
            end_time
            sparsif_fraction

        Intervals should be disjoint.

    Attack behavior:
        Uniformly removes edge events inside each attack window.
        Since removed edges are sampled directly from the window,
        the timestamp activity profile and edge-pair profile are
        preserved in expectation.
    """

    attack_list = sorted(attack_list, key=lambda x: x["init_time"])

    # Edge info
    tt = edgelist[:, 2].astype(int)

    out_parts = []
    cur = 0

    for attack in attack_list:
        init_time = int(attack["init_time"])
        end_time = int(attack["end_time"])
        frac = float(attack["sparsif_fraction"])

        # Find slice [l, r)
        l = int(np.searchsorted(tt, init_time, side="left"))
        r = int(np.searchsorted(tt, end_time, side="left"))

        # Append untouched part before this interval
        if l > cur:
            out_parts.append(edgelist[cur:l])

        window = edgelist[l:r]
        window_len = r - l

        if window_len == 0:
            cur = r
            continue

        # Number of edges to remove
        num_remove = max(min_remove_edges, int(frac * window_len))
        num_remove = min(num_remove, window_len)

        # Randomly sample edge-event indices to remove
        remove_idx = rng.choice(
            window_len,
            size=num_remove,
            replace=False,
        )

        keep_mask = np.ones(window_len, dtype=bool)
        keep_mask[remove_idx] = False

        # Append sparsified window
        out_parts.append(window[keep_mask])

        # Update cur
        cur = r

    # Append remaining untouched tail
    if cur < len(edgelist):
        out_parts.append(edgelist[cur:])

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

    # Attack the edgelist
    edges = np.loadtxt(edgelist_clean_csv, delimiter=",")
    
    edges = topology_sparsification_attack(
        edgelist=edges,
        attack_list=attack_list,
        rng=rng,
    )

    # Save the attacked edgelist
    np.savetxt(
        edgelist_attacked_csv,
        edges,
        delimiter=",",
        fmt=["%d", "%d", "%d", "%.17g"],
    )

    # Save the features without change
    shutil.copyfile(features_clean_csv, features_attacked_csv)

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
