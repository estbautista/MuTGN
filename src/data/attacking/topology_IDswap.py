import yaml
import argparse
import shutil
import os
import numpy as np


#####################################################
# Attack function
#####################################################
def id_swap_attack(
    edgelist,
    attack_list,
    rng,
    min_affected_nodes=2,
):
    """
    Swap node IDs inside user-defined attack windows.

    edgelist:
        Array with columns:
            source, destination, timestamp, weight
        Assumed sorted by timestamp.

    attack_list:
        Each attack is a dictionary with keys:
            init_time
            end_time
            swap_fraction
        Intervals should be disjoint.

    Attack behavior:
        Selects a fraction of active nodes inside each attack window.
        Randomly pairs them.
        For each pair (a, b), swaps node ID a with node ID b
        everywhere inside the window, both in source and destination columns.
    """

    attack_list = sorted(attack_list, key=lambda x: x["init_time"])

    # Edge info
    tt = edgelist[:, 2].astype(int)

    out_parts = []
    cur = 0

    for attack in attack_list:
        init_time = int(attack["init_time"])
        end_time = int(attack["end_time"])
        frac = float(attack["swap_fraction"])

        # Find slice [l, r)
        l = int(np.searchsorted(tt, init_time, side="left"))
        r = int(np.searchsorted(tt, end_time, side="left"))

        # Append untouched part before this interval
        if l > cur:
            out_parts.append(edgelist[cur:l])

        window = edgelist[l:r].copy()
        window_len = r - l

        if window_len == 0:
            cur = r
            continue

        # Active nodes inside the attack window
        active_nodes = np.unique(
            np.concatenate([
                window[:, 0].astype(int),
                window[:, 1].astype(int),
            ])
        )

        # Number of affected nodes
        num_active = len(active_nodes)
        num_swap = max(min_affected_nodes, int(frac * num_active))
        num_swap = min(num_swap, num_active)

        # Need an even number of nodes to form pairs
        if num_swap % 2 == 1:
            num_swap -= 1

        if num_swap < 2:
            out_parts.append(window)
            cur = r
            continue

        # Select affected nodes and randomly pair them
        affected_nodes = rng.choice(
            active_nodes,
            size=num_swap,
            replace=False,
        )

        rng.shuffle(affected_nodes)

        # Build swap mapping
        swap_map = {}
        for i in range(0, num_swap, 2):
            a = int(affected_nodes[i])
            b = int(affected_nodes[i + 1])
            swap_map[a] = b
            swap_map[b] = a

        # Apply the ID swap to source and destination columns
        src = window[:, 0].astype(int)
        dst = window[:, 1].astype(int)
        for old_id, new_id in swap_map.items():
            window[src == old_id, 0] = new_id
            window[dst == old_id, 1] = new_id

        out_parts.append(window)

        # Update cur
        cur = r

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
    edges = np.loadtxt(edgelist_clean_csv, delimiter=",", dtype=float)

    edges = id_swap_attack(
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
