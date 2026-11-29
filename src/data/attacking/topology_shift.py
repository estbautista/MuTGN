import yaml
import argparse
import shutil
import os
import numpy as np


#####################################################
# Attack function
#####################################################
def phase_shift_attack(
    edgelist,
    attack_list,
    rng,
    min_attacked_pairs=1,
):
    """
    Circularly shift timestamps of selected edge pairs inside user-defined
    attack windows.

    edgelist:
        Array with columns:
            source, destination, timestamp, weight
        Assumed sorted by timestamp.

    attack_list:
        Each attack is a dictionary with keys:
            init_time
            end_time
            pair_fraction
            shift
        Intervals should be disjoint.

    Attack behavior:
        Selects a fraction of active edge pairs (u, v). 
        All events (u, v, t) in the window are circularly shifted in time.
        It only changes the temporal phase of selected edge pairs.
    """

    attack_list = sorted(attack_list, key=lambda x: x["init_time"])

    # Edge info
    tt = edgelist[:, 2].astype(int)

    out_parts = []
    cur = 0

    for attack in attack_list:
        init_time = int(attack["init_time"])
        end_time = int(attack["end_time"])
        frac = float(attack["pair_fraction"])
        shift = int(attack["shift"])

        interval_length = end_time - init_time
        if interval_length <= 0:
            continue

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

        # Active edge pairs inside the attack window
        edge_pairs = window[:, :2].astype(int)
        unique_pairs = np.unique(edge_pairs, axis=0)

        # Number of attacked edge pairs
        num_pairs = len(unique_pairs)
        num_attack = max(min_attacked_pairs, int(frac * num_pairs))
        num_attack = min(num_attack, num_pairs)

        if num_attack < 1:
            out_parts.append(window)
            cur = r
            continue

        # Select attacked edge pairs
        attacked_pair_idx = rng.choice(
            num_pairs,
            size=num_attack,
            replace=False,
        )

        attacked_pairs = unique_pairs[attacked_pair_idx]
        attacked_pair_set = set(map(tuple, attacked_pairs))

        # Rows belonging to attacked pairs
        attacked_mask = np.array([
            tuple(pair) in attacked_pair_set
            for pair in edge_pairs
        ])

        # Circularly shift timestamps of attacked rows
        attacked = window[attacked_mask, 2].astype(int)
        window[attacked_mask, 2] = (
                init_time + ((attacked - init_time + shift) % interval_length)
                ) 

        # Restore temporal order
        window = window[np.argsort(window[:, 2], kind="stable")]

        # Store
        out_parts.append(window)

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
    edges = np.loadtxt(edgelist_clean_csv, delimiter=",", dtype=float)
    edges = phase_shift_attack(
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
