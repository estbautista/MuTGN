import yaml
import argparse
import shutil
import os
import numpy as np


#####################################################
# Attack function
#####################################################
def persistence_attack(
    edgelist,
    attack_list,
    rng,
    min_attacked_edges=10,
):
    """
    Extend edge persistence inside user-defined attack windows.

    edgelist:
        Array with columns:
            source, destination, timestamp, weight
        Assumed sorted by timestamp.

    attack_list:
        Each attack is a dictionary with keys:
            init_time
            end_time
            persistence_fraction
            persistence_duration
        Intervals should be disjoint.

    Attack behavior:
        Randomly selects a fraction of edge events inside each attack window.
        For each selected edge (u, v, t), attempts to make it persist for
        persistence_duration timestamps by adding:
            (u, v, t+1), ..., (u, v, t+persistence_duration)

        Existing edges are not duplicated.
        Existing future occurrences count as part of the persistence duration.
    """

    attack_list = sorted(attack_list, key=lambda x: x["init_time"])

    # Edge info
    tt = edgelist[:, 2].astype(int)

    out_parts = []
    cur = 0

    # Global collision set
    existing = set(map(tuple, edgelist[:, :3].astype(int)))

    for attack in attack_list:
        init_time = int(attack["init_time"])
        end_time = int(attack["end_time"])
        frac = float(attack["persistence_fraction"])
        duration = int(attack["persistence_duration"])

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

        # Number of seed edge events to extend
        num_attack = max(min_attacked_edges, int(frac * window_len))
        num_attack = min(num_attack, window_len)

        # Randomly select seed edges
        attack_idx = rng.choice(
            window_len,
            size=num_attack,
            replace=False,
        )

        new_edges = []

        for idx in attack_idx:
            u = int(window[idx, 0])
            v = int(window[idx, 1])
            t = int(window[idx, 2])
            w = float(window[idx, 3])

            for dt in range(1, duration + 1):
                new_t = t + dt

                # Keep persistence additions inside the attack window
                if new_t >= end_time: break

                # If it already exists, it counts as persistence
                key = (u, v, new_t)
                if key in existing: continue
                existing.add(key)
                new_edges.append((u, v, new_t, w))

        # Merge original window + injected persistence edges
        if len(new_edges) > 0:
            new_edges = np.asarray(new_edges, dtype=float)
            merged = np.vstack([window, new_edges])
            merged = merged[np.argsort(merged[:, 2], kind="stable")]
            out_parts.append(merged)
        else:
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
    edges = persistence_attack(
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
