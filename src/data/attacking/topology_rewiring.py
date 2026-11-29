import yaml
import argparse
import shutil
import os
import numpy as np


#####################################################
# Attack function
#####################################################
def topology_rewiring_attack(
    edgelist,
    attack_list,
    rng,
    min_rewire_edges=10,
    attempt_multiplier=100,
):
    """
    Rewire a temporal graph edgelist during user-defined attack windows.

    edgelist:
        Array with columns:
            source, destination, timestamp, weight
        Assumed sorted by timestamp.

    attack_list:
        Each attack is a dictionary with keys:
            init_time
            end_time
            rewire_fraction

        Intervals should be disjoint.

    Attack behavior:
        Randomly selects edge events inside each attack window.
        For each selected edge, keeps source, timestamp, and weight fixed,
        but replaces the destination with a randomly sampled destination node.
        Existing (source, destination, timestamp) triples are not duplicated.
    """

    attack_list = sorted(attack_list, key=lambda x: x["init_time"])

    # Edge info
    tt = edgelist[:, 2].astype(int)
    destin_set = np.unique(edgelist[:, 1].astype(int))

    out_parts = []
    cur = 0

    for attack in attack_list:
        init_time = int(attack["init_time"])
        end_time = int(attack["end_time"])
        frac = float(attack["rewire_fraction"])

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

        # Number of edges to rewire
        num_rewire = max(min_rewire_edges, int(frac * window_len))
        num_rewire = min(num_rewire, window_len)

        # Existing triples in the window
        existing = set(map(tuple, window[:, :3].astype(int)))

        # Randomly select edge-event indices to rewire
        candidate_idx = rng.choice(
            window_len,
            size=num_rewire,
            replace=False,
        )

        rewired_count = 0
        max_attempts = attempt_multiplier * num_rewire
        attempts = 0

        for idx in candidate_idx:
            old_u = int(window[idx, 0])
            old_v = int(window[idx, 1])
            old_t = int(window[idx, 2])

            old_key = (old_u, old_v, old_t)

            success = False

            while attempts < max_attempts:
                attempts += 1

                new_v = int(rng.choice(destin_set))

                # Avoid unchanged edge
                if new_v == old_v:
                    continue

                new_key = (old_u, new_v, old_t)

                # Avoid collisions
                if new_key in existing:
                    continue

                # Update collision set
                existing.remove(old_key)
                existing.add(new_key)

                # Rewire endpoint
                window[idx, 1] = new_v

                rewired_count += 1
                success = True
                break

            if not success:
                continue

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

    edges = topology_rewiring_attack(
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
