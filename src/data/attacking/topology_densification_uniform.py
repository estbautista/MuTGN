import yaml
import argparse
import shutil
import os
import numpy as np


#####################################################
# Helper functions
#####################################################

def build_seen_node_pools(edgelist, r):
    """
    Build source and destination pools from all edges seen up to the
    current attack window, including the current attack window.

    Sources are sampled from the set of source nodes observed in
    edgelist[:r]. Destinations are sampled from the set of destination
    nodes observed in edgelist[:r].
    """

    seen_src = edgelist[:r, 0].astype(int)
    seen_dst = edgelist[:r, 1].astype(int)

    src_pool = np.unique(seen_src)
    dst_pool = np.unique(seen_dst)

    return src_pool, dst_pool


def sample_from_seen_node_pools(
    init_time,
    end_time,
    src_pool,
    dst_pool,
    rng,
    batch,
):
    """
    Sample new candidate edges by independently drawing u from the seen
    source-node pool and v from the seen destination-node pool, while
    sampling timestamps uniformly inside the attack interval.
    """

    sampled_t = rng.integers(init_time, end_time, size=batch, dtype=np.int64)

    sampled_u_idx = rng.choice(
        len(src_pool),
        size=batch,
        replace=True,
    )

    sampled_v_idx = rng.choice(
        len(dst_pool),
        size=batch,
        replace=True,
    )

    sampled_u = src_pool[sampled_u_idx]
    sampled_v = dst_pool[sampled_v_idx]

    return sampled_u, sampled_v, sampled_t


def topology_densification_attack(
    edgelist,
    attack_list,
    rng,
    attempt_multiplier=100,
):
    """
    Densify a temporal graph edgelist during user-defined attack windows.

    edgelist:
        Array with columns:
            source, destination, timestamp, weight
        Assumed sorted by timestamp.

    attack_list:
        Each attack is a dictionary with keys:
            init_time:
            end_time:
            densif_fraction:
        Intervals should be disjoint.

    Attack behavior:
        Timestamps are sampled uniformly inside each attack interval.
        Source nodes are sampled uniformly from the set of source nodes
        seen up to the current attack window, including the current window.
        Destination nodes are sampled uniformly from the set of destination
        nodes seen up to the current attack window, including the current window.
        Existing (u, v, t) are not duplicated.
    """

    attack_list = sorted(attack_list, key=lambda x: x['init_time'])

    # Edge info
    src = edgelist[:, 0].astype(int)
    dst = edgelist[:, 1].astype(int)
    tt = edgelist[:, 2].astype(int)

    out_parts = []
    cur = 0

    for attack in attack_list:
        init_time       = int(attack['init_time'])
        end_time        = int(attack['end_time'])
        frac            = float(attack['densif_fraction'])
        min_new_edges   = int(attack['min_new_edges'])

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

        # Avg edge weight
        avg_weight = np.mean(window[:,3])

        # Lower bound for the number of added edges
        num_new = max(min_new_edges, int(frac * window_len))

        # Build collision set for this window
        existing = set(map(tuple, window[:, :3].astype(int)))

        # Build seen source and destination pools up to this window
        src_pool, dst_pool = build_seen_node_pools(edgelist, r)

        # Avoid requesting more unique (u, v, t) triplets than can exist
        possible_new = len(src_pool) * len(dst_pool) * max(0, end_time - init_time) - len(existing)
        if possible_new <= 0:
            out_parts.append(window)
            cur = r
            continue
        num_new = min(num_new, possible_new)

        # Data structures
        new_edges = []
        new_set = set()

        # Counters
        max_attempts = attempt_multiplier * num_new
        attempts = 0

        # Sample new edges uniformly from the seen node pools and time interval
        while len(new_edges) < num_new and attempts < max_attempts:

            # Sample a batch of triplets
            batch = max(256, (num_new - len(new_edges)) * 4)
            u, v, t = sample_from_seen_node_pools(
                init_time,
                end_time,
                src_pool,
                dst_pool,
                rng,
                batch,
            )

            # Check for collisions
            for ui, vi, ti in zip(u, v, t):
                attempts += 1
                key = (int(ui), int(vi), int(ti))

                if key in existing or key in new_set: continue
                new_set.add(key)
                new_edges.append((key[0], key[1], key[2], avg_weight))

                if len(new_edges) >= num_new or attempts >= max_attempts: break

        # If collisions prevented completion, keep sampling from the same seen node pools
        remaining = num_new - len(new_edges)
        while remaining > 0 and attempts < max_attempts:
            batch = max(256, remaining * 4)
            u, v, t = sample_from_seen_node_pools(
                init_time,
                end_time,
                src_pool,
                dst_pool,
                rng,
                batch,
            )

            # Check for collisions
            for ui, vi, ti in zip(u, v, t):
                attempts += 1
                key = (int(ui), int(vi), int(ti))

                if key in existing or key in new_set: continue
                new_set.add(key)
                new_edges.append((key[0], key[1], key[2], avg_weight))

                remaining = num_new - len(new_edges)
                if remaining <= 0 or attempts >= max_attempts: break

        # Merge original window + injected edges, preserving time order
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


    # Recover the list of attacks:
    attack_list = config['attack_list']

    # Make folders for attacked data
    reset_dir(os.path.dirname(edgelist_attacked_csv))
    reset_dir(os.path.dirname(features_attacked_csv))

    # Random seed
    rng = np.random.default_rng(seed)

    # Attack the edgelist
    edges = np.loadtxt(edgelist_clean_csv, delimiter=",")

    """
    ####### DEBUG
    clean_t = dict()
    attacked_t = dict()
    import matplotlib.pyplot as plt

    for i in range(edges.shape[0]):
        ix = int( edges[i, 2] / 86400 )
        if ix not in clean_t: clean_t[ix] =0
        clean_t[ix] += 1
    ####### DEBUG
    """

    edges = topology_densification_attack(
        edgelist = edges,
        attack_list = attack_list,
        rng = rng,
    )

    """
    ####### DEBUG
    for i in range(edges.shape[0]):
        ix = int( edges[i, 2] / 86400 )
        if ix not in attacked_t: attacked_t[ix] =0
        attacked_t[ix] += 1

    plt.figure()
    plt.plot( attacked_t.keys(), attacked_t.values() )
    plt.plot( clean_t.keys(), clean_t.values() )
    plt.show()
    ####### DEBUG
    """

    # Save the attacked edgelist
    np.savetxt(
        edgelist_attacked_csv,
        edges,
        delimiter = ",",
        fmt = ["%d", "%d", "%d", "%.17g"],
    )

    # Save the feature without change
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
