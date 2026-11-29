import os
import csv
import yaml
import argparse
import shutil
import gzip
import math
from typing import Generator
from collections import defaultdict


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def iter_hegemony_edges(filepath: str) -> Generator[tuple[str, str, float], None, None]:
    """
    Generator that yields valid weighted edges from a gzipped CSV file.
    Yields tuples of (source, target, weight).
    """
    with gzip.open(filepath, "rt", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            weight = float(row[2])
            if weight <= 1e-15:
                continue
            yield (row[0], row[1], weight)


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


def parse_timestamp_from_filename(snapshot_name):
    snapshot_split = snapshot_name.replace("_", ".")
    snapshot_label = snapshot_split.split(".")
    return snapshot_label[4] + snapshot_label[5]


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    return config


def main():
    config = get_config()

    input_path = config["paths"]["dataset_raw"]
    events_out_csv = config["paths"]["edgelist_cleaned"]
    node_features_out_csv = config["paths"]["features_cleaned"]

    # Optional threshold to ignore tiny floating-point changes
    event_epsilon = float(config["cleaning"]["event_epsilon"])

    reset_dir(os.path.dirname(events_out_csv))
    reset_dir(os.path.dirname(node_features_out_csv))

    filelist = sorted(os.listdir(input_path))

    # global node and time relabeling across all snapshots
    node_labels = {}
    time_label = {}

    # Previous snapshot edge weights, keyed by raw node labels
    prev_edges = {}

    with open(events_out_csv, "w", newline="", encoding="utf-8") as f_events, \
         open(node_features_out_csv, "w", newline="", encoding="utf-8") as f_nodes:

        w_events = csv.writer(f_events)
        w_nodes = csv.writer(f_nodes)

        for ts, snapshot in enumerate(filelist):
            print(f"Processing snapshot {ts}: {snapshot}")

            time_label[ts] = parse_timestamp_from_filename(snapshot)
            snapshot_path = os.path.join(input_path, snapshot)

            # Current snapshot edge weights
            current_edges = {}

            # Per-snapshot accumulators for node feature mean(delta)
            feat_sum = defaultdict(float)
            feat_cnt = defaultdict(int)

            # Read current snapshot
            for raw_src, raw_dst, weight in iter_hegemony_edges(snapshot_path):
                key = (raw_src, raw_dst)
                current_edges[key] = weight

                # global node id mapping
                if raw_src not in node_labels:
                    node_labels[raw_src] = len(node_labels)
                if raw_dst not in node_labels:
                    node_labels[raw_dst] = len(node_labels)

            # Skip the first complete snapshot
            if ts == 0: 
                prev_edges = current_edges
                continue

            # 1) Additions / updates
            for (raw_src, raw_dst), new_weight in current_edges.items():
                old_weight = prev_edges.get((raw_src, raw_dst), 0.0)
                delta = new_weight - old_weight

                if abs(delta) <= event_epsilon:
                    continue

                src = node_labels[raw_src]
                dst = node_labels[raw_dst]

                # Save event: (src, dst, ts, delta)
                w_events.writerow([src, dst, ts, f"{delta:.15f}"])

                # Node feature = average incident delta
                feat_sum[src] += delta
                feat_sum[dst] += delta
                feat_cnt[src] += 1
                feat_cnt[dst] += 1

            # 2) Deletions: edges present before, absent now
            for (raw_src, raw_dst), old_weight in prev_edges.items():
                if (raw_src, raw_dst) in current_edges:
                    continue


                delta = -old_weight
                if abs(delta) <= event_epsilon:
                    continue

                src = node_labels[raw_src]
                dst = node_labels[raw_dst]

                # Save deletion event
                w_events.writerow([src, dst, ts, f"{delta:.15f}"])

                # Node feature update from deletion
                feat_sum[src] += delta
                feat_sum[dst] += delta
                feat_cnt[src] += 1
                feat_cnt[dst] += 1

            # Write node features for this snapshot: (ts, node, mean_delta)
            for node_id in sorted(feat_sum.keys()):
                mean_delta = feat_sum[node_id] / feat_cnt[node_id] if feat_cnt[node_id] > 0 else 0.0
                w_nodes.writerow([ts, node_id, f"{mean_delta:.15f}"])

            f_events.flush()
            f_nodes.flush()

            # Move current snapshot to previous
            prev_edges = current_edges


if __name__ == "__main__":
    main()
