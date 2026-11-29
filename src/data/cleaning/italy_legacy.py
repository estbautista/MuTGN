import os
import csv
import bz2
import yaml
import argparse
import shutil
from collections import defaultdict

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

def iter_bz2_edges(filename):
    with bz2.open(filename, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line:
                continue
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split(",")
            # expects at least 4 columns: src,dst,weight,feature
            if len(parts) < 4:
                continue

            yield parts[0], parts[1], parts[2], parts[3]

def parse_timestamp_from_filename(snapshot_name):
    snapshot_split = snapshot_name.replace("_", ".")
    snapshot_label = snapshot_split.split(".")
    return snapshot_label[1] + snapshot_label[2]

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
    edges_out_csv = config["paths"]["edgelist_cleaned"]
    node_features_out_csv = config["paths"]["features_cleaned"]

    reset_dir(os.path.dirname(edges_out_csv))
    reset_dir(os.path.dirname(node_features_out_csv))

    filelist = sorted(os.listdir(input_path))

    # global node and time relabeling across all snapshots
    node_labels = {}
    time_label = {}

    # Writers 
    with open(edges_out_csv, "w", newline="", encoding="utf-8") as f_edges, \
         open(node_features_out_csv, "w", newline="", encoding="utf-8") as f_nodes:

        w_edges = csv.writer(f_edges)
        w_nodes = csv.writer(f_nodes)

        for ts, snapshot in enumerate(filelist):
            print(f"Processing snapshot {ts}: {snapshot}")

            time_label[ts] = parse_timestamp_from_filename(snapshot)

            # Per-snapshot accumulators for node feature mean
            feat_sum = defaultdict(float)
            feat_cnt = defaultdict(int)

            snapshot_path = os.path.join(input_path, snapshot)

            # Stream edges from bz2
            for raw_src, raw_dst, w_str, feat_str in iter_bz2_edges(snapshot_path):
                # global node id mapping
                if raw_src not in node_labels:
                    node_labels[raw_src] = len(node_labels)
                if raw_dst not in node_labels:
                    node_labels[raw_dst] = len(node_labels)

                src = node_labels[raw_src]
                dst = node_labels[raw_dst]

                try:
                    weight = float(w_str)
                except ValueError:
                    continue

                try:
                    feat = float(feat_str)
                except ValueError:
                    continue

                # Saving of timestamped edge: (src, dst, ts, weight)
                w_edges.writerow([src, dst, ts, weight])

                # Incident-edge feature for both endpoints
                feat_sum[src] += feat
                feat_cnt[src] += 1
                feat_sum[dst] += feat
                feat_cnt[dst] += 1

            # Write node features for this snapshot: (ts, node, mean_feature)
            for node_id in sorted(feat_sum.keys()):
                mean_feat = feat_sum[node_id] / feat_cnt[node_id] if feat_cnt[node_id] else 0.0
                w_nodes.writerow([ts, node_id, f"{mean_feat:.6f}"])

            # Ensure OS flushes data regularly (helps memory + crash safety)
            f_edges.flush()
            f_nodes.flush()

if __name__ == "__main__":
    main()

