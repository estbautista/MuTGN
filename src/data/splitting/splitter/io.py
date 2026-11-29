import argparse
import csv
import os
import shutil

import numpy as np
import pandas as pd
import torch
import yaml


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        return yaml.safe_load(f)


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


def first_pass(edgelist_path, features_path, window_size, window_shift, chunksize=5_000_000):
    """
    First pass over the two sorted CSV files.

    Computes only global metadata:
      - num_nodes
      - feat_dim
      - num_windows
      - observed source node set
      - observed destination node set

    This does not materialize windows.
    """
    max_node = -1
    max_ts = -1
    feat_dim = None

    src_uniques = []
    dst_uniques = []

    # Edgelist rows: source, destination, timestamp, weight
    for chunk in pd.read_csv(
        edgelist_path,
        header=None,
        usecols=[0, 1, 2],
        dtype={0: np.int64, 1: np.int64, 2: np.int64},
        chunksize=chunksize,
    ):
        s = chunk.iloc[:, 0].to_numpy()
        d = chunk.iloc[:, 1].to_numpy()
        t = chunk.iloc[:, 2].to_numpy()

        max_node = max(max_node, int(s.max(initial=-1)), int(d.max(initial=-1)))
        max_ts = max(max_ts, int(t.max(initial=-1)))

        src_uniques.append(np.unique(s))
        dst_uniques.append(np.unique(d))

    src_np = np.unique(np.concatenate(src_uniques)) if src_uniques else np.empty(0, np.int64)
    dst_np = np.unique(np.concatenate(dst_uniques)) if dst_uniques else np.empty(0, np.int64)

    # Feature rows: timestamp, node, f1, ..., fk
    for chunk in pd.read_csv(features_path, header=None, chunksize=chunksize):
        if feat_dim is None:
            feat_dim = chunk.shape[1] - 2

        t = chunk.iloc[:, 0].to_numpy(dtype=np.int64, copy=False)
        n = chunk.iloc[:, 1].to_numpy(dtype=np.int64, copy=False)

        max_node = max(max_node, int(n.max(initial=-1)))
        max_ts = max(max_ts, int(t.max(initial=-1)))

    num_nodes = max_node + 1
    num_windows = (max_ts // window_shift) + 1
    feat_dim = feat_dim or 0

    src_set = torch.from_numpy(src_np.astype(np.int64, copy=False))
    dst_set = torch.from_numpy(dst_np.astype(np.int64, copy=False))

    return num_nodes, feat_dim, num_windows, src_set, dst_set


class TwoWayCsvStream:
    """
    Streaming merge of the edge CSV and feature CSV.

    Assumption:
      both input files are already sorted by timestamp.
    """

    def __init__(self, edgelist_path, features_path):
        self.ef = open(edgelist_path, "r", newline="")
        self.ff = open(features_path, "r", newline="")

        self.er = csv.reader(self.ef)
        self.fr = csv.reader(self.ff)

        self.e = self._next_edge()
        self.f = self._next_feat()

    def close(self):
        self.ef.close()
        self.ff.close()

    def _next_edge(self):
        row = next(self.er, None)

        if row is None:
            return None

        # Return as: timestamp, source, destination, weight
        return int(row[2]), int(row[0]), int(row[1]), float(row[3])

    def _next_feat(self):
        row = next(self.fr, None)

        if row is None:
            return None

        ts = int(row[0])
        node = int(row[1])
        feat = [float(x) for x in row[2:]]

        return ts, node, feat

    def pop(self):
        if self.e is None and self.f is None:
            return None

        take_edge = self.f is None or (self.e is not None and self.e[0] <= self.f[0])

        if take_edge:
            item = ("edge", self.e)
            self.e = self._next_edge()
            return item

        item = ("feat", self.f)
        self.f = self._next_feat()
        return item
