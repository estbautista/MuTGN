import csv
import os
import yaml
import argparse
import numpy as np
from collections import defaultdict

def reset_dir(path):
    if os.path.exists(path):
        # remove everything inside (files + subdirs)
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
    parser.add_argument("--config", type=str)
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    return config

def main():

    # Read config file
    config = get_config()

    # Recover config variables
    input_csv           = config['paths']['edgelist_raw']
    input_npy           = config['paths']['features_raw']
    edges_out_csv       = config['paths']['edgelist_cleaned']
    features_out_csv    = config['paths']['features_cleaned']
    num_features        = int(config['cleaning']['num_features'])

    # Make folders for cleaned data
    reset_dir( os.path.dirname(edges_out_csv) )
    reset_dir( os.path.dirname(features_out_csv) )

    # Data structures
    sum_map = defaultdict(lambda: np.zeros(num_features))
    cnt_map = defaultdict(int)
    node_ix_map = dict()
    edgelist = []

    # Reading of features file
    # Each row of the csv corresponds to a line of the feature npy array
    features = np.load(input_npy)    

    with open(input_csv, "r", newline="", encoding="utf-8") as f_in:
        reader = csv.reader(f_in, delimiter=",")

        # Header handling
        next(reader)
        for ix_count, row in enumerate(reader):

            # Read line elements 
            source_id = row[1].strip()
            destin_id = row[2].strip()
            timestamp = int(float(row[3].strip()))
            weight = float(1.0)

            # Node indices
            if source_id not in node_ix_map: node_ix_map[source_id] = len(node_ix_map)
            if destin_id not in node_ix_map: node_ix_map[destin_id] = len(node_ix_map)

            # Update edgelist
            edgelist.append( (node_ix_map[source_id], node_ix_map[destin_id], timestamp, weight) )

            # Feature of (u,v,t) contributes to feature vector of (u,t) and (v,t)
            for node_id in (node_ix_map[source_id], node_ix_map[destin_id]):
                sum_map[(timestamp, node_id)] += features[ix_count]
                cnt_map[(timestamp, node_id)] += 1

    # Sort edgelist
    edgelist.sort(key=lambda x: x[2])

    # Write edges
    with open(edges_out_csv, "w", newline="", encoding="utf-8") as f_edges:
        w_edges = csv.writer(f_edges)
        w_edges.writerows(edgelist)

    # Write node features 
    with open(features_out_csv, "w", newline="", encoding="utf-8") as f_nodes:
        w_nodes = csv.writer(f_nodes)

        for (timestamp, node_id) in sorted(sum_map.keys()):
            feat = sum_map[(timestamp, node_id)] / cnt_map[(timestamp, node_id)]
            row = [timestamp, node_id] + feat.tolist() 
            w_nodes.writerow(row)

if __name__ == "__main__":
    main()
