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
    input_csv           = config['paths']['dataset_raw']
    edges_out_csv       = config['paths']['edgelist_cleaned']
    features_out_csv    = config['paths']['features_cleaned']
    num_features        = int(config['cleaning']['num_features'])

    # Make folders for cleaned data
    reset_dir( os.path.dirname(edges_out_csv) )
    reset_dir( os.path.dirname(features_out_csv) )

    # Data structures
    sum_map = defaultdict(lambda: np.zeros(num_features))
    cnt_map = defaultdict(int)
    edgelist_dic = defaultdict(int)
    node_ix_map = dict()
    edgelist = []

    with open(input_csv, "r", newline="", encoding="utf-8") as f_in:
        reader = csv.reader(f_in, delimiter=",")

        # Header handling
        next(reader)
        for row in reader:

            # Read line elements 
            user_id = 'u_' + row[0].strip()
            item_id = 'i_' + row[1].strip()
            timestamp = int(float(row[2].strip()))
            features = np.array(row[4:4+num_features], dtype=float)

            # Node indices
            if user_id not in node_ix_map: node_ix_map[user_id] = len(node_ix_map)
            if item_id not in node_ix_map: node_ix_map[item_id] = len(node_ix_map)
            
            # Update edgelist
            edgelist_dic[ (node_ix_map[user_id], node_ix_map[item_id], timestamp) ] += 1
 
            # Feature of (u,v,t) contributes to feature vector of (u,t) and (v,t)
            for node_id in (node_ix_map[user_id], node_ix_map[item_id]):
                sum_map[(timestamp, node_id)] += features
                cnt_map[(timestamp, node_id)] += 1


    # From dico to edgelist
    for e, w in edgelist_dic.items(): 
        edgelist.append( (e[0], e[1], e[2], w) )
        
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
            feat_vec = sum_map[(timestamp, node_id)] / cnt_map[(timestamp, node_id)]
            row = [timestamp, node_id] + feat_vec.tolist()
            w_nodes.writerow(row)


if __name__ == "__main__":
    main()
