import yaml
import argparse
import shutil
import os
import numpy as np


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

    # Save the feature without change
    shutil.copyfile(edgelist_clean_csv, edgelist_attacked_csv)

    # Save the feature without change
    shutil.copyfile(features_clean_csv, features_attacked_csv)

    # Save a gt attack file for interface consistence with splitter
    attack_list = sorted(attack_list, key=lambda x: x["init_time"])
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

