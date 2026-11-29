import yaml
import numpy as np
import pickle
import torch
import argparse
import math
from pyCP_APR import CP_APR


#####################################################
# Helper functions
#####################################################
def get_features_window(features, t0, t1, window_size):
    features_win = features[:, t0:t1, :]

    if features_win.shape[1] < window_size:
        pad_width = ((0,0), (0, window_size - features_win.shape[1]), (0,0))
        features_win = np.pad(features_win, pad_width, mode='constant')

    return torch.tensor(features_win, dtype=torch.float32)
   

def get_edgelist_window(edgelist, t0, t1, pointer_start):
    pointer_end = pointer_start

    while pointer_end < edgelist.shape[0] and edgelist[pointer_end, 2] < t1: 
        pointer_end += 1 
    while pointer_start < edgelist.shape[0] and edgelist[pointer_start, 2] < t0: 
        pointer_start += 1

    edgelist_win = edgelist[pointer_start:pointer_end]
    pointer_start = pointer_end

    return edgelist_win, pointer_start

def decompose_sample(edgelist, N, window_size, rank):
    if len(edgelist) == 0:
        factor1 = torch.zeros((N, rank))
        factor2 = torch.zeros((N, rank))
        factor3 = torch.zeros((window_size, rank))
        weights = torch.zeros(rank)
    else:
        indices = edgelist[:,0:3].astype(int)
        vals = edgelist[:,3]

        # Sentinel to force consisent tensor shape due to sparsity
        indices = np.vstack([indices, np.array([[N-1, N-1, window_size-1]])])
        vals = np.concatenate([vals, np.array([1])])

        # Decomposition
        cp_apr = CP_APR(n_iters=100, verbose=10, method='numpy')
        result = cp_apr.fit(coords=indices, values=vals, rank=rank)

        factor1 = torch.from_numpy(result['Factors']['0']).to(torch.float32)
        factor2 = torch.from_numpy(result['Factors']['1']).to(torch.float32)
        factor3 = torch.from_numpy(result['Factors']['2']).to(torch.float32)
        weights = torch.from_numpy(result['Weights']).to(torch.float32)

    return factor1, factor2, factor3, weights


#####################################################
# Main program
#####################################################
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    data_attacked_path = config['paths']['data_attacked']
    data_splitted_train_path = config['paths']['data_splitted_train']
    data_splitted_test_path = config['paths']['data_splitted_test']
    window_size = config['splitting']['window_size']
    rank = config['splitting']['rank']
    decompose_train_samples = config['splitting']['decompose_train_samples']
    test_ratio = config['global']['test_ratio']

    # Load data
    with open(data_attacked_path, "rb") as f:
        attacked_data = pickle.load(f)

    N = attacked_data['N']
    T = attacked_data['T']
    edgelist = attacked_data['edgelist']
    features = attacked_data['features']
    attack_times = attacked_data['attack_times']

    # Build sequence of samples
    num_windows = (T + window_size - 1)//window_size
    num_windows_train = math.ceil(num_windows*(1 - test_ratio))
    pointer_start = 0

    # Store samples
    train_samples = []
    test_samples = []
    
    for nwin in range(num_windows):
        sample = dict()
        t0 = nwin*window_size
        t1 = min((nwin+1)*window_size, T)

        # Get features of window
        features_win = get_features_window(features, t0, t1, window_size)
    
        # Get edgelist of window
        edgelist_win, pointer_start = get_edgelist_window(edgelist, t0, t1, pointer_start)
    
        # Relabel time axis
        edgelist_win[:, 2] -= t0
        
        # CP-APR Factors
        if nwin >= num_windows_train:
            factor1, factor2, factor3, weights = decompose_sample(edgelist_win, N, window_size, rank)
            sample['factor1'] = factor1
            sample['factor2'] = factor2
            sample['factor3'] = factor3
            sample['factor_weights'] = weights

        elif decompose_train_samples == True:
            factor1, factor2, factor3, weights = decompose_sample(edgelist_win, N, window_size, rank)
            sample['factor1'] = factor1
            sample['factor2'] = factor2
            sample['factor3'] = factor3
            sample['factor_weights'] = weights

        # Label
        for a0, a1 in attack_times:
            if t0 < a1 and a0 < t1:
                label = 1
            else: label = 0
        sample['label'] = label
        
        # Form the adj tensor
        if len(edgelist_win) == 0:
            idx = torch.empty((3, 0), dtype=torch.int64)
            val = torch.empty((0,), dtype=torch.float32)
        else:
            idx = torch.from_numpy(edgelist_win[:, :3].astype(np.int64)).T
            val = torch.from_numpy(edgelist_win[:, 3]).to(torch.float32)
        sample["adj_tensor"] = torch.sparse_coo_tensor(idx, val, (N, N, window_size)).coalesce()

        # features
        sample['features'] = features_win

        # Fill the sample
        # we don't use t1 as we might do padding on the features of last tensor
        sample['N'] = N
        sample['T'] = num_windows*window_size 
        sample['window_size'] = window_size
        sample['sample_index'] = nwin
        sample['interval'] = (t0, t0+window_size)
        
        # store sample
        if nwin < num_windows_train:
            train_samples.append( sample ) 
        else:
            test_samples.append( sample )

    # Save splitted data
    with open(data_splitted_train_path, "wb") as f:
        pickle.dump(train_samples, f)
    with open(data_splitted_test_path, "wb") as f:
        pickle.dump(test_samples, f)


if __name__ == "__main__":
    main()
