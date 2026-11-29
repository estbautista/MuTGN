import argparse
import csv
import os
import shutil
import random
import yaml
import torch
import numpy as np
from pyCP_APR import CP_APR

def get_config():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    args = p.parse_args()
    with open(args.config, "r") as f:
        return yaml.safe_load(f)

def first_pass(edgelist_path, features_path, window_size):
    max_node = -1
    max_ts = -1
    feat_dim = None
    src_set, dst_set = set(), set()

    with open(edgelist_path, "r", newline="") as f:
        r = csv.reader(f)
        for src, dst, ts, w in r:
            src = int(src); dst = int(dst); ts = int(ts)
            if src not in src_set: src_set.add(src)
            if dst not in dst_set: dst_set.add(dst)
            if src > max_node: max_node = src
            if dst > max_node: max_node = dst
            if ts > max_ts: max_ts = ts

    with open(features_path, "r", newline="") as f:
        r = csv.reader(f)
        for row in r:
            ts = int(row[0]); node = int(row[1])
            if node > max_node: max_node = node
            if ts > max_ts: max_ts = ts
            if feat_dim is None:
                feat_dim = len(row) - 2

    num_nodes = max_node + 1
    num_windows = (max_ts // window_size) + 1
    src_set = torch.tensor(list(src_set))
    dst_set = torch.tensor(list(dst_set))
    return num_nodes, feat_dim, num_windows, src_set, dst_set


def compute_k_train(num_windows, test_ratio):
    test_n = int(round(num_windows * test_ratio))
    return num_windows - test_n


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
    
def split_and_save(edgelist_path, features_path, train_dir, test_dir,
                   window_size, num_nodes, feat_dim, k_train, rank, 
                   num_windows, src_set, dst_set, attack_list):

    def sample_negative_edge_based(pos_set, num_samples):
        i_edge= torch.empty(num_samples, dtype=torch.long) 
        j_edge = torch.empty(num_samples, dtype=torch.long) 
        t_edge = torch.empty(num_samples, dtype=torch.long) 
        values_edge = torch.zeros(num_samples, dtype=torch.float32) 

        agg_graph = list({(u,v) for u,v,t in pos_set})
        neg_set = set()
        filled = 0 
        while filled < num_samples:
            ee = torch.randint(0, len(agg_graph), (1,)).item()
            ii = agg_graph[ee][0]
            jj = agg_graph[ee][1]
            tt = torch.randint(0, window_size, (1,)).item() 

            if (ii, jj, tt) not in pos_set and (ii, jj, tt) not in neg_set: 
                i_edge[filled] = ii
                j_edge[filled] = jj
                t_edge[filled] = tt
                neg_set.add( (ii, jj, tt) )
                filled += 1
        return i_edge, j_edge, t_edge, values_edge

    def sample_negative_degree_based(pos_set, num_samples):
        u_pos = torch.tensor([u for u,v,t in pos_set])
        v_pos = torch.tensor([v for u,v,t in pos_set])
        deg_u = torch.bincount(u_pos, minlength=num_nodes).float()
        deg_v = torch.bincount(v_pos, minlength=num_nodes).float()

        i_degree = torch.empty(num_samples, dtype=torch.long) 
        j_degree = torch.empty(num_samples, dtype=torch.long) 
        t_degree = torch.empty(num_samples, dtype=torch.long) 
        values_degree = torch.zeros(num_samples, dtype=torch.float32) 

        neg_set = set()
        filled = 0 
        while filled < num_samples:
            ii = torch.multinomial(deg_u, num_samples=1, replacement=True).item()
            jj = torch.multinomial(deg_v, num_samples=1, replacement=True).item()
            tt = torch.randint(0, window_size, (1,)).item()

            if (ii, jj, tt) not in pos_set and (ii, jj, tt) not in neg_set: 
                i_degree[filled] = ii
                j_degree[filled] = jj
                t_degree[filled] = tt
                neg_set.add( (ii, jj, tt) )
                filled += 1
        return i_degree, j_degree, t_degree, values_degree

    def sample_negative_bipartite_based(pos_set, num_samples):
        i_unif = torch.empty(num_samples, dtype=torch.long) 
        j_unif = torch.empty(num_samples, dtype=torch.long) 
        t_unif = torch.empty(num_samples, dtype=torch.long) 
        values_unif = torch.zeros(num_samples, dtype=torch.float32) 

        neg_set = set()
        filled = 0 
        while filled < num_samples:
            ii_idx = torch.randint(0, src_set.numel(), (1,))
            ii = src_set[ii_idx].item()
            jj_idx = torch.randint(0, dst_set.numel(), (1,))
            jj = dst_set[jj_idx].item()
            tt = torch.randint(0, window_size, (1,)).item() 
            
            if (ii, jj, tt) not in pos_set and (ii, jj, tt) not in neg_set: 
                i_unif[filled] = ii
                j_unif[filled] = jj
                t_unif[filled] = tt 
                neg_set.add( (ii, jj, tt) )
                filled += 1 
        return i_unif, j_unif, t_unif, values_unif

    def sample_negative_uniform(pos_set, num_samples):
        i_unif = torch.empty(num_samples, dtype=torch.long) 
        j_unif = torch.empty(num_samples, dtype=torch.long) 
        t_unif = torch.empty(num_samples, dtype=torch.long) 
        values_unif = torch.zeros(num_samples, dtype=torch.float32) 

        neg_set = set()
        filled = 0 
        while filled < num_samples:
            ii = torch.randint(0, num_nodes, (1,)).item()
            jj = torch.randint(0, num_nodes, (1,)).item()
            tt = torch.randint(0, window_size, (1,)).item() 
            
            if (ii, jj, tt) not in pos_set and (ii, jj, tt) not in neg_set: 
                i_unif[filled] = ii
                j_unif[filled] = jj
                t_unif[filled] = tt 
                neg_set.add( (ii, jj, tt) )
                filled += 1 
                print('filled : ', filled)
        return i_unif, j_unif, t_unif, values_unif

    def negative_samples(A, num_negatives):
        i_pos, j_pos, t_pos = A.indices()
        pos_set = set(zip(i_pos.tolist(), j_pos.tolist(), t_pos.tolist()))

        if len(pos_set) > 0:
            num_edge_based = min(len(pos_set) // 2, num_negatives // 4)
            num_degree_based = num_negatives // 4
            num_bipartite_based = num_negatives // 4
            num_uniform = num_negatives - num_edge_based - num_degree_based - num_bipartite_based

            i_neg_edge, j_neg_edge, t_neg_edge, val_neg_edge = sample_negative_edge_based(pos_set, num_edge_based)
            i_neg_degree, j_neg_degree, t_neg_degree, val_neg_degree = sample_negative_degree_based(pos_set, num_degree_based)
            i_neg_bipartite, j_neg_bipartite, t_neg_bipartite, val_neg_bipartite = sample_negative_bipartite_based(pos_set, num_bipartite_based)
            i_neg_uniform, j_neg_uniform, t_neg_uniform, val_neg_uniform = sample_negative_uniform(pos_set, num_uniform)

            i_neg = torch.cat([i_neg_edge, i_neg_degree, i_neg_bipartite, i_neg_uniform])
            j_neg = torch.cat([j_neg_edge, j_neg_degree, j_neg_bipartite, j_neg_uniform])
            t_neg = torch.cat([t_neg_edge, t_neg_degree, t_neg_bipartite, t_neg_uniform])
            values_neg = torch.cat([val_neg_edge, val_neg_degree, val_neg_bipartite, val_neg_uniform]) 
        else:
            num_uniform = num_negatives 
            i_neg, j_neg, t_neg, values_neg = sample_negative_uniform(pos_set, num_uniform)

        return i_neg, j_neg, t_neg, values_neg

    def flush(w_id, a_i, a_j, a_t, a_val, x_n, x_t, x_val):
        # Build A
        if a_val:
            A = torch.sparse_coo_tensor(
                torch.tensor([a_i, a_j, a_t], dtype=torch.long),
                torch.tensor(a_val, dtype=torch.float32),
                size=(num_nodes, num_nodes, window_size),
            ).coalesce()
        else:
            A = torch.sparse_coo_tensor(
                torch.empty((3, 0), dtype=torch.long),
                torch.empty((0,), dtype=torch.float32),
                size=(num_nodes, num_nodes, window_size),
            ).coalesce()

        # Build X
        if x_val:
            X = torch.sparse_coo_tensor(
                torch.tensor([x_n, x_t], dtype=torch.long),
                torch.tensor(x_val, dtype=torch.float32),  # [nnz, feat_dim]
                size=(num_nodes, window_size, feat_dim),
            ).coalesce()
        else:
            X = torch.sparse_coo_tensor(
                torch.empty((2, 0), dtype=torch.long),
                torch.empty((0, feat_dim), dtype=torch.float32),
                size=(num_nodes, window_size, feat_dim),
            ).coalesce()

        # CP-APR only for test windows
        if w_id < k_train:
            factor1 = factor2 = factor3 = weights = None
        else:
            if A._nnz() == 0:
                factor1 = torch.zeros(size=(num_nodes, rank), dtype=torch.float32)
                factor2 = torch.zeros(size=(num_nodes, rank), dtype=torch.float32)
                factor3 = torch.zeros(size=(window_size, rank), dtype=torch.float32)
                weights = torch.zeros(rank, dtype=torch.float32)
            else:
                indices = A.indices().numpy().T
                values = A.values().numpy()
                
                indices = np.vstack([indices, np.array([num_nodes - 1, num_nodes - 1, window_size - 1])])
                values = np.concatenate([values, np.array([1.0])])

                cp_apr = CP_APR(n_iters=100, verbose=10, method='numpy')
                result = cp_apr.fit(coords=indices, values=values, rank=rank)

                factor1 = torch.from_numpy(result['Factors']['0']).to(torch.float32)
                factor2 = torch.from_numpy(result['Factors']['1']).to(torch.float32)
                factor3 = torch.from_numpy(result['Factors']['2']).to(torch.float32)
                weights = torch.from_numpy(result['Weights']).to(torch.float32)

        # Label 
        for attack in attack_list:
            a0 = attack[0]
            a1 = attack[1]
            if w_id*window_size < a1 and a0 < (w_id + 1)*window_size:
                label = 1
                break
            else: label = 0

        # Negative samples
        num_negatives = max(10, 4*A._nnz())
        i_neg, j_neg, t_neg, values_neg = negative_samples(A, num_negatives)
        
        out_dir = train_dir if w_id < k_train else test_dir
        torch.save(
            {
                "window_id": w_id,
                "label": label,
                "A": A,
                "X": X,
                "i_neg": i_neg,
                "j_neg": j_neg,
                "t_neg": t_neg,
                "values_neg": values_neg,
                "Factor1": factor1,
                "Factor2": factor2,
                "Factor3": factor3,
                "Weights": weights
            },
            os.path.join(out_dir, f"window_{w_id:06d}.pt")
        )

    def flush_empty_window(w_id):
        flush(w_id, [], [], [], [], [], [], [])

    with open(edgelist_path, "r", newline="") as ef, open(features_path, "r", newline="") as ff:
        er = csv.reader(ef)
        fr = csv.reader(ff)

        def next_edge():
            row = next(er, None)
            if row is None:
                return None
            return (int(row[2]), int(row[0]), int(row[1]), float(row[3]))  # (ts, s, d, w)

        def next_feat():
            row = next(fr, None)
            if row is None:
                return None
            ts = int(row[0]); n = int(row[1])
            feat = [float(x) for x in row[2:]]
            return (ts, n, feat)

        e = next_edge()
        f = next_feat()

        cur_w = None
        a_i, a_j, a_t, a_val = [], [], [], []
        x_n, x_t, x_val = [], [], []

        def start_new_window(new_w):
            nonlocal cur_w, a_i, a_j, a_t, a_val, x_n, x_t, x_val
            cur_w = new_w
            a_i, a_j, a_t, a_val = [], [], [], []
            x_n, x_t, x_val = [], [], []

        while e is not None or f is not None:
            take_edge = (f is None) or (e is not None and e[0] <= f[0])

            if take_edge:
                ts, s, d, w = e
                w_id = ts // window_size
                if cur_w is None:
                    start_new_window(w_id)
                elif w_id != cur_w:
                    # flush current window
                    flush(cur_w, a_i, a_j, a_t, a_val, x_n, x_t, x_val)
                    # flush any missing empty windows between cur_w and w_id
                    for missing in range(cur_w + 1, w_id):
                        flush_empty_window(missing)
                    start_new_window(w_id)

                t_local = ts - cur_w * window_size  # ts in [cur_w*ws, (cur_w+1)*ws)
                a_i.append(s); a_j.append(d); a_t.append(t_local); a_val.append(w)
                e = next_edge()

            else:
                ts, n, feat = f
                w_id = ts // window_size
                if cur_w is None:
                    start_new_window(w_id)
                elif w_id != cur_w:
                    flush(cur_w, a_i, a_j, a_t, a_val, x_n, x_t, x_val)
                    for missing in range(cur_w + 1, w_id):
                        flush_empty_window(missing)
                    start_new_window(w_id)

                t_local = ts - cur_w * window_size
                x_n.append(n); x_t.append(t_local); x_val.append(feat)
                f = next_feat()

        # flush last seen window
        if cur_w is not None:
            flush(cur_w, a_i, a_j, a_t, a_val, x_n, x_t, x_val)
            for missing in range(cur_w + 1, num_windows):
                flush_empty_window(missing)
        else:
            # if both files are empty, still emit all-empty windows
            for w_id in range(num_windows):
                flush_empty_window(w_id)


def main():
    config = get_config()

    edgelist_csv = config["paths"]["edgelist_attacked"]
    features_csv = config["paths"]["features_attacked"]
    train_dir = config["paths"]["split_train_dir"]
    test_dir = config["paths"]["split_test_dir"]
    window_size = int(config["splitting"]["window_size"])
    rank = int(config["splitting"]["rank"])
    test_ratio = float(config["global"]["test_ratio"])
    seed = int(config["global"]["seed"])

    attack_list = [tuple(p) for p in config['attacking']['attack_list']]

    torch.manual_seed(seed)
    reset_dir(train_dir)
    reset_dir(test_dir)

    num_nodes, feat_dim, num_windows, src_set, dst_set = first_pass(edgelist_csv, features_csv, window_size)
    k_train = compute_k_train(num_windows, test_ratio)
    split_and_save(edgelist_csv, 
                   features_csv, 
                   train_dir, 
                   test_dir, 
                   window_size, 
                   num_nodes, 
                   feat_dim, 
                   k_train, 
                   rank,
                   num_windows,
                   src_set,
                   dst_set,
                   attack_list)

if __name__ == "__main__":
    main()
