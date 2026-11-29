import argparse
import csv
import os
import shutil
import yaml
import torch
import numpy as np
import pandas as pd


def build_sparse_A(num_nodes, window_size, acc):
    if acc.a_i:
        idx = torch.tensor([acc.a_i, acc.a_j, acc.a_t], dtype=torch.long)
        val = torch.tensor(acc.a_val, dtype=torch.float32)
        return torch.sparse_coo_tensor(idx, val, size=(num_nodes, num_nodes, window_size)).coalesce()
    return torch.sparse_coo_tensor(
        torch.empty((3, 0), dtype=torch.long),
        torch.empty((0,), dtype=torch.float32),
        size=(num_nodes, num_nodes, window_size),
    ).coalesce()


def build_sparse_X(num_nodes, window_size, feat_dim, acc):
    if acc.x_n:
        idx = torch.tensor([acc.x_n, acc.x_t], dtype=torch.long)
        val = torch.tensor(acc.x_val, dtype=torch.float32)
        return torch.sparse_coo_tensor(idx, val, size=(num_nodes, window_size, feat_dim)).coalesce()
    return torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((0, feat_dim), dtype=torch.float32),
        size=(num_nodes, window_size, feat_dim),
    ).coalesce()


def window_label(start_ts, window_size, attack_list):
    end_ts = start_ts + window_size
    for a0, a1 in attack_list:
        if start_ts < a1 and a0 < end_ts:
            return 1
    return 0


def save_window(out_dir, w_id, label, A, X, topo_neg, feat_neg):
    i_topo_neg, j_topo_neg, t_topo_neg, values_topo_neg = topo_neg
    n_feat_neg, t_feat_neg, values_feat_neg = feat_neg
    os.makedirs(out_dir, exist_ok=True)
    print('saving window: ', w_id)
    torch.save(
        {
            "window_id": w_id,
            "label": label,
            "A": A,
            "X": X,
            "i_topo_neg": i_topo_neg,
            "j_topo_neg": j_topo_neg,
            "t_topo_neg": t_topo_neg,
            "values_topo_neg": values_topo_neg,
            "n_feat_neg": n_feat_neg,
            "t_feat_neg": t_feat_neg,
            "values_feat_neg": values_feat_neg,
            "Factor1": None,
            "Factor2": None,
            "Factor3": None,
            "Weights": None,
        },
        os.path.join(out_dir, f"window_{w_id:06d}.pt"),
    )
def get_config():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    args = p.parse_args()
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


def compute_k_train(num_windows, test_ratio):
    test_n = int(round(num_windows * test_ratio))
    return num_windows - test_n


def first_pass(edgelist_path, features_path, window_size, window_shift, chunksize=5_000_000):
    max_node = -1
    max_ts = -1
    feat_dim = None

    src_uniques = []
    dst_uniques = []

    # Edge list: columns are (src, dst, ts, w)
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

    # Features: columns (ts, node, f1..fk)
    for chunk in pd.read_csv(features_path, header=None, chunksize=chunksize):
        if feat_dim is None and len(chunk) > 0:
            feat_dim = chunk.shape[1] - 2

        t = chunk.iloc[:, 0].to_numpy(dtype=np.int64, copy=False)
        n = chunk.iloc[:, 1].to_numpy(dtype=np.int64, copy=False)
        max_node = max(max_node, int(n.max(initial=-1)))
        max_ts = max(max_ts, int(t.max(initial=-1)))

    num_nodes = max_node + 1 if max_node >= 0 else 0
    num_windows = (max_ts // window_shift) + 1 if max_ts >= 0 else 0

    src_set = torch.from_numpy(src_np.astype(np.int64, copy=False))
    dst_set = torch.from_numpy(dst_np.astype(np.int64, copy=False))
    return num_nodes, feat_dim or 0, num_windows, src_set, dst_set


class TwoWayCsvStream:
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
        # (ts, s, d, w)
        return (int(row[2]), int(row[0]), int(row[1]), float(row[3]))

    def _next_feat(self):
        row = next(self.fr, None)
        if row is None:
            return None
        ts = int(row[0])
        n = int(row[1])
        feat = [float(x) for x in row[2:]]
        return (ts, n, feat)

    def peek_ts(self):
        te = self.e[0] if self.e is not None else None
        tf = self.f[0] if self.f is not None else None
        if te is None:
            return tf
        if tf is None:
            return te
        return te if te <= tf else tf

    def pop(self):
        if self.e is None and self.f is None:
            return None

        take_edge = (self.f is None) or (self.e is not None and self.e[0] <= self.f[0])
        if take_edge:
            ev = ("edge", self.e)
            self.e = self._next_edge()
            return ev
        ev = ("feat", self.f)
        self.f = self._next_feat()
        return ev


class WindowAccumulator:
    def __init__(self, w_id, start_ts):
        self.w_id = w_id
        self.start_ts = start_ts
        self.a_i = []
        self.a_j = []
        self.a_t = []
        self.a_val = []
        self.x_n = []
        self.x_t = []
        self.x_val = []

    def add_edge(self, ts, s, d, w):
        self.a_i.append(s)
        self.a_j.append(d)
        self.a_t.append(ts - self.start_ts)
        self.a_val.append(w)

    def add_feat(self, ts, n, feat):
        self.x_n.append(n)
        self.x_t.append(ts - self.start_ts)
        self.x_val.append(feat)


class TopKHistoryUV:
    def __init__(self, num_nodes, k=1_000_000, prune_every=20):
        self.num_nodes = int(num_nodes)
        self.k = int(k)
        self.prune_every = int(prune_every)

        self.uv = torch.empty((0, 2), dtype=torch.long)
        self.w_max = torch.empty((0,), dtype=torch.float32)
        self._updates = 0

    @property
    def tensor(self):
        return self.uv

    def update_from_A(self, A):
        i, j, _ = A.indices()
        if i.numel() == 0:
            return

        vals = A.values().to(torch.float32)
        N = self.num_nodes

        key = (i.to(torch.int64) * N + j.to(torch.int64))
        uniq, inv = torch.unique(key, return_inverse=True)

        seg_max = torch.full((uniq.numel(),), -float("inf"), dtype=torch.float32)
        seg_max.scatter_reduce_(0, inv, vals, reduce="amax", include_self=True)

        uv_new = torch.stack([uniq // N, uniq % N], dim=1).to(torch.long)

        self.uv = torch.cat([self.uv, uv_new], dim=0)
        self.w_max = torch.cat([self.w_max, seg_max], dim=0)

        self._updates += 1
        if self._updates % self.prune_every == 0:
            self._coalesce()
            self._prune()

    def _coalesce(self):
        if self.uv.numel() == 0:
            return

        N = self.num_nodes
        keys = self.uv[:, 0].to(torch.int64) * N + self.uv[:, 1].to(torch.int64)

        order = torch.argsort(keys)
        keys_s = keys[order]
        w_s = self.w_max[order]

        # boundaries
        is_new = torch.empty_like(keys_s, dtype=torch.bool)
        is_new[0] = True
        is_new[1:] = keys_s[1:] != keys_s[:-1]

        group_id = torch.cumsum(is_new.to(torch.int64), dim=0) - 1
        U = int(group_id[-1].item() + 1)

        w_uq = torch.full((U,), -float("inf"), dtype=w_s.dtype)
        w_uq.scatter_reduce_(0, group_id, w_s, reduce="amax", include_self=True)

        unique_keys = keys_s[is_new]
        uv_uq = torch.stack([unique_keys // N, unique_keys % N], dim=1).to(torch.long)

        self.uv = uv_uq
        self.w_max = w_uq

    def _prune(self):
        if self.w_max.numel() <= self.k:
            return
        topv, topi = torch.topk(self.w_max, k=self.k, largest=True, sorted=False)
        self.uv = self.uv[topi]
        self.w_max = topv


class NegativeSampler:
    def __init__(self, window_size, num_nodes, feat_dim, src_set, dst_set, hist_uv, topo_cfg=None):
        self.W = int(window_size)
        self.N = int(num_nodes)
        self.D = int(feat_dim)
        self.src_set = src_set
        self.dst_set = dst_set
        self.hist_uv = hist_uv

        topo_cfg = topo_cfg or {}

        r_edge_cur = float(topo_cfg.get("edge_current", 0.0))
        r_edge_hist = float(topo_cfg.get("edge_history", 0.0))
        r_bip = float(topo_cfg.get("bipartite", 0.0))
        r_uni = float(topo_cfg.get("uniform", 0.0))

        total = r_edge_cur + r_edge_hist + r_bip + r_uni
        if total <= 0:
            raise ValueError("topo_neg_sampling must have a positive total weight")

        r_edge_cur /= total
        r_edge_hist /= total
        r_bip /= total
        r_uni /= total
        self.ratios = {
            "edge_current": r_edge_cur,
            "edge_history": r_edge_hist,
            "bipartite": r_bip,
            "uniform": r_uni,
        }

    def _build_uv_time_index(self, i_pos, j_pos, t_pos):
        """
        Build a searchable representation of positive times per (u,v) in the current window.

        Returns:
          uv_keys_uq_sorted: (U,) int64 sorted unique uv_key = u*N + v
          offsets: (U+1,) int64 offsets into t_cat
          t_cat: (nnz,) int64 concatenation of sorted times per uv, grouped by uv
          lens: (U,) int64 number of positive times per uv within the window
        """
        if i_pos.numel() == 0:
            uv_keys_uq_sorted = torch.empty(0, dtype=torch.long)
            offsets = torch.zeros(1, dtype=torch.long)
            t_cat = torch.empty(0, dtype=torch.long)
            lens = torch.empty(0, dtype=torch.long)
            return uv_keys_uq_sorted, offsets, t_cat, lens

        uv_key = (i_pos.to(torch.long) * self.N + j_pos.to(torch.long))
        # Sort by uv_key, then by time, so times are grouped and ordered
        order = torch.argsort(uv_key * self.W + t_pos.to(torch.long))
        uv_s = uv_key[order]
        t_s = t_pos[order].to(torch.long)

        # Find boundaries of each uv group
        is_new = torch.empty_like(uv_s, dtype=torch.bool)
        is_new[0] = True
        is_new[1:] = uv_s[1:] != uv_s[:-1]
        uv_keys_uq_sorted = uv_s[is_new]

        group_id = torch.cumsum(is_new.to(torch.long), dim=0) - 1
        U = int(group_id[-1].item() + 1)

        lens = torch.zeros(U, dtype=torch.long)
        lens.scatter_add_(0, group_id, torch.ones_like(group_id, dtype=torch.long))

        offsets = torch.empty(U + 1, dtype=torch.long)
        offsets[0] = 0
        offsets[1:] = torch.cumsum(lens, dim=0)

        return uv_keys_uq_sorted, offsets, t_s, lens

    def _lookup_uv_group(self, uv_keys_uq_sorted, offsets, lens, uv_key_query):
        """
        For each uv_key in uv_key_query, return:
          found (bool): whether uv_key exists in uv_keys_uq_sorted
          start (int64): offsets[pos] if found else 0
          length (int64): lens[pos] if found else 0
        """
        # Q = number of queries
        if uv_keys_uq_sorted.numel() == 0:
            found = torch.zeros_like(uv_key_query, dtype=torch.bool)
            start = torch.zeros_like(uv_key_query, dtype=torch.long)
            length = torch.zeros_like(uv_key_query, dtype=torch.long)
            return found, start, length

        U = uv_keys_uq_sorted.numel()
        pos = torch.searchsorted(uv_keys_uq_sorted, uv_key_query)

        in_bounds = pos < U
        pos_safe = torch.where(in_bounds, pos, torch.zeros_like(pos))
        found = in_bounds & (uv_keys_uq_sorted[pos_safe] == uv_key_query)

        start = torch.where(found, offsets[pos_safe], torch.zeros_like(pos, dtype=torch.long))
        length = torch.where(found, lens[pos_safe], torch.zeros_like(pos, dtype=torch.long))
        return found, start, length


    def _sample_neg_time_skip_over(self, t_pos_sorted_1d, W, num_samples):
        """
        Given sorted positive times for ONE uv (t_pos_sorted_1d, length L),
        sample num_samples times uniformly from the complement in [0, W-1]
        using the 'skip-over' method.
        """
        L = int(t_pos_sorted_1d.numel())
        if L == 0:
            return torch.randint(0, W, (num_samples,), dtype=torch.long)

        if L >= W:
            # No available negatives
            return torch.empty(0, dtype=torch.long)

        neg_count = W - L
        r = torch.randint(0, neg_count, (num_samples,), dtype=torch.long)

        # Skip-over: for each positive time p, increment r where r >= p - (#positives before p)
        # p' = p - k where k is index in sorted positives; compare against r.
        for k in range(L):
            p = int(t_pos_sorted_1d[k].item())
            threshold = p - k
            r = r + (r >= threshold).to(torch.long)

        return r

    def _sample_uv_weighted(self, uv_pairs, uv_weight, uv_neg_avail, n, alpha=0.7):
        """
        Sample n indices into uv_pairs with probability proportional to:
          (uv_weight^alpha) * max(1, uv_neg_avail)
        Drops items with uv_neg_avail == 0.
        """
        if uv_pairs.numel() == 0 or n <= 0:
            return torch.empty(0, dtype=torch.long)

        avail = uv_neg_avail.to(torch.long)
        keep = avail > 0
        if keep.sum().item() == 0:
            return torch.empty(0, dtype=torch.long)

        uv_pairs_k = uv_pairs[keep]
        w_k = uv_weight[keep].to(torch.float32)
        avail_k = avail[keep].to(torch.float32)

        w_k = torch.clamp(w_k, min=0.0)
        #p = torch.pow(w_k, alpha) * torch.clamp(avail_k, min=1.0)
        p = torch.pow(w_k, alpha)
        p = p / p.sum()

        idx_local = torch.multinomial(p, num_samples=n, replacement=True)
        idx_global = torch.nonzero(keep, as_tuple=False).view(-1)[idx_local]
        return idx_global

    def _edge_negatives_from_uv_pool(
        self,
        uv_pool,
        uv_pool_weight,
        uv_keys_uq_sorted,
        offsets,
        t_cat,
        lens,
        n_needed,
        alpha=0.2,
        max_rounds=1,
    ):
        if n_needed <= 0 or uv_pool.numel() == 0:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
            )

        uv_key_pool = uv_pool[:, 0].to(torch.long) * self.N + uv_pool[:, 1].to(torch.long)
        found, start, length = self._lookup_uv_group(uv_keys_uq_sorted, offsets, lens, uv_key_pool)

        pos_len = torch.where(found, length, torch.zeros_like(length))
        neg_avail = self.W - pos_len  # (E,)

        out_i, out_j, out_t = [], [], []
        remaining = int(n_needed)
        print(f'number of demanded {n_needed}')

        # Store keys we've already accepted (unique negatives so far)
        seen_keys = torch.empty(0, dtype=torch.long)

        for _ in range(max_rounds):
            if remaining <= 0:
                break

            m = max(remaining * 2, 2048)
            uv_idx = self._sample_uv_weighted(uv_pool, uv_pool_weight, neg_avail, m, alpha=alpha)
            if uv_idx.numel() == 0:
                break

            uv_idx_uq, counts = torch.unique(uv_idx, return_counts=True)

            # Build this round's candidate negatives
            round_i, round_j, round_t = [], [], []

            for k in range(uv_idx_uq.numel()):
                idx = int(uv_idx_uq[k].item())
                c = int(counts[k].item())

                if int(neg_avail[idx].item()) <= 0:
                    continue

                u = int(uv_pool[idx, 0].item())
                v = int(uv_pool[idx, 1].item())

                if not bool(found[idx].item()):
                    tt = torch.randint(0, self.W, (c,), dtype=torch.long)
                else:
                    st = int(start[idx].item())
                    ln = int(length[idx].item())
                    t_pos_uv = t_cat[st : st + ln]
                    tt = self._sample_neg_time_skip_over(t_pos_uv, self.W, c)
                    if tt.numel() == 0:
                        continue

                round_i.append(torch.full((tt.numel(),), u, dtype=torch.long))
                round_j.append(torch.full((tt.numel(),), v, dtype=torch.long))
                round_t.append(tt)

            if not round_i:
                continue

            ri = torch.cat(round_i, dim=0)
            rj = torch.cat(round_j, dim=0)
            rt = torch.cat(round_t, dim=0)

            # Encode round keys
            rkeys = ri * (self.N * self.W) + rj * self.W + rt

            # 1) Remove duplicates WITHIN the round (works without return_index)
            perm = torch.argsort(rkeys)
            rkeys_s = rkeys[perm]
            is_first = torch.ones_like(rkeys_s, dtype=torch.bool)
            is_first[1:] = rkeys_s[1:] != rkeys_s[:-1]
            keep_sorted = torch.nonzero(is_first, as_tuple=False).view(-1)
            keep_idx = perm[keep_sorted]

            ri, rj, rt, rkeys = ri[keep_idx], rj[keep_idx], rt[keep_idx], rkeys[keep_idx]

            # 2) Remove keys seen in previous rounds
            if seen_keys.numel() > 0 and rkeys.numel() > 0:
                keep = ~torch.isin(rkeys, seen_keys)
                ri, rj, rt, rkeys = ri[keep], rj[keep], rt[keep], rkeys[keep]

            if rkeys.numel() == 0:
                continue

            # 3) Accept only as many as needed
            take = min(remaining, int(rkeys.numel()))
            ri, rj, rt, rkeys = ri[:take], rj[:take], rt[:take], rkeys[:take]

            out_i.append(ri)
            out_j.append(rj)
            out_t.append(rt)

            # Update seen set and remaining count
            seen_keys = torch.cat([seen_keys, rkeys], dim=0)
            remaining -= take

        if not out_i:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
            )

        i = torch.cat(out_i, dim=0)
        j = torch.cat(out_j, dim=0)
        t = torch.cat(out_t, dim=0)
        return i, j, t
 
    def _decode_topo(self, keys):
        t = keys % self.W
        tmp = keys // self.W
        v = tmp % self.N
        u = tmp // self.N
        return u.to(torch.long), v.to(torch.long), t.to(torch.long)

    def _decode_feat(self, keys):
        t = keys % self.W
        n = keys // self.W
        return n.to(torch.long), t.to(torch.long)

    def _sample_keys(self, sampler_fn, pos_keys, need):
        if need <= 0:
            return torch.empty(0, dtype=torch.long)

        out = []
        oversample = 2
        max_rounds = 1

        for _ in range(max_rounds):
            if need <= 0:
                break

            m = max(int(need * oversample), 2048)
            keys = sampler_fn(m)

            if pos_keys.numel():
                keys = keys[~torch.isin(keys, pos_keys)]

            if keys.numel() == 0:
                oversample = min(oversample * 2, 64)
                continue

            keys = torch.unique(keys)
            take = min(need, keys.numel())
            out.append(keys[:take])
            need -= take

        return torch.cat(out, dim=0) if out else torch.empty(0, dtype=torch.long)

    def _sampler_uniform_topo(self, m):
        ii = torch.randint(0, self.N, (m,))
        jj = torch.randint(0, self.N, (m,))
        tt = torch.randint(0, self.W, (m,))
        return ii * (self.N * self.W) + jj * self.W + tt

    def _sampler_edge_weighted(self, pool_uv, pool_w, m, alpha=0.7, eps=1e-12):
        if pool_uv.numel() == 0:
            return self._sampler_uniform_topo(m)
        w = torch.clamp(pool_w.to(torch.float32), min=0.0) + eps
        p = torch.pow(w, alpha)
        p = p / p.sum()
        idx = torch.multinomial(p, num_samples=m, replacement=True)
        ii = pool_uv[idx, 0]
        jj = pool_uv[idx, 1]
        tt = torch.randint(0, self.W, (m,))
        return ii * (self.N * self.W) + jj * self.W + tt

    def _sampler_edge_based(self, pool_uv, m):
        E = pool_uv.size(0)
        idx = torch.randint(0, E, (m,))
        ii = pool_uv[idx, 0]
        jj = pool_uv[idx, 1]
        tt = torch.randint(0, self.W, (m,))
        return ii * (self.N * self.W) + jj * self.W + tt

    def _sampler_bipartite(self, m):
        # Uniform within each partition (src_set -> dst_set)
        if self.src_set.numel() == 0 or self.dst_set.numel() == 0:
            return self._sampler_uniform_topo(m)
        iu = torch.randint(0, self.src_set.numel(), (m,))
        iv = torch.randint(0, self.dst_set.numel(), (m,))
        ii = self.src_set[iu].to(torch.long)
        jj = self.dst_set[iv].to(torch.long)
        tt = torch.randint(0, self.W, (m,))
        return ii * (self.N * self.W) + jj * self.W + tt

    def topo(self, A, num_negatives):
        i_pos, j_pos, t_pos = A.indices()
        if num_negatives <= 0:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.float32),
            )

        pos_keys = (i_pos * (self.N * self.W) + j_pos * self.W + t_pos).to(torch.long)
        pos_keys = torch.unique(pos_keys)

        # Build per-(u,v) positive time index for the CURRENT window
        uv_keys_uq_sorted, offsets, t_cat, lens = self._build_uv_time_index(i_pos, j_pos, t_pos)


        if i_pos.numel() == 0:
            uv_cur = torch.empty((0, 2), dtype=torch.long)
            uv_cur_w = torch.empty((0,), dtype=torch.float32)
        else:
            vals = A.values().to(torch.float32)
            key_uv = (i_pos * self.N + j_pos).to(torch.long)
            uniq_uv, inv_uv = torch.unique(key_uv, return_inverse=True)

            # importance = sum of weights across timestamps in the window
            uv_cur_w = torch.zeros(uniq_uv.numel(), dtype=torch.float32, device=vals.device)
            uv_cur_w.scatter_add_(0, inv_uv, vals)
            u = (uniq_uv // self.N).to(torch.long)
            v = (uniq_uv % self.N).to(torch.long)
            uv_cur = torch.stack([u, v], dim=1)

        uv_hist = self.hist_uv.tensor if self.hist_uv is not None else torch.empty((0, 2), dtype=torch.long)

        if uv_cur.numel() == 0 and uv_hist.numel() == 0:
            keys = self._sample_keys(self._sampler_uniform_topo, pos_keys, int(num_negatives))
            i, j, t = self._decode_topo(keys)
            v = torch.zeros(i.numel(), dtype=torch.float32)
            return i, j, t, v

        n_total = int(num_negatives)
        n_edge_cur = int(round(n_total * self.ratios["edge_current"]))
        n_edge_hist = int(round(n_total * self.ratios["edge_history"]))
        n_bip = int(round(n_total * self.ratios["bipartite"]))
        n_uni = n_total - (n_edge_cur + n_edge_hist + n_bip)
        if n_uni < 0:
            n_uni = 0

        keys_all = []
        i_all, j_all, t_all = [], [], []

        # Edge-current: sample uv from current window, then sample only negative times for that uv
        if n_edge_cur > 0:
            if uv_cur.numel() > 0:
                i_e, j_e, t_e = self._edge_negatives_from_uv_pool(
                    uv_pool=uv_cur,
                    uv_pool_weight=uv_cur_w,
                    uv_keys_uq_sorted=uv_keys_uq_sorted,
                    offsets=offsets,
                    t_cat=t_cat,
                    lens=lens,
                    n_needed=n_edge_cur,
                    alpha=0,
                )
                if i_e.numel():
                    i_all.append(i_e); j_all.append(j_e); t_all.append(t_e)

        # Edge-history: sample uv from history, but avoid colliding with current positives by sampling negative times for that uv
        if n_edge_hist > 0:
            if uv_hist.numel() > 0:
                # hist weights: align with uv_hist entries
                hist_w = self.hist_uv.w_max if (self.hist_uv is not None and hasattr(self.hist_uv, "w_max")) else torch.ones((uv_hist.size(0),), dtype=torch.float32)
                i_e, j_e, t_e = self._edge_negatives_from_uv_pool(
                    uv_pool=uv_hist,
                    uv_pool_weight=hist_w,
                    uv_keys_uq_sorted=uv_keys_uq_sorted,
                    offsets=offsets,
                    t_cat=t_cat,
                    lens=lens,
                    n_needed=n_edge_hist,
                    alpha=0,
                )
                if i_e.numel():
                    i_all.append(i_e); j_all.append(j_e); t_all.append(t_e)

        # Bipartite + Uniform still use key-based rejection (unchanged)
        if n_bip > 0:
            keys_all.append(self._sample_keys(self._sampler_bipartite, pos_keys, n_bip))
        if n_uni > 0:
            keys_all.append(self._sample_keys(self._sampler_uniform_topo, pos_keys, n_uni))

        # Decode key-based samples and merge with (i,j,t) samples from edge_current/history
        if keys_all:
            keys = torch.cat([k for k in keys_all if k.numel()], dim=0) if any(k.numel() for k in keys_all) else torch.empty(0, dtype=torch.long)
            if keys.numel():
                i_k, j_k, t_k = self._decode_topo(keys)
                i_all.append(i_k); j_all.append(j_k); t_all.append(t_k)

        if not i_all:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.float32),
            )

        i = torch.cat(i_all, dim=0)[:n_total]
        j = torch.cat(j_all, dim=0)[:n_total]
        t = torch.cat(t_all, dim=0)[:n_total]
        v = torch.zeros(i.numel(), dtype=torch.float32)
        return i, j, t, v


    def feat(self, X, num_negatives):
        if num_negatives <= 0:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty((0, self.D), dtype=torch.float32),
            )

        n_pos, t_pos = X.indices()
        pos_keys = (n_pos * self.W + t_pos).to(torch.long)
        pos_keys = torch.unique(pos_keys)

        def sampler(m):
            nn = torch.randint(0, self.N, (m,))
            tt = torch.randint(0, self.W, (m,))
            return nn * self.W + tt

        keys = self._sample_keys(sampler, pos_keys, int(num_negatives))
        n, t = self._decode_feat(keys)
        v = torch.zeros((n.numel(), self.D), dtype=torch.float32)
        return n, t, v


def split_and_save(
    edgelist_path,
    features_path,
    train_dir,
    test_dir,
    window_size,
    window_shift,
    num_nodes,
    feat_dim,
    k_train,
    num_windows,
    src_set,
    dst_set,
    attack_list,
    sample_negatives_feat=True,
    topo_neg_cfg=None,
):
    stream = TwoWayCsvStream(edgelist_path, features_path)
    hist_uv = TopKHistoryUV(num_nodes=num_nodes, k=5*num_nodes, prune_every=1)
    neg = NegativeSampler(window_size, num_nodes, feat_dim, src_set, dst_set, hist_uv, topo_cfg=topo_neg_cfg)

    active = {}  # w_id -> WindowAccumulator
    next_to_write = 0

    def ensure_window(w_id):
        if w_id not in active:
            active[w_id] = WindowAccumulator(w_id=w_id, start_ts=w_id * window_shift)
        return active[w_id]

    def add_to_relevant_windows(ts, kind, payload):
        # windows starts are multiples of window_shift. A point at ts belongs to all
        # starts s where s <= ts < s + window_size.
        k_max = ts // window_shift
        k_min = (ts - window_size + 1 + window_shift - 1) // window_shift  # ceil((ts-window_size+1)/shift)
        if k_min < 0:
            k_min = 0

        for w_id in range(k_min, k_max + 1):
            start_ts = w_id * window_shift
            if ts >= start_ts + window_size:
                continue
            acc = ensure_window(w_id)
            if kind == "edge":
                _, s, d, w = payload
                acc.add_edge(ts, s, d, w)
            else:
                _, n, feat = payload
                acc.add_feat(ts, n, feat)

    def flush_ready(up_to_ts):
        nonlocal next_to_write

        # finalize windows whose end <= up_to_ts, in order, including empty windows
        while next_to_write < num_windows:
            start_ts = next_to_write * window_shift
            end_ts = start_ts + window_size
            if end_ts > up_to_ts:
                break

            acc = active.pop(next_to_write, None) or WindowAccumulator(next_to_write, start_ts)
            A = build_sparse_A(num_nodes, window_size, acc)
            X = build_sparse_X(num_nodes, window_size, feat_dim, acc)

            label = window_label(start_ts, window_size, attack_list)

            topo_neg = neg.topo(A, max(10, 4*A._nnz()))
            if sample_negatives_feat:
                feat_neg = neg.feat(X, max(10, X._nnz()))
            else:
                feat_neg = (
                    torch.empty(0, dtype=torch.long),
                    torch.empty(0, dtype=torch.long),
                    torch.empty((0, feat_dim), dtype=torch.float32),
                )

            hist_uv.update_from_A(A)
            out_dir = train_dir if next_to_write < k_train else test_dir
            save_window(out_dir, next_to_write, label, A, X, topo_neg, feat_neg)
            next_to_write += 1

    try:
        while True:
            item = stream.pop()
            if item is None:
                break
            kind, payload = item
            ts = payload[0]

            # before consuming ts, we can flush windows that end before this ts
            flush_ready(up_to_ts=ts)

            add_to_relevant_windows(ts, kind, payload)

        # flush remaining windows after last timestamp
        flush_ready(up_to_ts=float("inf"))

    finally:
        stream.close()


def main():
    config = get_config()

    edgelist_csv = config["paths"]["edgelist_attacked"]
    features_csv = config["paths"]["features_attacked"]
    train_dir = config["paths"]["split_train_dir"]
    test_dir = config["paths"]["split_test_dir"]

    window_size = int(config["splitting"]["window_size"])
    window_shift = int(config["splitting"].get("window_shift", window_size))
    test_ratio = float(config["global"]["test_ratio"])
    seed = int(config["global"]["seed"])

    attack_list = [tuple(p) for p in config["attacking"]["attack_list"]]

    # if you keep one flag only, interpret it as "sample negatives for node features"
    sample_negatives_feat = bool(config["splitting"].get("sample_negatives_feat", True))

    topo_neg_cfg = config["splitting"].get("topo_neg_sampling", {})

    torch.manual_seed(seed)
    reset_dir(train_dir)
    reset_dir(test_dir)

    num_nodes, feat_dim, num_windows, src_set, dst_set = first_pass(
        edgelist_csv,
        features_csv,
        window_size=window_size,
        window_shift=window_shift,
    )
    k_train = compute_k_train(num_windows, test_ratio)

    split_and_save(
        edgelist_csv,
        features_csv,
        train_dir,
        test_dir,
        window_size=window_size,
        window_shift=window_shift,
        num_nodes=num_nodes,
        feat_dim=feat_dim,
        k_train=k_train,
        num_windows=num_windows,
        src_set=src_set,
        dst_set=dst_set,
        attack_list=attack_list,
        sample_negatives_feat=sample_negatives_feat,
        topo_neg_cfg=topo_neg_cfg,
    )


if __name__ == "__main__":
    main()
