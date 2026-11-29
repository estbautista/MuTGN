import torch


class TopKHistoryUV:
    """
    Online memory of past (source, destination) pairs.

    Keeps only the top-k pairs according to their maximum observed weight.
    """

    def __init__(self, num_nodes, k, prune_every=1):
        # Initialize empty history.
        self.num_nodes = int(num_nodes)
        self.k = int(k)
        self.prune_every = int(prune_every)

        self.uv = torch.empty((0, 2), dtype=torch.long)
        self.w_max = torch.empty((0,), dtype=torch.float32)
        self._updates = 0

    @property
    def tensor(self):
        # Return stored (source, destination) pairs.
        return self.uv

    def update_from_A(self, A):
        # Add all observed (source, destination) pairs from one finalized window.
        i, j, _ = A.indices()

        if i.numel() == 0:
            return

        vals = A.values().to(torch.float32)
        key = i.to(torch.long) * self.num_nodes + j.to(torch.long)

        uniq, inv = torch.unique(key, return_inverse=True)

        seg_max = torch.full(
            (uniq.numel(),),
            -float("inf"),
            dtype=torch.float32,
        )
        seg_max.scatter_reduce_(0, inv, vals, reduce="amax", include_self=True)

        uv_new = torch.stack(
            [uniq // self.num_nodes, uniq % self.num_nodes],
            dim=1,
        ).to(torch.long)

        self.uv = torch.cat([self.uv, uv_new], dim=0)
        self.w_max = torch.cat([self.w_max, seg_max], dim=0)

        self._updates += 1

        if self._updates % self.prune_every == 0:
            self._coalesce()
            self._prune()

    def _coalesce(self):
        # Merge duplicate (source, destination) pairs, keeping max weight.
        if self.uv.numel() == 0:
            return

        keys = self.uv[:, 0] * self.num_nodes + self.uv[:, 1]
        order = torch.argsort(keys)

        keys_s = keys[order]
        w_s = self.w_max[order]

        is_new = torch.empty_like(keys_s, dtype=torch.bool)
        is_new[0] = True
        is_new[1:] = keys_s[1:] != keys_s[:-1]

        group_id = torch.cumsum(is_new.to(torch.long), dim=0) - 1
        num_groups = int(group_id[-1].item() + 1)

        w_uq = torch.full(
            (num_groups,),
            -float("inf"),
            dtype=torch.float32,
        )
        w_uq.scatter_reduce_(0, group_id, w_s, reduce="amax", include_self=True)

        unique_keys = keys_s[is_new]

        self.uv = torch.stack(
            [unique_keys // self.num_nodes, unique_keys % self.num_nodes],
            dim=1,
        ).to(torch.long)

        self.w_max = w_uq

    def _prune(self):
        # Keep only the top-k historical pairs by stored weight.
        if self.w_max.numel() <= self.k:
            return

        topv, topi = torch.topk(
            self.w_max,
            k=self.k,
            largest=True,
            sorted=False,
        )

        self.uv = self.uv[topi]
        self.w_max = topv


class TopKHistoryTimes:
    def __init__(self, window_size, k):
        self.W = int(window_size)
        self.k = int(k)
        self.time_score = torch.zeros(self.W, dtype=torch.float32)
        self.top_t = torch.empty(0, dtype=torch.long)
        self.top_w = torch.empty(0, dtype=torch.float32)

    @property
    def weights(self):
        return self.top_t, self.top_w

    def update_from_A(self, A):
        _, _, t = A.indices()
        if t.numel() == 0:
            return

        vals = A.values().to(torch.float32)
        self.time_score.scatter_add_(0, t.to(torch.long), vals)
        self._refresh_topk()

    def _refresh_topk(self):
        nonzero = self.time_score > 0
        nnz = int(nonzero.sum().item())
        if nnz == 0:
            self.top_t = torch.empty(0, dtype=torch.long)
            self.top_w = torch.empty(0, dtype=torch.float32)
            return

        k = min(self.k, nnz)
        top_w, top_t = torch.topk(self.time_score, k=k, largest=True, sorted=False)
        self.top_t = top_t
        self.top_w = top_w


class NegativeSampler:
    """
    Samples topology and feature negatives for one temporal window.

    Topology negatives can be drawn from four sources:
      - current observed edges,
      - historical observed edges,
      - bipartite source/destination support,
      - fully uniform node pairs.

    Feature negatives are sampled uniformly over (node, time).
    """

    def __init__(self, window_size, num_nodes, feat_dim, src_set, dst_set, hist_uv, hist_times, neg_cfg):
        # Store dimensions, node supports, history, and negative-sampling config.
        self.W = int(window_size)
        self.N = int(num_nodes)
        self.D = int(feat_dim)

        self.src_set = src_set
        self.dst_set = dst_set
        self.hist_uv = hist_uv
        self.hist_times = hist_times
        self.neg_cfg = neg_cfg

        self.topo_weights = {
            "edge_current": float(neg_cfg.get("topo_edge_current", 0.0)),
            "edge_history": float(neg_cfg.get("topo_edge_history", 0.0)),
            "bipartite": float(neg_cfg.get("topo_bipartite", 0.0)),
            "uniform": float(neg_cfg.get("topo_uniform", 0.0)),
        }

        self.topo_total_weight = sum(self.topo_weights.values())

    def topo_num_neg(self, A):
        # Compute number of topology negatives requested for this window.
        neg_pos_ratio = float(self.neg_cfg["topo_neg_pos_ratio"])
        return int(round(neg_pos_ratio * A._nnz()))

    def feat_num_neg(self, X):
        # Compute number of feature negatives requested for this window.
        neg_pos_ratio = float(self.neg_cfg["feat_neg_pos_ratio"])
        return int(round(neg_pos_ratio * X._nnz()))

    def _topo_count(self, name, total):
        # Allocate part of the topology negative budget to one strategy.
        if self.topo_total_weight <= 0:
            return 0

        return int(round(total * self.topo_weights[name] / self.topo_total_weight))

    def _empty_topo_triplet(self):
        # Return empty topology index tensors.
        return (
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
        )

    def _decode_topo(self, keys):
        # Decode flattened topology keys into source, destination, time.
        t = keys % self.W
        tmp = keys // self.W
        j = tmp % self.N
        i = tmp // self.N

        return i.to(torch.long), j.to(torch.long), t.to(torch.long)

    def _decode_feat(self, keys):
        # Decode flattened feature keys into node, time.
        t = keys % self.W
        n = keys // self.W

        return n.to(torch.long), t.to(torch.long)

    def _sample_keys(self, sampler_fn, pos_keys, num_negatives):
        # Draw candidate keys and reject positives.
        if num_negatives <= 0:
            return torch.empty(0, dtype=torch.long)

        out = []
        remaining = int(num_negatives)

        for _ in range(5):
            if remaining <= 0:
                break

            m = max(4*remaining, 2048)
            keys = sampler_fn(m)

            if pos_keys.numel() > 0:
                keys = keys[~torch.isin(keys, pos_keys)]

            keys = torch.unique(keys)
            keys = keys[torch.randperm(len(keys))]

            take = min(remaining, keys.numel())

            if take > 0:
                out.append(keys[:take])
                remaining -= take

        if not out:
            return torch.empty(0, dtype=torch.long)

        return torch.cat(out, dim=0)

    def _sampler_uniform_topo(self, m):
        # Sample topology keys uniformly from all node pairs and times.
        i = torch.randint(0, self.N, (m,))
        j = torch.randint(0, self.N, (m,))
        t = torch.randint(0, self.W, (m,))

        return i * (self.N * self.W) + j * self.W + t

    def _sampler_bipartite(self, m):
        # Sample topology keys uniformly from observed source/destination supports.
        if self.src_set.numel() == 0 or self.dst_set.numel() == 0:
            return self._sampler_uniform_topo(m)

        src_idx = torch.randint(0, self.src_set.numel(), (m,))
        dst_idx = torch.randint(0, self.dst_set.numel(), (m,))

        i = self.src_set[src_idx].to(torch.long)
        j = self.dst_set[dst_idx].to(torch.long)
        t = torch.randint(0, self.W, (m,))

        return i * (self.N * self.W) + j * self.W + t

    def _build_uv_time_index(self, i_pos, j_pos, t_pos):
        # Build grouped positive times for each observed (source, destination) pair.
        if i_pos.numel() == 0:
            return (
                torch.empty(0, dtype=torch.long),
                torch.zeros(1, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
            )

        uv_key = i_pos.to(torch.long) * self.N + j_pos.to(torch.long)

        order = torch.argsort(uv_key * self.W + t_pos.to(torch.long))
        uv_s = uv_key[order]
        t_s = t_pos[order].to(torch.long)

        is_new = torch.empty_like(uv_s, dtype=torch.bool)
        is_new[0] = True
        is_new[1:] = uv_s[1:] != uv_s[:-1]

        uv_keys = uv_s[is_new]

        group_id = torch.cumsum(is_new.to(torch.long), dim=0) - 1
        num_groups = int(group_id[-1].item() + 1)

        lens = torch.zeros(num_groups, dtype=torch.long)
        lens.scatter_add_(0, group_id, torch.ones_like(group_id))

        offsets = torch.empty(num_groups + 1, dtype=torch.long)
        offsets[0] = 0
        offsets[1:] = torch.cumsum(lens, dim=0)

        return uv_keys, offsets, t_s, lens

    def _lookup_uv_group(self, uv_keys, offsets, lens, query):
        # Locate each queried (source, destination) pair in the grouped time index.
        if uv_keys.numel() == 0:
            return (
                torch.zeros_like(query, dtype=torch.bool),
                torch.zeros_like(query, dtype=torch.long),
                torch.zeros_like(query, dtype=torch.long),
            )

        pos = torch.searchsorted(uv_keys, query)
        in_bounds = pos < uv_keys.numel()
        pos_safe = torch.where(in_bounds, pos, torch.zeros_like(pos))

        found = in_bounds & (uv_keys[pos_safe] == query)
        start = torch.where(found, offsets[pos_safe], torch.zeros_like(pos))
        length = torch.where(found, lens[pos_safe], torch.zeros_like(pos))

        return found, start, length

    def _sample_neg_time_skip_over(self, t_pos, num_samples):
        L = int(t_pos.numel())

        if L >= self.W:
            return torch.empty(0, dtype=torch.long)

        allowed = torch.ones(self.W, dtype=torch.bool)
        if L > 0:
            allowed[t_pos.to(torch.long)] = False

        candidates = torch.nonzero(allowed, as_tuple=False).flatten()
        take = min(num_samples, candidates.numel())

        perm = torch.randperm(candidates.numel())[:take]
        return candidates[perm]

    def _sample_neg_time_weighted(self, t_pos, num_samples, time_weight=None):
        if num_samples <= 0:
            return torch.empty(0, dtype=torch.long)

        if time_weight is None:
            return self._sample_neg_time_skip_over(t_pos, num_samples)

        hist_t, hist_w = time_weight

        if hist_t.numel() == 0:
            return self._sample_neg_time_skip_over(t_pos, num_samples)

        if t_pos.numel() > 0:
            keep = ~torch.isin(hist_t, t_pos.to(torch.long))
            hist_t = hist_t[keep]
            hist_w = hist_w[keep]

        if hist_t.numel() == 0:
            return self._sample_neg_time_skip_over(t_pos, num_samples)

        hist_w = torch.clamp(hist_w.to(torch.float32), min=0.0)

        if hist_w.sum().item() <= 0:
            return self._sample_neg_time_skip_over(t_pos, num_samples)

        take = min(num_samples, hist_t.numel())
        idx = torch.multinomial(hist_w, num_samples=take, replacement=False)

        return hist_t[idx]

    def _sample_from_uv_pool(
        self,
        uv_pool,
        uv_weight,
        uv_keys,
        offsets,
        t_cat,
        lens,
        num_negatives,
        time_weight=None,
    ):
        # Sample negatives from a pool of candidate (source, destination) pairs.
        if num_negatives <= 0 or uv_pool.numel() == 0:
            return self._empty_topo_triplet()

        uv_key_pool = uv_pool[:, 0] * self.N + uv_pool[:, 1]

        found, start, length = self._lookup_uv_group(
            uv_keys,
            offsets,
            lens,
            uv_key_pool,
        )

        neg_avail = self.W - torch.where(found, length, torch.zeros_like(length))
        keep = neg_avail > 0

        if keep.sum().item() == 0:
            return self._empty_topo_triplet()

        uv_pool = uv_pool[keep]
        uv_weight = uv_weight[keep]
        found = found[keep]
        start = start[keep]
        length = length[keep]

        uv_weight = torch.clamp(uv_weight.to(torch.float32), min=0.0)

        if uv_weight.sum().item() <= 0:
            p = torch.ones_like(uv_weight) / uv_weight.numel()
        else:
            p = uv_weight / uv_weight.sum()

        m = max(4 * num_negatives, 2048)
        idx = torch.multinomial(p, num_samples=m, replacement=True)

        idx_uq, counts = torch.unique(idx, return_counts=True)

        rnd_order = torch.randperm(len(idx_uq))
        idx_uq = idx_uq[rnd_order]
        counts = counts[rnd_order]

        out_i = []
        out_j = []
        out_t = []

        for k in range(idx_uq.numel()):
            q = int(idx_uq[k].item())
            c = int(counts[k].item())

            i = int(uv_pool[q, 0].item())
            j = int(uv_pool[q, 1].item())

            if bool(found[q].item()):
                st = int(start[q].item())
                ln = int(length[q].item())
                t_pos = t_cat[st : st + ln]
                t = self._sample_neg_time_weighted(t_pos, c, time_weight=time_weight)
            else:
                t = self._sample_neg_time_weighted(
                    torch.empty(0, dtype=torch.long),
                    c,
                    time_weight=time_weight,
                )

            if t.numel() == 0:
                continue

            out_i.append(torch.full((t.numel(),), i, dtype=torch.long))
            out_j.append(torch.full((t.numel(),), j, dtype=torch.long))
            out_t.append(t)

        if not out_i:
            return self._empty_topo_triplet()

        i = torch.cat(out_i)[:num_negatives]
        j = torch.cat(out_j)[:num_negatives]
        t = torch.cat(out_t)[:num_negatives]

        return i, j, t

    def topo(self, A):
        sample_negative_topology = bool(self.neg_cfg['sample_negative_topology'])
        if not sample_negative_topology:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.float32),
            )

        # Sample topology negatives for one sparse adjacency window.
        num_negatives = max(
                int(self.neg_cfg['topo_min_neg']), 
                self.topo_num_neg(A)
        )

        i_pos, j_pos, t_pos = A.indices()

        pos_keys = i_pos * (self.N * self.W) + j_pos * self.W + t_pos
        pos_keys = torch.unique(pos_keys.to(torch.long))

        uv_keys, offsets, t_cat, lens = self._build_uv_time_index(
            i_pos,
            j_pos,
            t_pos,
        )

        i_all = []
        j_all = []
        t_all = []

        n_edge_current = self._topo_count("edge_current", num_negatives)
        n_edge_history = self._topo_count("edge_history", num_negatives)
        n_bipartite = self._topo_count("bipartite", num_negatives)
        n_uniform = self._topo_count("uniform", num_negatives)

        if n_edge_current > 0 and i_pos.numel() > 0:
            vals = A.values().to(torch.float32)
            uv_key = i_pos * self.N + j_pos

            uniq_uv, inv = torch.unique(
                uv_key.to(torch.long),
                return_inverse=True,
            )

            uv_weight = torch.zeros(uniq_uv.numel(), dtype=torch.float32)
            uv_weight.scatter_add_(0, inv, vals)

            uv_pool = torch.stack(
                [uniq_uv // self.N, uniq_uv % self.N],
                dim=1,
            ).to(torch.long)

            i, j, t = self._sample_from_uv_pool(
                uv_pool,
                uv_weight,
                uv_keys,
                offsets,
                t_cat,
                lens,
                n_edge_current,
                time_weight=None,
            ) 

            i_all.append(i)
            j_all.append(j)
            t_all.append(t)

        if n_edge_history > 0 and self.hist_uv.tensor.numel() > 0:
            hist_time_weight = self.hist_times.weights
        
            i, j, t = self._sample_from_uv_pool(
                self.hist_uv.tensor,
                self.hist_uv.w_max,
                uv_keys,
                offsets,
                t_cat,
                lens,
                n_edge_history,
                time_weight=hist_time_weight,
            )

            i_all.append(i)
            j_all.append(j)
            t_all.append(t)

        keys_all = []

        if n_bipartite > 0:
            keys_all.append(
                self._sample_keys(
                    self._sampler_bipartite,
                    pos_keys,
                    n_bipartite,
                )
            )

        if n_uniform > 0:
            keys_all.append(
                self._sample_keys(
                    self._sampler_uniform_topo,
                    pos_keys,
                    n_uniform,
                )
            )
        nonempty_keys = [k for k in keys_all if k.numel() > 0]

        if nonempty_keys:
            keys = torch.cat(nonempty_keys)
            i, j, t = self._decode_topo(keys)
            i_all.append(i)
            j_all.append(j)
            t_all.append(t)

        if not i_all:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.float32),
            )

        i = torch.cat(i_all)[:num_negatives]
        j = torch.cat(j_all)[:num_negatives]
        t = torch.cat(t_all)[:num_negatives]

        v = torch.zeros(i.numel(), dtype=torch.float32)

        return i, j, t, v

    def feat(self, X):
        sample_negative_features = bool(self.neg_cfg['sample_negative_features'])
        if not sample_negative_features:
            return (
                torch.empty(0, dtype=torch.long),
                torch.empty(0, dtype=torch.long),
                torch.empty((0, self.D), dtype=torch.float32),
            )

        # Sample feature negatives uniformly over missing (node, time) entries.
        num_negatives = max(
            int(self.neg_cfg['feat_min_neg']), 
            self.feat_num_neg(X)
        )

        n_pos, t_pos = X.indices()

        pos_keys = n_pos * self.W + t_pos
        pos_keys = torch.unique(pos_keys.to(torch.long))

        def sampler(m):
            n = torch.randint(0, self.N, (m,))
            t = torch.randint(0, self.W, (m,))
            return n * self.W + t

        keys = self._sample_keys(sampler, pos_keys, num_negatives)

        n, t = self._decode_feat(keys)
        v = torch.zeros((n.numel(), self.D), dtype=torch.float32)

        return n, t, v
