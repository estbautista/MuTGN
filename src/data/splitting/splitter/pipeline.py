import os
import torch

from splitter.io import TwoWayCsvStream
from splitter.sparse import WindowAccumulator, build_sparse_A, build_sparse_X
from splitter.labels import window_label
from splitter.negative_sampling import TopKHistoryUV, TopKHistoryTimes, NegativeSampler


def save_window(out_dir, w_id, label, A, X, topo_neg, feat_neg):
    print(f'Saving window: {w_id}')
    # Save one finalized window as one torch sample.
    i_topo_neg, j_topo_neg, t_topo_neg, values_topo_neg = topo_neg
    n_feat_neg, t_feat_neg, values_feat_neg = feat_neg

    os.makedirs(out_dir, exist_ok=True)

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


def split_and_save(
    edgelist_path,
    features_path,
    train_dir,
    test_dir,
    window_size,
    window_shift,
    num_nodes,
    feat_dim,
    num_windows,
    k_train,
    src_set,
    dst_set,
    ground_truth_intervals,
    neg_cfg_train,
    neg_cfg_test,
):
    # Stream sorted CSV files, build windows, sample negatives, and save each window.
    stream = TwoWayCsvStream(edgelist_path, features_path)

    hist_uv = TopKHistoryUV(
        num_nodes=num_nodes,
        k=min(4*num_nodes, 4096),
        prune_every=1,
    )

    hist_times = TopKHistoryTimes(
        window_size=window_size,
        k=min(4*window_size, 4096),
    )

    neg_train = NegativeSampler(
        window_size=window_size,
        num_nodes=num_nodes,
        feat_dim=feat_dim,
        src_set=src_set,
        dst_set=dst_set,
        hist_uv=hist_uv,
        hist_times=hist_times,
        neg_cfg=neg_cfg_train,
    )

    neg_test = NegativeSampler(
        window_size=window_size,
        num_nodes=num_nodes,
        feat_dim=feat_dim,
        src_set=src_set,
        dst_set=dst_set,
        hist_uv=hist_uv,
        hist_times=hist_times,
        neg_cfg=neg_cfg_test,
    )

    active = {}
    next_to_write = 0

    def ensure_window(w_id):
        # Create an accumulator for a window if it does not already exist.
        if w_id not in active:
            active[w_id] = WindowAccumulator(
                w_id=w_id,
                start_ts=w_id * window_shift,
            )

        return active[w_id]

    def add_to_relevant_windows(ts, kind, payload):
        # Add one event to all overlapping windows that contain its timestamp.
        k_max = ts // window_shift
        k_min = (ts - window_size + 1 + window_shift - 1) // window_shift

        if k_min < 0:
            k_min = 0

        for w_id in range(k_min, k_max + 1):
            start_ts = w_id * window_shift

            if ts >= start_ts + window_size:
                continue

            acc = ensure_window(w_id)

            if kind == "edge":
                _, source, destination, weight = payload
                acc.add_edge(ts, source, destination, weight)
            else:
                _, node, feat = payload
                acc.add_feat(ts, node, feat)

    def flush_ready(up_to_ts):
        # Finalize all windows whose end time is not after up_to_ts.
        nonlocal next_to_write

        while next_to_write < num_windows:
            start_ts = next_to_write * window_shift
            end_ts = start_ts + window_size

            if end_ts > up_to_ts:
                break

            acc = active.pop(
                next_to_write,
                WindowAccumulator(next_to_write, start_ts),
            )

            A = build_sparse_A(num_nodes, window_size, acc)
            X = build_sparse_X(num_nodes, window_size, feat_dim, acc)

            label = window_label(
                start_ts,
                window_size,
                ground_truth_intervals,
            )

            if next_to_write < k_train:
                topo_neg = neg_train.topo(A)
                feat_neg = neg_train.feat(X)
            else:
                topo_neg = neg_test.topo(A)
                feat_neg = neg_test.feat(X)

            hist_uv.update_from_A(A)
            hist_times.update_from_A(A)

            out_dir = train_dir if next_to_write < k_train else test_dir

            save_window(
                out_dir=out_dir,
                w_id=next_to_write,
                label=label,
                A=A,
                X=X,
                topo_neg=topo_neg,
                feat_neg=feat_neg,
            )

            next_to_write += 1

    try:
        while True:
            item = stream.pop()

            if item is None:
                break

            kind, payload = item
            ts = payload[0]

            flush_ready(up_to_ts=ts)
            add_to_relevant_windows(ts, kind, payload)

        flush_ready(up_to_ts=float("inf"))

    finally:
        stream.close()
