import torch


class WindowAccumulator:
    """
    Temporary storage for one active window.

    It stores raw lists while streaming.
    When the window is ready to be flushed, these lists are converted
    into sparse torch tensors.
    """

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

    def add_edge(self, ts, source, destination, weight):
        self.a_i.append(source)
        self.a_j.append(destination)
        self.a_t.append(ts - self.start_ts)
        self.a_val.append(weight)

    def add_feat(self, ts, node, feat):
        self.x_n.append(node)
        self.x_t.append(ts - self.start_ts)
        self.x_val.append(feat)


def build_sparse_A(num_nodes, window_size, acc):
    """
    Builds sparse adjacency tensor A.

    Shape:
        num_nodes x num_nodes x window_size

    Indices:
        source, destination, relative_time
    """
    if acc.a_i:
        idx = torch.tensor(
            [acc.a_i, acc.a_j, acc.a_t],
            dtype=torch.long,
        )
        val = torch.tensor(acc.a_val, dtype=torch.float32)

        return torch.sparse_coo_tensor(
            idx,
            val,
            size=(num_nodes, num_nodes, window_size),
        ).coalesce()

    return torch.sparse_coo_tensor(
        torch.empty((3, 0), dtype=torch.long),
        torch.empty((0,), dtype=torch.float32),
        size=(num_nodes, num_nodes, window_size),
    ).coalesce()


def build_sparse_X(num_nodes, window_size, feat_dim, acc):
    """
    Builds sparse feature tensor X.

    Shape:
        num_nodes x window_size x feat_dim

    Indices:
        node, relative_time

    Values:
        feature vectors of size feat_dim
    """
    if acc.x_n:
        idx = torch.tensor(
            [acc.x_n, acc.x_t],
            dtype=torch.long,
        )
        val = torch.tensor(acc.x_val, dtype=torch.float32)

        return torch.sparse_coo_tensor(
            idx,
            val,
            size=(num_nodes, window_size, feat_dim),
        ).coalesce()

    return torch.sparse_coo_tensor(
        torch.empty((2, 0), dtype=torch.long),
        torch.empty((0, feat_dim), dtype=torch.float32),
        size=(num_nodes, window_size, feat_dim),
    ).coalesce()
