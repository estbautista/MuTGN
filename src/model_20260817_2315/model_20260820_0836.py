import torch
import torch.nn as nn
import torch.nn.functional as F

class Node_embedding(nn.Module):
    def __init__(self, N, T, F, r, m4, eps=1e-8):
        super().__init__()
        self.N, self.T, self.F, self.r, self.m4 = N, T, F, r, m4 
        self.eps = eps

        self.Gamma = nn.Parameter(torch.empty(F, m4))
        self.Beta = nn.Parameter(torch.empty(T, r))

        self.n_bias = nn.Parameter(torch.empty(N))
        self.r_bias = nn.Parameter(torch.empty(r))
        self.f_bias = nn.Parameter(torch.empty(m4))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Gamma)
        nn.init.xavier_uniform_(self.Beta)
        nn.init.zeros_(self.n_bias)
        nn.init.zeros_(self.r_bias)
        nn.init.zeros_(self.f_bias)

    def forward(self, features_idx, features_values):
        device = features_values.device

        E_nodes = torch.zeros(self.N, self.r, self.m4, device=device)

        n_idx = features_idx[0]
        t_idx = features_idx[1]

        M = n_idx.numel()
        if M == 0: 
            return E_nodes + self.n_bias[:, None, None] + self.r_bias[None, :, None] + self.f_bias[None, None, :]

        # Feature projection: U = X @ Gamma -> (M, m4)
        U = torch.einsum("mf,fc->mc", features_values, self.Gamma)

        # Time weights: w_t -> (M, r)
        w = self.Beta[t_idx]

        # Contribution: (M, r, m4)
        # Same as contrib[m,a,f] = w[m,a] * U[m,f]
        contrib = w.unsqueeze(-1) * U.unsqueeze(1)

        # Aggregate by node
        # Same as E_nodes[n_idx[m]] += contrib[m]
        E_nodes.index_add_(0, n_idx, contrib)

        # Normalize by observation counts per node
        counts = torch.zeros(self.N, device=device)
        counts.index_add_(0, n_idx, torch.ones_like(n_idx, dtype=counts.dtype, device=device))
        E_nodes = E_nodes / (counts.view(self.N, 1, 1) + self.eps)

        return E_nodes + self.n_bias[:, None, None] + self.r_bias[None, :, None] + self.f_bias[None, None, :]

class Time_embedding(nn.Module):
    def __init__(self, N, T, F, r, m4, eps=1e-8):
        super().__init__()
        self.N, self.T, self.F, self.r, self.m4 = N, T, F, r, m4 
        self.eps = eps

        self.Gamma = nn.Parameter(torch.empty(F, m4))
        self.Alpha = nn.Parameter(torch.empty(N, r))
        
        self.t_bias = nn.Parameter(torch.empty(T))
        self.r_bias = nn.Parameter(torch.empty(r))
        self.f_bias = nn.Parameter(torch.empty(m4))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Gamma)
        nn.init.xavier_uniform_(self.Alpha)
        nn.init.zeros_(self.t_bias)
        nn.init.zeros_(self.r_bias)
        nn.init.zeros_(self.f_bias)

    def forward(self, features_idx, features_values):
        device = features_values.device

        E_times = torch.zeros(self.T, self.r, self.m4, device=device)

        n_idx = features_idx[0]
        t_idx = features_idx[1]
        M = n_idx.numel()
        if M == 0:
            return E_times + self.t_bias[:, None, None] + self.r_bias[None, :, None] + self.f_bias[None, None, :]

        # Feature projection: U = X @ Gamma_times -> (M, m4)
        U = torch.einsum("mf,fc->mc", features_values, self.Gamma)

        # Node weights: w -> (M, r)
        w = self.Alpha[n_idx]

        # Contribution: (M, r, m4)
        contrib = w.unsqueeze(-1) * U.unsqueeze(1)

        # Aggregate by time 
        E_times.index_add_(0, t_idx, contrib)

        # Normalize by number of observed nodes at each time 
        counts = torch.zeros(self.T, device=device)
        counts.index_add_(0, t_idx, torch.ones_like(t_idx, dtype=counts.dtype, device=device))
        E_times = E_times / (counts.view(self.T, 1, 1) + self.eps)

        return E_times + self.t_bias[:, None, None] + self.r_bias[None, :, None] + self.f_bias[None, None, :]


class InitialEncoderLayer(nn.Module):
    def __init__(self, H_shape, X_shape, A_shape, r):
        super().__init__()
        N, T, Fdim = X_shape
        m1, m2, m3, m4 = H_shape

        self.N, self.T, self.Fdim = N, T, Fdim
        self.m1, self.m2, self.m3, self.m4 = m1, m2, m3, m4
        self.r = r

        self.gen_E_nodes = Node_embedding(N=N, T=T, F=Fdim, r=r, m4=m4)
        self.gen_E_times = Time_embedding(N=N, T=T, F=Fdim, r=r, m4=m4)

        self.Q1 = nn.Parameter(torch.empty(m1, r))
        self.Q2 = nn.Parameter(torch.empty(m2, r))
        self.Q3 = nn.Parameter(torch.empty(m3, r))

        self.ln = nn.LayerNorm((self.m1, self.m2, self.m3, self.m4))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Q1)
        nn.init.xavier_uniform_(self.Q2)
        nn.init.xavier_uniform_(self.Q3)

    def forward(self, features_idx, features_values, topology_idx, topology_values):
        device = features_values.device

        mask = topology_values != 0
        src_idx = topology_idx[0][mask]
        dst_idx = topology_idx[1][mask]
        time_idx = topology_idx[2][mask]
        val = topology_values[mask]
        M = val.numel()

        # Feature embeddings
        E_nodes = self.gen_E_nodes(features_idx, features_values)   # (N, r, m4)
        E_times = self.gen_E_times(features_idx, features_values)   # (T, r, m4)

        # If no positive samples
        if M == 0:
            H = torch.zeros(self.m1, self.m2, self.m3, self.m4, device=device)
            return F.leaky_relu(self.ln(H)), E_nodes, E_times, self.Q1, self.Q2, self.Q3

        # Gather only the embeddings needed by the sampled edges
        u = E_nodes[src_idx]      # (M, r, m4)
        v = E_nodes[dst_idx]      # (M, r, m4)
        w = E_times[time_idx]     # (M, r, m4)

        # G[f,a,b,k] = sum_e val[e] * u[e,a,f] * v[e,b,f] * w[e,k,f]
        G = (1/M)*torch.einsum("eaf,ebf,ekf,e->fabk", u, v, w, val)   # (m4, r, r, r)
        H = torch.einsum("pa,qb,sk,fabk->fpqs", self.Q1, self.Q2, self.Q3, G)  # (m4, m1, m2, m3)
        H = H.permute(1, 2, 3, 0).contiguous()  # (m1, m2, m3, m4)

        return F.leaky_relu(self.ln(H)), E_nodes, E_times, self.Q1, self.Q2, self.Q3

class QuadriLinearEncoderLayer(nn.Module):
    def __init__(self, H_shape):
        super().__init__()
        self.m1, self.m2, self.m3, self.m4 = H_shape
       
        self.Alpha  = nn.Parameter(torch.empty(self.m1, self.m1))
        self.Beta   = nn.Parameter(torch.empty(self.m2, self.m2))
        self.Gamma  = nn.Parameter(torch.empty(self.m3, self.m3))
        self.Sigma  = nn.Parameter(torch.empty(self.m4, self.m4))
        self.coef   = nn.Parameter(torch.tensor(0.0))
        self.bias   = nn.Parameter(torch.empty(self.m1, self.m2, self.m3, self.m4))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Alpha)
        nn.init.xavier_uniform_(self.Beta)
        nn.init.xavier_uniform_(self.Gamma)
        nn.init.xavier_uniform_(self.Sigma)
        nn.init.zeros_(self.bias)

    def forward(self, H):
        T = torch.einsum('abcd,pa,qb,sc,fd->pqsf', H, self.Alpha, self.Beta, self.Gamma, self.Sigma)
        T = F.leaky_relu(T + self.bias)
        return H + self.coef*T

class TopologyDecoderLayer(nn.Module):
    def __init__(self, H_shape, A_shape, r):
        super().__init__()
        m1, m2, m3, m4 = H_shape
        N1, N2, T = A_shape

        self.m1, self.m2, self.m3, self.m4 = m1, m2, m3, m4
        self.N, self.T = N1, T
        self.r = r

        # Channel -> edge weight
        self.Sigma = nn.Parameter(torch.empty(m4, 1))

        # Lernable matrices
        self.C_nodes = nn.Parameter(torch.empty(self.N, r, m4))
        self.C_times = nn.Parameter(torch.empty(self.T, r, m4))

        self.W1 = nn.Parameter(torch.empty(m1, r))
        self.W2 = nn.Parameter(torch.empty(m2, r))
        self.W3 = nn.Parameter(torch.empty(m3, r))

        # Biases
        self.bias_nodes = nn.Parameter(torch.empty(self.N))
        self.bias_time = nn.Parameter(torch.empty(self.T))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Sigma)

        nn.init.xavier_uniform_(self.C_nodes)
        nn.init.xavier_uniform_(self.C_times)

        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)
        nn.init.xavier_uniform_(self.W3)

        nn.init.zeros_(self.bias_nodes)
        nn.init.zeros_(self.bias_time)

    def forward(self, H, topology_idx):
        device = H.device

        i_idx, j_idx, t_idx = topology_idx
        if i_idx.numel() == 0:
            return torch.zeros(0, device=device)

        # Gather embeddings for samples
        u = self.C_nodes[i_idx]  # (M, r, m4)
        v = self.C_nodes[j_idx]  # (M, r, m4)
        w = self.C_times[t_idx]  # (M, r, m4)

        # Projected core into r-space per channel:
        # G[f,a,b,k] = sum_{p,q,s} H[p,q,s,f] * V1[p,a] * V2[q,b] * V3[s,k]
        G = torch.einsum("pqsf,pa,qb,sk->fabk", H, self.W1, self.W2, self.W3)  # (m4, r, r, r)

        # Samples reconstuction, summing over f,a,b,c in one hit
        # z[m,f] = sum_{f,a,b,k} G[f,a,b,k] * u[m,a,f] * v[m,b,f] * w[m,k,f]
        z = torch.einsum("fabk,maf,mbf,mkf->mf", G, u, v, w)

        # Feature channel -> raw feature dims
        out = z @ self.Sigma  # (M, F)

        out = out + self.bias_nodes[i_idx].unsqueeze(1) + self.bias_nodes[j_idx].unsqueeze(1) + self.bias_time[t_idx].unsqueeze(1)

        return out.squeeze(1)


class FeatureDecoderLayer(nn.Module):
    def __init__(self, H_shape, X_shape, r):
        super().__init__()
        m1, m2, m3, m4 = H_shape
        N, T, Fdim = X_shape

        self.m1, self.m2, self.m3, self.m4 = m1, m2, m3, m4
        self.N, self.T, self.Fdim = N, T, Fdim
        self.r = r

        # Channel -> feature map 
        self.Sigma = nn.Parameter(torch.empty(m4, Fdim))

        # Lernable matrices
        self.D_nodes = nn.Parameter(torch.empty(self.N, r, m4))
        self.D_times = nn.Parameter(torch.empty(self.T, r, m4))

        self.V1 = nn.Parameter(torch.empty(m1, r))
        self.V2 = nn.Parameter(torch.empty(m2, r))
        self.V3 = nn.Parameter(torch.empty(m3, r))

        # Biassess
        self.bias_n = nn.Parameter(torch.zeros(self.N))   
        self.bias_t = nn.Parameter(torch.zeros(self.T))  
        self.bias_f = nn.Parameter(torch.zeros(self.Fdim))  
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Sigma)

        nn.init.xavier_uniform_(self.D_nodes)
        nn.init.xavier_uniform_(self.D_times)

        nn.init.xavier_uniform_(self.V1)
        nn.init.xavier_uniform_(self.V2)
        nn.init.xavier_uniform_(self.V3)

        nn.init.zeros_(self.bias_n)
        nn.init.zeros_(self.bias_t)
        nn.init.zeros_(self.bias_f)

    def forward(self, H, features_idx):
        device = H.device

        n_idx, t_idx = features_idx
        M = n_idx.numel()
        if M == 0:
            X_hat = torch.zeros(0, self.Fdim, device=device)
            return X_hat

        # Gather embeddings for samples
        u = self.D_nodes[n_idx]      # (M, r, m4)
        w = self.D_times[t_idx]      # (M, r, m4)

        # Projected core into r-space per channel:
        # G[f,a,b,k] = sum_{p,q,s} H[p,q,s,f] * V1[p,a] * V2[q,b] * V3[s,k]
        G = torch.einsum("pqsf,pa,qb,sk->fabk", H, self.V1, self.V2, self.V3)  # (m4, r, r, r)

        # Symmetric (diagonal) contraction over both node modes:
        # z[m,f] = sum_{a,b,k} G[f,a,b,k] * u[m,a,f] * u[m,b,f] * w[m,k,f]
        z = torch.einsum("fabk,maf,mbf,mkf->mf", G, u, u, w)    # (M, m4)

        # Feature channel -> raw feature dims
        X_hat = z @ self.Sigma  # (M, F)

        X_hat = X_hat + self.bias_n[n_idx].unsqueeze(1) + self.bias_t[t_idx].unsqueeze(1) + self.bias_f.unsqueeze(0)
        return X_hat


class MuTGN(nn.Module):
    def __init__(self, data_cfg, model_cfg):
        super(MuTGN, self).__init__()

        self.A_shape = data_cfg['A_shape']
        self.X_shape = data_cfg['X_shape']

        self.r = model_cfg['low_rank_dim']
        self.layer_dims = model_cfg['layer_dims']
        self.num_layers = model_cfg['num_layers']
        
        # Encoder
        self.layers = nn.ModuleList()
        self.layers.append(InitialEncoderLayer(self.layer_dims, self.X_shape, self.A_shape, self.r)) 
        for l in range(1, self.num_layers):
            self.layers.append(QuadriLinearEncoderLayer(self.layer_dims))

        # Decoder
        self.topology_decoder = TopologyDecoderLayer(self.layer_dims, self.A_shape, self.r)
        self.feature_decoder = FeatureDecoderLayer(self.layer_dims, self.X_shape, self.r)

    def encode(self, features_idx, features_values, topology_idx, topology_values):
        H, E_nodes, E_times, Q1, Q2, Q3 = self.layers[0](features_idx, features_values, topology_idx, topology_values) 
        for layer in range(1, len(self.layers)):
            H = self.layers[layer](H)
        return H, E_nodes, E_times, Q1, Q2, Q3

    def forward(self, features_idx, features_values, topology_idx, topology_values):

        # Encoder
        H, E_nodes, E_times, Q1, Q2, Q3 = self.encode(features_idx, features_values, topology_idx, topology_values)
        
        # Decoders
        A_hat = self.topology_decoder(H, topology_idx)
        X_hat = self.feature_decoder(H, features_idx)

        return A_hat, X_hat
