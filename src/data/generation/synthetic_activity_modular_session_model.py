import os
import shutil
import yaml
import math
import csv
import argparse
import numpy as np

#####################################################
# Helper functions
#####################################################
def powerlaw_continuous(num_nodes, activity_range, powerlaw_exp, rng):
    N = num_nodes
    alpha = powerlaw_exp
    amin, amax = [float(a) for a in activity_range]

    # Truncated continuous power-law: f(x) ∝ x^{-alpha} on [xmin, xmax]
    u = rng.random(N)
    alpha_comp = 1.0 - alpha
    return (u * (amax**alpha_comp - amin**alpha_comp) + amin**alpha_comp) ** (1.0 / alpha_comp)


def powerlaw_discrete_sampler(smin, smax, omega, rng):
    # Discrete truncated power-law over integers smin..smax: P(s) ∝ s^{-omega}
    smin, smax = int(smin), int(smax)
    support = np.arange(smin, smax + 1)
    weights = support.astype(float) ** (-omega)
    cdf = np.cumsum(weights)
    cdf /= cdf[-1]

    def draw():
        u = rng.random()
        return int(support[np.searchsorted(cdf, u, side="right")])

    return draw


def build_communities(num_nodes, size_range, powerlaw_exp, rng):
    N = num_nodes
    omega = powerlaw_exp
    smin, smax = [int(float(s)) for s in size_range]

    # Draw heavy-tailed community sizes until sum reaches N.
    # Nodes are assigned contiguous ids, matching the original script.
    draw_s = powerlaw_discrete_sampler(smin, smax, omega, rng)
    sizes = []
    nodes = []
    total = 0
    while total < N:
        s = draw_s()
        if total + s > N:
            s = N - total
        sizes.append(s)
        nodes.append(set(range(total, total + s)))
        total += s

    # Merge last tiny remainder into previous community
    if len(sizes) >= 2 and sizes[-1] < smin:
        sizes[-2] += sizes[-1]
        nodes[-2].update(nodes[-1])
        sizes.pop()
        nodes.pop()

    return sizes, nodes


def circadian_a(t, period=24, low=0.2, high=1.8, phase=0.0):
    # Smooth day/night modulation in [low, high]
    x = 2.0 * math.pi * ((t + phase) % period) / period
    s = 0.5 * (1.0 + np.sin(x))  # in [0, 1]
    return low + (high - low) * s


def build_target_pools(communities, N):
    """Precompute within-community and outside-community candidate arrays per node."""
    comm_to_members_arrays = {
        g: np.array(sorted(nodes), dtype=int)
        for g, nodes in enumerate(communities['comm_to_members'])
    }

    all_nodes = np.arange(N, dtype=int)
    in_pools = []
    out_pools = []
    for u in range(N):
        g = communities['node_to_comm'][u]
        in_pool = comm_to_members_arrays[g]
        in_pool = in_pool[in_pool != u]
        out_pool = np.setdiff1d(all_nodes, comm_to_members_arrays[g], assume_unique=True)
        in_pools.append(in_pool)
        out_pools.append(out_pool)

    return in_pools, out_pools


def pick_targets(rng, u, m, mu, in_pool, out_pool, node_activation_potential):
    # Pick m targets; within-community with prob mu.
    to_sample = int(np.sum(rng.random(m) < mu))

    def weighted_choice(candidates, k):
        if k <= 0 or len(candidates) == 0:
            return []

        weights = node_activation_potential[candidates].astype(float)
        weights_sum = weights.sum()
        if weights_sum <= 0:
            weights = None
        else:
            weights = weights / weights_sum

        return rng.choice(
            candidates,
            size=k,
            replace=(k > len(candidates)),
            p=weights,
        ).tolist()

    targets = []
    targets += weighted_choice(in_pool, to_sample)
    targets += weighted_choice(out_pool, m - to_sample)
    return targets


def generate_temporal_edgelist(params, communities, node_activation_potential, rng):
    N = params['global']['number_nodes']
    T = params['global']['number_timestamps']
    period = params['topology']['period']
    phase = params['topology']['phase']
    session_length = params['topology']['session_mean_length']
    session_edges = params['topology']['session_mean_edges']

    mu = params['topology']['community_intra_prob']
    low, high = [float(x) for x in params['topology']['circadian_scaling_range']]

    busy_until = np.zeros(N, dtype=int)
    edges = set()

    a = circadian_a(np.arange(0, T + 1), period, low, high, phase)
    in_pools, out_pools = build_target_pools(communities, N)

    for t in range(T):

        for u in range(N):
            if t < busy_until[u]:
                continue

            p = min(1.0, node_activation_potential[u] * a[t])
            if rng.random() >= p:
                continue

            lam = max(1, session_edges)
            m = int(rng.poisson(lam))
            if m == 0:
                continue

            rho = 1 / session_length
            L = int(rng.geometric(rho))
            end = min(T, t + L)
            busy_until[u] = end

            targets = pick_targets(
                rng,
                u,
                m,
                mu,
                in_pools[u],
                out_pools[u],
                node_activation_potential,
            )

            for tt in range(t, end):
                for v in targets:
                    edges.add((u, v, tt))

    edges = list(edges)
    edges.sort(key=lambda x: x[2])
    return edges


def get_source_times_from_edges(edges):
    """Return sorted timestamps at which each source node has an outgoing edge."""
    source_times = {}
    for u, _, t in edges:
        source_times.setdefault(int(u), set()).add(int(t))
    return {
        u: np.array(sorted(times), dtype=int)
        for u, times in source_times.items()
        if len(times) > 0
    }


def get_total_degrees_for_source_times(edges):
    """Total instantaneous degree (in + out) for recorded feature observations.

    Features are recorded only at (source node, timestamp) pairs. Count
    outgoing edges first to establish those pairs, then add incoming edges
    only where a feature observation exists. This avoids constructing a
    dense (number_nodes, number_timestamps) degree matrix.

    Each time-stamped edge contributes 1 to the source's out-degree and 1
    to the destination's in-degree. The edge list already contains unique
    (source, destination, timestamp) events.
    """
    degrees = {}
    for u, _, t in edges:
        key = (int(u), int(t))
        degrees[key] = degrees.get(key, 0) + 1

    for _, v, t in edges:
        key = (int(v), int(t))
        if key in degrees:
            degrees[key] += 1

    return degrees


def generate_features(params, communities, node_activation_potential, rng,
                      source_times, total_degrees):
    """
    Generate 3 features for recorded (source node, timestamp) pairs:
      1. Cyclic activity + AR(1) noise (unchanged).
      2. Community baseline + mean-reverting AR(1) (unchanged).
      3. Total instantaneous degree: in-degree + out-degree.

    Simulate the first two processes up to each node's last requested
    timestamp, without allocating a dense (N, T, 3) tensor. The degree
    feature comes directly from the generated edge list.
    """
    SNR = params['features']['signal_to_noise_ratio']
    period = params['features']['period']
    phase = params['features']['phase']
    jitter = params['features']['jitter']
    MRF = params['features']['AR_mean_reverting_factor']

    feature_map = {}
    if not source_times:
        return feature_map

    # Feature 2 shared community baselines.
    mu_g = rng.normal(
        0.0,
        np.sqrt(len(communities['sizes'])),
        size=len(communities['sizes']),
    )
    m_all = mu_g[communities['node_to_comm']]

    for u, times in source_times.items():
        max_t = int(times[-1])
        horizon = max_t + 1
        a_u = float(node_activation_potential[u])

        # =========================
        # Feature 1: cyclicity + AR(1) noise
        # =========================
        t_grid = np.arange(horizon, dtype=float)
        phase_degraded = rng.uniform(phase - jitter, phase + jitter)
        x = 2.0 * np.pi * ((t_grid + phase_degraded) % period) / period
        sinus = 0.5 * (1.0 + np.sin(x))

        eps = np.empty(horizon, dtype=float)
        eps[0] = rng.normal(0.0, (1 / SNR) * a_u)
        for tt in range(1, horizon):
            eps[tt] = 0.7 * eps[tt - 1] + rng.normal(0.0, (1 / SNR) * a_u)

        x0 = SNR * a_u * sinus + eps

        # =========================
        # Feature 2: community mean + AR(1) evolution
        # =========================
        m_u = float(m_all[u])
        step_std = (1 / SNR) * a_u * abs(m_u)

        x1 = np.empty(horizon, dtype=float)
        x1[0] = rng.normal(m_u, step_std)
        for tt in range(1, horizon):
            x1[tt] = (
                (1 - MRF) * x1[tt - 1]
                + MRF * m_u
                + rng.normal(0.0, step_std)
            )

        for tt in times:
            key = (int(u), int(tt))
            degree = total_degrees[key]
            feature_map[key] = np.array([x0[tt], x1[tt], float(degree)], dtype=float)

    return feature_map


def generate_attributed_temporal_graph(params):
    rng = np.random.default_rng(params['global']['seed'])

    comm_sizes, comm_members = build_communities(
        num_nodes=params['global']['number_nodes'],
        size_range=params['topology']['community_size_range'],
        powerlaw_exp=params['topology']['community_size_powerlaw_exp'],
        rng=rng,
    )

    node_to_comm = np.empty(params['global']['number_nodes'], dtype=int)
    for g, nodes in enumerate(comm_members):
        node_to_comm[list(nodes)] = g

    communities = {
        'sizes': comm_sizes,
        'comm_to_members': comm_members,
        'node_to_comm': node_to_comm,
    }

    node_activation_potential = powerlaw_continuous(
        num_nodes=params['global']['number_nodes'],
        activity_range=params['topology']['node_activity_range'],
        powerlaw_exp=params['topology']['node_activity_powerlaw_exp'],
        rng=rng,
    )

    edges = generate_temporal_edgelist(params, communities, node_activation_potential, rng)

    source_times = get_source_times_from_edges(edges)
    total_degrees = get_total_degrees_for_source_times(edges)
    features = generate_features(
        params,
        communities,
        node_activation_potential,
        rng,
        source_times,
        total_degrees,
    )

    return edges, features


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


#####################################################
# Main program
#####################################################
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    reset_dir(os.path.dirname(config['paths']['dataset_raw']))

    edgelist, features = generate_attributed_temporal_graph(config)

    # Output: source, destination, timestamp, feature_1, feature_2, total_degree.
    # Feature vectors are still recorded only for active source-node times.
    dataset = []
    for u, v, t in edgelist:
        dataset.append([u, v, t] + features[(u, t)].tolist())

    with open(config['paths']['dataset_raw'], mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerows(dataset)


if __name__ == '__main__':
    main()
