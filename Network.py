"""
================================================================================
Network Generation Module
================================================================================
Supports 5 network topologies:
    0: Erdős-Rényi random graph
    1: Watts-Strogatz small-world network
    2: Barabási-Albert scale-free network
    3: Stochastic Block Model (SBM)
    4: Random Regular Graph (used in Module II, Section 5.1.1, with d=4)
================================================================================
"""

import numpy as np
import networkx as nx


def generate_network(network_type, N, **kwargs):
    """
    Generate a network of the specified type.

    Parameters
    ----------
    network_type : int
        0: Erdős-Rényi
        1: Watts-Strogatz
        2: Barabási-Albert
        3: SBM
        4: Random Regular Graph
    N : int
        Number of nodes
    **kwargs : dict
        Network-specific parameters

    Returns
    -------
    G : networkx.Graph
        The generated network
    W : ndarray
        Row-stochastic trust matrix (as defined in Section 3.1)
    """
    seed = kwargs.get('seed', 42)   # random seed, default 42

    if network_type == 0:
        G = generate_erdos_renyi(N, kwargs.get('p', 0.1), seed)
    elif network_type == 1:
        G = generate_watts_strogatz(N, kwargs.get('k', 8), kwargs.get('p_rewire', 0.2), seed)
    elif network_type == 2:
        G = generate_barabasi_albert(N, kwargs.get('m', 4), seed)
    elif network_type == 3:
        G = generate_sbm(N, kwargs.get('p_in', 0.25), kwargs.get('p_out', 0.05),
                         kwargs.get('num_blocks', 2), seed)
    elif network_type == 4:
        G = generate_random_regular(N, kwargs.get('d', 4), seed)
    else:
        raise ValueError(f"Unknown network type: {network_type}")

    # Ensure the network is connected (take the largest connected component if needed)
    if not nx.is_connected(G):
        largest_cc = max(nx.connected_components(G), key=len)
        G = G.subgraph(largest_cc).copy()
        G = nx.convert_node_labels_to_integers(G)

    # Build row-stochastic trust matrix W (Eq. 5)
    W = build_trust_matrix(G)

    return G, W


def generate_erdos_renyi(N, p=0.1, seed=42):
    """
    Erdős-Rényi random graph.

    Parameters
    ----------
    N : int
        Number of nodes
    p : float
        Edge probability (default 0.1)
    seed : int
        Random seed
    """
    G = nx.erdos_renyi_graph(N, p, seed=seed)
    return G


def generate_watts_strogatz(N, k=8, p_rewire=0.2, seed=42):
    """
    Watts-Strogatz small-world network.

    Parameters
    ----------
    N : int
        Number of nodes
    k : int
        Number of neighbours per node (default 8)
    p_rewire : float
        Rewiring probability (default 0.2)
    seed : int
        Random seed
    """
    G = nx.watts_strogatz_graph(N, k, p_rewire, seed=seed)
    return G


def generate_barabasi_albert(N, m=4, seed=42):
    """
    Barabási-Albert scale-free network.

    Parameters
    ----------
    N : int
        Number of nodes
    m : int
        Number of edges to attach from a new node (default 4)
    seed : int
        Random seed
    """
    G = nx.barabasi_albert_graph(N, m, seed=seed)
    return G


def generate_sbm(N, p_in=0.25, p_out=0.05, num_blocks=2, seed=42):
    """
    Stochastic Block Model (SBM).

    Parameters
    ----------
    N : int
        Number of nodes
    p_in : float
        Intra-community edge probability (default 0.25)
    p_out : float
        Inter-community edge probability (default 0.05)
    num_blocks : int
        Number of blocks/communities (default 2)
    seed : int
        Random seed
    """
    # Split nodes evenly among blocks
    sizes = [N // num_blocks] * num_blocks
    sizes[-1] += N - sum(sizes)   # adjust for remainder

    # Build probability matrix
    p_matrix = np.full((num_blocks, num_blocks), p_out)
    np.fill_diagonal(p_matrix, p_in)

    G = nx.stochastic_block_model(sizes, p_matrix, seed=seed)
    return G


def generate_random_regular(N, d=4, seed=42):
    """
    Random Regular Graph.

    Each node has the same degree d (d-regular graph).
    This topology is used in Module II (Section 5.1.1) with d=4
    to isolate the effect of community design from network structure.

    Parameters
    ----------
    N : int
        Number of nodes
    d : int
        Node degree (default 4, as in Module II)
    seed : int
        Random seed

    Notes
    -----
    - d*N must be even (graph theory requirement)
    - Equivalent to Watts-Strogatz with k=d and p_rewire=0
    """
    G = nx.random_regular_graph(d, N, seed=seed)
    return G


def build_trust_matrix(G):
    """
    Build the row-stochastic trust matrix W.

    W_ij = A_ij / Σ_k A_ik

    This matrix encodes static, enduring trust weights (Section 3.1).
    """
    A = nx.to_numpy_array(G)
    np.fill_diagonal(A, 0)          # self-loops are not allowed (W_ii = 0)

    row_sums = A.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1     # avoid division by zero
    W = A / row_sums

    return W


def get_network_name(network_type):
    """Return the name of the network type."""
    names = {
        0: "Erdos-Renyi",
        1: "Watts-Strogatz",
        2: "Barabasi-Albert",
        3: "SBM",
        4: "Random-Regular"
    }
    return names.get(network_type, "Unknown")


# ==========================================
# Test code
# ==========================================
if __name__ == "__main__":
    N = 100

    print("=== Network Generation Test ===\n")

    for net_type in range(5):   # test all 5 types
        G, W = generate_network(net_type, N)
        name = get_network_name(net_type)
        print(f"{name}:")
        print(f"  Nodes: {G.number_of_nodes()}")
        print(f"  Edges: {G.number_of_edges()}")
        print(f"  Average degree: {2 * G.number_of_edges() / G.number_of_nodes():.2f}")
        print(f"  W shape: {W.shape}")
        print(f"  W row sum check: {W.sum(axis=1).mean():.6f} (should be 1.0)")
        print()