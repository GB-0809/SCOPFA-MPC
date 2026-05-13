"""
================================================================================
MPC Experimental Framework
================================================================================
Supports:
    - 4 network topologies (selected via network_type)
        0: Erdős-Rényi, 1: Watts-Strogatz, 2: Barabási-Albert, 3: SBM, 4: Random Regular
    - Loyalty distributions (lambda_distribution)
        'constant', 'uniform', 'beta', 'bimodal' 
    - Initial opinion distributions (x_init_distribution)
        'bimodal' (default, 50% aligned [0.7,0.9], 50% resistant [0.1,0.3]), 'normal', 'uniform'
    - Initial community structure types (S_init_type)
        'soft_departmentalization' (neutral baseline), 'uniform', 'hard_random', 
        'targeted' (optimised design per Section 5.1.1), 'worst', 'dirichlet'
    - Convergence criterion (strong consensus threshold, see Lemma 1)
    - Complete evaluation metrics 
================================================================================
"""

import numpy as np
import config
from Network import generate_network
import math
from SCOPFA import SCOPFA_Optimizer


class MPCFramework:
    def __init__(self, N, K=None, network_type=None, lambda_distribution=None,
                 x_init_distribution=None, S_init_type=None, cfg=None):
        """
        Initialize the MPC framework: generate network, loyalty vector,
        initial opinion vector, and initial community affiliation matrix.

        Parameters
        ----------
        cfg : module, optional
            Configuration module; defaults to config.py
        """
        self.cfg = cfg if cfg else config

        self.N = N
        # Number of communities K = floor(sqrt(N)/2) as recommended in Table B.2
        self.K = K if K else math.floor(math.sqrt(N) / 2)
        K = self.K

        # 1. Generate the static influence network W (Section 3.1)
        #    The network type is chosen via network_type (default 4 = random regular)
        self.network_type = network_type if network_type else 4
        cfg = self.cfg
        net_kwargs = {
            'p': cfg.er_p,
            'k': cfg.ws_k, 'p_rewire': cfg.ws_p_rewire,
            'm': cfg.ba_m,
            'p_in': cfg.sbm_p_in, 'p_out': cfg.sbm_p_out, 'num_blocks': cfg.sbm_num_blocks,
            'd': cfg.rr_d,  # Random Regular Graph parameter
            'seed': cfg.seed
        }
        _, self.W = generate_network(self.network_type, self.N, **net_kwargs)

        # 2. Generate loyalty vector λ_i (Section 3.1)
        #    Loyalty heterogeneity is a key parameter; see Lemma 1 and Section 5.3.1
        self.lambda_distribution = lambda_distribution if lambda_distribution else "bimodal"
        if self.lambda_distribution == "constant":
            lambda_vals = np.ones(N) * self.cfg.lambda_constant
        elif self.lambda_distribution == "uniform":
            lambda_vals = np.random.uniform(self.cfg.lambda_uniform_low,
                                            self.cfg.lambda_uniform_high, N)
        elif self.lambda_distribution == "beta":
            mean = self.cfg.lambda_mean
            std = self.cfg.lambda_std
            var = std ** 2
            if var >= mean * (1 - mean):
                var = mean * (1 - mean) * 0.99
            alpha_param = mean * (mean * (1 - mean) / var - 1)
            beta_param = (1 - mean) * (mean * (1 - mean) / var - 1)
            lambda_vals = np.random.beta(alpha_param, beta_param, N)
        elif self.lambda_distribution == "bimodal":
            # Bimodal distribution used in Module II (Section 5.2.1):
            # 10% high-loyalty advocates, 90% low-loyalty members
            lambda_vals = np.zeros(N)
            num_advocates = int(self.cfg.lambda_bimodal_advocate_ratio * N)
            advocates_idx = np.random.choice(N, num_advocates, replace=False)
            lambda_vals[advocates_idx] = np.random.uniform(
                self.cfg.lambda_bimodal_advocate_low,
                self.cfg.lambda_bimodal_advocate_high,
                num_advocates
            )
            others_mask = np.ones(N, dtype=bool)
            others_mask[advocates_idx] = False
            lambda_vals[others_mask] = np.random.uniform(
                self.cfg.lambda_bimodal_member_low,
                self.cfg.lambda_bimodal_member_high,
                N - num_advocates
            )
        else:
            raise ValueError(f"Unknown lambda_distribution: {self.cfg.lambda_distribution}")

        self.V_lambda = np.clip(lambda_vals, 0, 1)   # ensure λ_i ∈ [0,1]

        # 3. Generate initial opinion vector x(0) (Section 5.2.1)
        self.x_init_distribution = x_init_distribution if x_init_distribution else "bimodal"
        if self.x_init_distribution == "bimodal":
            # Bimodal initial opinions: 50% aligned [0.7,0.9], 50% resistant [0.1,0.3]
            x_0 = np.zeros(N)
            num_aligned = int(self.cfg.x_init_bimodal_aligned_ratio * N)
            aligned_idx = np.random.choice(N, num_aligned, replace=False)
            x_0[aligned_idx] = np.random.uniform(
                self.cfg.x_init_bimodal_aligned_low,
                self.cfg.x_init_bimodal_aligned_high,
                num_aligned
            )
            others_mask = np.ones(N, dtype=bool)
            others_mask[aligned_idx] = False
            x_0[others_mask] = np.random.uniform(
                self.cfg.x_init_bimodal_resistant_low,
                self.cfg.x_init_bimodal_resistant_high,
                N - num_aligned
            )
        elif self.x_init_distribution == "normal":
            x_0 = np.random.normal(self.cfg.x_init_mean, self.cfg.x_init_std, N)
            x_0 = np.clip(x_0, 0, 1)
        elif self.x_init_distribution == "uniform":
            x_0 = np.random.rand(N)
            current_mean = np.mean(x_0)
            x_0_adjusted = x_0 + (0.5 - current_mean)
            x_0 = np.clip(x_0_adjusted, 0, 1)
        else:
            raise ValueError(f"Unknown x_init_distribution: {self.cfg.x_init_distribution}")
        self.x_initial = x_0

        # 4. Generate initial community affiliation matrix S(0) (Section 3.1)
        self.S_init_type = S_init_type if S_init_type else "soft_departmentalization"
        if self.S_init_type == "uniform":
            # Uniform: each member belongs equally to all communities
            S_0 = np.ones((N, K)) / K
        elif self.S_init_type == "hard_random":
            # Hard random assignment: each member fully belongs to one random community
            S_0 = np.zeros((N, K))
            for i in range(N):
                assigned_community = np.random.randint(0, K)
                S_0[i, assigned_community] = 1.0
        elif self.S_init_type == "soft_departmentalization":
            # Soft departmentalization (baseline neutral structure used in Module II)
            S_0 = np.zeros((N, K))
            primary_departments = np.random.choice(K, N)
            for i in range(N):
                primary_dept = primary_departments[i]
                S_0[i, primary_dept] = self.cfg.S_init_primary_strength
                remaining_strength = 1.0 - self.cfg.S_init_primary_strength
                other_depts = [k for k in range(K) if k != primary_dept]
                S_0[i, other_depts] = remaining_strength / (K - 1)
        elif self.S_init_type == "targeted":
            # Optimised targeted design S_targeted (Section 5.1.1)
            # This structure intentionally pairs advocates with resistant members
            S_0 = np.zeros((N, K))
            high_opinion = np.where(x_0 > np.percentile(x_0, 70))[0]
            low_opinion = np.where(x_0 < np.percentile(x_0, 30))[0]
            high_loyal = np.where(lambda_vals > np.percentile(lambda_vals, 70))[0]
            low_loyal = np.where(lambda_vals < np.percentile(lambda_vals, 30))[0]

            # Identify cross-boundary nodes (neighbors span both opinion groups)
            cross_boundary_nodes = []
            for i in range(N):
                neighbors = np.where(self.W[i] > 0)[0]
                if len(neighbors) >= 2:
                    neighbor_opinions = x_0[neighbors]
                    high_neighbors = sum(neighbor_opinions > 0.5)
                    low_neighbors = sum(neighbor_opinions <= 0.5)
                    if high_neighbors > 0 and low_neighbors > 0:
                        cross_boundary_nodes.append(i)

            if self.cfg.S_targeted_strategy == "opinion_polarization":
                # Maximise opinion diversity within communities
                high_high = list(set(high_opinion) & set(high_loyal))
                low_low = list(set(low_opinion) & set(low_loyal))
                if len(high_high) < K:
                    high_high = list(set(high_opinion) | set(high_loyal))[:K]
                if len(low_low) < K * 2:
                    low_low = list(set(low_opinion) | set(low_loyal))[:K * 2]
                for k in range(K):
                    if k < len(high_high):
                        S_0[high_high[k], k] = 0.8
                    n_targets = min(3, len(low_low) // K)
                    for t in range(n_targets):
                        if (k * n_targets + t) < len(low_low):
                            S_0[low_low[k * n_targets + t], k] = 0.7
                    if cross_boundary_nodes:
                        for cb_node in cross_boundary_nodes:
                            if x_0[cb_node] > 0.5:
                                S_0[cb_node, (k + 1) % K] += 0.2
                            else:
                                S_0[cb_node, k] += 0.2
            elif self.cfg.S_targeted_strategy == "consensus_acceleration":
                # Accelerate consensus formation (Theorem 2)
                from sklearn.cluster import KMeans
                X = x_0.reshape(-1, 1)
                kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
                labels = kmeans.fit_predict(X)
                for i in range(N):
                    cluster_idx = labels[i]
                    S_0[i, cluster_idx] = 0.6
                    if lambda_vals[i] < 0.2:
                        other_cluster = np.random.choice([c for c in range(K) if c != cluster_idx])
                        S_0[i, other_cluster] = 0.4
                    else:
                        S_0[i, cluster_idx] = 0.9
                        S_0[i, :] /= S_0[i, :].sum()
            else:  # balanced strategy
                # Balanced design: combine steering and consensus acceleration
                opinion_diffs = np.abs(x_0.reshape(-1, 1) - x_0)
                for i in range(N):
                    similar_indices = np.argsort(opinion_diffs[i])[:K]
                    similarities = 1 - opinion_diffs[i, similar_indices]
                    similarities = similarities / similarities.sum()
                    for idx, sim_idx in enumerate(similar_indices):
                        if sim_idx == i:
                            S_0[i, idx] = 0.6
                        else:
                            S_0[sim_idx, idx] += 0.2
                for i in high_opinion[:10]:
                    if lambda_vals[i] > 0.5:
                        neighbors = np.where(self.W[i] > 0)[0]
                        low_opinion_neighbors = [n for n in neighbors if n in low_opinion]
                        if low_opinion_neighbors:
                            for neighbor in low_opinion_neighbors[:2]:
                                main_community_i = np.argmax(S_0[i])
                                S_0[neighbor, main_community_i] = 0.5
            # Row-stochastic normalisation
            row_sums = S_0.sum(axis=1, keepdims=True)
            zero_rows = row_sums.flatten() == 0
            if zero_rows.any():
                S_0[zero_rows] = 1.0 / K
                row_sums = S_0.sum(axis=1, keepdims=True)
            S_0 = S_0 / row_sums
            # Add small random perturbation for robustness
            noise = np.random.uniform(0, 0.05, S_0.shape)
            S_0 = (1 - 0.05) * S_0 + 0.05 * noise
            S_0 = S_0 / S_0.sum(axis=1, keepdims=True)

        elif self.S_init_type == "worst":
            # Worst-case community structure: maximal opinion homogeneity within communities
            S_0 = np.zeros((N, K))
            sorted_indices = np.argsort(x_0)
            members_per_community = N // K
            for k in range(K):
                start_idx = k * members_per_community
                end_idx = (k + 1) * members_per_community if k < K - 1 else N
                community_members = sorted_indices[start_idx:end_idx]
                S_0[community_members, k] = 1.0
        elif self.S_init_type == "dirichlet":
            alpha = np.ones(K) * self.cfg.dirichlet_alpha
            S_0 = np.random.dirichlet(alpha, N)
        else:
            raise ValueError(f"Unknown S_init_type: {self.cfg.S_init_type}")

        self.S_initial = S_0

    def run_single(self):
        """
        Run a single MPC simulation from the initial conditions.

        The outer loop implements the Model Predictive Control (MPC) scheme
        . At each decision epoch t, the current state
        (opinions x_current and community structure S_current) is observed.
        The SCOPFA algorithm solves the rolling-horizon problem  over
        horizon H, and only the first-period intervention S_new is implemented.
        The process repeats until strong consensus (V < threshold) is reached
        or the maximum horizon T is exhausted.

        Performance metrics are computed on the fly:
            - μ(t)     : average opinion 
            - V(t)     : opinion variance 
            - AC  : Adjustment cost 
            - PB : Peer benefit 
            - PS : Peer share 
            - MG : Marginal gain 
        """
        solver = SCOPFA_Optimizer(self.N, self.K, self.W, self.V_lambda)
        x_current = self.x_initial
        S_current = self.S_initial

        # Print parameter settings (for reproducibility)
        print("=== Parameter Settings for Implementation ===")
        if self.network_type == 0:
            print("network type: Erdős-Rényi (p=0.1)")
        elif self.network_type == 1:
            print("network type: Watts-Strogatz (k=4, p=0.1)")
        elif self.network_type == 2:
            print("network type: Barabási-Albert (m=4)")
        elif self.network_type == 3:
            print("network type: Stochastic Block Model")
        else:
            print("network type: Random Regular (d=4)")
        print(f"network size: N={self.N}")
        print(f"#communities: K={self.K}")
        print(f"strategic anchor: μ_target={self.cfg.mu_target}")
        print(f"initial opinion distribution: μ(0)={np.mean(x_current):.4f}, V(0)={np.var(x_current):.4f}")
        print(f"loyalty distribution: λ_mean={np.mean(self.V_lambda):.4f}, "
              f"λ_std={np.std(self.V_lambda):.4f}, λ_min={np.min(self.V_lambda):.4f}, "
              f"λ_max={np.max(self.V_lambda):.4f}")
        print(f"max iterations of MPC: T={self.cfg.T}")
        print(f"strong_consensus_threshold: ε={self.cfg.strong_consensus_threshold}")
        print("=== Parameter Settings for Implementation ===")

        # Table header for metrics (as in Section 5.2.1)
        print(f"{'t':<4} {'μ(t)':<10} {'V(t)':<10} {'AC':<12} "
              f"{'PB':<12} {'PS':<12} {'MG':<12}")

        Cchurn = 0          # cumulative structural churn
        Λsocial = 0         # cumulative social learning benefit
        x_prev = x_current.copy()

        for t in range(self.cfg.T):
            # --- MPC step: solve rolling-horizon problem (19) ---
            # The solver returns an optimised sequence of community structures
            S_sequence, _, _ = solver.solve_silent(x_current, S_current)
            S_new = S_sequence[0]          # only the first intervention is implemented

            # Update cumulative structural churn (Frobenius norm squared)
            churn_step = np.linalg.norm(S_new - S_current, 'fro') ** 2
            Cchurn += churn_step

            # Apply the new community structure
            S_current = S_new
            # Evolve opinions one step according to Eq. (7)
            x_current = solver._simulate_step(x_current, S_current)

            mu_t = np.mean(x_current)
            V_t = np.var(x_current)

            # Compute social learning benefit for this step:
            # Λ_social_step = Δμ(t) - direct strategic pull
            # (based on decomposition in Theorem 1)
            direct_pull = self.V_lambda.T @ (self.cfg.mu_target * np.ones(self.N) - x_prev) / self.N
            Λsocial_step = mu_t - np.mean(x_prev) - direct_pull
            Λsocial += Λsocial_step

            # Social learning share η_social (fraction of total opinion movement from peer influence)
            ηsocial = Λsocial / (mu_t - np.mean(self.x_initial)) if mu_t != np.mean(self.x_initial) else 0.0
            # Efficiency = social learning benefit per unit structural disruption
            Efficiency = Λsocial / Cchurn if Cchurn > 0 else 0.0

            # Print current metrics
            print(f"{t+1:<4} {mu_t:<10.6f} {V_t:<10.6f} {Cchurn:<12.6f} {Λsocial:<12.6f} "
                  f"{ηsocial:<12.6f} {Efficiency:<12.6f}")

            x_prev = x_current.copy()

            # Stop if strong consensus is reached (V(t) < threshold, as in Lemma 1)
            if V_t < self.cfg.strong_consensus_threshold:
                break


if __name__ == "__main__":
    # Example: run MPC with N=100, random regular network, bimodal loyalty,
    # bimodal initial opinions, and soft departmentalisation initial structure.
    myframework = MPCFramework(N=100,
                               network_type=4,
                               lambda_distribution="bimodal",
                               x_init_distribution="bimodal",
                               S_init_type="soft_departmentalization")
    myframework.run_single()