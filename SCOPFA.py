import numpy as np
import cvxpy as cp
import time

class SCOPFA_Optimizer:
    def __init__(self, N, K, W, V_lambda, beta=0.6, rho=0.5, H=5, mu_target=1, epsilon=1e-3, I_max=30, ls_gamma=0.5, ls_c=1e-4, max_ls_iters=20):
        """
        Initialize the optimizer.

        Parameters:
        - N: number of nodes
        - K: number of communities
        - W: static trust/adjacency matrix (row-stochastic)
        - V_lambda: loyalty vector (N,), range [0,1]
        - beta: strategic dial [-1, 1] (1=Steering, -1=Consensus)
        - rho: adjustment penalty coefficient
        - H: prediction horizon (rolling horizon)
        - mu_target: strategic target
        - epsilon: convergence threshold for community structure sequence
        - I_max: maximum number of SCOPFA iterations
        - ls_gamma: line search scaling factor for Armijo condition
        - ls_c: line search parameter for Armijo condition
        - max_ls_iters: maximum line search iterations
        """
        self.N = N
        self.K = K
        self.W = W
        self.V_lambda = np.array(V_lambda)
        self.beta = beta
        self.rho = rho
        self.H = H
        self.mu_target = mu_target
        self.epsilon = epsilon
        self.I_max = I_max
        self.ls_c = ls_c
        self.ls_gamma = ls_gamma
        self.max_ls_iters = max_ls_iters
        # Pre-computed matrix: (I - Lambda)
        self.L_mat = np.diag(1.0 - self.V_lambda)  # (I - Lambda)

    def _compute_P_matrix(self, S):
        """
        Compute the community-modulated influence matrix P(t) (Eq. 5 & 6).
        P = W ∘ (S S^T) + I - diag((W ∘ (S S^T)) 1)
        """
        M = S @ S.T                     # community overlap matrix
        W_M = self.W * M
        row_sums = np.sum(W_M, axis=1)
        # Set diagonal to 1 - (sum of off-diagonal entries)
        # Note: W has zero diagonal, so row_sums is already the sum of off-diagonals
        P = W_M + np.diag(1.0 - row_sums)
        return P

    def _simulate_step(self, x_curr, S_curr):
        """
        Perform one step of opinion dynamics (Eq. 7):
        x(t+1) = Λ 1 μ_target + (I - Λ) P(t) x(t)

        Parameters
        ----------
        x_curr : ndarray
            Current opinion vector
        S_curr : ndarray
            Current community structure
        """
        P = self._compute_P_matrix(S_curr)

        # Term 1: direct loyalty-driven pull
        term1 = self.V_lambda * self.mu_target

        # Term 2: community-modulated social learning (discounted by loyalty)
        # (I - Lambda) @ P @ x
        term2 = self.L_mat @ (P @ x_curr)
        x_next = term1 + term2
        return x_next

    def _compute_pressure_matrices(self, x_current):
        """
        Compute the pressure matrices D^λ and Q^λ (Def 1 & 2, Eq. 9, 13)
        and the scaled coordination matrix Ξ (Eq. 17).
        """
        mu_current = np.mean(x_current)

        # 1. centered opinions z
        z = x_current - mu_current
        Z_mat = np.diag(z)

        # 2. auxiliary matrix D(t) with entries D_ij = W_ij (z_j - z_i)
        z_col = z.reshape(-1, 1)
        z_diff = z_col.T - z_col        # z_j - z_i
        D_raw = self.W * z_diff         # D(t)

        # 3. compute D^λ (Eq. 10): 0.5 * (L D + D^T L)
        # L is diagonal (1-λ)
        L_D = self.L_mat @ D_raw
        D_lambda = 0.5 * (L_D + L_D.T)

        # 4. compute Q^λ (Eq. 14): 0.5 * (Z L D + D^T L Z)
        ZL_D = Z_mat @ L_D
        Q_lambda = 0.5 * (ZL_D + ZL_D.T)

        # 5. scaling (Eq. 16)
        D_tilde = (1.0 / self.N) * D_lambda
        Q_tilde = (2.0 / self.N) * Q_lambda

        # 6. coordination matrix Ξ (Eq. 17)
        # Ξ = [(β+1)/2] D_tilde + [(β-1)/2] Q_tilde
        coef_D = (self.beta + 1.0) / 2.0
        coef_Q = (self.beta - 1.0) / 2.0
        Xi = coef_D * D_tilde + coef_Q * Q_tilde
        return Xi

    def _calculate_total_objective(self, x_current, S_last, S_seq):
        """
        Compute the full MPC objective function value J_H (Eq. 18/19)
        to be maximized.

        Note: Xi depends on x(t), and x(t) depends on S(t).
        Therefore we must re-simulate the entire process to evaluate the true objective.
        """
        H = len(S_seq)
        Social_learning_benefit = 0.0
        Cumulative_penalty = 0.0

        for tau in range(H):
            # Compute Xi at current state
            Xi = self._compute_pressure_matrices(x_current)

            # 1. social learning benefit: tr(S^T Ξ S)
            S_tau = S_seq[tau]
            Social_learning_benefit_per_step = np.trace(S_tau.T @ Xi @ S_tau)
            Social_learning_benefit += Social_learning_benefit_per_step

            # 2. adjustment cost penalty
            diff = S_tau - S_last
            penalty_per_step = (self.rho / (2 * self.N)) * (np.linalg.norm(diff, 'fro') ** 2)
            Cumulative_penalty += penalty_per_step

            # Simulate next step
            x_current = self._simulate_step(x_current, S_tau)
            S_last = S_tau

        J_total = Social_learning_benefit - Cumulative_penalty
        return J_total, Social_learning_benefit, Cumulative_penalty, x_current

    def _calculate_approx_objective(self, S_last, S_seq, Xi_list, S_k_seq):
        """
        Compute the approximate objective J_tilde used for the Armijo condition (line search).

        Key correction: use the linearized approximation (Eq. 20):
        tr(S^T Ξ S) ≈ 2 * tr(S^T Ξ S_k) - tr(S_k^T Ξ S_k)
        instead of the full quadratic form.

        Parameters:
        - S_seq: candidate community structure sequence (S)
        - S_last: previous structure (for penalty)
        - Xi_list: list of fixed pressure matrices
        - S_k_seq: linearization point (S^(k))
        """
        H = len(S_seq)
        total_val = 0.0

        for tau in range(H):
            Xi = Xi_list[tau]
            S_tau = S_seq[tau]       # variable S
            S_k = S_k_seq[tau]       # expansion point S^(k)

            # Term 1: linearized trace (approximation)
            # Eq. 20: tr(S^T Ξ S) ≈ 2 tr(S^T Ξ S^(k)) - tr(S^(k)^T Ξ S^(k))
            linear_part = 2.0 * np.trace(S_tau.T @ Xi @ S_k)
            const_part = np.trace(S_k.T @ Xi @ S_k)
            approx_trace = linear_part - const_part

            # Term 2: penalty (kept as convex quadratic)
            diff = S_tau - S_last
            penalty = (self.rho / (2 * self.N)) * (np.linalg.norm(diff, 'fro') ** 2)

            total_val += (approx_trace - penalty)
            S_last = S_tau

        return total_val

    def _solve_qp_phase(self, S_last, S_seq_curr, Xi_list):
        """
        Phase 2: Solve the convex quadratic program (QP).
        Based on Eq. 21 (linearization of trace).

        Maximize Σ [ 2*tr(S^T Xi S_curr) - penalty ]
        Subject to constraints.
        """
        S_vars = [cp.Variable((self.N, self.K), nonneg=True) for _ in range(self.H)]

        obj_expr = 0
        constraints = []

        for tau in range(self.H):
            Xi = Xi_list[tau]
            S_k = S_seq_curr[tau]   # current S for linearization

            # Linearized trace term: tr(S(τ)^T Ξ S(τ)) ≈ 2 tr(S(τ)^T Ξ S_k) - const
            # We keep only the term containing variable S(τ)
            grad_trace = 2 * (Xi @ S_k)
            linear_trace_term = cp.trace(S_vars[tau].T @ grad_trace)

            # Penalty term
            if tau == 0:
                diff = S_vars[tau] - S_last
            else:
                diff = S_vars[tau] - S_vars[tau - 1]
            penalty_term = (self.rho / (2 * self.N)) * cp.sum_squares(diff)

            # Accumulate objective (maximization)
            obj_expr += (linear_trace_term - penalty_term)

            # Constraints
            # 1. Row stochastic (rows sum to 1)
            constraints.append(cp.sum(S_vars[tau], axis=1) == 1)
            # 2. Element <= 1 (non-negativity already enforced by nonneg=True)
            constraints.append(S_vars[tau] <= 1)

        prob = cp.Problem(cp.Maximize(obj_expr), constraints)

        try:
            prob.solve(solver=cp.OSQP, verbose=False)
        except cp.SolverError:
            return None

        if prob.status not in ["optimal", "optimal_inaccurate"]:
            return None

        # Extract results and project to simplex (guard against numerical errors)
        S_hat = []
        for tau in range(self.H):
            val = S_vars[tau].value
            val = np.clip(val, 0, 1)
            row_sums = val.sum(axis=1, keepdims=True)
            val = val / row_sums
            S_hat.append(val)

        return S_hat

    def solve(self, x_current, S_last):
        """
        Main solving loop (for one MPC decision step).
        """
        # Initialize S sequence (warm start)
        S_seq = [S_last.copy() for _ in range(self.H)]

        # Initial objective value
        J_current, _, _, _ = self._calculate_total_objective(x_current, S_last, S_seq)

        print(f"{'Iter':<5} {'J_real':<12} {'dJ':<12} {'Max_dS':<10} {'Alpha':<8}")
        print("-" * 65)

        for k in range(self.I_max):
            # === Phase 1: Simulation & Pressure Matrices ===
            x_sim = x_current.copy()
            Xi_list = []

            # Simulate over prediction horizon and compute pressure matrices at each step
            for tau in range(self.H):
                Xi = self._compute_pressure_matrices(x_sim)
                Xi_list.append(Xi)
                # Advance state
                x_sim = self._simulate_step(x_sim, S_seq[tau])

            # === Phase 2: Convex Optimization (QP) ===
            # Obtain candidate direction S_hat
            S_hat = self._solve_qp_phase(S_last, S_seq, Xi_list)

            if S_hat is None:
                print("QP Solver Failed.")
                break

            # Compute candidate direction Delta S
            Delta_S = [S_hat[tau] - S_seq[tau] for tau in range(self.H)]

            # Compute approximate gain of S_hat (for line search condition)
            J_tilde_curr = self._calculate_approx_objective(S_last, S_seq, Xi_list, S_k_seq=S_seq)
            J_tilde_hat = self._calculate_approx_objective(S_last, S_hat, Xi_list, S_k_seq=S_seq)
            predicted_gain = J_tilde_hat - J_tilde_curr

            # === Phase 3: Line Search ===
            alpha = 1.0
            S_next = S_hat
            J_next = -np.inf

            # Armijo condition (for maximization):
            # J(S + a*dS) >= J(S) + c * a * (J_tilde(S_hat) - J_tilde(S))

            found_step = False
            for ls_iter in range(self.max_ls_iters):
                # Construct candidate S
                S_cand = []
                for tau in range(self.H):
                    S_temp = S_seq[tau] + alpha * Delta_S[tau]
                    # Project back to feasible set
                    S_temp = np.clip(S_temp, 0, 1)
                    S_temp = S_temp / S_temp.sum(axis=1, keepdims=True)
                    S_cand.append(S_temp)

                # Compute true J
                J_cand, _, _, _ = self._calculate_total_objective(x_current, S_last, S_cand)

                # Check Armijo condition
                target_improvement = self.ls_c * alpha * predicted_gain
                if J_cand >= J_current + target_improvement:
                    S_next = S_cand
                    J_next = J_cand
                    found_step = True
                    break

                alpha *= self.ls_gamma

            if not found_step:
                # If line search fails, conservative strategy: do not update and exit (treat as converged)
                print(f"{k+1:<5} {J_current:<12.4f} 0.0000       0.0000     0.0000")
                break

            # === Update & Check Convergence ===
            # Compute change in S
            max_dS = 0.0
            for tau in range(self.H):
                diff = np.linalg.norm(S_next[tau] - S_seq[tau], 'fro')
                max_dS = max(max_dS, diff)

            dJ = J_next - J_current

            print(f"{k+1:<5} {J_next:<12.4f} {dJ:<12.4f} {max_dS:<10.4f} {alpha:<8.4f}")

            S_seq = S_next
            J_current = J_next

            # Normalized convergence check
            if (1.0 / self.N) * max_dS < self.epsilon:
                print("Converged.")
                break

        # Compute final results for return
        J_real_final, coord_gain, adj_cost, x_final = self._calculate_total_objective(x_current, S_last, S_seq)

        # Compute approximate objective using last Xi_list
        J_approx_final = self._calculate_approx_objective(S_last, S_seq, Xi_list, S_k_seq=S_seq)

        # Update interface variables
        self.last_iter_count = k + 1
        self.last_real_obj = J_real_final
        self.last_approx_obj = J_approx_final

        return S_seq, x_final, J_real_final

    def solve_silent(self, x_current, S_last):
        """
        Silent mode solving (for MPC loop).

        No console output, returns only the optimized S sequence.
        """
        # Initialize S sequence (warm start)
        S_seq = [S_last.copy() for _ in range(self.H)]

        # Initial objective value
        J_current, _, _, _ = self._calculate_total_objective(x_current, S_last, S_seq)

        for k in range(self.I_max):
            # === Phase 1: Simulation & Pressure Matrices ===
            x_sim = x_current.copy()
            Xi_list = []

            for tau in range(self.H):
                Xi = self._compute_pressure_matrices(x_sim)
                Xi_list.append(Xi)
                x_sim = self._simulate_step(x_sim, S_seq[tau])

            # === Phase 2: Convex Optimization (QP) ===
            S_hat = self._solve_qp_phase(S_last, S_seq, Xi_list)

            if S_hat is None:
                break

            # Compute candidate direction Delta S
            Delta_S = [S_hat[tau] - S_seq[tau] for tau in range(self.H)]

            # Compute approximate gain of S_hat
            J_tilde_curr = self._calculate_approx_objective(S_last, S_seq, Xi_list, S_k_seq=S_seq)
            J_tilde_hat = self._calculate_approx_objective(S_last, S_hat, Xi_list, S_k_seq=S_seq)
            predicted_gain = J_tilde_hat - J_tilde_curr

            # === Phase 3: Line Search ===
            alpha = 1.0
            S_next = S_hat
            J_next = -np.inf

            found_step = False
            for ls_iter in range(self.max_ls_iters):
                S_cand = []
                for tau in range(self.H):
                    S_temp = S_seq[tau] + alpha * Delta_S[tau]
                    S_temp = np.clip(S_temp, 0, 1)
                    S_temp = S_temp / S_temp.sum(axis=1, keepdims=True)
                    S_cand.append(S_temp)

                J_cand, _, _, _ = self._calculate_total_objective(x_current, S_last, S_cand)

                target_improvement = self.ls_c * alpha * predicted_gain
                if J_cand >= J_current + target_improvement:
                    S_next = S_cand
                    J_next = J_cand
                    found_step = True
                    break

                alpha *= self.ls_gamma

            if not found_step:
                break

            # === Update & Check Convergence ===
            max_dS = 0.0
            for tau in range(self.H):
                diff = np.linalg.norm(S_next[tau] - S_seq[tau], 'fro')
                max_dS = max(max_dS, diff)

            S_seq = S_next
            J_current = J_next

            if (1.0 / self.N) * max_dS < self.epsilon:
                break

        # Update interface variables
        self.last_iter_count = k + 1

        # Compute final objective values
        J_real_final, coord_gain, adj_cost, x_final = self._calculate_total_objective(x_current, S_last, S_seq)
        J_approx_final = self._calculate_approx_objective(S_last, S_seq, Xi_list, S_k_seq=S_seq)

        self.last_real_obj = J_real_final
        self.last_approx_obj = J_approx_final

        return S_seq, x_final, J_real_final
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    

# ==========================================
# Example run (using Karate Club dataset)
# ==========================================
if __name__ == "__main__":
    import networkx as nx
    
    # 1. Setup
    np.random.seed(42)
    G = nx.karate_club_graph()
    N = len(G.nodes)
    K = 2 # 2 communities
    
    # Build adjacency matrix W (row normalized)
    A = nx.to_numpy_array(G)
    np.fill_diagonal(A, 0) # ensure no self-loops
    degrees = A.sum(axis=1)
    # Handle isolated nodes (not present in Karate club)
    degrees[degrees == 0] = 1
    W = A / degrees[:, np.newaxis]
    
    # 2. Initialize parameters (based on paper Table B.1)
    beta = 0.6       #steering-oriented
    rho = 0.5        #adjustment cost
    H = 5            #prediction horizon
    mu_target = 1.0  #target opinion
    
    # Random initial state
    x_current = np.random.rand(N)
    S_last = np.random.rand(N, K)
    S_last = S_last / S_last.sum(axis=1, keepdims=True)
    
    
    # Assume some nodes have high loyalty, others low
    V_lambda = np.random.beta(2, 5, N) # distribution skewed toward low loyalty
    
    print(f"=== SCOPFA Experiment (N={N}, K={K}, H={H}) ===")
    print(f"Beta={beta}, Rho={rho}, Target={mu_target}")
    print(f"Avg Loyalty={np.mean(V_lambda):.4f}")
    
    # 3. Run SCOPFA (Standard)
    print("\n--- Running SCOPFA  ---")
    opt_std = SCOPFA_Optimizer(N, K, W, V_lambda)
    start_t = time.time()
    S_res_std, x_fin_std, J_std = opt_std.solve(x_current, S_last)
    print(f"Running Time: {time.time()-start_t:.4f}s")
    print(f"Final Mean Opinion: {np.mean(x_fin_std):.4f}")
    
    print(f"Obj value: {J_std:.6f}")
