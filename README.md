================================================================================
                    MPC-SCOPFA: ADAPTIVE GOVERNANCE OF STRATEGIC CONSENSUS
================================================================================

This repository implements the Model Predictive Control (MPC) framework with
Sequential Community Optimization via Pressure-Fixed Approximation (SCOPFA)
proposed in the paper:

  "A Model Predictive Control-Based Decision Support System for 
  Strategic Consensus Building in Organizations"

The code allows simulation of opinion dynamics in an organization, design of
dynamic community structures S(t), and steering of strategic consensus under
loyalty heterogeneity. It reproduces the numerical experiments 
of the paper and provides a toolkit for adaptive organizational governance.

================================================================================
TABLE OF CONTENTS
================================================================================

1. Overview
2. Code Structure
3. Dependencies
4. Quick Start
5. Detailed Usage
   5.1 Configuration
   5.2 Network Generation
   5.3 SCOPFA Optimizer
   5.4 MPC Framework
6. Reproducing Paper Experiments
7. Output and Metrics
8. License

================================================================================
1. OVERVIEW
================================================================================

The framework addresses the leader's fundamental paradox in strategic change:
steering the organization toward a new direction while maintaining cohesion.
Key features:

- Dual-regulator property (Theorems 1 and 3): community structure independently
  controls both the mean and variance of opinions.

- Loyalty-modulated opinion dynamics: each individual's update combines
  direct loyalty-driven pull (lambda_i * mu_target) and community-modulated
  social learning.

- Model Predictive Control (MPC): rolling-horizon optimization
  that adapts community design in closed-loop.

- SCOPFA algorithm: efficiently solves the non-convex MPC problem
  by alternating simulation, convex quadratic programming, and line search.

- Comprehensive evaluation metrics: consensus time, final
  alignment, Adjustment cost, Peer benefit, Peer share, and Marginal gain.

================================================================================
2. CODE STRUCTURE
================================================================================

.
├── config.py                 # All experimental parameters (network, loyalty, MPC)
├── Network.py                # Network generation (ER, WS, BA, SBM, random regular)
├── SCOPFA.py                 # SCOPFA_Optimizer class (core algorithm)
└── MPC_Framework.py          # MPCFramework class (outer MPC loop)

================================================================================
3. DEPENDENCIES
================================================================================

- Python >= 3.8
- NumPy
- NetworkX
- CVXPY (with OSQP solver)
- scikit-learn (only for some targeted initializations)

Install via pip:

  pip install numpy networkx cvxpy scikit-learn

================================================================================
4. QUICK START
================================================================================

Run a single MPC simulation with default parameters (N=100, random regular
network, bimodal loyalty, bimodal initial opinions, soft departmentalization):

  from MPC_Framework import MPCFramework

  framework = MPCFramework(N=100,
                           network_type=4,
                           lambda_distribution="bimodal",
                           x_init_distribution="bimodal",
                           S_init_type="soft_departmentalization")
  framework.run_single()

The console will print parameter settings and then a step-by-step table of
metrics (mu(t), V(t), Adjustment cost, Peer benefit, Peer share,
Marginal gain) until strong consensus is reached.

================================================================================
5. DETAILED USAGE
================================================================================

5.1 Configuration (config.py)

All tunable parameters are centralized in config.py. Important categories:

- Network: network_type, N, rr_d (degree for random regular), etc.
- MPC-SCOPFA: beta (strategic dial), rho (adjustment penalty), H (prediction
  horizon), T (max steps), epsilon (convergence tolerance).
- Loyalty distribution: lambda_distribution ("bimodal", "beta", "uniform",
  "constant") with associated parameters.
- Initial opinions: x_init_distribution ("bimodal", "normal", "uniform").
- Initial community structure: S_init_type ("soft_departmentalization",
  "targeted", "worst", etc.).

Modify the configuration file directly or pass overrides when creating the
MPCFramework instance.

5.2 Network Generation (Network.py)

Function generate_network(network_type, N, **kwargs) returns a NetworkX graph G
and a row-stochastic trust matrix W.

Supported types:

  network_type   Topology                    Default parameters (paper)
  ------------- --------------------------- ------------------------------
  0              Erdos-Renyi                 p=0.1
  1              Watts-Strogatz (small-world) k=4, p_rewire=0.1
  2              Barabasi-Albert (scale-free) m=4
  3              Stochastic Block Model      p_in=0.25, p_out=0.05, blocks=2
  4              Random Regular Graph        d=4 (used in Module II)

All functions accept a seed parameter for reproducibility.

5.3 SCOPFA Optimizer (SCOPFA.py)

Class SCOPFA_Optimizer implements the inner optimization loop for a single MPC
decision step.

Constructor parameters:
  N, K, W, V_lambda, beta, rho, H, mu_target, epsilon, I_max,
  ls_gamma, ls_c, max_ls_iters

Key method: solve(x_current, S_last) returns a sequence of H community matrices
S_seq, the final opinion vector after the horizon, and the objective value.
Use solve_silent() for quiet execution inside the MPC loop.

5.4 MPC Framework (MPC_Framework.py)

Class MPCFramework handles the outer MPC loop. It:
  - Generates network, loyalty, initial opinions, and initial S according to
    configuration.
  - In each time step t, calls SCOPFA_Optimizer.solve_silent() to get an
    optimized sequence, implements only the first step S_new, updates opinions
    via _simulate_step(), and computes cumulative metrics.
  - Stops when V(t) < strong_consensus_threshold (default 1e-3) or after T steps.

Method run_single() runs one realization and prints the metrics table.
To run multiple Monte Carlo runs, loop over different seeds or use the num_runs
parameter in config.py.

================================================================================
6. REPRODUCING PAPER EXPERIMENTS
================================================================================

The paper's numerical experiments can be reproduced by setting
the corresponding configuration parameters.

Analysis of Mechanisms:
  network_type=4 (d=4 regular)
  lambda_distribution="bimodal"
  x_init_distribution="bimodal"
  S_init_type in {"low_overlap", "high_overlap", "targeted"} (implemented via
  custom initialization).


Boundary Conditions:
  Vary beta, lambda_distribution, rho, K as described in Section 6.

Robustness Checks:
  Add noise to opinions/loyalty
  or increase N up to 10,000.

The config.py file already contains the default values used in the paper. To run a different loyalty distribution, simply change lambda_distribution to "beta" or "uniform".

================================================================================
7. OUTPUT AND METRICS
================================================================================

During execution, MPCFramework.run_single() prints a table with:

  Column       Description (see paper Section 5.2.1)
  ------------ ----------------------------------------------------------------
  t            Time step (starting from 1)
  mu(t)        Average opinion 
  V(t)         Opinion variance 
  AC       	   Adjustment cost = sum ||S(tau)-S(tau-1)||_F^2
  PB           Peer benefit (based on Theorem 1)
  PS    	   Peer share = Peer benefit / (mu(t)-mu(0))
  MG           Marginal gain=Peer benefit / Adjustment cost (for strategies with Adjustment cost > 0)

After the loop finishes, the final values of all metrics are available as
attributes of the MPCFramework instance (not printed by default but can be
collected for batch runs).

================================================================================
8. LICENSE
================================================================================

This code is provided for research and educational purposes. Please cite the
original paper if you use it in your work.

Citation:
  "A Model Predictive Control-Based Decision Support System for Strategic Consensus Building in
Organizations" (2026) – authors as listed in the manuscript.

For questions or issues, please contact the authors.