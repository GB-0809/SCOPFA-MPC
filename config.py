"""
================================================================================
MPC Experiment Configuration File
================================================================================
Unified management of all experimental parameters, following the paper's settings.
================================================================================
"""
import random
import time
import math

# ==========================================
# Experiment Control Parameters
# ==========================================
seed = random.seed(time.time_ns())           # random seed
num_runs = 50               # number of independent runs (paper: 50)
strong_consensus_threshold = 1e-3

# ==========================================
# Network Parameters
# ==========================================
# Paper experimental settings:
# - N = 100 members
# - K = 4 communities
# - Static influence network W: d=4 random regular graph (maximally symmetric topology)

network_type = 4            # network type: 0=ER, 1=WS, 2=BA, 3=SBM, 4=Random-Regular
                            # Paper Module II: uses d=4 random regular graph
                            # Use network_type=4 (Random-Regular, d=4)
                            # or network_type=1 (Watts-Strogatz, k=4, p=0) as approximation
N = 100                     # number of nodes (paper Module II: 100)

# Erdős-Rényi parameters
er_p = 0.1                  # connection probability

# Watts-Strogatz parameters
# Paper Module II: d=4 random regular graph
# Using WS(k=4, p=0) generates a 4-regular graph
ws_k = 4                    # number of neighbours (paper Module II: d=4)
ws_p_rewire = 0.1           # rewiring probability (0 = regular graph, paper Module II setting)

# Barabási-Albert parameters
ba_m = 4                    # number of edges for new node

# SBM parameters
sbm_p_in = 0.25             # intra-community connection probability
sbm_p_out = 0.05            # inter-community connection probability
sbm_num_blocks = 2          # number of SBM blocks

# Random Regular Graph parameters
rr_d = 4                    # node degree (paper Module II: d=4)
                            # each node has exactly d neighbours

# ==========================================
# SCOPFA Core Parameters
# ==========================================
# Paper Module II experimental settings:
# - K = 4 communities
# - β = 0.5, δ = 0.1 (inertia parameter)
# - ρ = 0.5 (adjustment cost)
# - H = 5 (prediction horizon, MPC-SCOPFA)

K = math.floor(math.sqrt(N) / 2)            # number of communities (paper Module II: 4)
                            # typical range [√N/2, √N], for N=100: K ∈ [5, 10]

beta = 0.6                  # β: strategic dial (paper Module II: 0)  range -1 to 1
                            # β=1: Steering (opinion alignment)
                            # β=-1: Consensus (consensus building)
                            # β=0: balanced

mu_target = 1.0             # μ_target: target average opinion (paper Module II: 1.0)

rho = 0.5                   # ρ: adjustment cost penalty (paper Module II: 0.5)  range 0-1
                            # range [0.1, 1.0]
                            # higher ρ favours gradual adjustments
                            # lower ρ allows more aggressive restructuring

delta = 0                   # δ: single-step change limit (paper Module II: 0.1) range 0.05-0.20
                            # higher δ allows fast reconfiguration
                            # lower δ respects organisational inertia

H = 5                       # H: prediction horizon (paper Module II: 5 for MPC-SCOPFA)
                            # range [5, 10] periods
                            # represents the leader's strategic foresight depth

epsilon = 1e-4              # ε: convergence tolerance
                            # range [10^-4, 10^-6]
                            # 10^-4: routine decisions
                            # 10^-6: irreversible interventions

max_iters = 20              # I_max: maximum number of iterations
                            # empirical tests show convergence within 15-30 iterations

# ==========================================
# SCOPFA Loyalty Parameters (Λ)
# ==========================================
# Paper Module II experimental settings: bimodal distribution
# - 10% high-loyalty advocates: λ ~ U(0.85, 0.95)
# - 90% low-loyalty members: λ ~ U(0.05, 0.21)

lambda_distribution = "bimodal"  # loyalty distribution type: "bimodal", "beta", "uniform", "constant"
                                 # "bimodal": paper Module II setting (recommended)
                                 # "beta": flexible control of mean and variance
                                 # "uniform": uniform distribution [0,1]
                                 # "constant": all nodes share same loyalty

# Bimodal distribution parameters (paper Module II)
lambda_bimodal_advocate_ratio = 0.1      # proportion of high-loyalty advocates (paper: 10%)
lambda_bimodal_advocate_low = 0.85       # lower bound for advocates (paper: 0.85)
lambda_bimodal_advocate_high = 0.95      # upper bound for advocates (paper: 0.95)
lambda_bimodal_member_low = 0.00         # lower bound for ordinary members (paper: 0.00)
lambda_bimodal_member_high = 0.20        # upper bound for ordinary members (paper: 0.20)

# Uniform distribution parameters (used when lambda_distribution="uniform")
lambda_uniform_low = 0.7    # lower bound for uniform distribution
lambda_uniform_high = 0.9   # upper bound for uniform distribution

# Beta distribution parameters (used when lambda_distribution="beta")
lambda_mean = 0.1           # mean loyalty
                            # lower values (0.2-0.4): individuals more susceptible to social influence
                            # higher values (0.6-0.8): individuals more attached to own views

lambda_std = 0.15           # standard deviation of loyalty
                            # controls heterogeneity of loyalty among individuals

# Constant loyalty (used when lambda_distribution="constant")
lambda_constant = 0.05      # constant loyalty value

# ==========================================
# SLS-SCOPFA Line Search Parameters (paper Table B.1)
# ==========================================
gamma = 0.9                 # γ: step size reduction factor
                            # standard value, balances sufficient decrease and computational efficiency
c = 1e-4                    # c: Armijo condition parameter
                            # standard value, ensures monotonic improvement for SLS-SCOPFA
max_ls_iters = 20           # maximum line search iterations

# ==========================================
# Baseline Parameters (retained for compatibility)
# ==========================================
p_random = 0.1              # adjustment probability for Periodic Random baseline (paper: 0.1)

# ==========================================
# MPC Parameters
# ==========================================
T = 50                      # T: maximum number of MPC steps
                            # paper Module II: T=100 (for evaluation)
                    

# ==========================================
# Convergence Criteria
# ==========================================
# Paper Module II definitions:
# - strong consensus: V(t) < 10^-3
# - consensus speed T_consensus = min{t | V(t) < 10^-3}

consensus_threshold = 1e-3  # strong consensus threshold (paper Module II)



# ==========================================
# Initialisation Parameters
# ==========================================
# Paper Module II experimental settings:
# - initial opinions x(0): bimodal distribution
#   * 50% of members with opinions in [0.7, 0.9] (aligned with target μ_target=1)
#   * 50% of members with opinions in [0.1, 0.3] (resistant)
# - initial community structure S(-1): soft departmentalisation scheme
#   * each member randomly assigned to a primary department, receiving α=0.8 affiliation strength
#   * remaining 0.2 distributed equally among the other K-1 communities

x_init_distribution = "bimodal"  # initial opinion distribution: "bimodal", "normal", "uniform"
                                 # "bimodal": paper Module II setting
                                 # "normal": normal distribution
                                 # "uniform": uniform distribution

# Bimodal initial opinion parameters (paper Module II)
x_init_bimodal_aligned_ratio = 0.5       # proportion of members aligned with target (paper: 50%)
x_init_bimodal_aligned_low = 0.7         # lower bound for aligned members (paper: 0.7)
x_init_bimodal_aligned_high = 0.9        # upper bound for aligned members (paper: 0.9)
x_init_bimodal_resistant_low = 0.1       # lower bound for resistant members (paper: 0.1)
x_init_bimodal_resistant_high = 0.3      # upper bound for resistant members (paper: 0.3)

# Normal distribution parameters (used when x_init_distribution="normal")
x_init_mean = 0.5           # mean initial opinion
x_init_std = 0.15           # standard deviation of initial opinion

# Initial community structure parameters
S_init_type = "soft_departmentalisation"       # initialisation type:
                            # "uniform": uniform distribution [1/K, ..., 1/K] (structureless baseline)
                            # "hard_random": hard assignment, each member randomly belongs to one community
                            # "soft_departmentalisation": soft departmentalisation (paper Module II standard)
                            # "targeted": optimised targeted design (based on network, opinions, loyalty)
                            # "worst": worst-case community structure (maximises opinion homogeneity)
                            # "dirichlet": symmetric Dirichlet distribution

# Soft departmentalisation parameters (used when S_init_type="soft_departmentalisation")
S_init_primary_strength = 0.8             # primary department affiliation strength α (paper: 0.8)

# Dirichlet distribution parameters (used when S_init_type="dirichlet")
dirichlet_alpha = 1.0                     # Dirichlet parameter (symmetric)

# Targeted design parameters (used when S_init_type="targeted")
S_targeted_strategy = "balanced"          # strategy: "balanced", "opinion_polarisation", "consensus_acceleration"
                                          # "balanced": balanced strategy (recommended)
                                          # "opinion_polarisation": maximise opinion diversity within communities
                                          # "consensus_acceleration": accelerate consensus formation

# ==========================================
# Output Settings
# ==========================================
output_dir = "results"      # output directory