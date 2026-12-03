import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

def create_ring_topology(num_states=128):
    """
    Creates an adjacency matrix for a 1D Ring Gridworld environment.
    Each state connects to its left and right neighbors.
    """
    A = np.zeros((num_states, num_states))
    for i in range(num_states):
        A[i, (i + 1) % num_states] = 1
        A[i, (i - 1) % num_states] = 1
    return A

def compute_lazy_random_walk(A):
    """
    Computes the lazy random walk diffusion operator: P = 0.5 * (I + D^-1 * A)
    """
    degrees = np.sum(A, axis=1)
    D_inv = np.diag(1.0 / degrees)
    P_rw = D_inv @ A
    I = np.eye(A.shape[0])
    # Lazy random walk ensures positive eigenvalues and prevents oscillations
    P_lazy = 0.5 * (I + P_rw) 
    return P_lazy

def construct_diffusion_wavelets(P, num_levels=4):
    """
    Constructs multiscale diffusion wavelets (Psi) and scaling functions (Phi).
    Uses the classical dyadic framework: Psi_j = P^(2^(j-1)) - P^(2^j)
    """
    N = P.shape[0]
    wavelet_dict = {}
    
    # Base level (j=0)
    I = np.eye(N)
    P_current = P.copy()
    wavelet_dict['Psi_0'] = I - P_current
    
    # Construct dyadic scales
    for j in range(1, num_levels + 1):
        P_next = np.linalg.matrix_power(P_current, 2) # P^(2^j)
        # The wavelet captures the details lost going from scale j-1 to j
        wavelet_dict[f'Psi_{j}'] = P_current - P_next
        P_current = P_next
        
    wavelet_dict[f'Phi_{num_levels}'] = P_current
    return wavelet_dict

# --- Experiment Execution ---
np.random.seed(42)
num_states = 128
num_levels = 4

# 1. Initialize environment topology & diffusion mechanics
A = create_ring_topology(num_states)
P = compute_lazy_random_walk(A)
wavelets = construct_diffusion_wavelets(P, num_levels=num_levels)

# 2. Define a Sharp, Localized Value Function (Discontinuity)
# This simulates an RL Value function with a sudden cliff/goal transition.
true_value_function = np.zeros(num_states)
true_value_function[40:55] = 2.0   # A local plateau
true_value_function[55:75] = -1.0  # A sharp negative cliff
true_value_function[90:95] = 4.0   # A sharp spike (Goal reward state)

# 3. Compile the Dictionary Matrix (All basis vectors across scales)
# Combine Scaling functions (Phi) and Wavelets (Psi)
Phi_target = wavelets[f'Phi_{num_levels}']
Psi_combined = [wavelets[f'Psi_{j}'] for j in range(num_levels + 1)]
Dictionary = np.hstack([Phi_target] + Psi_combined)

# 4. Project Value Function into Diffusion Wavelet Space (Approximation)
# Linear least squares projection onto our compact, multiscale basis
weights, residuals, rank, s = np.linalg.lstsq(Dictionary, true_value_function, rcond=None)
approximated_value_function = Dictionary @ weights

# 5. Evaluate Reconstruction Performance
reconstruction_error = np.linalg.norm(true_value_function - approximated_value_function)
print(f"--- Experiment Metrics ---")
print(f"Total Diffusion Wavelet Basis Vectors Compiled: {Dictionary.shape[1]}")
print(f"Value Function L2 Reconstruction Error: {reconstruction_error:.6e}\n")

# 6. Plotting the Metrics and Multi-Scale Localization
fig, axes = plt.subplots(3, 1, figsize=(10, 12))

# Top Plot: Target vs Approximated Value Function
axes[0].plot(true_value_function, 'k-', linewidth=2.5, label='True Value Function V(s)')
axes[0].plot(approximated_value_function, 'r--', linewidth=2, label='Diffusion Wavelet Approximation')
axes[0].set_title('Value Function Approximation under Topological Discontinuities', fontsize=12)
axes[0].set_xlabel('State Space Index')
axes[0].set_ylabel('Value Amount')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Middle Plot: Micro-level localization (Fine Scale Details)
axes[1].plot(wavelets['Psi_1'][:, 45], color='blue', label='Psi_1 (Fine scale details at State 45)')
axes[1].plot(wavelets['Psi_2'][:, 45], color='orange', label='Psi_2 (Mid-fine details at State 45)')
axes[1].set_title('Spatial Localization of Fine Diffusion Wavelets', fontsize=12)
axes[1].set_xlabel('State Space Index')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Bottom Plot: Macro-level localization (Coarse Scale Geometric Trends)
axes[2].plot(wavelets[f'Psi_{num_levels}'][:, 45], color='purple', label=f'Psi_{num_levels} (Coarse Scale Wavelet)')
axes[2].plot(wavelets[f'Phi_{num_levels}'][:, 45], color='green', label=f'Phi_{num_levels} (Global Trend Scaling Vector)')
axes[2].set_title('Spatial Extent of Coarse Scale Scaling and Dilations', fontsize=12)
axes[2].set_xlabel('State Space Index')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
