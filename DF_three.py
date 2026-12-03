import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

def create_three_room_gridworld(room_size=7):
    """
    Creates a 3-room gridworld topology.
    Rooms are laid out horizontally. 
    Room 1 (left), Room 2 (center), Room 3 (right).
    Connected by two narrow doorways.
    """
    # Grid Dimensions: Height = room_size, Width = 3 * room_size
    height = room_size
    width = room_size * 3
    
    # Grid tracking matrix: -1 for walls, integers >= 0 for valid state IDs
    grid_map = -1 * np.ones((height, width), dtype=int)
    
    state_id = 0
    state_coords = {}
    
    # Populate valid room states
    for r in range(3): # 3 rooms
        for y in range(height):
            for x in range(room_size):
                global_x = r * room_size + x
                grid_map[y, global_x] = state_id
                state_coords[state_id] = (y, global_x)
                state_id += 1
                
    num_states = state_id
    A = np.zeros((num_states, num_states))
    
    # Connect neighbors (Up, Down, Left, Right)
    for s_id in range(num_states):
        y, x = state_coords[s_id]
        # Check standard 4-connected movements
        for dy, dx in [(-1,0), (1,0), (0,-1), (0,1)]:
            ny, nx = y + dy, x + dx
            if 0 <= ny < height and 0 <= nx < width:
                neighbor_id = grid_map[ny, nx]
                if neighbor_id != -1:
                    A[s_id, neighbor_id] = 1
                    
    # Inject Topological Bottlenecks (Disconnect rooms except at narrow doorways)
    # Doorway 1 (between room 1 and 2) at middle row
    # Doorway 2 (between room 2 and 3) at middle row
    mid_row = room_size // 2
    
    for y in range(height):
        if y != mid_row:
            # Wall between Room 1 and Room 2
            s1 = grid_map[y, room_size - 1]
            s2 = grid_map[y, room_size]
            A[s1, s2] = 0
            A[s2, s1] = 0
            
            # Wall between Room 2 and Room 3
            s3 = grid_map[y, (2 * room_size) - 1]
            s4 = grid_map[y, 2 * room_size]
            A[s3, s4] = 0
            A[s4, s3] = 0
            
    return A, num_states, grid_map, state_coords

def compute_lazy_random_walk(A):
    """Computes stable lazy diffusion matrix: P = 0.5 * (I + D^-1 * A)"""
    degrees = np.sum(A, axis=1)
    D_inv = np.diag(1.0 / degrees)
    P_rw = D_inv @ A
    P_lazy = 0.5 * (np.eye(A.shape[0]) + P_rw)
    return P_lazy

def construct_diffusion_wavelets(P, num_levels=4):
    """Constructs multiscale dyadic diffusion wavelets dictionary."""
    N = P.shape[0]
    wavelet_dict = {}
    P_current = P.copy()
    
    wavelet_dict['Psi_0'] = np.eye(N) - P_current
    for j in range(1, num_levels + 1):
        P_next = np.linalg.matrix_power(P_current, 2) # Dyadic step P^(2^j)
        wavelet_dict[f'Psi_{j}'] = P_current - P_next
        P_current = P_next
        
    wavelet_dict[f'Phi_{num_levels}'] = P_current
    return wavelet_dict

# --- Run 3-Room Experiment ---
np.random.seed(42)
room_size = 7
A, num_states, grid_map, state_coords = create_three_room_gridworld(room_size)
P = compute_lazy_random_walk(A)
num_levels = 4
wavelets = construct_diffusion_wavelets(P, num_levels=num_levels)

# Create a challenging Value Function with high discontinuity over doorways
# Room 1: Low values, Room 2: Medium Plateau, Room 3: High value peak + deep sinkhole
true_value_function = np.zeros(num_states)
for s_id in range(num_states):
    y, x = state_coords[s_id]
    if x < room_size: 
        true_value_function[s_id] = 1.0     # Room 1 uniform floor
    elif room_size <= x < 2 * room_size:
        true_value_function[s_id] = 5.0     # Room 2 jump
    else:
        true_value_function[s_id] = 10.0    # Room 3 base
        
# Inject local specific spikes/rewards inside the environments
sinkhole_id = grid_map[1, 2 * room_size + 2]
goal_id = grid_map[room_size - 2, 3 * room_size - 2]
true_value_function[sinkhole_id] = -5.0     # Sudden Trap in Room 3
true_value_function[goal_id] = 20.0         # Ultimate Goal in Room 3

# Compile Dictionary and Approximate via Linear Projection
Phi_target = wavelets[f'Phi_{num_levels}']
Psi_combined = [wavelets[f'Psi_{j}'] for j in range(num_levels + 1)]
Dictionary = np.hstack([Phi_target] + Psi_combined)

weights, _, _, _ = np.linalg.lstsq(Dictionary, true_value_function, rcond=None)
approximated_value_function = Dictionary @ weights
reconstruction_error = np.linalg.norm(true_value_function - approximated_value_function)

print(f"--- 3-Room Gridworld Metrics ---")
print(f"Total States in Environment: {num_states}")
print(f"Dictionary Representation Dimension: {Dictionary.shape}")
print(f"Value Function L2 Reconstruction Error: {reconstruction_error:.6e}\n")

# --- Visualizations ---
def state_vector_to_grid(vector, grid_map):
    grid = np.zeros(grid_map.shape)
    grid[grid_map == -1] = np.nan # Mark walls
    for s_id, val in enumerate(vector):
        y, x = state_coords[s_id]
        grid[y, x] = val
    return grid

fig, axes = plt.subplots(2, 2, figsize=(14, 8))

# 1. True Value Function Layout
grid_true = state_vector_to_grid(true_value_function, grid_map)
im1 = axes[0, 0].imshow(grid_true, cmap='coolwarm', origin='upper')
axes[0, 0].set_title("True Value Function V(s)")
fig.colorbar(im1, ax=axes[0, 0], fraction=0.015, pad=0.04)

# 2. Reconstructed Value Function Layout
grid_approx = state_vector_to_grid(approximated_value_function, grid_map)
im2 = axes[0, 1].imshow(grid_approx, cmap='coolwarm', origin='upper')
axes[0, 1].set_title("Diffusion Wavelet Approximation")
fig.colorbar(im2, ax=axes[0, 1], fraction=0.015, pad=0.04)

# 3. Fine-Scale Wavelet Vector (Psi_1 localized around the Room 3 goal)
grid_psi1 = state_vector_to_grid(wavelets['Psi_1'][:, goal_id], grid_map)
im3 = axes[1, 0].imshow(grid_psi1, cmap='bwr', origin='upper')
axes[1, 0].set_title(f"Fine Wavelet (Psi_1) focused on Goal State")
fig.colorbar(im3, ax=axes[1, 0], fraction=0.015, pad=0.04)

# 4. Coarse-Scale Scaling Vector (Phi_4 showing structural diffusion across rooms)
grid_phi4 = state_vector_to_grid(wavelets[f'Phi_{num_levels}'][:, goal_id], grid_map)
im4 = axes[1, 1].imshow(grid_phi4, cmap='bwr', origin='upper')
axes[1, 1].set_title(f"Coarse Scale Scaling Vector (Phi_{num_levels})")
fig.colorbar(im4, ax=axes[1, 1], fraction=0.015, pad=0.04)

for ax in axes.flat:
    ax.set_xticks(np.arange(-0.5, room_size*3, room_size), minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=2.5) # Draw clear room boundaries
    ax.set_xlabel("X-Coordinate")
    ax.set_ylabel("Y-Coordinate")

plt.tight_layout()
#plt.show()
plt.savefig("dw_3.png")