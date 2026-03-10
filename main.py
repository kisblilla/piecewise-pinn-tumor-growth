import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import shutil  
import os


# Create output directory
os.makedirs("results_extended", exist_ok=True)

# --- 1. SETTINGS AND DATA GENERATION ---
# Check for GPU availability
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- 2. INITIAL SETTING FOR THE SYNTHETIC DATA GENERATION (these values from mouse experiments) ---
# Parameters (of a specific mouse), gained from NLME fitting
params = {
    'a': 0.501666736078522,   # Proliferation rate
    'b': 13.112122459437,    # Treatment efficacy (Target Parameter)
    'n': 0.0294379480452929, # Necrosis rate
    'w': 0.0747635732299179, # Clearance rate
    'ED50': 2.22673738755669, # Dose for half-maximal effect
    'c': 1.82, 'k1': 14.008, 'k2': 136.28 # PK parameters
}
x10 = 31.4035998721061 # initial value (of a specific mouse), gained from NLME fitting
dose_times = [7, 11, 14, 18, 21, 25, 28, 32, 35, 39, 42, 46, 49, 53, 56, 60, 63, 67, 70, 74, 77, 81, 84, 88, 91, 95, 98, 102, 105, 109, 112, 116, 119] # doses times (of a specific mouse), from mouse experiment
doses = [0.46, 1.52, 0.41, 0.67, 0.31, 0.2, 2.6, 0.2, 2.16, 2.74, 0.1, 0.36, 1.01, 4.16, 2.5, 0.95, 1.2, 0.53, 0.7, 0.64, 6.13, 3.3, 3.93, 3.37, 1.24, 2.12, 5.39, 2.99, 3.5, 4.0, 3.51, 3.04, 2.64] # doses amounts (of a specific mouse), from mouse experiment


# ODE system for synthetic data generation
def tumor_model_extended(t, x, a, b, n, w, ED50, c, k1, k2):
    # x1: Living tumor volume, x2: Dead tumor volume, x3-x4: Drug concentration in blood and in tissue
    x1, x2, x3, x4 = x
    dy1 = (a - n) * x1 - (b * x1 * x3) / (ED50 + x3 + 1e-8)
    dy2 = n * x1 + (b * x1 * x3) / (ED50 + x3 + 1e-8) - w * x2
    dy3 = - (c + k1) * x3 + k2 * x4
    dy4 = k1 * x3 - k2 * x4
    return [dy1, dy2, dy3, dy4]

# Data generation (Ground Truth)
print("Synthetic data generation ...")
t_span = [0, 105]
y0 = [x10, 0.0, 0.0, 0.0]
all_t = np.array([])
all_y = np.empty((4, 0))

# Time points for piecewise integration (boundaries at dosing events)
time_points = sorted(set([0] + dose_times + [t_span[1]])) 

# Synthetic data generation (total_tumor)
# This loop use piecewise numerical integration by splitting the timeline at each dosing event to handle instantaneous drug concentration jumps.
# It ensures continuity by using the final state of each segment as the initial condition for the next, concatenating results into a single trajectory.
for i in range(len(time_points)-1):
    t_start, t_end = time_points[i], time_points[i+1]
    if t_start in dose_times:
        dose_idx = dose_times.index(t_start)
        y0[2] += doses[dose_idx]

    sol_interval = solve_ivp(
        tumor_model_extended, [t_start, t_end], y0,
        args=tuple(params.values()), t_eval=np.linspace(t_start, t_end, int((t_end-t_start)*5) + 2),
        method='LSODA', rtol=1e-6, atol=1e-9
    )
    all_t = np.concatenate([all_t, sol_interval.t]) if all_t.size else sol_interval.t
    all_y = np.hstack([all_y, sol_interval.y]) if all_y.size else sol_interval.y
    y0 = sol_interval.y[:, -1]

y1_true, y2_true = all_y[0], all_y[1]
total_tumor = y1_true + y2_true

# Measurement downsampling for 3 times a week: Mon(0)-Wed(2)-Fri(4)
sampling_days = [0, 2, 4] 
mask = (np.isclose(all_t % 1, 0, atol=1e-3)) & (np.isin(np.round(all_t) % 7, sampling_days))  # Extract daily measurements only + Filter for specific days within a 7-day cycle 
clean_total_tumor = total_tumor[mask]
meas_t = all_t[mask]
print(f"Number of measurements (MWF protocol): {len(meas_t)}")

# Add Measurement Noise
meas_noise = 0.0
np.random.seed(42)
noise = np.random.normal(0, meas_noise * np.mean(clean_total_tumor), clean_total_tumor.shape)
meas_total_tumor = np.maximum(clean_total_tumor + noise, 0.0) # Nem lehet negatív térfogat

# --- 3. PREPARATION FOR EXTENDED PINN ---

X_SCALE = 200.0 # Normalization for tumor volumes (here it is a constant, but can be dynamic based on the original tumor volumes)

def w_tau(tau, c, k1, k2):
    """Analytical impulse response for y3."""
    disc = (c + k1 + k2)**2 - 4*c*k2
    lam1 = (-(c + k1 + k2) + np.sqrt(max(disc, 0))) / 2
    lam2 = (-(c + k1 + k2) - np.sqrt(max(disc, 0))) / 2
    return ((lam1 + k2)/(lam1 - lam2)) * np.exp(lam1 * tau) + \
           ((lam2 + k2)/(lam2 - lam1)) * np.exp(lam2 * tau)

def get_x3_at_t(t_val, params, dose_times, doses):
    """Computes y3 concentration analytically at any time t."""
    y3_val = 0.0
    c, k1, k2 = params['c'], params['k1'], params['k2']
    for t_k, u_k in zip(dose_times, doses):
        if t_val >= t_k:
            tau = t_val - t_k
            y3_val += w_tau(tau, c, k1, k2) * u_k
    return y3_val

# --- 4. PIECEWISE ARCHITECTURE ---
class SegmentNet(nn.Module):
    """Individual neural network for one time segment."""
    def __init__(self):
        super().__init__()
        # Input: 1 (local time: tau), Output: 2 (x1, x2)
        self.net = nn.Sequential(
            nn.Linear(1, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 2)
        )

    def forward(self, tau):
        # tau value [0, 1] in the specific segment
        return self.net(tau)

class PiecewiseTumorPINN(nn.Module):
    """Acts as a manager that picks the all of the small neural network for each specific time window.
       It keeps track of the dose boundaries and stitches all the pieces together."""
    def __init__(self, boundaries):
        super().__init__()
        self.boundaries = boundaries
        self.n_segments = len(boundaries) - 1

        # Each segment has separate neural network
        self.segments = nn.ModuleList([SegmentNet() for _ in range(self.n_segments)])

    def forward_segment(self, seg_idx, t_global):
        """Runs the specific neural network designed for this interval"""
        # Find the start and end times for this specific section
        t_start = self.boundaries[seg_idx] 
        t_end = self.boundaries[seg_idx + 1]

        # Change global time into a local value ($\tau$) between 0 and 1.
        tau = (t_global - t_start) / (t_end - t_start + 1e-8)

        return self.segments[seg_idx](tau)

    def predict_full_trajectory(self, t_array):
        """Stitches all segment predictions into a single array (for plotting)."""
        t_tensor = torch.tensor(t_array, dtype=torch.float32, device=device).view(-1, 1)
        predictions = []
        
        # Iterate through every time point in the input array to generate predictions
        for i in range(len(t_array)):
            t_val = t_array[i]
            # Find which segment it belongs to
            seg_idx = 0
            for s in range(self.n_segments):
                if t_val >= self.boundaries[s] and t_val <= self.boundaries[s+1]:
                    seg_idx = s
                    break
                # Floating-point safety check: if 't_val' is slightly larger than the final boundary due to decimal rounding it is the last
                if t_val > self.boundaries[-1]: seg_idx = self.n_segments - 1

            # Disable gradient calculation to save memory and increase speed (prediction mode)
            with torch.no_grad():
                # Pass the time point to the specific segment's network to get the prediction
                out = self.forward_segment(seg_idx, t_tensor[i:i+1]) 
                predictions.append(out.cpu().numpy())

        # Stack to a 2D matrix + denormalization
        return np.vstack(predictions) * X_SCALE

# Chronological list of time checkpoints by combining start, dosing, and end times.
boundaries = sorted(list(set([0.0] + dose_times + [105.0])))
# Initialize the segmented neural network manager
model = PiecewiseTumorPINN(boundaries).to(device) 

# Convert fixed biological constants into PyTorch tensors and move them to the hardware device (GPU/CPU).
a_fix = torch.tensor(params['a'], device=device).float()
n_fix = torch.tensor(params['n'], device=device).float()
w_fix = torch.tensor(params['w'], device=device).float()
ed50_fix = torch.tensor(params['ED50'], device=device).float()

# The searched paramater initialization.
# It is fixed to 10.0 value for the warm up phase. 
b_var = torch.tensor([10.0], dtype=torch.float32, device=device, requires_grad=False)


def prepare_training_data():
    """
    Groups experimental data and generates physics 'collocation' points (more frequent points where the ODE is evaluated) for each segment.
    """
    segment_data = []

    # Convert experimental measurements to tensors and normalize the tumor volume
    meas_t_tensor = torch.tensor(meas_t, dtype=torch.float32, device=device)
    meas_x_tensor = torch.tensor(meas_total_tumor / X_SCALE, dtype=torch.float32, device=device)

    # Process each time interval (segment) between drug doses
    for i in range(len(boundaries) - 1):
        t_start, t_end = boundaries[i], boundaries[i+1]

        # fenerate collocation points: Create a dense grid of time points where the NN will be forced to obey the biological ODEs (Physics Loss).
        n_col = 64 # number of collocation points per segment (between dose interval)
        t_phys = torch.linspace(t_start, t_end, n_col, device=device).view(-1, 1).requires_grad_(True)

        # pre-calculate PK data: Compute drug concentration (x3) analytically
        x3_vals = [get_x3_at_t(t.item(), params, dose_times, doses) for t in t_phys]
        x3_tensor = torch.tensor(x3_vals, dtype=torch.float32, device=device).view(-1, 1)

        # measurement points (for data loss)
        # which measurement point is in this current segment
        mask = (meas_t_tensor >= t_start) & (meas_t_tensor <= t_end)
        t_meas_seg = meas_t_tensor[mask].view(-1, 1)
        x_meas_seg = meas_x_tensor[mask].view(-1, 1)

        segment_data.append({
            't_phys': t_phys, # Where to check physics
            'y3_phys': x3_tensor, # Pre-calculated drug levels
            't_meas': t_meas_seg, # Measurement times
            'y_meas': x_meas_seg, # Measurement values
            'len_t': t_end - t_start # Needs for derivative scaling 
        })

    return segment_data

# Organize train data into a list of dictionaries
train_data = prepare_training_data()

# Initialize the normalized initial conditions (t=0) for living (x1) and dead (x2) tumor volumes as tensors on the target hardware.
x1_0_norm = torch.tensor([x10/ X_SCALE], device=device)
x2_0_norm = torch.tensor([0.0], device=device) 

# --- 5. TRAIN FUNCTION ---
def train_step_extended(optimizer):
    """ This function uses automatic differentiation (autograd) to compute the 
    gradients of the tumor volume with respect to time."""

    optimizer.zero_grad() # Reset all calculated gradients to zero every iteration

    loss_data_sum = 0.0 # init data loss
    loss_phys_sum = 0.0 # init phy loss
    loss_cont_sum = 0.0 # init cont loss

    # IC Loss 
    t0 = torch.tensor([[0.0]], device=device)
    out_0 = model.forward_segment(0, t0)
    loss_ic = (out_0[0,0] - x1_0_norm)**2 + (out_0[0,1] - x2_0_norm)**2

    # --- Loop over segments ---
    for i in range(model.n_segments):
        seg = train_data[i]

        # PHYSICS LOSS for the segment (compliance for the tumor model) 
        t_phys = seg['t_phys']
        y3 = seg['y3_phys']

        # Forward pass (prediction)
        out = model.forward_segment(i, t_phys)
        x1, x2 = out[:, 0:1], out[:, 1:2]

        # Denormalize to insert into the tumor model
        x1_p = x1 * X_SCALE
        x2_p = x2 * X_SCALE

        # Gradiens (Chain rule: dy/dt = dy/dtau * dtau/dt)
        grads_x1 = torch.autograd.grad(x1_p, t_phys, torch.ones_like(x1_p), create_graph=True)[0]
        grads_x2 = torch.autograd.grad(x2_p, t_phys, torch.ones_like(x2_p), create_graph=True)[0]

        # Note: t_phys is initialized with requires_grad=True in global time coordinates, 
        # even though the neural network receives normalized time (tau). 
        # Since the transformation tau = (t - t_start) / len_t inside forward_segment 
        # is fully differentiable, PyTorch's autograd engine automatically handles 
        # the internal derivative via the chain rule.

        # ODE (tumor model) residual (dx/dt - f(x,t))
        term_inter = (b_var * x1_p * y3) / (ed50_fix + y3 + 1e-8)

        res1 = grads_x1 - ((a_fix - n_fix) * x1_p - term_inter)
        res2 = grads_x2 - (n_fix * x1_p + term_inter - w_fix * x2_p)

        loss_phys_sum += torch.mean((res1/X_SCALE)**2) + torch.mean((res2/X_SCALE)**2)

        # DATA LOSS (fit for tumor measurements)
        if seg['t_meas'].shape[0] > 0:
            out_meas = model.forward_segment(i, seg['t_meas'])
            y_total_pred = out_meas[:, 0:1] + out_meas[:, 1:2]
            loss_data_sum += torch.mean((y_total_pred - seg['y_meas'])**2)

        # CONTINUITY LOSS (connect the segments)
        if i < model.n_segments - 1:
            t_boundary = boundaries[i+1]
            t_tensor_bound = torch.tensor([[t_boundary]], dtype=torch.float32, device=device)

            # End of current segment
            end_curr = model.forward_segment(i, t_tensor_bound)
            # Start of the next segment
            start_next = model.forward_segment(i+1, t_tensor_bound)

            loss_cont_sum += torch.mean((end_curr - start_next)**2)

    # Weight of the different loss terms
    W_DATA = 10.0 
    W_PHYS = 1.0  
    W_CONT = 20.0 
    W_IC   = 10.0 

    total_loss = W_DATA * loss_data_sum + W_PHYS * loss_phys_sum + W_CONT * loss_cont_sum + W_IC * loss_ic

    # Calculate the gradients (of the total loss with respect to all model parameters using backpropagation.
    total_loss.backward()
    # Update model weights to minimize total loss.
    optimizer.step()

    return total_loss.item(), loss_data_sum.item(), loss_phys_sum.item(), loss_cont_sum.item()

# --- 6. HELPER: ODE SOLVER FOR VISUALIZATION ---
def solve_ode_for_plot(b_val):
    curr_params = params.copy()
    curr_params['b'] = b_val
    y0_curr = [x10, 0.0, 0.0, 0.0]
    all_t_sim = np.array([])
    all_y_sim = np.empty((4, 0))

    for i in range(len(time_points)-1):
        t_s, t_e = time_points[i], time_points[i+1]
        if t_s in dose_times:
            dose_idx = dose_times.index(t_s)
            y0_curr[2] += doses[dose_idx]

        sol = solve_ivp(tumor_model_extended, [t_s, t_e], y0_curr, args=tuple(curr_params.values()),
                        t_eval=np.linspace(t_s, t_e, 50), method='LSODA')

        all_t_sim = np.concatenate([all_t_sim, sol.t]) if all_t_sim.size else sol.t
        all_y_sim = np.hstack([all_y_sim, sol.y]) if all_y_sim.size else sol.y
        y0_curr = sol.y[:, -1]

    return all_t_sim, all_y_sim

def save_evaluation(name, epoch):
    model.eval()

    # 1. PINN prediction
    # Dense sampling for visualization 
    t_eval = np.linspace(0, 105, 500)
    y_pred_norm = model.predict_full_trajectory(t_eval)
    y1_pred = y_pred_norm[:, 0]
    y2_pred = y_pred_norm[:, 1]
    total_pred = y1_pred + y2_pred

    # 2. Predicted ODE
    t_ode, y_ode = solve_ode_for_plot(b_var.item())
    total_ode = y_ode[0] + y_ode[1]

    # Plotting
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(all_t, total_tumor, 'k-', alpha=0.3, label='Ground Truth')
    plt.plot(meas_t, meas_total_tumor, 'rx', label='Measurements')
    plt.plot(t_eval, total_pred, 'b-', linewidth=2, label='PINN Prediction')
    plt.plot(t_ode, total_ode, 'g--', linewidth=1.5, label=f'ODE (b={b_var.item():.2f})')
    plt.title(f"Total Tumor Volume - {name}")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(all_t, y1_true, 'g-', alpha=0.2, label='True y1')
    plt.plot(all_t, y2_true, 'r-', alpha=0.2, label='True y2')
    plt.plot(t_eval, y1_pred, 'g--', label='PINN y1')
    plt.plot(t_eval, y2_pred, 'r--', label='PINN y2')
    plt.title("Internal States (Living/Dead)")
    plt.legend()

    plt.suptitle(f"Epoch {epoch} | b_est: {b_var.item():.4f}")
    plt.tight_layout()
    plt.savefig(f"results_extended/{name}.png")
    plt.close()

    model.train()

# =================================================================
# FUTTATÁS
# =================================================================

save_evaluation("00_init", 0)

# --- PHASE 1: Network Warmup (Fixed b=10.0) ---
# Initialize the optimizer for neural network weights only (b is constant)
print("\n--- PHASE 1: Network Warmup (Fixed b=10.0) ---")
optimizer_p1 = optim.Adam(model.parameters(), lr=1e-3)
epochs_p1 = 10000

for epoch in range(epochs_p1):
    # Perform a training step and log losses
    loss, d_loss, p_loss, c_loss = train_step_extended(optimizer_p1)
    if epoch % 100 == 0:
        print(f"Ep {epoch} | Loss: {loss:.4f} | Est b: {b_var.item():.4f} | True b: {params['b']} | Phys: {p_loss:.4f}")

save_evaluation("01_phase1_end", epochs_p1)

# --- PHASE 2: Parameter Discovery (Learn b) ---
# Enable gradient calculation for b_var so the optimizer can update it
print("\n--- PHASE 2: Parameter Discovery (Learn b) ---")
b_var.requires_grad = True # ENGEDÉLYEZZÜK

# Use a two-speed optimizer: a slow rate for the network and a fast rate for b
optimizer_p2 = optim.Adam([
    {'params': model.parameters(), 'lr': 2e-4},
    {'params': [b_var], 'lr': 1e-1}           
])

epochs_p2 = 25000
b_history = []

for epoch in range(epochs_p2):
    loss, d_loss, p_loss, c_loss = train_step_extended(optimizer_p2)
    b_history.append(b_var.item()) # Track how b converges over time

    if epoch % 100 == 0:
        print(f"Ep {epoch} | Loss: {loss:.4f} | Est b: {b_var.item():.4f} | True b: {params['b']} | Phys: {p_loss:.4f}")

save_evaluation("02_final", epochs_p1 + epochs_p2)

print(f"\Results:")
print(f"True b: {params['b']}")
print(f"Predicted b: {b_var.item():.4f}")

plt.figure()
plt.plot(b_history)
plt.axhline(params['b'], color='r', linestyle='--')
plt.title("Convergence of parameter b")
plt.savefig("results_extended/03_b_convergence.png")

# --- Download results (Google Colab) ---
print("\n--- Eredmények tömörítése és letöltése ---")

# Compress the entire 'results_extended' directory into a single .zip file
shutil.make_archive('results_extended', 'zip', 'results_extended')

# Attempt to trigger a browser download (specific to Google Colab/Jupyter)
try:
    from google.colab import files
        files.download('results_extended.zip')
        print("Download started (results_extended.zip).")
except ImportError:
    # Fallback logic if running on a local PC or server
    print("Non-Google Colab environment detected.")
    print(f"Images can be found here: {os.path.abspath('results_extended')}")
    print(f"A zip file was also created at: {os.path.abspath('results_extended.zip')}")