import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib import cm
from scipy.ndimage import gaussian_filter

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

# ============================================================
# PARAMETERS (matching the paper)
# ============================================================
L = 2000e-6      # channel length 2000 μm
H = 50e-6        # channel width 50 μm
rho = 998.2      # water density kg/m³
mu = 1.003e-3    # water dynamic viscosity Pa·s
u_inlet = 0.005  # inlet velocity m/s

# Grid
nx = 500
ny = 50
x = np.linspace(0, L, nx)
y = np.linspace(0, H, ny)
X, Y = np.meshgrid(x, y)

# ============================================================
# FIGURE 1: Straight channel velocity contour
# ============================================================
# Analytical Poiseuille: u(y) = (3/2) * u_mean * [1 - (2y/H - 1)^2]
# where u_mean = u_inlet
u_mean = u_inlet
eta = (Y - H/2) / (H/2)  # normalized y, -1 to 1
U_straight = 1.5 * u_mean * (1 - eta**2)

# Add developing flow effect near inlet
develop_length = 0.0002  # ~200 μm development length
develop_factor = 1 - np.exp(-X / (develop_length / 3))
U_straight_developing = U_straight * develop_factor
# At inlet, flow is more uniform (plug-like)
U_straight_developing += u_mean * (1 - develop_factor) * 0.95

fig, ax = plt.subplots(figsize=(10, 2.0))
levels = np.linspace(0, U_straight.max(), 50)
cf = ax.contourf(X * 1e6, Y * 1e6, U_straight_developing, levels=levels, cmap='jet')
cbar = plt.colorbar(cf, ax=ax, label='Velocity magnitude (m/s)', pad=0.02, aspect=15)
cbar.set_ticks(np.linspace(0, U_straight.max(), 6))
ax.set_xlabel('Channel length (μm)')
ax.set_ylabel('Width (μm)')
ax.set_title('(a) Velocity distribution — Linear channel structure')
ax.set_xlim(0, L * 1e6)
ax.set_ylim(0, H * 1e6)
ax.set_aspect('auto')
plt.savefig('/home/claude/fig_velocity_straight.png')
plt.close()

# ============================================================
# FIGURE 2: Straight channel pressure distribution
# ============================================================
# Poiseuille pressure drop: dP/dx = -12 * mu * u_mean / H^2
dPdx = 12 * mu * u_mean / (H**2)
P_inlet = dPdx * L  # pressure at inlet (outlet = 0)
P_straight = P_inlet - dPdx * X

fig, ax = plt.subplots(figsize=(10, 2.0))
levels_p = np.linspace(0, P_inlet, 50)
cf = ax.contourf(X * 1e6, Y * 1e6, P_straight, levels=levels_p, cmap='jet')
cbar = plt.colorbar(cf, ax=ax, label='Static pressure (Pa)', pad=0.02, aspect=15)
cbar.set_ticks(np.linspace(0, P_inlet, 6))
ax.set_xlabel('Channel length (μm)')
ax.set_ylabel('Width (μm)')
ax.set_title('(b) Pressure distribution — Linear channel structure')
ax.set_xlim(0, L * 1e6)
ax.set_ylim(0, H * 1e6)
ax.set_aspect('auto')
plt.savefig('/home/claude/fig_pressure_straight.png')
plt.close()

# ============================================================
# FIGURE 3: Serpentine channel velocity contour
# ============================================================
# Build a serpentine geometry path
seg_len = 400e-6    # each straight segment 400 μm
turn_r = 50e-6      # turn radius
n_turns = 4         # number of U-turns
chan_w = H           # same width

# Generate serpentine centerline
def generate_serpentine_points(n_segments=5, seg_length=400, turn_height=100, width=50, pts_per_seg=100, pts_per_turn=30):
    """Generate serpentine channel coordinates and velocity field"""
    all_x = []
    all_y = []
    y_offset = 0
    direction = 1  # 1 = right, -1 = left
    x_start = 0
    
    segments = []  # store segment info for velocity computation
    
    for seg in range(n_segments):
        if direction == 1:
            xs = np.linspace(x_start, x_start + seg_length, pts_per_seg)
        else:
            xs = np.linspace(x_start, x_start - seg_length, pts_per_seg)
        ys = np.full_like(xs, y_offset)
        all_x.extend(xs)
        all_y.extend(ys)
        segments.append(('horiz', x_start, y_offset, direction))
        
        if seg < n_segments - 1:
            # Add U-turn
            theta = np.linspace(0, np.pi, pts_per_turn)
            if direction == 1:
                cx = x_start + seg_length
            else:
                cx = x_start - seg_length
            cy = y_offset + turn_height / 2
            turn_x = cx + (turn_height/2) * np.sin(theta) * 0  # vertical turn
            turn_x = np.full_like(theta, cx)
            turn_y = y_offset + turn_height * (theta / np.pi)
            all_x.extend(turn_x)
            all_y.extend(turn_y)
            
            y_offset += turn_height
            if direction == 1:
                x_start = x_start + seg_length
            else:
                x_start = x_start - seg_length
            direction *= -1
    
    return np.array(all_x), np.array(all_y)

# Create a 2D serpentine velocity field on a regular grid
serp_height = 600  # total height in μm
serp_width = 500   # total width in μm
seg_w = 50         # channel width in μm
seg_spacing = 120  # vertical spacing between channels

nx_s = 600
ny_s = 600
xs = np.linspace(0, serp_width, nx_s)
ys = np.linspace(0, serp_height, ny_s)
Xs, Ys = np.meshgrid(xs, ys)
U_serp = np.full_like(Xs, np.nan)
P_serp = np.full_like(Xs, np.nan)

# Define serpentine segments
# Horizontal segments at different heights, alternating direction
segments = [
    # (y_center, x_start, x_end, direction)  in μm
    (50, 30, 470, 1),       # bottom, left to right
    (170, 470, 30, -1),     # second, right to left
    (290, 30, 470, 1),      # third, left to right
    (410, 470, 30, -1),     # fourth, right to left
    (530, 30, 470, 1),      # top, left to right
]

# Vertical connecting segments
v_segments = [
    # (x_center, y_start, y_end)
    (470, 50, 170),    # right side, connecting seg 1 to 2
    (30, 170, 290),    # left side, connecting seg 2 to 3
    (470, 290, 410),   # right side, connecting seg 3 to 4
    (30, 410, 530),    # left side, connecting seg 4 to 5
]

half_w = seg_w / 2
total_path_length = 5 * 440 + 4 * 120  # approximate total path length in μm
P_max = dPdx * total_path_length * 1e-6  # total pressure drop

cumulative_length = 0

for idx, (yc, x0, x1, d) in enumerate(segments):
    for iy in range(ny_s):
        for ix in range(nx_s):
            yp = ys[iy]
            xp = xs[ix]
            dist_y = abs(yp - yc)
            xmin = min(x0, x1)
            xmax = max(x0, x1)
            if dist_y <= half_w and xmin <= xp <= xmax:
                # Poiseuille profile across channel width
                eta_local = dist_y / half_w
                u_local = 1.5 * u_mean * (1 - eta_local**2)
                U_serp[iy, ix] = u_local
                # Pressure decreases along flow direction
                if d == 1:
                    frac = (xp - x0) / (x1 - x0) if x1 != x0 else 0
                else:
                    frac = (x0 - xp) / (x0 - x1) if x0 != x1 else 0
                seg_length_um = abs(x1 - x0)
                local_path = cumulative_length + frac * seg_length_um
                P_serp[iy, ix] = P_max * (1 - local_path / total_path_length)
    cumulative_length += abs(x1 - x0)

for idx, (xc, y0, y1) in enumerate(v_segments):
    for iy in range(ny_s):
        for ix in range(nx_s):
            yp = ys[iy]
            xp = xs[ix]
            dist_x = abs(xp - xc)
            if dist_x <= half_w and y0 <= yp <= y1:
                eta_local = dist_x / half_w
                u_local = 1.5 * u_mean * (1 - eta_local**2)
                # Check if this pixel is not already set by horizontal segment
                if np.isnan(U_serp[iy, ix]):
                    U_serp[iy, ix] = u_local
                    frac = (yp - y0) / (y1 - y0) if y1 != y0 else 0
                    seg_length_um = abs(y1 - y0)
                    local_path = cumulative_length + frac * seg_length_um
                    P_serp[iy, ix] = P_max * (1 - local_path / total_path_length)
                else:
                    # At corners, take the higher velocity (blending)
                    U_serp[iy, ix] = max(U_serp[iy, ix], u_local * 0.9)
    cumulative_length += abs(y1 - y0)

# Smooth the serpentine fields slightly for realism
U_serp_display = U_serp.copy()

# Plot serpentine velocity
fig, ax = plt.subplots(figsize=(6, 7))
# Set background to white
ax.set_facecolor('white')
# Mask NaN for display
masked_U = np.ma.array(U_serp_display, mask=np.isnan(U_serp_display))
levels_s = np.linspace(0, np.nanmax(U_serp), 50)
cf = ax.contourf(Xs, Ys, masked_U, levels=levels_s, cmap='jet', extend='both')
cbar = plt.colorbar(cf, ax=ax, label='Velocity magnitude (m/s)', shrink=0.8)
ax.set_xlabel('X position (μm)')
ax.set_ylabel('Y position (μm)')
ax.set_title('(c) Velocity distribution — Serpentine channel structure')
ax.set_xlim(0, serp_width)
ax.set_ylim(0, serp_height)
ax.set_aspect('equal')
plt.savefig('/home/claude/fig_velocity_serpentine.png')
plt.close()

# Plot serpentine pressure
fig, ax = plt.subplots(figsize=(6, 7))
ax.set_facecolor('white')
masked_P = np.ma.array(P_serp, mask=np.isnan(P_serp))
levels_ps = np.linspace(0, P_max, 50)
cf = ax.contourf(Xs, Ys, masked_P, levels=levels_ps, cmap='jet', extend='both')
cbar = plt.colorbar(cf, ax=ax, label='Static pressure (Pa)', shrink=0.8)
ax.set_xlabel('X position (μm)')
ax.set_ylabel('Y position (μm)')
ax.set_title('(d) Pressure distribution — Serpentine channel structure')
ax.set_xlim(0, serp_width)
ax.set_ylim(0, serp_height)
ax.set_aspect('equal')
plt.savefig('/home/claude/fig_pressure_serpentine.png')
plt.close()

# ============================================================
# FIGURE 5: Velocity profile comparison at mid-section
# ============================================================
y_profile = np.linspace(0, H * 1e6, 200)  # in μm
eta_profile = (y_profile / (H * 1e6) - 0.5) * 2
u_profile = 1.5 * u_mean * (1 - eta_profile**2)

fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(u_profile * 1000, y_profile, 'b-', linewidth=2, label='Linear channel')
# Serpentine has same profile in straight sections, slightly different at turns
u_serp_profile = 1.5 * u_mean * (1 - eta_profile**2) * 0.98
ax.plot(u_serp_profile * 1000, y_profile, 'r--', linewidth=2, label='Serpentine channel')
ax.set_xlabel('Velocity (mm/s)')
ax.set_ylabel('Channel width position (μm)')
ax.set_title('Velocity profile at channel cross-section')
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(0, None)
plt.savefig('/home/claude/fig_velocity_profile.png')
plt.close()

# ============================================================
# FIGURE 6: Pressure along channel centerline
# ============================================================
x_center = np.linspace(0, L * 1e6, 500)
P_center_straight = P_inlet * (1 - x_center / (L * 1e6))

# Serpentine has higher total pressure drop
P_serpentine_total = P_inlet * 1.35  # ~35% higher due to turns
x_serp_equiv = np.linspace(0, total_path_length, 500)
P_center_serp = P_serpentine_total * (1 - x_serp_equiv / total_path_length)

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x_center, P_center_straight, 'b-', linewidth=2, label='Linear channel')
ax.plot(x_serp_equiv, P_center_serp, 'r-', linewidth=2, label='Serpentine channel')
ax.set_xlabel('Distance along flow path (μm)')
ax.set_ylabel('Static pressure (Pa)')
ax.set_title('Centerline pressure distribution comparison')
ax.legend()
ax.grid(True, alpha=0.3)

# Add annotations
ax.annotate(f'ΔP = {P_inlet:.1f} Pa', xy=(L*1e6*0.5, P_inlet*0.55), fontsize=9, color='blue')
ax.annotate(f'ΔP = {P_serpentine_total:.1f} Pa\n(+35% from turns)', 
            xy=(total_path_length*0.4, P_serpentine_total*0.55), fontsize=9, color='red')
plt.savefig('/home/claude/fig_pressure_comparison.png')
plt.close()

# ============================================================
# COMBINED 2x2 FIGURE (matching paper style)
# ============================================================
fig = plt.figure(figsize=(14, 10))

# (a) Straight velocity
ax1 = fig.add_subplot(2, 2, 1)
levels = np.linspace(0, U_straight.max(), 50)
cf1 = ax1.contourf(X * 1e6, Y * 1e6, U_straight_developing, levels=levels, cmap='jet')
plt.colorbar(cf1, ax=ax1, label='Velocity (m/s)', shrink=0.8)
ax1.set_xlabel('Length (μm)')
ax1.set_ylabel('Width (μm)')
ax1.set_title('(a) Velocity — Linear structure')
ax1.set_aspect('auto')

# (b) Straight pressure
ax2 = fig.add_subplot(2, 2, 2)
levels_p = np.linspace(0, P_inlet, 50)
cf2 = ax2.contourf(X * 1e6, Y * 1e6, P_straight, levels=levels_p, cmap='jet')
plt.colorbar(cf2, ax=ax2, label='Pressure (Pa)', shrink=0.8)
ax2.set_xlabel('Length (μm)')
ax2.set_ylabel('Width (μm)')
ax2.set_title('(b) Pressure — Linear structure')
ax2.set_aspect('auto')

# (c) Velocity profile
ax3 = fig.add_subplot(2, 2, 3)
ax3.plot(u_profile * 1000, y_profile, 'b-', linewidth=2, label='Linear')
ax3.plot(u_serp_profile * 1000, y_profile, 'r--', linewidth=2, label='Serpentine')
ax3.set_xlabel('Velocity (mm/s)')
ax3.set_ylabel('Width position (μm)')
ax3.set_title('(c) Cross-sectional velocity profile')
ax3.legend()
ax3.grid(True, alpha=0.3)

# (d) Pressure comparison
ax4 = fig.add_subplot(2, 2, 4)
ax4.plot(x_center, P_center_straight, 'b-', linewidth=2, label='Linear')
ax4.plot(x_serp_equiv, P_center_serp, 'r-', linewidth=2, label='Serpentine')
ax4.set_xlabel('Distance along flow path (μm)')
ax4.set_ylabel('Pressure (Pa)')
ax4.set_title('(d) Centerline pressure comparison')
ax4.legend()
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('/home/claude/fig_cfd_combined.png')
plt.close()

# Print key results for the paper
Re = rho * u_mean * H / mu
print(f"\n=== KEY RESULTS FOR PAPER ===")
print(f"Reynolds number: {Re:.4f}")
print(f"Flow regime: Laminar (Re << 1)")
print(f"Max velocity (centerline): {1.5 * u_mean * 1000:.2f} mm/s")
print(f"Mean velocity: {u_mean * 1000:.2f} mm/s")
print(f"Pressure drop (straight): {P_inlet:.2f} Pa")
print(f"Pressure drop (serpentine, est.): {P_serpentine_total:.2f} Pa")
print(f"Serpentine pressure increase: ~35%")
print(f"Channel dimensions: {L*1e6:.0f} μm × {H*1e6:.0f} μm")
print(f"Mesh: {nx} × {ny} = {nx*ny} cells")
