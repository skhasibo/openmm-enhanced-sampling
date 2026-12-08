"""Compare 10 ns unbiased MD and well-tempered metadynamics.
System: alanine dipeptide in explicit water.
Run after analysis_metad.py has generated the complete phi_psi.dat.
Requirements: NumPy and Matplotlib.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Allow plotting on a cluster without a display.
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent

# ============================================================
# PART A: Time evolution of backbone dihedral angles
# ============================================================
# Read phi and psi (degrees) previously calculated by MDAnalysis.
# Both trajectories contain 10,000 frames, saved every 1 ps.
md = np.loadtxt(root / '../01_unbiased_MD_10ns/phi_psi.dat')
meta = np.loadtxt(root / 'phi_psi.dat')

for name, data in [('Unbiased MD', md), ('Metadynamics', meta)]:
    if data.shape != (10000, 2) or not np.isfinite(data).all():
        raise ValueError(f'{name}: expected 10,000 finite phi/psi pairs; got {data.shape}')

# Time measured from the start of production, excluding equilibration.
# Scatter points avoid artificial lines across the periodic boundary.
# Biased transition times do not represent physical kinetics.
dt = 0.001  # ns per frame
fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True)
for j, (data, title, color) in enumerate([
    (md, 'Unbiased MD (10 ns)', 'royalblue'),
    (meta, 'Metadynamics (10 ns)', 'darkorange')
]):
    time = np.arange(1, len(data) + 1) * dt
    for i, cv in enumerate([r'$\phi$', r'$\psi$']):
        ax = axes[i, j]
        ax.scatter(time, data[:, i], s=3, color=color, alpha=0.6)
        ax.set_ylabel(cv + ' (degrees)')
        ax.set_ylim(-180, 180)
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.set_xlim(0, 10)
        ax.grid(alpha=0.2)
    axes[0, j].set_title(title)
    axes[1, j].set_xlabel('Time (ns)')
fig.tight_layout()
fig.savefig(root / 'dihedral_timeseries.png', dpi=300)
plt.close(fig)

# ============================================================
# PART B: Quantification of collective variable space coverage
# ============================================================
# Divide periodic phi/psi space into identical 10 x 10 degree bins.
# A bin is occupied if it contains at least one saved configuration.
# Coverage (%) = 100 * occupied bins / total bins.
# Coverage measures geometric exploration, not equilibrium populations.
# It depends on bin width, trajectory duration and saving frequency.
bin_width = 10
edges = np.arange(-180, 181, bin_width)

def calculate_coverage(data):
    # Map +180 and -180 to the same periodic boundary.
    wrapped = (data + 180) % 360 - 180
    H, _, _ = np.histogram2d(wrapped[:, 0], wrapped[:, 1], bins=[edges, edges])
    occupied = np.count_nonzero(H)
    total = H.size
    return H, occupied, total, 100 * occupied / total

H_md, n_md, total, cov_md = calculate_coverage(md)
H_meta, n_meta, _, cov_meta = calculate_coverage(meta)

print('\nCV SPACE COVERAGE')
print(f'Total bins: {total}')
print(f'Unbiased MD: {n_md} bins ({cov_md:.2f}%)')
print(f'Metadynamics: {n_meta} bins ({cov_meta:.2f}%)')
if cov_md > 0:
    print(f'Coverage improvement: {cov_meta/cov_md:.2f}x')

# Histogram rows correspond to phi; transpose for plotting phi on x.
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
for ax, H, title, cov in zip(axes, [H_md, H_meta],
                            ['Unbiased MD', 'Metadynamics'], [cov_md, cov_meta]):
    ax.pcolormesh(edges, edges, (H.T > 0).astype(int), cmap='Blues', vmin=0, vmax=1)
    ax.set_title(f'{title}: {cov:.2f}% explored')
    ax.set_xlabel(r'$\phi$ (degrees)')
    ax.set_ylabel(r'$\psi$ (degrees)')
    ax.set_aspect('equal')
fig.tight_layout()
fig.savefig(root / 'cv_space_coverage.png', dpi=300)
plt.close(fig)

# Rows: unbiased MD, then metadynamics (same order as the 2 ns analysis).
np.savetxt(root / 'coverage.dat', [[n_md, total, cov_md], [n_meta, total, cov_meta]],
           header='Occupied_bins Total_bins Coverage_percent\nRows: Unbiased_MD, Metadynamics', fmt='%.4f')

# ============================================================
# PART C: Free energy surface (FES) convergence analysis
# ============================================================
# Load 20 cumulative FES estimates, saved every 500 ps.
# OpenMM has already converted the bias into a free energy estimate:
# F(s) ~ -gamma/(gamma-1) * V(s) + constant.
# Do not apply this conversion again. Shift each minimum to zero.
times = list(range(500, 10001, 500))
surfaces = []
for t in times:
    F = np.load(root / f'block_{t:05d}/fes_{t}ps.npy')
    if F.shape != (181, 181) or not np.isfinite(F).all():
        raise ValueError(f'Invalid FES at {t} ps: shape {F.shape}')
    surfaces.append(F - F.min())

# OpenMM array order for our CVs [phi, psi] is [psi, phi].
phi_grid = np.linspace(-180, 180, surfaces[0].shape[1])
psi_grid = np.linspace(-180, 180, surfaces[0].shape[0])

# Exclude duplicated periodic endpoints in numerical comparisons.
# Use the final FES to define one fixed low-energy mask for all pairs.
# The 20 kJ/mol cutoff is a diagnostic choice, not proof of sampling.
mask = surfaces[-1][:-1, :-1] <= 20.0
if not mask.any():
    raise ValueError('Low-energy mask is empty')

# ------------------------------------------------------------
# C.1: Differences and RMSE between successive cumulative FESs
# ------------------------------------------------------------
# D = F(later) - F(earlier), then remove the arbitrary constant
# using the mean difference over the common low-energy region.
# RMSE = sqrt(mean(D**2)); both metrics use the same alignment.
# Smaller RMSE indicates similarity, not necessarily convergence.
differences = []
results = []
print('\nFES CONVERGENCE')
for i in range(len(times) - 1):
    D = surfaces[i+1] - surfaces[i]
    offset = np.mean(D[:-1, :-1][mask])
    D = D - offset
    unique = D[:-1, :-1]
    rmse_all = np.sqrt(np.mean(unique**2))
    rmse_low = np.sqrt(np.mean(unique[mask]**2))
    differences.append(D)
    results.append([times[i], times[i+1], rmse_all, rmse_low])
    print(f'{times[i]}-{times[i+1]} ps: Full RMSE = {rmse_all:.3f}, '
          f'Low-energy RMSE = {rmse_low:.3f} kJ/mol')

results = np.array(results)
np.savetxt(root / 'fes_rmse.dat', results,
           header='Start_ps End_ps RMSE_full_kJ_mol RMSE_low_energy_kJ_mol', fmt='%.4f')

# ------------------------------------------------------------
# C.2: Visualize all 19 difference maps with a common color scale
# ------------------------------------------------------------
# Red: relative free energy increased; blue: decreased; white: little change.
fig, axes = plt.subplots(4, 5, figsize=(20, 16), layout='constrained')
vmax = max(max(np.max(np.abs(D)) for D in differences), 1e-6)
for i, ax in enumerate(axes.flat[:len(differences)]):
    im = ax.contourf(phi_grid, psi_grid, differences[i],
                     levels=np.linspace(-vmax, vmax, 31), cmap='RdBu_r')
    ax.set_title(f'{times[i+1]/1000:.1f} - {times[i]/1000:.1f} ns')
    ax.set_xlabel(r'$\phi$ (degrees)')
    ax.set_ylabel(r'$\psi$ (degrees)')
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_aspect('equal')
for ax in axes.flat[len(differences):]:
    ax.set_visible(False)
fig.colorbar(im, ax=list(axes.flat[:len(differences)]), label='Free energy difference (kJ/mol)')
fig.savefig(root / 'fes_difference_maps.png', dpi=300)
plt.close(fig)

# ------------------------------------------------------------
# C.3: Plot RMSE versus the later time of each FES pair
# ------------------------------------------------------------
# Each point compares FES snapshots separated by 500 ps.
# Successive cumulative estimates share history; low RMSE alone
# cannot establish accuracy or independent reproducibility.
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(results[:, 1]/1000, results[:, 2], 'o-', label='Full CV space')
ax.plot(results[:, 1]/1000, results[:, 3], 's-', label='Low-energy region')
ax.set_xlabel('Simulation time (ns)')
ax.set_ylabel('FES RMSE (kJ/mol)')
ax.set_xticks(np.arange(1, 11, 1))
ax.set_xlim(0.8, 10.2)
ax.legend()
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(root / 'fes_rmse.png', dpi=300)
plt.close(fig)
print('\nAll analyses completed.')
