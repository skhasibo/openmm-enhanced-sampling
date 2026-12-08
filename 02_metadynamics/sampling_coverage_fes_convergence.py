# ============================================================
# Sampling Efficiency and Free Energy Convergence Analysis
# System: Alanine dipeptide in explicit water
#
# Objective:
# Compare conventional MD and well-tempered metadynamics
# simulations of equal duration (2 ns).
#
# Analysis performed:
# 1. Phi and psi dihedral angle time series
# 2. Quantification of explored collective variable (CV) space
# 3. Free energy surface (FES) difference maps
# 4. Quantitative FES convergence analysis using RMSE
#
# Required packages: NumPy, Matplotlib
# ============================================================

# ============================================================
# PART A: Time Evolution of Backbone Dihedral Angles
# ============================================================
# Load phi and psi angles previously calculated using MDAnalysis
# for unbiased MD and well-tempered metadynamics trajectories.
#
# Each saved trajectory frame corresponds to 1 ps.
# Plot both dihedral angles as a function of simulation time
# to identify conformational transitions and basin exploration.
#
# Scatter plots avoid artificial connecting lines across the
# periodic angular boundary (-180/+180 degrees).
#
# Note: Metadynamics transition times do not represent
# unbiased physical kinetics.
#
# Output: dihedral_timeseries.png
# ============================================================


import numpy as np
import matplotlib.pyplot as plt

# Load dihedral angles (degrees)
md = np.loadtxt("../01_unbiased_MD/phi_psi.dat")
meta = np.loadtxt("phi_psi.dat")

# Each trajectory frame represents 1 ps
dt = 0.001  # ns

assert len(md) == len(meta), "Unequal trajectory lengths"

fig, axes = plt.subplots(
    2, 2, figsize=(12, 7), sharex=True, sharey=True
)

for j, (data, title, color) in enumerate([
    (md, "Unbiased MD", "royalblue"),
    (meta, "Metadynamics", "darkorange")
]):
    time = np.arange(1, len(data)+1) * dt

    for i, cv in enumerate([r"$\phi$", r"$\psi$"]):
        ax = axes[i, j]
        ax.scatter(time, data[:, i], s=3, color=color)
        ax.set_ylabel(cv + " (degrees)")
        ax.set_ylim(-180, 180)
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.grid(alpha=0.2)

    axes[0, j].set_title(title)
    axes[1, j].set_xlabel("Time (ns)")

plt.tight_layout()
plt.savefig("dihedral_timeseries.png", dpi=300)
plt.close()

# ============================================================
# PART B: Quantification of Collective Variable Space Coverage
# ============================================================
# Divide the 2D phi-psi space into uniform 10 x 10 degree bins.
# Total number of bins = (360/10)^2 = 1296.
#
# Construct a 2D histogram for each simulation trajectory.
# A bin is considered occupied if at least one configuration
# is observed within that bin.
#
# Coverage (%) = 100 * Occupied bins / Total bins
#
# Sampling improvement = Metadynamics coverage / MD coverage
#
# Identical bin sizes and trajectory lengths ensure a consistent
# comparison between the two simulation methods.
#
# Note: Coverage depends on bin size and sampling frequency.
# It measures geometric exploration, not equilibrium populations.
#
# Outputs:
#   cv_space_coverage.png : Spatial distribution of occupied bins
#   coverage.dat          : Numerical coverage statistics
# ============================================================


# Define identical 10-degree bins
bin_width = 10
edges = np.arange(-180, 181, bin_width)

def calculate_coverage(data):
    # Wrap angles into [-180, 180)
    data = (data + 180) % 360 - 180

    H, _, _ = np.histogram2d(
        data[:, 0], data[:, 1],
        bins=[edges, edges]
    )

    occupied = np.count_nonzero(H)
    total = H.size
    coverage = 100 * occupied / total

    return H, occupied, total, coverage

H_md, n_md, total, cov_md = calculate_coverage(md)
H_meta, n_meta, _, cov_meta = calculate_coverage(meta)

print("\nCV SPACE COVERAGE")
print(f"Total bins: {total}")
print(f"Unbiased MD: {n_md} bins ({cov_md:.2f}%)")
print(f"Metadynamics: {n_meta} bins ({cov_meta:.2f}%)")

if cov_md > 0:
    print(f"Coverage improvement: {cov_meta/cov_md:.2f}x")

# Plot occupied bins
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, H, title, cov in zip(
    axes,
    [H_md, H_meta],
    ["Unbiased MD", "Metadynamics"],
    [cov_md, cov_meta]
):
    ax.pcolormesh(
        edges, edges, (H.T > 0).astype(int),
        cmap="Blues", vmin=0, vmax=1
    )

    ax.set_title(f"{title}: {cov:.2f}% explored")
    ax.set_xlabel(r"$\phi$ (degrees)")
    ax.set_ylabel(r"$\psi$ (degrees)")
    ax.set_aspect("equal")

plt.tight_layout()
plt.savefig("cv_space_coverage.png", dpi=300)
plt.close()

np.savetxt(
    "coverage.dat",
    [[n_md, total, cov_md],
     [n_meta, total, cov_meta]],
    header="Occupied_bins Total_bins Coverage_percent",
    fmt="%.4f"
)
# ============================================================
# PART C: Free Energy Surface Convergence Analysis
# ============================================================
# Load cumulative FES estimates obtained from well-tempered
# metadynamics at 500, 1000, 1500 and 2000 ps.
#
# OpenMM calculates the FES from the accumulated bias using:
# F(s) = -gamma/(gamma-1) * V(s) + constant
#
# Shift each FES minimum to zero before comparison.
# Exclude duplicate periodic endpoints during numerical analysis
# to avoid double counting grid points.
#
# Define a common low-energy region using grid points within
# 20 kJ/mol of the final FES minimum.
#
# This threshold is a chosen diagnostic criterion, not proof
# of sufficient sampling.
# ============================================================
# ------------------------------------------------------------
# Calculate differences between successive cumulative FESs
#
# Difference = FES(later time) - FES(earlier time)
#
# Remove the arbitrary additive free energy offset using the
# mean difference within the common low-energy region.
#
# Calculate RMSE = sqrt(mean(Difference^2)) for:
#   1. Entire non-duplicated periodic CV grid
#   2. Selected low-energy region
#
# Smaller RMSE indicates greater similarity between successive
# free energy estimates.
#
# Output: fes_rmse.dat (RMSE values in kJ/mol)
# ------------------------------------------------------------
# ------------------------------------------------------------
# Visualize spatial changes in successive free energy surfaces.
#
# Red   : Increase in relative free energy
# Blue  : Decrease in relative free energy
# White : Little or no change
#
# Use a common symmetric color scale for direct comparison
# across all time intervals.
#
# Output: fes_difference_maps.png
# ------------------------------------------------------------
# ------------------------------------------------------------
# Plot RMSE between successive FES estimates against time.
#
# Compare convergence behavior across the entire CV space
# and the selected low-energy region.
#
# A decreasing RMSE suggests increasing FES stability.
# However, successive cumulative estimates share sampling
# history, so decreasing RMSE alone cannot prove convergence.
#
# Output: fes_rmse.png
# ------------------------------------------------------------


times = [500, 1000, 1500, 2000]

# Load cumulative free energy surfaces
surfaces = []

for t in times:
    F = np.load(f"fes_{t}ps.npy")
    surfaces.append(F - F.min())

phi_grid = np.linspace(-180, 180, F.shape[1])
psi_grid = np.linspace(-180, 180, F.shape[0])

# Exclude duplicate periodic endpoints
# Define a fixed low-energy region using the final FES
mask = surfaces[-1][:-1, :-1] <= 20.0

differences = []
results = []

for i in range(len(times)-1):

    # Difference between successive FES estimates
    D = surfaces[i+1] - surfaces[i]

    # Align arbitrary free energy references
    offset = np.mean(D[:-1, :-1][mask])
    D = D - offset

    # RMSE across the full periodic grid
    rmse_all = np.sqrt(
        np.mean(D[:-1, :-1]**2)
    )

    # RMSE within the low-energy region
    rmse_low = np.sqrt(
        np.mean(D[:-1, :-1][mask]**2)
    )

    differences.append(D)
    results.append([
        times[i], times[i+1],
        rmse_all, rmse_low
    ])

    print(
        f"{times[i]}-{times[i+1]} ps: "
        f"Full RMSE = {rmse_all:.3f}, "
        f"Low-energy RMSE = {rmse_low:.3f} kJ/mol"
    )

results = np.array(results)

np.savetxt(
    "fes_rmse.dat", results,
    header="Start_ps End_ps RMSE_full RMSE_low_energy",
    fmt="%.4f"
)

# Plot FES difference maps
fig, axes = plt.subplots(
    1, 3, figsize=(14, 5), layout="constrained"
)

vmax = max(np.max(np.abs(D)) for D in differences)
vmax = max(vmax, 1e-6)

for i, ax in enumerate(axes):

    im = ax.contourf(
        phi_grid, psi_grid, differences[i],
        levels=np.linspace(-vmax, vmax, 31),
        cmap="RdBu_r"
    )

    ax.set_title(
        f"{times[i+1]/1000:.1f} - "
        f"{times[i]/1000:.1f} ns"
    )
    ax.set_xlabel(r"$\phi$ (degrees)")
    ax.set_ylabel(r"$\psi$ (degrees)")
    ax.set_aspect("equal")

fig.colorbar(
    im, ax=axes,
    label="Free energy difference (kJ/mol)"
)

plt.savefig("fes_difference_maps.png", dpi=300)
plt.close()

# Plot RMSE against simulation time
plt.figure(figsize=(6, 4))

plt.plot(
    results[:, 1]/1000, results[:, 2],
    "o-", label="Full CV space"
)

plt.plot(
    results[:, 1]/1000, results[:, 3],
    "s-", label="Low-energy region"
)

plt.xlabel("Simulation time (ns)")
plt.ylabel("FES RMSE (kJ/mol)")
plt.xticks([1.0, 1.5, 2.0])
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig("fes_rmse.png", dpi=300)
plt.close()

print("\nAll analyses completed.")

