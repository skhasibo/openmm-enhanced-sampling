
import MDAnalysis as mda
from MDAnalysis.analysis.dihedrals import Dihedral
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. Calculate phi and psi using MDAnalysis
# ==========================================
from pathlib import Path

# Combine all 500 ps trajectory blocks in chronological order
trajectories = sorted(Path(".").glob("block_*/metad.dcd"))

assert len(trajectories) == 20, "Incomplete simulation"

u = mda.Universe(
    "../00_system/alanine-dipeptide-explicit.pdb",
    [str(p) for p in trajectories]
)

print("Total trajectory blocks:", len(trajectories))
print("Total frames:", len(u.trajectory))

phi = u.atoms[[4, 6, 8, 14]]
psi = u.atoms[[6, 8, 14, 16]]

angles = Dihedral([phi, psi]).run().results.angles

np.savetxt(
    "phi_psi.dat", angles,
    header="Phi(deg) Psi(deg)",
    fmt="%.4f"
)

unbiased = np.loadtxt("../01_unbiased_MD_10ns/phi_psi.dat")

# ==========================================
# 2. Compare conformational sampling
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

for ax, data, title, color in zip(
    axes,
    [unbiased, angles],
    ["Unbiased MD (10 ns)", "Metadynamics (10 ns)"],
    ["royalblue", "darkorange"]
):
    ax.scatter(
        data[:, 0], data[:, 1],
        s=5, alpha=0.4, color=color
    )

    ax.set_xlabel(r"$\phi$ (degrees)")
    ax.set_ylabel(r"$\psi$ (degrees)")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-180, 180)
    ax.set_xticks(np.arange(-180, 181, 60))
    ax.set_yticks(np.arange(-180, 181, 60))
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("ramachandran_comparison.png", dpi=300)
plt.close()

# ==========================================
# 3. Free energy surface
# ==========================================

# Load the cumulative FES after 10 ns
fes = np.load("block_10000/fes_10000ps.npy")

# Set global minimum to zero
fes = fes - np.min(fes)

# OpenMM array order: [psi, phi]
phi_grid = np.linspace(-180, 180, fes.shape[1])
psi_grid = np.linspace(-180, 180, fes.shape[0])

fig, ax = plt.subplots(figsize=(7, 6))

im = ax.contourf(
    phi_grid, psi_grid, fes,
    levels=np.linspace(0, 40, 21),
    cmap="viridis", extend="max"
)

plt.colorbar(im, ax=ax, label="Free energy (kJ/mol)")

ax.set_xlabel(r"$\phi$ (degrees)")
ax.set_ylabel(r"$\psi$ (degrees)")
ax.set_title("Well-tempered metadynamics: 10 ns")
ax.set_aspect("equal")
ax.set_xticks(np.arange(-180, 181, 60))
ax.set_yticks(np.arange(-180, 181, 60))

plt.tight_layout()
plt.savefig("free_energy_surface.png", dpi=300)
plt.close()

# ==========================================
# 4. Free energy convergence
# ==========================================

# Visualize FES evolution at every 500 ps
fig, axes = plt.subplots(
    4, 5, figsize=(20, 16),
    layout="constrained"
)

times = range(500, 10001, 500)

for ax, time in zip(axes.flat, times):
    F = np.load(f"block_{time:05d}/fes_{time}ps.npy")
    F -= F.min()

    im = ax.contourf(
        phi_grid, psi_grid, F,
        levels=np.linspace(0, 40, 21),
        cmap="viridis", extend="max"
    )

    ax.set_title(f"{time / 1000:.1f} ns")
    ax.set_xlabel(r"$\phi$ (degrees)")
    ax.set_ylabel(r"$\psi$ (degrees)")
    ax.set_aspect("equal")

fig.colorbar(
    im, ax=axes,
    label="Free energy (kJ/mol)"
)

plt.savefig("fes_convergence.png", dpi=300)
plt.close()

print("Analysis complete.")

