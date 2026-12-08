
import MDAnalysis as mda
from MDAnalysis.analysis.dihedrals import Dihedral
import numpy as np
import matplotlib.pyplot as plt

# Load topology and trajectory
# Combine the original 2 ns trajectory with the
# extended 8 ns trajectory for complete 10 ns analysis.

u = mda.Universe(
    "../00_system/alanine-dipeptide-explicit.pdb",
    [
        "../01_unbiased_MD/unbiased.dcd",
        "unbiased_extension.dcd"
    ]
)

print("Total frames:", len(u.trajectory))

# Define phi and psi using zero-based indices
phi = u.atoms[[4, 6, 8, 14]]
psi = u.atoms[[6, 8, 14, 16]]

# Verify atom selections
print("Phi:", phi.names)
print("Psi:", psi.names)

# Calculate dihedral angles (degrees)
d = Dihedral([phi, psi]).run()
angles = d.results.angles

# Save numerical data
np.savetxt(
    "phi_psi.dat", angles,
    header="Phi(deg) Psi(deg)",
    fmt="%.4f"
)

# Ramachandran plot
fig, ax = plt.subplots(figsize=(6, 6))

ax.scatter(
    angles[:, 0], angles[:, 1],
    s=5, alpha=0.4, color="royalblue"
)

ax.set_xlabel(r"$\phi$ (degrees)", fontsize=14)
ax.set_ylabel(r"$\psi$ (degrees)", fontsize=14)
ax.set_xlim(-180, 180)
ax.set_ylim(-180, 180)
ax.set_xticks(np.arange(-180, 181, 60))
ax.set_yticks(np.arange(-180, 181, 60))
ax.set_aspect("equal")
ax.set_title("Alanine dipeptide: Unbiased MD (10 ns)")
ax.grid(alpha=0.2)

plt.tight_layout()
plt.savefig("ramachandran.png", dpi=300)
plt.savefig("ramachandran.pdf")
plt.close()

