
# ============================================================
# Prepare initial configurations for umbrella sampling.
#
# Select the configuration closest to each target phi angle
# from the 10 ns metadynamics trajectory.
#
# Account for periodic angular distances and preserve
# atomic positions and periodic box vectors.
# ============================================================

import MDAnalysis as mda
import numpy as np
from pathlib import Path

root = Path(__file__).resolve().parent
meta = root / "../02_metadynamics_10ns"

# Load dihedral angles and trajectory blocks
angles = np.loadtxt(meta / "phi_psi.dat")

trajectories = sorted(meta.glob("block_*/metad.dcd"))

u = mda.Universe(
    str(root / "../00_system/alanine-dipeptide-explicit.pdb"),
    [str(p) for p in trajectories]
)

assert len(u.trajectory) == len(angles) == 10000

# Define 36 umbrella window centers
centers = np.arange(-180, 180, 10)

output = root / "windows"
output.mkdir(exist_ok=True)

records = []

for i, center in enumerate(centers):

    # Calculate shortest periodic angular distance
    distance = np.abs(
        (angles[:, 0] - center + 180) % 360 - 180
    )

    # Identify closest configuration
    frame = np.argmin(distance)
    ts = u.trajectory[frame]

    # Create individual window directory
    folder = output / f"window_{i:02d}"
    folder.mkdir(exist_ok=True)

    # Convert MDAnalysis coordinates from angstrom to nm
    np.savez(
        folder / "initial_structure.npz",
        positions=ts.positions / 10,
        box_vectors=ts.triclinic_dimensions / 10,
        center_deg=center
    )

    records.append([
        i, center, frame,
        angles[frame, 0],
        angles[frame, 1],
        distance[frame]
    ])

    print(
        f"Window {i:02d}: target={center:4d}, "
        f"selected={angles[frame, 0]:8.3f}, "
        f"error={distance[frame]:.3f} degrees"
    )

# Save configuration selection details
np.savetxt(
    root / "window_centers.dat",
    records,
    header="Window Target_phi Frame Actual_phi Actual_psi Error",
    fmt=["%d", "%d", "%d", "%.4f", "%.4f", "%.4f"]
)

print("All umbrella windows prepared.")

