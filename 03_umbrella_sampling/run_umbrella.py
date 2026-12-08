
# ============================================================
# Umbrella Sampling of Alanine Dipeptide using OpenMM
#
# Apply a periodic harmonic restraint along phi.
# Each window has a different fixed restraint center.
#
# Equilibration: 100 ps
# Production: 1 ns
# ============================================================

from openmm import *
from openmm.app import *
from openmm.unit import *
from pathlib import Path
import numpy as np
import argparse

# 1. Select umbrella window from command line
parser = argparse.ArgumentParser()
parser.add_argument("window", type=int, choices=range(36))
args = parser.parse_args()

root = Path(__file__).resolve().parent
folder = root / "windows" / f"window_{args.window:02d}"

# Avoid accidentally overwriting completed simulations
if (folder / "final_state.xml").exists():
    print("Window already completed.")
    raise SystemExit(0)

# 2. Load initial configuration
data = np.load(folder / "initial_structure.npz")

positions = data["positions"]
box_vectors = data["box_vectors"]

center_deg = float(data["center_deg"])
center_rad = np.deg2rad(center_deg)

print(f"Window: {args.window:02d}")
print(f"Target phi: {center_deg} degrees")

# 3. Prepare the same physical system used in previous MD
pdb = PDBFile(str(
    root / "../00_system/alanine-dipeptide-explicit.pdb"
))

forcefield = ForceField(
    "amber14-all.xml", "amber14/tip3p.xml"
)

system = forcefield.createSystem(
    pdb.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0*nanometer,
    constraints=HBonds,
    rigidWater=True
)

# 4. Define the periodic harmonic umbrella potential
#
# U = 0.5 * k * delta_phi^2
#
# Use the shortest angular distance to handle
# the periodic boundary at -180/+180 degrees.

umbrella = CustomTorsionForce(
    "0.5*k*min(dtheta, 2*pi-dtheta)^2;"
    "dtheta=abs(theta-theta0);"
    "pi=3.141592653589793"
)

umbrella.addGlobalParameter("k", 300.0)
umbrella.addGlobalParameter("theta0", center_rad)

# Phi atom indices: C(ACE)-N-CA-C(ALA)
umbrella.addTorsion(4, 6, 8, 14)
umbrella.setUsesPeriodicBoundaryConditions(True)

system.addForce(umbrella)

# 5. Maintain NPT conditions
seed = 1000 + args.window

barostat = MonteCarloBarostat(
    1*bar, 300*kelvin, 25
)
barostat.setRandomNumberSeed(seed)
system.addForce(barostat)

integrator = LangevinMiddleIntegrator(
    300*kelvin,
    1/picosecond,
    2*femtoseconds
)
integrator.setRandomNumberSeed(seed)

# 6. Initialize CUDA simulation
simulation = Simulation(
    pdb.topology,
    system,
    integrator,
    Platform.getPlatformByName("CUDA"),
    {"Precision": "mixed"}
)

# Restore periodic box and atomic coordinates
simulation.context.setPeriodicBoxVectors(
    *[Vec3(*v)*nanometer for v in box_vectors]
)

simulation.context.setPositions(
    positions*nanometer
)

# 7. Minimization and equilibration under restraint
print("Minimizing...", flush=True)
simulation.minimizeEnergy()

simulation.context.setVelocitiesToTemperature(
    300*kelvin, seed
)

print("Equilibrating for 100 ps...", flush=True)
simulation.step(50000)

simulation.saveState(
    str(folder / "equilibrated.xml")
)

# 8. Save production trajectory every 1 ps
simulation.reporters.append(
    DCDReporter(
        str(folder / "umbrella.dcd"), 500
    )
)

simulation.reporters.append(
    StateDataReporter(
        str(folder / "umbrella.csv"), 500,
        step=True,
        time=True,
        potentialEnergy=True,
        temperature=True,
        density=True,
        speed=True
    )
)

# 9. Production: 1 ns under fixed umbrella restraint
print("Running 1 ns production...", flush=True)
simulation.step(500000)

simulation.reporters.clear()

simulation.saveState(
    str(folder / "final_state.xml")
)

print(f"Window {args.window:02d} completed.")

