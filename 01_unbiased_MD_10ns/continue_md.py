
from openmm import *
from openmm.app import *
from openmm.unit import *
from pathlib import Path

# 1. Load structure
root = Path(__file__).resolve().parent
pdb = PDBFile(str(root / "../00_system/alanine-dipeptide-explicit.pdb"))

# 2. Force field and system
forcefield = ForceField("amber14-all.xml", "amber14/tip3p.xml")

system = forcefield.createSystem(
    pdb.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0*nanometer,
    constraints=HBonds,
    rigidWater=True
)

# 3. NPT ensemble
barostat = MonteCarloBarostat(1*bar, 300*kelvin, 25)
barostat.setRandomNumberSeed(42)
system.addForce(barostat)

integrator = LangevinMiddleIntegrator(
    300*kelvin,
    1/picosecond,
    2*femtoseconds
)
integrator.setRandomNumberSeed(42)

# 4. CUDA platform
platform = Platform.getPlatformByName("CUDA")

simulation = Simulation(
    pdb.topology, system, integrator,
    platform, {"Precision": "mixed"}
)

simulation.context.setPositions(pdb.positions)

# ============================================================
# Continue unbiased MD from the previous 2 ns simulation.
# Restore positions, velocities and periodic box from XML.
# No additional minimization or equilibration is required.
# ============================================================

simulation.loadState(
    str(root / "../01_unbiased_MD/final_state.xml")
)

# Original simulation: 100 ps equilibration + 2 ns production
simulation.currentStep = 1050000

# Save the additional 8 ns trajectory separately
simulation.reporters.append(
    DCDReporter("unbiased_extension.dcd", 500)
)

simulation.reporters.append(
    StateDataReporter(
        "unbiased_extension.csv", 500,
        step=True, time=True,
        potentialEnergy=True,
        temperature=True,
        density=True, speed=True
    )
)

# 8 ns / 2 fs = 4,000,000 integration steps
print("Continuing unbiased MD for 8 ns...", flush=True)
simulation.step(4000000)

simulation.saveState("final_state_10ns.xml")

print("10 ns unbiased MD completed.")
