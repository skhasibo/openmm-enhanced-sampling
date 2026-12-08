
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

# 5. Energy minimization
print("Minimizing...")
simulation.minimizeEnergy()

# 6. Equilibration: 100 ps
simulation.context.setVelocitiesToTemperature(300*kelvin, 42)

print("Equilibrating...")
simulation.step(50000)
simulation.saveState("equilibrated.xml")

# 7. Production MD: 2 ns
simulation.reporters.append(
    DCDReporter("unbiased.dcd", 500)
)

simulation.reporters.append(
    StateDataReporter(
        "unbiased.csv", 500,
        step=True, time=True,
        potentialEnergy=True,
        temperature=True,
        density=True, speed=True
    )
)

print("Production MD...")
simulation.step(1000000)

# 8. Save final state
simulation.saveState("final_state.xml")
print("Simulation complete.")

