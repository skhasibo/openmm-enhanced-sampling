
from openmm import *
from openmm.app import *
from openmm.unit import *
from openmm.app.metadynamics import BiasVariable, Metadynamics
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent

# 1. Prepare the same physical system
pdb = PDBFile(str(root / "../00_system/alanine-dipeptide-explicit.pdb"))

forcefield = ForceField("amber14-all.xml", "amber14/tip3p.xml")

system = forcefield.createSystem(
    pdb.topology,
    nonbondedMethod=PME,
    nonbondedCutoff=1.0*nanometer,
    constraints=HBonds,
    rigidWater=True
)

barostat = MonteCarloBarostat(1*bar, 300*kelvin, 25)
barostat.setRandomNumberSeed(43)
system.addForce(barostat)

# 2. Define collective variables
phi_force = CustomTorsionForce("theta")
phi_force.addTorsion(4, 6, 8, 14)

psi_force = CustomTorsionForce("theta")
psi_force.addTorsion(6, 8, 14, 16)

phi = BiasVariable(
    phi_force, -np.pi, np.pi,
    0.35, periodic=True, gridWidth=181
)

psi = BiasVariable(
    psi_force, -np.pi, np.pi,
    0.35, periodic=True, gridWidth=181
)

# 3. Initialize well-tempered metadynamics
meta = Metadynamics(
    system,
    [phi, psi],
    temperature=300*kelvin,
    biasFactor=10.0,
    height=1.2*kilojoules_per_mole,
    frequency=500
)

# 4. Integrator and CUDA platform
integrator = LangevinMiddleIntegrator(
    300*kelvin, 1/picosecond, 2*femtoseconds
)
integrator.setRandomNumberSeed(43)

simulation = Simulation(
    pdb.topology, system, integrator,
    Platform.getPlatformByName("CUDA"),
    {"Precision": "mixed"}
)

# 5. Start from the unbiased equilibrated structure
with open(root / "../01_unbiased_MD/equilibrated.xml") as f:
    state = XmlSerializer.deserialize(f.read())

simulation.context.setPeriodicBoxVectors(
    *state.getPeriodicBoxVectors()
)
simulation.context.setPositions(state.getPositions())
simulation.context.setVelocities(state.getVelocities())

# 6. Output
simulation.reporters.append(
    DCDReporter("metad.dcd", 500)
)

simulation.reporters.append(
    StateDataReporter(
        "metad.csv", 500,
        step=True, time=True,
        potentialEnergy=True,
        temperature=True,
        density=True, speed=True
    )
)

# 7. Run 2 ns, saving FES every 500 ps
for i in range(1, 5):

    meta.step(simulation, 250000)

    fes = meta.getFreeEnergy().value_in_unit(
        kilojoules_per_mole
    )

    np.save(f"fes_{i*500}ps.npy", fes)

    print(f"Completed {i*500} ps", flush=True)

simulation.saveState("final_state.xml")
print("Metadynamics complete.")

