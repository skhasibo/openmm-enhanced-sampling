
from openmm import *
from openmm.app import *
from openmm.unit import *
from openmm.app.metadynamics import BiasVariable, Metadynamics
from pathlib import Path
import numpy as np
import shutil
import tempfile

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

# ============================================================
# Detect the last successfully completed 500 ps block.
# Recover its accumulated bias for restarting metadynamics.
# Use a separate working directory to avoid mixing bias files
# from incomplete runs or independent simulations.
# ============================================================

completed = sorted(root.glob("block_*"))

last_ps = 0

if completed:
    previous = completed[-1]
    last_ps = int(previous.name.split("_")[-1])

bias_work = tempfile.TemporaryDirectory(
    prefix=".bias_work_", dir=root
)

bias_dir = Path(bias_work.name)

if last_ps > 0:
    for file in (previous / "bias").glob("bias_*.npy"):
        shutil.copy2(file, bias_dir)

print(f"Starting from {last_ps} ps", flush=True)

# Initialize well-tempered metadynamics.
# Deposit Gaussian hills every 1 ps.
# Save accumulated bias every 500 ps.

meta = Metadynamics(
    system,
    [phi, psi],
    temperature=300*kelvin,
    biasFactor=10.0,
    height=1.2*kilojoules_per_mole,
    frequency=500,
    saveFrequency=250000,
    biasDir=str(bias_dir)
)

# 4. Integrator and CUDA platform
integrator = LangevinMiddleIntegrator(
    300*kelvin, 1/picosecond, 2*femtoseconds
)
barostat.setRandomNumberSeed(43 + last_ps)
integrator.setRandomNumberSeed(43 + last_ps)

simulation = Simulation(
    pdb.topology, system, integrator,
    Platform.getPlatformByName("CUDA"),
    {"Precision": "mixed"}
)

# ============================================================
# Initialize from the original equilibrated structure,
# or restore the last successfully completed simulation block.
# ============================================================

if last_ps == 0:

    with open(root / "../01_unbiased_MD/equilibrated.xml") as f:
        state = XmlSerializer.deserialize(f.read())

    simulation.context.setPeriodicBoxVectors(
        *state.getPeriodicBoxVectors()
    )
    simulation.context.setPositions(state.getPositions())
    simulation.context.setVelocities(state.getVelocities())

    simulation.currentStep = 0
    simulation.context.setTime(0*picosecond)

else:

    simulation.loadState(str(previous / "state.xml"))
    simulation.currentStep = last_ps * 500

# ============================================================
# Run metadynamics in 500 ps blocks up to 10 ns.
# Each completed block contains:
#   1. Trajectory
#   2. Simulation statistics
#   3. Free energy surface
#   4. Simulation state
#   5. Accumulated bias
#
# Only mark a block as completed after saving all its files.
# This allows restarting from the last completed block.
# ============================================================

for time_ps in range(last_ps + 500, 10001, 500):

    block = Path(tempfile.mkdtemp(
        prefix=".partial_", dir=root
    ))

    simulation.reporters.append(
        DCDReporter(str(block / "metad.dcd"), 500)
    )

    simulation.reporters.append(
        StateDataReporter(
            str(block / "metad.csv"), 500,
            step=True, time=True,
            potentialEnergy=True,
            temperature=True,
            density=True, speed=True
        )
    )

    # Simulate another 500 ps
    meta.step(simulation, 250000)

    # Close trajectory and statistics reporters
    simulation.reporters.clear()

    # Save cumulative free energy surface
    fes = meta.getFreeEnergy().value_in_unit(
        kilojoules_per_mole
    )

    np.save(block / f"fes_{time_ps}ps.npy", fes)

    # Save physical simulation state
    simulation.saveState(str(block / "state.xml"))

    # Save matching accumulated bias
    shutil.copytree(bias_dir, block / "bias")

    # Mark the block as successfully completed
    block.rename(root / f"block_{time_ps:05d}")

    print(f"Completed {time_ps} ps", flush=True)

bias_work.cleanup()

print("10 ns metadynamics completed.")
