"""Diagnose sampling in the 36 phi umbrella windows of alanine dipeptide.
Run after all windows have finished. Requires MDAnalysis, NumPy, Matplotlib.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CENTERS = np.arange(-180, 180, 10)
EDGES = np.arange(-180, 181, 5)  # identical 5-degree bins
NFRAMES = 1000  # 1 ns production, saved every 1 ps


def wrap(angle):
    """Map angles to [-180, 180), including the periodic seam."""
    return (angle + 180) % 360 - 180


def extract_angles():
    """Read production trajectories, not the 100 ps equilibration."""
    import MDAnalysis as mda
    from MDAnalysis.analysis.dihedrals import Dihedral

    folders = [ROOT / 'windows' / f'window_{i:02d}' for i in range(36)]
    required = ('initial_structure.npz', 'umbrella.dcd', 'final_state.xml')
    missing = [f'{p.name}/{f}' for p in folders for f in required
               if not (p / f).is_file()]
    if missing:
        raise RuntimeError('Incomplete windows: ' + ', '.join(missing))
    data = []
    for i, folder in enumerate(folders):
        with np.load(folder / 'initial_structure.npz') as init:
            center = float(init['center_deg'])
        if not np.isclose(center, CENTERS[i]):
            raise ValueError(f'Unexpected restraint center in {folder}')
        u = mda.Universe(str(ROOT / '../00_system/alanine-dipeptide-explicit.pdb'),
                         str(folder / 'umbrella.dcd'))
        phi = u.atoms[[4, 6, 8, 14]]  # C(ACE)-N-CA-C(ALA)
        psi = u.atoms[[6, 8, 14, 16]]  # N-CA-C(ALA)-N(NME)
        if list(phi.names) != ['C', 'N', 'CA', 'C'] or list(psi.names) != ['N', 'CA', 'C', 'N']:
            raise ValueError('Unexpected atom ordering in topology')
        if len(u.trajectory) != NFRAMES:
            raise ValueError(f'{folder.name}: expected {NFRAMES} frames, got {len(u.trajectory)}')
        angles = wrap(Dihedral([phi, psi]).run().results.angles)
        if not np.isfinite(angles).all():
            raise ValueError(f'Nonfinite dihedral values in {folder.name}')
        # Use known production output interval (1 ps), not DCD header time.
        time = np.arange(1, len(angles) + 1)  # ps relative to production start
        np.savetxt(folder / 'phi_psi.dat', np.column_stack((time, angles)),
                   fmt=['%d', '%.6f', '%.6f'], header='Time_ps Phi_deg Psi_deg')
        data.append(angles)
        print(f'{folder.name}: center={center:6.1f} deg, {len(angles)} frames', flush=True)
    return np.array(data)


def analyze(data, out):
    """Compare normalized periodic histograms and diagnose orthogonal sampling."""
    if data.shape != (36, NFRAMES, 2) or not np.isfinite(data).all():
        raise ValueError('Expected 36 windows x 1000 frames x 2 finite angles')
    data = wrap(data)
    out.mkdir(parents=True, exist_ok=True)
    # Probability mass in each bin: counts divided by number of frames.
    def histogram(values):
        counts = np.histogram(values, bins=EDGES)[0]
        return counts / counts.sum()

    phi_hist = np.array([histogram(a[:, 0]) for a in data])
    psi_hist = np.array([histogram(a[:, 1]) for a in data])
    # Overlay every phi histogram. Duplicate boundary bin centers for a
    # continuous periodic view at -180/+180; normalization is not changed.
    x = (EDGES[:-1] + EDGES[1:]) / 2
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, h in enumerate(phi_hist):
        ax.plot(np.r_[x[-1]-360, x, x[0]+360], np.r_[h[-1], h, h[0]],
                color=plt.cm.twilight(i / 36), lw=1.3)
    ax.set(xlim=(-180, 180), xticks=np.arange(-180, 181, 30),
           xlabel=r'$\phi$ (degrees)', ylabel='Probability per 5-degree bin',
           title='Umbrella sampling: neighboring window histograms')
    ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out / 'phi_histogram_overlap.png', dpi=200); plt.close(fig)

    # Overlap coefficient = sum(min(p_i, p_j)), between 0 and 1.
    # Include final +170 / first -180 pair, which are periodic neighbors.
    overlap = np.minimum(phi_hist, np.roll(phi_hist, -1, axis=0)).sum(axis=1)
    np.savetxt(out / 'neighbor_overlap.dat',
               np.column_stack((np.arange(36), CENTERS, np.roll(CENTERS, -1), overlap)),
               fmt=['%d', '%d', '%d', '%.6f'],
               header='Window Center_deg Next_center_deg Overlap_coefficient')
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(CENTERS, overlap, width=8)
    ax.set(xlim=(-186, 176), ylim=(0, 1), xticks=np.arange(-180, 180, 30),
           xlabel='Window center (degrees); compared with next periodic window',
           ylabel='Overlap coefficient', title='Adjacent-window histogram overlap')
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout(); fig.savefig(out / 'neighbor_overlap.png', dpi=200); plt.close(fig)
    print(f'\nLowest adjacent overlap: {overlap.min():.3f}')
    print(f'Mean adjacent overlap: {overlap.mean():.3f}')
    print('Five weakest neighboring pairs:')
    for i in np.argsort(overlap)[:5]:
        print(f'  {CENTERS[i]:4d} / {CENTERS[(i+1)%36]:4d} deg: {overlap[i]:.3f}')
    if np.any(overlap == 0):
        print('WARNING: at least one adjacent pair has zero observed histogram overlap.')

    # Psi is NOT restrained. A heatmap shows conditional sampling in each
    # biased phi window, not equilibrium populations of the whole system.
    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.pcolormesh(np.arange(-185, 176, 10), EDGES, psi_hist.T, shading='flat')
    ax.set(xlabel=r'Umbrella center $\phi$ (degrees)', ylabel=r'$\psi$ (degrees)',
           xticks=np.arange(-180, 180, 30), yticks=np.arange(-180, 181, 60),
           title='Unrestrained psi sampling in individual umbrella windows')
    fig.colorbar(im, ax=ax, label='Probability per 5-degree bin within window')
    fig.tight_layout(); fig.savefig(out / 'psi_window_sampling.png', dpi=200); plt.close(fig)

    # Plot psi time series for every window to detect persistent trapping.
    # Scatter avoids artificial lines at the periodic +/-180-degree seam.
    fig, axes = plt.subplots(6, 6, figsize=(16, 12), sharex=True, sharey=True,
                             layout='constrained')
    time_ns = np.arange(1, NFRAMES + 1) / 1000
    for i, ax in enumerate(axes.flat):
        ax.scatter(time_ns, data[i, :, 1], s=1, alpha=.65)
        ax.set_title(f'phi center = {CENTERS[i]}°', fontsize=10)
        ax.set(xlim=(0, 1), ylim=(-180, 180), yticks=[-180, 0, 180], xticks=[0, .5, 1])
    fig.supxlabel('Production time (ns)'); fig.supylabel('Psi (degrees)')
    fig.savefig(out / 'psi_timeseries.png', dpi=200); plt.close(fig)

    # Summarize actual phi fluctuations relative to the restraint center.
    # Use periodic displacements instead of naive arithmetic on raw angles.
    delta = wrap(data[:, :, 0] - CENTERS[:, None])
    np.savetxt(out / 'window_statistics.dat', np.column_stack((
        np.arange(36), CENTERS, np.full(36, NFRAMES), delta.mean(axis=1),
        delta.std(axis=1, ddof=1))), fmt=['%d', '%d', '%d', '%.5f', '%.5f'],
        header='Window Center_deg Frames Mean_phi_displacement_deg SD_phi_displacement_deg')
    print(f'\nAnalysis complete: {out}')


if __name__ == '__main__':
    angles = extract_angles()
    analyze(angles, ROOT / 'analysis')
