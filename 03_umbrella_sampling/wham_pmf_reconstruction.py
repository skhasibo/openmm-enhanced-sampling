"""Periodic, binned WHAM for alanine dipeptide umbrella sampling.

Run from any directory; paths are relative to this script. Requires NumPy
and Matplotlib. All energies are in kJ/mol and input angles in degrees.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Simulation parameters: must match run_umbrella.py.
ROOT = Path(__file__).resolve().parent
TEMPERATURE = 300.0
R = 0.008314462618  # kJ/(mol K)
RT = R * TEMPERATURE
K = 300.0  # kJ/mol/rad^2
CENTERS = np.arange(-180., 180., 10.)
NFRAMES = 1000
BIN_WIDTH = 2.0  # degrees; separate from 10-degree window spacing
TOL = 1e-9  # dimensionless window-offset tolerance
MAX_ITER = 100000


def wrap(angle):
    """Shortest periodic angular displacement, in [-180, 180)."""
    return (angle + 180.) % 360. - 180.


def logsumexp(a, axis=None):
    """Stable log(sum(exp(a))) using NumPy only."""
    return np.logaddexp.reduce(a, axis=axis)


def load_angles():
    # Input from umbrella_window_sampling_analysis.py: time, phi, psi.
    # Production frames only; the 100 ps equilibration was not recorded.
    data = []
    for i, center in enumerate(CENTERS):
        folder = ROOT / 'windows' / f'window_{i:02d}'
        arr = np.loadtxt(folder / 'phi_psi.dat', ndmin=2)
        if arr.shape != (NFRAMES, 3) or not np.isfinite(arr).all():
            raise ValueError(f'Unexpected data in {folder}: {arr.shape}')
        if not np.allclose(arr[:, 0], np.arange(1, NFRAMES+1)):
            raise ValueError(f'Unexpected production times in {folder}')
        with np.load(folder / 'initial_structure.npz') as start:
            if not np.isclose(float(start['center_deg']), center):
                raise ValueError(f'Window center mismatch in {folder}')
        data.append(wrap(arr[:, 1]))
    return np.array(data)


def wham(samples, bin_width=BIN_WIDTH):
    # Part 1: Build common histograms. H[i,b] is the count in bin b
    # from window i. N[i] is the number of samples in that window.
    nbins = int(round(360 / bin_width))
    if bin_width <= 0 or not np.isclose(nbins*bin_width, 360):
        raise ValueError('Bin width must divide 360 degrees')
    edges = np.linspace(-180, 180, nbins+1)
    phi = (edges[:-1] + edges[1:]) / 2
    H = np.array([np.histogram(wrap(s), bins=edges)[0] for s in samples])
    N = H.sum(axis=1)
    counts = H.sum(axis=0)
    if np.any(N == 0):
        raise ValueError('Empty umbrella window')
    # Check connectivity of observed histogram overlaps, including periodic
    # neighbors. The graph must be connected for identifiable offsets.
    shared = (H > 0).astype(int) @ (H > 0).astype(int).T > 0
    seen = {0}
    while True:
        new = seen | set(np.flatnonzero(shared[list(seen)].any(axis=0)))
        if new == seen:
            break
        seen = new
    if len(seen) != len(N):
        raise ValueError('Window histogram overlap graph is disconnected')
    sampled = counts > 0  # no invented probabilities for unvisited bins

    # Part 2: Evaluate all umbrella energies at each histogram bin center.
    # u[i,b] = U_i(phi_b)/(RT), a dimensionless bias energy.
    # IMPORTANT: convert periodic angular displacements to radians.
    delta = np.deg2rad(wrap(phi[None, sampled] - CENTERS[:, None]))
    u = 0.5 * K * delta**2 / RT
    logN = np.log(N)
    logH = np.log(counts[sampled])

    # Part 3: Solve the coupled WHAM equations in log space.
    # p_b = sum_i H_ib / sum_i N_i exp(f_i - u_ib)
    # f_i = -ln(sum_b p_b exp(-u_ib))
    # p_b is probability mass per equal-width bin, and f_i is a
    # dimensionless window normalization offset. Fix f_0 = 0 because
    # the overall additive reference is arbitrary.
    f = np.zeros(len(N))
    def probability(f):
        logp = logH - logsumexp(logN[:, None] + f[:, None] - u, axis=0)
        return logp - logsumexp(logp)
    for iteration in range(1, MAX_ITER+1):
        logp = probability(f)
        new_f = -logsumexp(logp[None, :] - u, axis=1)
        new_f -= new_f[0]
        residual = np.max(np.abs(new_f - f))
        f = new_f
        if residual < TOL:
            break
    else:
        raise RuntimeError(f'WHAM failed to converge: residual={residual:g}')

    # Part 4: Convert the final unbiased probabilities to the relative PMF.
    # F = -RT ln(p); the equal bin width contributes only a constant.
    # Unsampled bins are NaN, not a fabricated large free energy.
    logp = probability(f)
    p = np.zeros(nbins)
    p[sampled] = np.exp(logp)
    pmf = np.full(nbins, np.nan)
    pmf[sampled] = -RT * logp
    pmf -= np.nanmin(pmf)
    return phi, p, pmf, counts, f, iteration, residual


def main():
    samples = load_angles()
    phi, p, pmf, counts, f, niter, residual = wham(samples)
    out = ROOT / 'analysis'
    out.mkdir(exist_ok=True)
    np.savetxt(out / 'wham_pmf.dat', np.column_stack((phi, pmf, p, counts)),
               fmt=['%.6f', '%.8f', '%.12e', '%d'],
               header='Phi_deg PMF_kJ_per_mol Probability_per_bin Total_raw_count')
    np.savetxt(out / 'wham_window_offsets.dat',
               np.column_stack((CENTERS, f*RT)), fmt='%.8f',
               header='Window_center_deg Relative_offset_kJ_per_mol')

    # Part 5: Plot the periodic PMF. Repeat the end bins outside the
    # principal interval so the curve joins continuously at the seam.
    # NaNs deliberately leave a gap wherever no observations exist.
    x = np.r_[phi[-1]-360, phi, phi[0]+360]
    y = np.r_[pmf[-1], pmf, pmf[0]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y, linewidth=2, label='Umbrella sampling (WHAM)')
    ax.set(xlim=(-180, 180), xticks=np.arange(-180, 181, 60),
           xlabel=r'$\phi$ (degrees)', ylabel='PMF (kJ/mol)',
           title='Alanine dipeptide: periodic WHAM')
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'wham_pmf.png', dpi=300)
    plt.close(fig)
    print(f'Windows: {len(samples)}; total frames: {samples.size}')
    print(f'WHAM iterations: {niter}; residual: {residual:.3e} (dimensionless)')
    print(f'Sampled bins: {np.count_nonzero(counts)}/{len(counts)}')
    print(f'Probability sum: {p.sum():.10f}')
    print(f'PMF minimum: phi = {phi[np.nanargmin(pmf)]:.1f} degrees')
    print('Numerical WHAM convergence does not establish sampling convergence.')
    print('Initial PMF uses raw correlated frames; no uncertainty estimate yet.')
    print(f'Outputs saved in {out}')


if __name__ == '__main__':
    main()
