"""WHAM convergence and block-bootstrap uncertainty for periodic phi umbrellas.

Requires NumPy, SciPy, Matplotlib, and the previous wham_pmf_reconstruction.py.
Run from any directory. Inputs: windows/window_XX/phi_psi.dat and initial_structure.npz.
All energies are kJ/mol; production frames are 1 ps apart.
"""
from pathlib import Path
import argparse
import numpy as np
from scipy.optimize import root
from scipy.special import logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wham_pmf_reconstruction import (load_angles, wham, wrap, RT, K, CENTERS,
                                     NFRAMES, BIN_WIDTH)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'

# ============================================================
# PART A: Fast WHAM solver for repeated bootstrap calculations
# ============================================================
# Same binned periodic WHAM equations as the original script.
# scipy.optimize.root solves the self-consistency equations for
# dimensionless window offsets, with the first offset fixed to 0.
# An analytical Jacobian accelerates the repeated calculations.
# A numerical residual check ensures the solution is self-consistent.
EDGES = np.linspace(-180, 180, int(round(360/BIN_WIDTH))+1)
PHI = (EDGES[:-1] + EDGES[1:]) / 2
U = 0.5*K*np.deg2rad(wrap(PHI[None, :] - CENTERS[:, None]))**2 / RT


def fast_wham(H, initial_f):
    H = np.asarray(H)
    N = H.sum(axis=1)
    counts = H.sum(axis=0)
    if np.any(N == 0):
        raise ValueError('Empty umbrella window')
    # All windows must be connected by observed histogram overlaps.
    present = (H > 0).astype(int)
    adjacent = (present @ present.T) > 0
    seen = np.zeros(len(N), dtype=bool)
    seen[0] = True
    while True:
        new = seen | adjacent[seen].any(axis=0)
        if np.array_equal(new, seen):
            break
        seen = new
    if not seen.all():
        raise ValueError('Disconnected window overlap graph')
    sampled = counts > 0
    u = U[:, sampled]
    logN = np.log(N)
    logH = np.log(counts[sampled])

    def terms(x):
        f = np.r_[0., x]
        a = logN[:, None] + f[:, None] - u
        logden = logsumexp(a, axis=0)
        # Unnormalized log probabilities; the constant cancels in offsets.
        q = logH - logden
        logz = logsumexp(q[None, :] - u, axis=1)
        target = -logz + logz[0]
        return a, logden, q, logz, f, target

    def residual(x):
        _, _, _, _, f, target = terms(x)
        return (f-target)[1:]

    def jac(x):
        a, logden, q, logz, _, _ = terms(x)
        # Derivative of each window normalization with respect to offsets.
        responsibility = np.exp(a-logden)
        conditional = np.exp(q[None, :]-u-logz[:, None])
        m = conditional @ responsibility.T
        return np.eye(len(N)-1) - (m[1:, 1:] - m[0, 1:])

    sol = root(residual, np.asarray(initial_f)[1:], jac=jac,
               method='hybr', options={'xtol': 1e-10})
    err = np.max(np.abs(residual(sol.x)))
    if not np.isfinite(err) or err > 1e-8:
        raise RuntimeError(f'WHAM root residual too large: {err:g}')
    _, _, q, _, _, _ = terms(sol.x)
    pmf = np.full(len(PHI), np.nan)
    pmf[sampled] = -RT*(q-logsumexp(q))
    pmf -= np.nanmin(pmf)
    return pmf, err


def histograms(samples):
    return np.array([np.histogram(wrap(s), bins=EDGES)[0] for s in samples])


def align(pmf, ref):
    # A common reference is required: free energies have arbitrary offsets.
    # Use the full-data minimum bin for ALL curves, not each curve's own min.
    if not np.isfinite(pmf[ref]):
        raise ValueError('Common reference bin not sampled')
    return pmf - pmf[ref]


def rmse(a, b, region):
    mask = region & np.isfinite(a) & np.isfinite(b)
    if not mask.any():
        return np.nan, 0
    return np.sqrt(np.mean((a[mask]-b[mask])**2)), int(mask.sum())


def periodic(x, y):
    # Extend one bin on each side to display the periodic seam correctly.
    return np.r_[x[-1]-360, x, x[0]+360], np.r_[y[-1], y, y[0]]


def axis_style(ax):
    ax.set(xlim=(-180,180), xticks=np.arange(-180,181,60),
           xlabel=r'$\phi$ (degrees)', ylabel='Relative PMF (kJ/mol)')
    ax.grid(alpha=.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--block-ps', type=int, default=100,
                        help='Nonoverlapping block length in ps (default 100)')
    parser.add_argument('--replicates', type=int, default=200)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    if args.block_ps <= 0 or NFRAMES % args.block_ps or NFRAMES//args.block_ps < 2:
        parser.error('Block length must divide 1000 ps and leave >=2 blocks')
    if args.replicates < 20:
        parser.error('Use at least 20 replicates (200 or more recommended)')
    OUT.mkdir(exist_ok=True)
    tag = f'block{args.block_ps}ps'
    samples = load_angles()  # 36 windows x 1000 phi observations

    # ============================================================
    # PART B: Cumulative convergence and independent time segments
    # ============================================================
    # Reconstruct the full-data PMF using the original implementation.
    # Check the accelerated solver against it before using that solver
    # for the prefix and bootstrap analyses.
    phi, _, full, counts, offsets, _, _ = wham(samples)
    assert np.allclose(phi, PHI)
    ref = np.nanargmin(full)
    full = align(full, ref)
    check, _ = fast_wham(histograms(samples), offsets)
    check = align(check, ref)
    if not np.allclose(full, check, atol=1e-5, rtol=0, equal_nan=True):
        raise RuntimeError('Fast WHAM does not reproduce original WHAM')
    low = np.isfinite(full) & (full <= 20.)
    all_bins = np.isfinite(full)
    print(f'Reference phi = {phi[ref]:.1f} degrees; low-energy bins = {low.sum()}')
    print('Fast WHAM agrees with original WHAM.', flush=True)
    times = [250, 500, 750, 1000]
    profiles = []
    rows = []
    for t in times:
        F, err = fast_wham(histograms(samples[:, :t]), offsets)
        F = align(F, ref)
        a, na = rmse(F, full, all_bins)
        b, nb = rmse(F, full, low)
        profiles.append(F)
        rows.append([t, a, b, na, nb])
        print(f'{t} ps vs 1000 ps: full RMSE={a:.3f}, low={b:.3f} kJ/mol; '
              f'common bins={na}/{all_bins.sum()}, {nb}/{low.sum()}', flush=True)
    rows = np.asarray(rows)
    np.savetxt(OUT/'wham_cumulative_rmse.dat', rows, fmt='%.8g',
               header='Time_ps RMSE_full_kJmol RMSE_low_kJmol Common_full_bins Common_low_bins')
    np.savetxt(OUT/'wham_cumulative_pmf.dat', np.column_stack([phi]+profiles),
               header='Phi_deg PMF_250ps PMF_500ps PMF_750ps PMF_1000ps')
    fig, ax = plt.subplots(figsize=(8,5))
    for t, F in zip(times, profiles):
        ax.plot(*periodic(phi,F), label=f'{t} ps/window')
    axis_style(ax); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'wham_cumulative_pmf.png',dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6,4))
    ax.plot(rows[:,0],rows[:,1],'o-',label='Full PMF')
    ax.plot(rows[:,0],rows[:,2],'s-',label='Low-energy region')
    ax.set(xlabel='Production used per window (ps)',ylabel='RMSE vs 1000 ps (kJ/mol)',xticks=times)
    ax.grid(alpha=.2); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'wham_cumulative_rmse.png',dpi=300); plt.close(fig)

    # Nonoverlapping half-trajectories provide a complementary check.
    # They do not share frames, unlike the cumulative curves; they still
    # may be correlated and are NOT independent simulation replicas.
    first = profiles[1]
    second, _ = fast_wham(histograms(samples[:,500:]),offsets)
    second = align(second,ref)
    a, na = rmse(first,second,all_bins); b, nb = rmse(first,second,low)
    print(f'First vs second 500 ps: full RMSE={a:.3f}, low={b:.3f} kJ/mol; common bins={na}, {nb}',flush=True)
    np.savetxt(OUT/'wham_half_comparison.dat',np.column_stack([phi,first,second]),
               header='Phi_deg PMF_first_500ps PMF_last_500ps')
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(*periodic(phi,first),label='First 500 ps')
    ax.plot(*periodic(phi,second),label='Last 500 ps')
    axis_style(ax); ax.legend(); fig.tight_layout()
    fig.savefig(OUT/'wham_half_comparison.png',dpi=300);plt.close(fig)

    # ============================================================
    # PART C: Nonoverlapping block bootstrap within each window
    # ============================================================
    # Keep the chronological order inside every sampled block. Resample
    # the blocks independently for each window (with replacement), keeping
    # the total duration and number of samples per window unchanged.
    # Histograms are additive, so precomputing block histograms gives
    # exactly the same WHAM input as concatenating resampled angles.
    # This estimates finite-sampling uncertainty conditional on observed
    # states; unvisited metastable states and hidden psi barriers are not
    # captured. Compare several block sizes to assess sensitivity.
    nblocks=NFRAMES//args.block_ps
    block_H=np.array([[np.histogram(wrap(b),bins=EDGES)[0]
                       for b in s.reshape(nblocks,args.block_ps)] for s in samples])
    rng=np.random.default_rng(args.seed)
    boots=[]; failed=0
    for r in range(args.replicates):
        selected=rng.integers(0,nblocks,size=(len(samples),nblocks))
        H=block_H[np.arange(len(samples))[:,None],selected].sum(axis=1)
        try:
            F, _=fast_wham(H,offsets)
            boots.append(align(F,ref))
        except (ValueError,RuntimeError) as exc:
            failed+=1
            print(f'Bootstrap {r+1} failed: {exc}',flush=True)
        if (r+1)%50==0 or r+1==args.replicates:
            print(f'Bootstrap {r+1}/{args.replicates} complete',flush=True)
    print(f'Successful bootstrap replicates: {len(boots)}/{args.replicates}')
    if len(boots)<max(20, .95*args.replicates):
        raise RuntimeError('Too many failed replicates; uncertainty not reliable')
    boots=np.asarray(boots)
    # Pointwise uncertainty of PMF, not standard deviation of raw phi angles.
    # Percentile intervals require adequate observed support per bin. Report
    # valid counts; do not fill unsampled bins or silently assign zero error.
    valid=np.isfinite(boots).sum(axis=0)
    sd=np.full(len(phi),np.nan); lower=sd.copy(); upper=sd.copy()
    for j in range(len(phi)):
        if valid[j]>=max(20,.95*args.replicates):
            vals=boots[np.isfinite(boots[:,j]),j]
            sd[j]=np.std(vals,ddof=1)
            lower[j],upper[j]=np.percentile(vals,[2.5,97.5])
    np.savez_compressed(OUT/f'wham_bootstrap_{tag}.npz',phi=phi,pmfs=boots,
                        reference_phi=phi[ref],block_ps=args.block_ps,
                        requested_replicates=args.replicates,seed=args.seed)
    np.savetxt(OUT/f'wham_bootstrap_{tag}.dat',
               np.column_stack([phi,full,sd,lower,upper,valid]),
               header='Phi_deg Full_PMF Bootstrap_SE CI_2.5percent CI_97.5percent Valid_replicates')
    fig,ax=plt.subplots(figsize=(8,5))
    ax.plot(*periodic(phi,full),label='Full WHAM PMF')
    x,lo=periodic(phi,lower); _,hi=periodic(phi,upper)
    ax.fill_between(x,lo,hi,alpha=.25,label='Pointwise 95% bootstrap interval')
    axis_style(ax);ax.legend();fig.tight_layout()
    fig.savefig(OUT/f'wham_bootstrap_{tag}.png',dpi=300);plt.close(fig)
    for label,mask in [('Full',all_bins),('Low-energy',low)]:
        ok=mask & np.isfinite(sd)
        if ok.any():
            print(f'{label} mean bootstrap SE = {sd[ok].mean():.3f} kJ/mol '
                  f'({ok.sum()}/{mask.sum()} bins with intervals)')
    print('Bootstrap intervals are conditional on observed sampling; not proof of convergence.')
    if failed:
        print('Warning: intervals exclude failed resamples and may understate uncertainty.')
    print(f'Outputs: {OUT}')

if __name__=='__main__':
    main()
