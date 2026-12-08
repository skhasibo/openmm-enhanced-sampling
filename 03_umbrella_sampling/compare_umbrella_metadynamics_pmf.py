#!/usr/bin/env python3
"""Compare periodic WHAM and marginalized metadynamics PMFs (kJ/mol).
Run from the umbrella sampling project; inputs are relative to this script.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'analysis'
T = 300.0
RT = 0.008314462618 * T  # kJ/mol


def marginalize(F):
    # OpenMM grid axes: [psi, phi]. Both angular endpoints are stored.
    # Exclude the duplicate +180-degree psi endpoint from the integral.
    # For a uniform grid, sum exp(-F/RT)*dpsi; dpsi is a common
    # factor that cancels upon shifting the PMF minimum to zero.
    if F.ndim != 2 or min(F.shape) < 3 or not np.isfinite(F).all():
        raise ValueError('Expected a finite 2D FES array.')
    if not (np.allclose(F[0], F[-1], atol=1e-5, rtol=1e-8)
            and np.allclose(F[:, 0], F[:, -1], atol=1e-5, rtol=1e-8)):
        raise ValueError('FES endpoints are not periodic duplicates; check grid convention.')
    F = F - F.min()
    # logaddexp.reduce is a numerically stable log(sum(exp(x))).
    log_p_phi = np.logaddexp.reduce(-F[:-1, :] / RT, axis=0)
    return np.linspace(-180, 180, F.shape[1]), log_p_phi


def compare(F, phi, wham):
    grid, log_p = marginalize(F)
    # WHAM uses 2-degree bins, centered at -179, -177, ..., +179.
    # Match the probability in each bin via trapezoidal integration
    # between the corresponding 2-degree metadynamics grid endpoints.
    # Work in log space to retain very small probabilities.
    edges = np.linspace(-180, 180, 181)
    if len(phi) != 180 or not np.allclose(phi, (edges[:-1] + edges[1:])/2):
        raise ValueError('Expected the original WHAM 2-degree bin centers.')
    if len(grid) != len(edges) or not np.allclose(grid, edges):
        raise ValueError('Expected the original 181-point metadynamics phi grid.')
    log_bin_p = np.logaddexp(log_p[:-1], log_p[1:]) - np.log(2)
    meta = -RT * log_bin_p
    meta -= meta.min()
    # Use the minimum of each curve as its zero-energy reference.
    wham = wham.copy()
    valid = np.isfinite(wham) & np.isfinite(meta)
    if not valid.any():
        raise ValueError('No common finite PMF bins.')
    wham -= np.min(wham[valid])
    D = wham - meta
    # Fixed low-energy region: based on the metadynamics PMF alone.
    # This 20 kJ/mol cutoff is a diagnostic choice, not a guarantee
    # of sufficient sampling or an acceptance threshold.
    low = valid & (meta <= 20.0)
    rmse_full = np.sqrt(np.mean(D[valid]**2))
    rmse_low = np.sqrt(np.mean(D[low]**2)) if low.any() else np.nan
    return wham, meta, D, rmse_full, rmse_low, low


def main():
    # Read WHAM output and the final 10 ns cumulative FES.
    phi, wham = np.loadtxt(OUT / 'wham_pmf.dat', usecols=(0, 1), unpack=True)
    F = np.load(ROOT / '../02_metadynamics_10ns/block_10000/fes_10000ps.npy')
    wham, meta, D, rmse_full, rmse_low, low = compare(F, phi, wham)
    np.savetxt(OUT / 'pmf_comparison.dat', np.column_stack([phi, wham, meta, D]),
               fmt='%.8f', header='Phi_deg WHAM_kJ_per_mol Meta_kJ_per_mol WHAM_minus_Meta_kJ_per_mol')
    print(f'WHAM minimum: {phi[np.nanargmin(wham)]:.1f} degrees')
    print(f'Metadynamics minimum: {phi[np.nanargmin(meta)]:.1f} degrees')
    print(f'Full PMF RMSE: {rmse_full:.3f} kJ/mol')
    print(f'Low-energy PMF RMSE (Meta <= 20 kJ/mol; {low.sum()} bins): {rmse_low:.3f} kJ/mol')
    # Repeat the end bin outside each side of the domain for periodic plots.
    x = np.r_[phi[-1]-360, phi, phi[0]+360]
    def periodic(y):
        return np.r_[y[-1], y, y[0]]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, periodic(wham), label='Umbrella sampling (WHAM)', lw=2)
    ax.plot(x, periodic(meta), label='Metadynamics (10 ns)', lw=2)
    ax.set(xlim=(-180, 180), xticks=np.arange(-180, 181, 60),
           xlabel=r'$\phi$ (degrees)', ylabel='PMF (kJ/mol)')
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(OUT / 'pmf_comparison.png', dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(x, periodic(D), lw=2)
    ax.axhline(0, color='gray', ls='--')
    ax.set(xlim=(-180, 180), xticks=np.arange(-180, 181, 60),
           xlabel=r'$\phi$ (degrees)', ylabel='WHAM − metadynamics (kJ/mol)')
    ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(OUT / 'pmf_difference.png', dpi=300); plt.close(fig)
    print('Agreement is a cross-check, not a statistical convergence test.')


if __name__ == '__main__':
    main()
