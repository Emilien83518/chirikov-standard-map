import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from numba import njit
import time

FOUR_PI = 4 * np.pi
TWO_PI = 2 * np.pi


@njit(fastmath=True, cache=True)
def iterate_orbit_density(theta0, p0, K, N, grid,
                          theta_min, theta_max, p_min, p_max):
    n_cols = grid.shape[1]
    n_rows = grid.shape[0]
    inv_dtheta = n_cols / (theta_max - theta_min)
    inv_dp = n_rows / (p_max - p_min)

    theta = theta0
    p = p0

    for _ in range(N):
        p = p + K * np.sin(theta)
        theta = (theta + p) % FOUR_PI
        p = ((p + np.pi) % TWO_PI) - np.pi

        ti = int((theta - theta_min) * inv_dtheta)
        pi = int((p - p_min) * inv_dp)
        if 0 <= ti < n_cols and 0 <= pi < n_rows:
            grid[pi, ti] += 1

    return theta, p


K = 0.971
N_TOTAL = 100_000_000
CHUNK = N_TOTAL

GRID_COLS = 2000
GRID_ROWS = 1000
THETA_MIN, THETA_MAX = 0.0, FOUR_PI
P_MIN, P_MAX = -np.pi, np.pi

grid = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.int64)

np.random.seed(42)
theta = FOUR_PI * np.random.random()
p = TWO_PI * (0.5 - np.random.random())

print("Compiling numba kernel …")
_g = np.zeros((10, 10), dtype=np.int64)
iterate_orbit_density(0.0, 0.0, 0.5, 10, _g, 0.0, FOUR_PI, -np.pi, np.pi)

print(f"Chirikov Standard Map  K = {K}")
print(f"Iterations : {N_TOTAL:>14,}")
print(f"Grid       : {GRID_COLS} × {GRID_ROWS}")
print(f"Chunk      : {CHUNK:>14,}")
print()

t0 = time.time()
remaining = N_TOTAL
chunk_id = 0

while remaining > 0:
    n = min(remaining, CHUNK)
    theta, p = iterate_orbit_density(
        theta, p, K, n, grid, THETA_MIN, THETA_MAX, P_MIN, P_MAX,
    )
    remaining -= n
    chunk_id += 1
    done = N_TOTAL - remaining
    elapsed = time.time() - t0
    rate = done / elapsed
    eta = remaining / rate
    print(
        f"  [{chunk_id:>3}] {done:>14,} / {N_TOTAL:,}  "
        f"({100 * done / N_TOTAL:5.1f}%)  "
        f"{rate / 1e6:6.0f} M it/s  ETA {eta:6.0f}s"
    )

wall = time.time() - t0
print(f"\nDone in {wall:.1f}s  ({N_TOTAL / wall / 1e6:.0f} M iter/s)")

fig, ax = plt.subplots(figsize=(12, 6))
density = grid.astype(np.float64)
density[density == 0] = np.nan

im = ax.imshow(
    density,
    extent=[THETA_MIN, THETA_MAX, P_MIN, P_MAX],
    origin='lower',
    aspect='auto',
    cmap='inferno',
    norm=LogNorm(vmin=1),
    interpolation='bilinear',
)
plt.colorbar(im, ax=ax, label='Hit count (log scale)')

ax.set_xticks([0, np.pi, 2 * np.pi, 3 * np.pi, 4 * np.pi])
ax.set_xticklabels([r'$0$', r'$\pi$', r'$2\pi$', r'$3\pi$', r'$4\pi$'])
ax.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
ax.set_yticklabels([r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'])
ax.set_xlabel(r'$\theta$', fontsize=13)
ax.set_ylabel(r'$p$', fontsize=13)
ax.set_title(
    f'Chirikov Standard Map   $K = {K}$   ({N_TOTAL//1_000_000}M iterations, 1 orbit)',
    fontsize=13,
)

plt.tight_layout()
plt.savefig('StandMap.png', dpi=300)
print("Saved StandMap.png", flush=True)
