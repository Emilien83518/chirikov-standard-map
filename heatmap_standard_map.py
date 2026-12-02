import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.widgets import Button, TextBox
from tkinter import Tk, filedialog
from numba import njit

mpl.rcParams['toolbar'] = 'None'

FOUR_PI = 4 * np.pi
TWO_PI = 2 * np.pi

N_ITER_INIT = 500
K_INIT = 0.971

# ============================================================
#  CHANGE BOX SIZE HERE  (or type a new value in the GUI)
# ============================================================
EPSILON_INIT = 0.02     # <--- box size (smaller = finer grid)
# ============================================================

THETA_MIN, THETA_MAX = 0.0, FOUR_PI
P_MIN, P_MAX = -np.pi, np.pi
CHUNK = 1_000_000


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


class InteractiveHeatmap:
    def __init__(self):
        self.theta0s = []
        self.p0s = []
        self.K = K_INIT
        self.N = N_ITER_INIT
        self.epsilon = EPSILON_INIT

        self.fig = plt.figure(figsize=(10, 7))
        self.fig.canvas.manager.set_window_title('Chirikov Standard Map')

        self.ax = self.fig.add_axes([0.08, 0.22, 0.88, 0.72])
        self.im = None
        self._setup_axes()

        self.cax = self.fig.add_axes([0.48, 0.05, 0.45, 0.02])
        self.cax.set_visible(False)

        ax_k = self.fig.add_axes([0.12, 0.10, 0.15, 0.04])
        self.tb_k = TextBox(ax_k, 'K  ', initial=str(self.K))
        self.tb_k.on_submit(self._on_k_submit)

        ax_n = self.fig.add_axes([0.48, 0.10, 0.15, 0.04])
        self.tb_n = TextBox(ax_n, 'Iterations  ', initial=str(self.N))
        self.tb_n.on_submit(self._on_n_submit)

        ax_eps = self.fig.add_axes([0.12, 0.03, 0.15, 0.04])
        self.tb_eps = TextBox(ax_eps, 'ε  ', initial=str(self.epsilon))
        self.tb_eps.on_submit(self._on_eps_submit)

        ax_save = self.fig.add_axes([0.70, 0.10, 0.10, 0.04])
        self.btn_save = Button(ax_save, 'Save')
        self.btn_save.on_clicked(self._on_save)

        ax_clear = self.fig.add_axes([0.83, 0.10, 0.10, 0.04])
        self.btn_clear = Button(ax_clear, 'Clear')
        self.btn_clear.on_clicked(self._on_clear)

        self.fig.canvas.mpl_connect('button_press_event', self._on_click)

        print("Compiling numba kernel ...")
        _g = np.zeros((10, 10), dtype=np.int64)
        iterate_orbit_density(0.0, 0.0, 0.5, 10, _g, 0.0, FOUR_PI, -np.pi, np.pi)
        print("Ready. Click on the plot to add orbits.")

    def _setup_axes(self):
        self.ax.set_xlim(THETA_MIN, THETA_MAX)
        self.ax.set_ylim(P_MIN, P_MAX)
        self.ax.set_xticks([0, np.pi, 2 * np.pi, 3 * np.pi, FOUR_PI])
        self.ax.set_xticklabels([r'$0$', r'$\pi$', r'$2\pi$', r'$3\pi$', r'$4\pi$'])
        self.ax.set_yticks([-np.pi, -np.pi / 2, 0, np.pi / 2, np.pi])
        self.ax.set_yticklabels([r'$-\pi$', r'$-\pi/2$', r'$0$', r'$\pi/2$', r'$\pi$'])
        self.ax.set_xlabel(r'$\theta$', fontsize=13)
        self.ax.set_ylabel(r'$p$', fontsize=13)
        self._update_title()
        self.ax.grid(True, alpha=0.15)

    def _format_iter(self, n):
        if n >= 1_000_000_000:
            return f'{n / 1e9:.1f}B'
        elif n >= 1_000_000:
            return f'{n / 1e6:.1f}M'
        elif n >= 1_000:
            return f'{n / 1e3:.0f}K'
        return str(n)

    def _update_title(self):
        self.ax.set_title(
            f'Chirikov Standard Map   $K = {self.K:.3f}$   '
            f'$\\varepsilon = {self.epsilon}$   '
            f'({self._format_iter(self.N)} iter, {len(self.theta0s)} orbits)',
            fontsize=13,
        )

    def _build_grid(self):
        cols = max(1, int(np.ceil((THETA_MAX - THETA_MIN) / self.epsilon)))
        rows = max(1, int(np.ceil((P_MAX - P_MIN) / self.epsilon)))
        return np.zeros((rows, cols), dtype=np.int64)

    def _redraw_all(self):
        if self.im is not None:
            self.im.remove()
            self.im = None
        self.cax.clear()
        self.cax.set_visible(False)

        if not self.theta0s:
            self._update_title()
            self.fig.canvas.draw_idle()
            return

        grid = self._build_grid()

        for idx in range(len(self.theta0s)):
            cur_theta = self.theta0s[idx]
            cur_p = self.p0s[idx]
            remaining = self.N
            while remaining > 0:
                chunk_n = min(remaining, CHUNK)
                cur_theta, cur_p = iterate_orbit_density(
                    cur_theta, cur_p, self.K, chunk_n,
                    grid, THETA_MIN, THETA_MAX, P_MIN, P_MAX,
                )
                remaining -= chunk_n

        density = grid.astype(np.float64)
        density[density == 0] = np.nan

        vmax = np.nanmax(density) if np.any(~np.isnan(density)) else 1
        self.im = self.ax.imshow(
            density,
            extent=[THETA_MIN, THETA_MAX, P_MIN, P_MAX],
            origin='lower',
            aspect='auto',
            cmap='inferno',
            norm=LogNorm(vmin=1, vmax=max(vmax, 2)),
            interpolation='nearest',
        )
        self.cax.set_visible(True)
        self.fig.colorbar(self.im, cax=self.cax, orientation='horizontal')
        self.cax.set_ylabel('Hits (log)', rotation=0, ha='right', va='center')

        self._update_title()
        self.fig.canvas.draw_idle()

    def _on_k_submit(self, text):
        try:
            self.K = float(text)
            self._redraw_all()
        except ValueError:
            pass

    def _on_n_submit(self, text):
        try:
            val = text.strip().lower()
            multiplier = 1
            if val.endswith('b'):
                multiplier = 1_000_000_000
                val = val[:-1]
            elif val.endswith('m'):
                multiplier = 1_000_000
                val = val[:-1]
            elif val.endswith('k'):
                multiplier = 1_000
                val = val[:-1]
            self.N = int(float(val) * multiplier)
            self._redraw_all()
        except ValueError:
            pass

    def _on_eps_submit(self, text):
        try:
            val = float(text)
            if val > 0:
                self.epsilon = val
                self._redraw_all()
        except ValueError:
            pass

    def _on_click(self, event):
        if event.inaxes != self.ax:
            return
        if event.button != 1:
            return
        self.theta0s.append(event.xdata)
        self.p0s.append(event.ydata)
        self._redraw_all()

    def _build_default_filename(self):
        parts = [f'HeatMap_K{self.K:.4f}']
        parts.append(f'eps{self.epsilon}')
        parts.append(f'{self._format_iter(self.N)}iter')
        parts.append(f'{len(self.theta0s)}orbits')
        for i, (t, p) in enumerate(zip(self.theta0s, self.p0s)):
            parts.append(f'ic{i + 1}({t:.4f},{p:.4f})')
        return '_'.join(parts) + '.png'

    def _on_save(self, event):
        root = Tk()
        root.withdraw()
        path = filedialog.asksaveasfilename(
            defaultextension='.png',
            initialfile=self._build_default_filename(),
            filetypes=[('PNG', '*.png'), ('PDF', '*.pdf'),
                       ('SVG', '*.svg'), ('All files', '*.*')],
            title='Save heatmap image',
        )
        root.destroy()
        if path:
            self.fig.savefig(path, dpi=300, bbox_inches='tight')
            print(f'Saved to {path}')

    def _on_clear(self, event):
        if self.im is not None:
            self.im.remove()
            self.im = None
        self.cax.clear()
        self.cax.set_visible(False)
        self.theta0s.clear()
        self.p0s.clear()
        self._update_title()
        self.fig.canvas.draw_idle()


if __name__ == '__main__':
    app = InteractiveHeatmap()
    plt.show()
