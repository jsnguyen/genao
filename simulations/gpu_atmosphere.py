from pathlib import Path

import numpy as np
from scipy.sparse.linalg import cg, LinearOperator
import mlx.core as mx
from hcipy import *

from genao.rtc import *
from genao.params import Params

class TiledAtmosphericLayer():
    def __init__(self, grid_size, pixel_scale, r0, L0=np.inf, seed=None):

        self._initialized = False

        self._grid_size = grid_size
        self._pixel_scale = pixel_scale

        self.init_coords()

        self._L0 = L0

        self._r0 = r0

        self.psd = self.psd_von_karman()
        self.rng = np.random.default_rng(seed)

        self.generate_noisy_psd()
        self.phase_screen = self.generate_phase_screen()

        self._initialized = True

    @property
    def grid_size(self):
        return self._grid_size

    @property
    def pixel_scale(self):
        return self._pixel_scale

    @property
    def L0(self):
        return self._L0

    @property
    def r0(self):
        return self._r0

    def init_coords(self):
        '''
        Initialize the grid coordinates for the atmospheric layer. Only even for now!
        '''
        self.x_grid = np.linspace(-self.grid_size/2, self.grid_size/2, self.grid_size)
        self.y_grid = np.linspace(-self.grid_size/2, self.grid_size/2, self.grid_size)
        ys, xs = np.meshgrid(self.y_grid, self.x_grid)
        self.xs = xs * self.pixel_scale
        self.ys = ys * self.pixel_scale

        self.r = np.sqrt(xs**2 + ys**2) * self.pixel_scale
        self.theta = np.arctan2(ys, xs)

        # note that this is unshifted
        k = np.fft.fftfreq(self.grid_size, d=self.pixel_scale)
        kx, ky = np.meshgrid(k, k)

        self.freq_kx = kx
        self.freq_ky = ky

    def psd_von_karman(self):

        kappa_sq = np.square(self.freq_kx) + np.square(self.freq_ky)
        kappa0_sq = np.square(1/self.L0)

        cn = 0.023 * np.power(self.r0, -5/3)
        psd = cn * np.power(kappa_sq + kappa0_sq, -11/6)

        # zero out dc
        psd[0,0] = 0

        return psd

    def _complex_noise(self, size):
        return (self.rng.standard_normal(size) + 1j * self.rng.standard_normal(size))

    def covariance_operator(self, a):
        return np.fft.ifft2(np.fft.fft2(a) * self.psd).real

    def generate_noisy_psd(self):
        freq_bin_width = 1/(self.grid_size * self.pixel_scale) / np.sqrt(2)
        noise = self._complex_noise((self.grid_size, self.grid_size))
        self.noisy_psd = noise * np.sqrt(self.psd) * freq_bin_width

    def generate_phase_screen(self):
        phase_screen = np.fft.ifft2(self.noisy_psd).real
        return phase_screen

    def generate_advection(self, vx, vy, dt):
        self.advection = np.exp(-1j * (self.freq_kx*vx + self.freq_ky*vy) * dt)

    def apply_advection(self):
        self.noisy_psd *= self.advection

    def condition_tiles(tile_a, tile_b):
        right_edge = tile_a[:, -1]
        left_edge = tile_b[:, 0]

        constraint = right_edge

        diff = right_edge - left_edge


def seam_match_right_tile(
    left_tile: np.ndarray,
    right_tile_unconstrained: np.ndarray,
    apply_cov,
    *,
    edge: str = "left",      # which edge of RIGHT tile is constrained: "left" (default) or "right"
    tol: float = 1e-6,
    maxiter: int = 200,
    reg: float = 0.0,
):
    """
    Condition `right_tile_unconstrained` so it matches `left_tile` at the seam,
    using the conditional-GRF correction:
        x = x0 + Σ A^T λ
    where λ solves:
        (A Σ A^T + reg I) λ = (b - A x0)

    Parameters
    ----------
    left_tile : (N, N) array
        Already-placed tile on the left.
    right_tile_unconstrained : (N, N) array
        Fresh/unconditioned tile you want to correct so the seam matches.
    apply_cov : callable
        Function implementing the covariance operator Σ on a grid:
            w = apply_cov(v)  # v, w are (N, N)
        Typically: FFT(v) -> multiply by PSD -> iFFT -> real.
    edge : str
        Which edge of the RIGHT tile is constrained. For left-to-right tiling, use "left".
    tol, maxiter : CG solver settings.
    reg : float
        Optional diagonal regularization added to (A Σ A^T). Start with 0.0.

    Returns
    -------
    right_tile : (N, N) array
        Corrected tile matching the seam.
    info : dict
        Diagnostics including CG exit code and seam error.
    """
    L = np.asarray(left_tile, dtype=np.float64)
    x0 = np.asarray(right_tile_unconstrained, dtype=np.float64)

    if L.shape != x0.shape or L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError("left_tile and right_tile_unconstrained must be same shape (N, N).")

    N = L.shape[0]

    # --- Build target seam values b from the RIGHT edge of the left tile ---
    b = L[:, -1].copy()  # length N

    # --- Define A and A^T for the chosen constrained edge of the RIGHT tile ---
    if edge == "left":
        def A(x):          # grid -> seam vector
            return x[:, 0].copy()

        def AT(lam):       # seam vector -> grid
            v = np.zeros((N, N), dtype=np.float64)
            v[:, 0] = lam
            return v

    elif edge == "right":
        def A(x):
            return x[-1, :].copy()

        def AT(lam):
            v = np.zeros((N, N), dtype=np.float64)
            v[-1, :] = lam
            return v
    else:
        raise ValueError('edge must be "left" or "right".')

    # --- Mismatch r = b - A x0 ---
    r = b - A(x0)

    # --- Matvec for M = A Σ A^T (+ reg I) ---
    def matvec(lam):
        v = AT(lam)             # lift to grid
        w = apply_cov(v)        # Σ v
        y = A(w)                # restrict to seam
        if reg != 0.0:
            y = y + reg * lam
        return y

    M = LinearOperator((N, N), matvec=matvec, dtype=np.float64)

    # --- Solve for λ: (A Σ A^T + reg I) λ = r ---
    lam, exit_code = cg(M, r, rtol=tol, maxiter=maxiter)

    # --- Correction δ = Σ A^T λ, and corrected tile x = x0 + δ ---
    delta = apply_cov(AT(lam))
    x = x0 + delta

    seam_rel_err = np.linalg.norm(A(x) - b) / (np.linalg.norm(b) + 1e-12)

    return x, {
        "cg_exit_code": exit_code,   # 0 means converged
        "seam_rel_err": seam_rel_err,
        "tol": tol,
        "maxiter": maxiter,
        "reg": reg,
        "edge": edge,
    }

def seam_match_right_tile_c0c1_x(
    left_tile: np.ndarray,
    right_tile_unconstrained: np.ndarray,
    apply_cov,
    *,
    tol: float = 1e-6,
    maxiter: int = 300,
    reg: float = 0.0,
):
    """
    Condition right_tile_unconstrained so it matches left_tile at a vertical seam
    for left-to-right tiling in x, enforcing:
      C0:  R[:,0] == L[:,-1]
      C1:  (R[:,1]-R[:,0]) == (L[:,-1]-L[:,-2])

    Uses conditional GRF correction:
        x = x0 + Σ A^T λ
    with λ solving:
        (A Σ A^T + reg I) λ = (b - A x0)

    Notes
    -----
    - Constraints live in a vector of length 2N:
        [ values (N) ; x-derivatives (N) ]
    - A maps tile -> constraints
    - A^T maps constraint weights -> grid “force” pattern
    """
    L = np.asarray(left_tile, dtype=np.float64)
    x0 = np.asarray(right_tile_unconstrained, dtype=np.float64)

    if L.shape != x0.shape or L.ndim != 2 or L.shape[0] != L.shape[1]:
        raise ValueError("left_tile and right_tile_unconstrained must be same shape (N, N).")

    N = L.shape[0]
    if N < 2:
        raise ValueError("Need N>=2 to enforce a C1 finite-difference constraint.")

    # ---- Build target constraints b from the LEFT tile's right edge ----
    # C0 target: rightmost column
    b0 = L[:, -1].copy()                  # length N
    # C1 target: inward finite diff at the right edge
    b1 = (L[:, -1] - L[:, -2]).copy()     # length N
    b = np.concatenate([b0, b1])          # length 2N

    # ---- Define A and A^T for C0 + C1 on RIGHT tile's left edge ----
    def A(x):
        # values at left edge
        c0 = x[:, 0]
        # x-derivative (inward) at left edge
        c1 = x[:, 1] - x[:, 0]
        return np.concatenate([c0, c1]).copy()

    def AT(lam):
        """
        lam = [lam0; lam1], each length N
        For c0 = x[:,0], transpose contribution puts lam0 onto column 0.
        For c1 = x[:,1]-x[:,0], transpose contribution puts:
            -lam1 onto column 0
            +lam1 onto column 1
        """
        lam = np.asarray(lam, dtype=np.float64)
        if lam.shape != (2 * N,):
            raise ValueError(f"lambda must have shape {(2*N,)}")

        lam0 = lam[:N]
        lam1 = lam[N:]

        v = np.zeros((N, N), dtype=np.float64)
        v[:, 0] += lam0
        v[:, 0] += -lam1
        v[:, 1] += +lam1
        return v

    r = b - A(x0)  # mismatch vector length 2N

    # ---- Matvec for M = A Σ A^T (+ reg I) ----
    def matvec(lam):
        v = AT(lam)
        w = apply_cov(v)
        w = np.asarray(w.real, dtype=np.float64)  # keep CG purely real
        y = A(w)
        if reg != 0.0:
            y = y + reg * lam
        return y

    M = LinearOperator((2 * N, 2 * N), matvec=matvec, dtype=np.float64)

    # ---- Solve for λ ----
    lam, exit_code = cg(M, r, rtol=tol, maxiter=maxiter)

    # ---- Apply correction ----
    delta = apply_cov(AT(lam))
    delta = np.asarray(delta.real, dtype=np.float64)
    x = x0 + delta

    # Diagnostics: check both C0 and C1 residuals
    c = A(x)
    rel_err = np.linalg.norm(c - b) / (np.linalg.norm(b) + 1e-12)

    c0_err = np.linalg.norm(x[:, 0] - b0) / (np.linalg.norm(b0) + 1e-12)
    c1_err = np.linalg.norm((x[:, 1] - x[:, 0]) - b1) / (np.linalg.norm(b1) + 1e-12)

    return x, {
        "cg_exit_code": exit_code,
        "constraints_rel_err": rel_err,
        "c0_rel_err": c0_err,
        "c1_rel_err": c1_err,
        "tol": tol,
        "maxiter": maxiter,
        "reg": reg,
    }

def main():

    seed = 10

    grid_size = 1024

    r0 = 0.15
    L0 = 20

    windspeed = 30 # m/s
    diameter = 10.95*1.1 # m

    pixel_physical_scale = diameter / grid_size
    pixel_cross_time = pixel_physical_scale / windspeed
    total_simulation_time = 10 * 60 * 60
    total_pixels_crossed = total_simulation_time / pixel_cross_time
    print(f'Pixel cross time      -> {pixel_cross_time:.3e} s')
    print(f'Total simulation time -> {total_simulation_time:.3e} s')
    print(f'Total pixels crossed  -> {total_pixels_crossed:.3e}')

    grid = make_pupil_grid(grid_size, diameter=diameter)
    fgrid = make_fft_grid(grid)
    psd_von_karman = power_spectral_density_von_karman(r0, L0)

    atmo_a = TiledAtmosphericLayer(grid_size, pixel_physical_scale, r0, L0=L0, seed=seed)
    atmo_b = TiledAtmosphericLayer(grid_size, pixel_physical_scale, r0, L0=L0, seed=seed+1)

    Cn_squared = Cn_squared_from_fried_parameter(r0)
    hcipy_atmo = FiniteAtmosphericLayer(grid, Cn_squared=Cn_squared, L0=L0, seed=seed)

    phase_screen_a = atmo_a.generate_phase_screen()
    phase_screen_b = atmo_b.generate_phase_screen()

    atmo_a.generate_advection(10, 0, 20)
    atmo_a.apply_advection()

    advected_phase_screen_a = atmo_a.generate_phase_screen()
    matched, _ = seam_match_right_tile(phase_screen_a, phase_screen_b, atmo_a.covariance_operator)
    c1_matched, _ = seam_match_right_tile_c0c1_x(phase_screen_a, phase_screen_b, atmo_a.covariance_operator)

    combined = np.hstack((phase_screen_a, phase_screen_b))
    combined_matched = np.hstack((phase_screen_a, matched))
    combined_c1_matched = np.hstack((phase_screen_a, c1_matched))

    print(f'Combined Variance: {np.var(combined):.3e}')
    print(f'Combined Matched Variance: {np.var(combined_matched):.3e}')
    print(f'Combined C1 Matched Variance: {np.var(combined_c1_matched):.3e}')

    fig, axs = plt.subplots(3, 1, figsize=(5, 6))
    axs[0].set_title('Tiled')
    axs[1].set_title('Seam Match')
    axs[2].set_title('Seam + Derivative Match')
    lim = 20e-6
    im0 = axs[0].imshow(combined, vmin=-lim, vmax=lim, cmap='RdBu')
    im1 = axs[1].imshow(combined_matched, vmin=-lim, vmax=lim, cmap='RdBu')
    im2 = axs[2].imshow(combined_c1_matched, vmin=-lim, vmax=lim, cmap='RdBu')
    plt.tight_layout()
    plt.savefig('tiled_atmosphere.png', bbox_inches='tight', dpi=300)
    plt.show()


if __name__ == "__main__":
    main()
