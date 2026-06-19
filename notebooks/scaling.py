import marimo

__generated_with = "0.21.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return


@app.cell
def _():
    import os
    dir_path = os.path.dirname(os.path.realpath(__file__))
    os.chdir(dir_path)
    cwd = os.getcwd()
    cwd
    return


@app.cell
def _():
    import subprocess
    from pathlib import Path
    import matplotlib.pyplot as plt
    import numpy as np
    from tqdm import tqdm

    return Path, np, plt, tqdm


@app.cell
def _():
    import hcipy as hp
    from scipy.spatial import KDTree
    from astropy.io import fits
    from matplotlib.colors import LogNorm
    import cmasher as cmr

    return KDTree, LogNorm, cmr, fits, hp


@app.cell
def _():
    import boilerplate.matplotlib as bmpl
    bmpl.set_font('IBM Plex Mono')
    bmpl.overwrite_defaults()
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _(hp, np):
    grid = hp.make_pupil_grid(256, diameter=11)
    influence = hp.make_gaussian_influence_functions(grid, 21, 11/21)
    aperture = hp.make_keck_aperture(with_segment_gaps=False, with_spiders=False)

    active_ind = []
    inactive_ind = []
    active_pos = []
    inactive_pos = []
    coords = []
    for i,infl in enumerate(influence):
        max_idx_flat = np.argmax(infl.shaped)
        coords = np.unravel_index(max_idx_flat, infl.shaped.shape)
        if aperture(grid.scaled(0.9))[max_idx_flat] > 0:
            active_ind.append(i)
            active_pos.append(coords)
        else:
            inactive_ind.append(i)
            inactive_pos.append(coords)
    return active_ind, active_pos, grid, inactive_pos, influence


@app.cell
def _(grid, hp, np):
    cn2 = hp.atmosphere.Cn_squared_from_fried_parameter(0.15, 500e-9)

    layer = hp.atmosphere.FiniteAtmosphericLayer(grid, cn2, L0=20)
    print(np.max(layer.phase_for(1e-6)), np.min(layer.phase_for(1e-6)))

    return


@app.cell
def _():
    return


@app.cell
def _(KDTree, active_pos, inactive_pos):
    inactive_to_active_mapping = []
    for el in inactive_pos:
        tree = KDTree(active_pos)
        dist, idx = tree.query(inactive_pos)
        inactive_to_active_mapping.append(idx)
    return


@app.cell
def _(active_ind, influence, np):
    inside_sum = np.sum([influence[i].shaped for i in active_ind], axis=0)
    return (inside_sum,)


@app.cell
def _(inside_sum, plt):
    fig, ax = plt.subplots()
    ax.imshow(inside_sum)
    return


@app.cell
def _(hp):
    mag = hp.Magnifier(1.1)
    return


@app.cell
def _(Path, fits):
    data_folder = Path('../data/sim copy/')

    frames = []
    for fn in sorted(data_folder.glob('*.fits')):
        data = fits.getdata(fn)
        frames.append(data)

    return data_folder, frames


@app.cell
def _(LogNorm, cmr, data_folder, frames, plt, tqdm):
    def _():
        for i,f in tqdm(enumerate(frames), total=len(frames)):

            if i % 3 == 0:
                fig, ax = plt.subplots(figsize=(5,5))
                plate_scale = 0.01
                extent = [-f.shape[1]//2*plate_scale, f.shape[1]//2*plate_scale, -f.shape[0]//2*plate_scale, f.shape[0]//2*plate_scale]
                im = ax.imshow(f, norm=LogNorm(vmin=1e3, vmax=1e6), cmap=cmr.copper, extent=extent)

                ax.set_xlim(-0.6, 0.6)
                ax.set_ylim(-0.6, 0.6)

                ax.set_title('H-band NIRC2-like PSF')
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Photoelectrons')
                plt.grid(False)
                plt.savefig(data_folder / f'frame_{i:>04}.png', bbox_inches='tight', dpi=300)
                plt.close()

        return


    _()
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
