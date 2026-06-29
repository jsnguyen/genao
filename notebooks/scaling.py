import marimo

__generated_with = "0.23.6"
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
    return active_pos, aperture, grid, inactive_pos, influence


@app.cell
def _(grid, hp, np):
    cn2 = hp.atmosphere.Cn_squared_from_fried_parameter(0.15, 500e-9)

    layer = hp.atmosphere.FiniteAtmosphericLayer(grid, cn2, L0=20)
    print(np.max(layer.phase_for(1e-6)), np.min(layer.phase_for(1e-6)))
    return


@app.cell
def _(aperture, grid, hp):
    hp.imshow_field(aperture(grid))
    return


@app.cell
def _(aperture, grid, influence, np, plt):
    aoe_frac_cutoff = 0.1
    aoe_fracs = []
    filtered_influence_funcs = []
    for index in range(len(influence)):
        aoe_actuator = influence[index]/np.max(influence[index]) > 0.1 # area of effect actuator
        frac = np.sum(aoe_actuator * aperture(grid)) /  np.sum(aoe_actuator)
        aoe_fracs.append(frac)
        if frac > aoe_frac_cutoff:
            filtered_influence_funcs.append(influence[index])

    hist, bin_edges = np.histogram(aoe_fracs, bins=20)

    bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
    plt.plot(bin_centers, hist, marker='o')
    return (filtered_influence_funcs,)


@app.cell
def _(KDTree, active_pos, inactive_pos):
    inactive_to_active_mapping = []
    for el in inactive_pos:
        tree = KDTree(active_pos)
        dist, idx = tree.query(inactive_pos)
        inactive_to_active_mapping.append(idx)
    return


@app.cell
def _(filtered_influence_funcs, np):
    inside_sum = np.sum([el.shaped for el in filtered_influence_funcs], axis=0)
    return (inside_sum,)


@app.cell
def _(aperture, grid, inside_sum, plt):
    fig, ax = plt.subplots()
    ax.imshow(inside_sum)
    ax.imshow(aperture(grid).shaped, alpha=0.3, cmap='RdBu')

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
