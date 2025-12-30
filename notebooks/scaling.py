import marimo

__generated_with = "0.18.4"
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
    return np, plt


@app.cell
def _():
    import hcipy as hp
    from scipy.spatial import KDTree
    return KDTree, hp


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
    return active_ind, active_pos, inactive_pos, influence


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
def _(hp):
    hp.imshow_field()
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
