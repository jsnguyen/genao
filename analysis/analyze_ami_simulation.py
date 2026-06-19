import os
from pathlib import Path

from itertools import combinations
import astropy.io.fits as fits
import numpy as np
import matplotlib.pyplot as plt
import cmasher as cmr
from tqdm import tqdm

from hcipy import *
import json

import boilerplate.matplotlib as bmpl

dir_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(dir_path)

bmpl.set_font(font_family='Work Sans')
bmpl.overwrite_defaults()

copper_sub_cmap = cmr.get_sub_cmap('cmr.copper', 0.15, 0.85)

def extract_splodge_visibility(visibility_image, center, radius, extent, xs, ys):
    crop = crop_extent(visibility_image, center, radius, extent)
    # uv grid matching the crop
    xmin, xmax, ymin, ymax = extent
    nx, ny = visibility_image.shape[1], visibility_image.shape[0]
    xpix = int(round((center[0]-xmin)/(xmax-xmin)*(nx-1)))
    ypix = int(round((center[1]-ymin)/(ymax-ymin)*(ny-1)))
    dx = int(round(radius/(xmax-xmin)*(nx-1)))
    dy = int(round(radius/(ymax-ymin)*(ny-1)))
    x0, x1 = max(0, xpix-dx), min(nx, xpix+dx+1)
    y0, y1 = max(0, ypix-dy), min(ny, ypix+dy+1)

    uu, vv = np.meshgrid(xs[x0:x1], ys[y0:y1])
    rr2 = (uu - center[0])**2 + (vv - center[1])**2   # uv units, true center
    sigma = radius / 2                                 # uv units — now consistent
    w = np.exp(-0.5 * rr2 / sigma**2)

    good = np.isfinite(crop)
    splodge_vis = np.sum(w[good] * crop[good]) / np.sum(w[good])
    return splodge_vis

def crop_extent(im, center, radius, extent, fill_value=np.nan):
    """
    Circular punchout centered at (x, y) in extent coordinates.
    """

    xmin, xmax, ymin, ymax = extent
    ny, nx = im.shape

    # full-image coordinate grids in extent units
    x = np.linspace(xmin, xmax, nx)
    y = np.linspace(ymin, ymax, ny)

    # center/radius to pixel units for bounding box
    xpix = int(round((center[0] - xmin) / (xmax - xmin) * (nx - 1)))
    ypix = int(round((center[1] - ymin) / (ymax - ymin) * (ny - 1)))

    dx = int(round(radius / (xmax - xmin) * (nx - 1)))
    dy = int(round(radius / (ymax - ymin) * (ny - 1)))

    x0 = max(0, xpix - dx)
    x1 = min(nx, xpix + dx + 1)

    y0 = max(0, ypix - dy)
    y1 = min(ny, ypix + dy + 1)

    crop = im[y0:y1, x0:x1]

    xx, yy = np.meshgrid(x[x0:x1], y[y0:y1])
    mask = (xx - center[0])**2 + (yy - center[1])**2 <= radius**2

    punchout = np.full(crop.shape, fill_value, dtype=np.result_type(im, float))
    punchout[mask] = crop[mask]

    return punchout

def calc_closure_triangle_visibility(visibility_image, vis_triangles, radius, extent, xs, ys):
    closure_triangle_visibilities = []
    for vt in vis_triangles:

        splodge_vis_a = extract_splodge_visibility(visibility_image, vt[0], radius, extent, xs, ys)
        splodge_vis_b = extract_splodge_visibility(visibility_image, vt[1], radius, extent, xs, ys)
        splodge_vis_c = extract_splodge_visibility(visibility_image, vt[2], radius, extent, xs, ys)

        closure_triangle_visibilities.append(splodge_vis_a * splodge_vis_b * splodge_vis_c)

    return closure_triangle_visibilities

def calc_vis(img):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))

def analyze_ami_simulation_limiting_contrast():

    hole_indexes=(20, 22, 25, 28, 29, 32, 33, 35, 36)

    ami_hole_diameter = 0.8
    sci_wl = 650e-9
    rad2arcsec = 180/np.pi * 60 * 60
    lambd = sci_wl/ami_hole_diameter * rad2arcsec

    for i in range(32):
        data_folder = Path(f'../data/ami_sim_contrast_run_{i:>02d}/')

        splodge_diameter = 1/lambd

        actual_segment_flat_diameter = np.sqrt(3) / 2 * 1.8  # m actual segment flat-to-flat diameter
        actual_segment_gap = 0.003  # m actual gap size between segments
        num_rings = 3  # number of full rings of hexagons around central segment

        segment_positions = make_hexagonal_grid(actual_segment_flat_diameter + actual_segment_gap, num_rings)
        hole_positions = [segment_positions[i] for i in hole_indexes]
        closure_triangles = list(combinations(hole_positions, 3))
        print(len(closure_triangles))

        vector_baselines = []
        for tri in closure_triangles:
            vb = np.array([
                tri[1] - tri[0],  # AB
                tri[2] - tri[1],  # BC
                tri[0] - tri[2],  # CA
            ])
            vector_baselines.append(vb)

        vector_spatial_freqs = []
        for vb in vector_baselines:
            vector_spatial_freqs.append(vb / sci_wl /  rad2arcsec)

        data_cube = fits.getdata(data_folder / 'cube_0000.fits')
        model_data = fits.getdata(data_folder / 'perfect_psf_sci_wl_0.fits')
        with open(data_folder / 'sim.json', 'r') as f:
            contrast = json.load(f)['companion_relative_power']

        plate_scale = 0.0067
        ys = np.fft.fftshift(np.fft.fftfreq(data_cube[0].shape[0], d=plate_scale))
        xs = np.fft.fftshift(np.fft.fftfreq(data_cube[0].shape[1], d=plate_scale))
        extent = (xs[0], xs[-1], ys[0], ys[-1])

        closure_phases = []
        for data_frame in tqdm(data_cube, total=data_cube.shape[0]):
            data_vis = calc_vis(data_frame)
            closure_phases.append(calc_closure_triangle_visibility(data_vis, vector_spatial_freqs, splodge_diameter/2, extent, xs, ys))

        model_vis = calc_vis(model_data)
        model_closure_phases = calc_closure_triangle_visibility(model_vis, vector_spatial_freqs, splodge_diameter/2, extent, xs, ys)

        B_sci = np.asarray(closure_phases)
        B_sci_mean = np.nanmean(B_sci, axis=0)
        calibrated = np.angle(B_sci_mean, deg=True)

        model = np.angle(np.asarray(model_closure_phases), deg=True)

        fig, ax = plt.subplots(figsize=(5, 5))

        ax.plot(model, calibrated, 'o')
        ax.plot([-10, 10], [-10, 10], 'k--')

        ax.set_xlabel("Model closure phase [deg]")
        ax.set_ylabel("Data closure phase [deg]")
        lim = 2.5
        ax.set_xlim(-lim,lim)
        ax.set_ylim(-lim,lim)
        ax.set_aspect("equal")
        ax.set_title(f'Contrast {float(contrast):.2e}')
        fig_dir = Path('figs')
        fig_dir.mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_dir / f'closure_phase_calibration_{i:>02d}.png', dpi=300, bbox_inches='tight')

def analyze_ami_simulation_long_total_time():

    hole_indexes=(20, 22, 25, 28, 29, 32, 33, 35, 36)

    ami_hole_diameter = 0.8
    sci_wl = 650e-9
    rad2arcsec = 180/np.pi * 60 * 60
    lambd = sci_wl/ami_hole_diameter * rad2arcsec

    data_folder = Path('../data/ami_sim_long_total_time/')

    splodge_diameter = 1/lambd

    actual_segment_flat_diameter = np.sqrt(3) / 2 * 1.8  # m actual segment flat-to-flat diameter
    actual_segment_gap = 0.003  # m actual gap size between segments
    num_rings = 3  # number of full rings of hexagons around central segment

    segment_positions = make_hexagonal_grid(actual_segment_flat_diameter + actual_segment_gap, num_rings)
    hole_positions = [segment_positions[i] for i in hole_indexes]
    closure_triangles = list(combinations(hole_positions, 3))
    print(len(closure_triangles))

    vector_baselines = []
    for tri in closure_triangles:
        vb = np.array([
            tri[1] - tri[0],  # AB
            tri[2] - tri[1],  # BC
            tri[0] - tri[2],  # CA
        ])
        vector_baselines.append(vb)

    vector_spatial_freqs = []
    for vb in vector_baselines:
        vector_spatial_freqs.append(vb / sci_wl /  rad2arcsec)

    data_cube = []
    for fn in data_folder.glob("cube_*.fits"):
        cube = fits.getdata(fn)
        data_cube.append(cube)
    data_cube = np.concatenate(data_cube, axis=0)

    model_data = fits.getdata(data_folder / 'perfect_psf_sci_wl_0.fits')
    with open(data_folder / 'sim.json', 'r') as f:
        contrast = json.load(f)['companion_relative_power']

    plate_scale = 0.0067
    ys = np.fft.fftshift(np.fft.fftfreq(data_cube[0].shape[0], d=plate_scale))
    xs = np.fft.fftshift(np.fft.fftfreq(data_cube[0].shape[1], d=plate_scale))
    extent = (xs[0], xs[-1], ys[0], ys[-1])

    closure_phases = []
    for data_frame in tqdm(data_cube, total=data_cube.shape[0]):
        data_vis = calc_vis(data_frame)
        closure_phases.append(calc_closure_triangle_visibility(data_vis, vector_spatial_freqs, splodge_diameter/2, extent, xs, ys))

    model_vis = calc_vis(model_data)
    model_closure_phases = calc_closure_triangle_visibility(model_vis, vector_spatial_freqs, splodge_diameter/2, extent, xs, ys)

    B_sci = np.asarray(closure_phases)
    B_sci_mean = np.nanmean(B_sci, axis=0)
    calibrated = np.angle(B_sci_mean, deg=True)

    model = np.angle(np.asarray(model_closure_phases), deg=True)

    fig, ax = plt.subplots(figsize=(5, 5))

    ax.plot(model, calibrated, 'o')
    ax.plot([-10, 10], [-10, 10], 'k--')

    ax.set_xlabel("Model closure phase [deg]")
    ax.set_ylabel("Data closure phase [deg]")
    lim = 2.5
    ax.set_xlim(-lim,lim)
    ax.set_ylim(-lim,lim)
    ax.set_aspect("equal")
    ax.set_title(f'Contrast {float(contrast):.2e}')

    fig_dir = Path('figs')
    fig_dir.mkdir(exist_ok=True, parents=True)
    fig.savefig(fig_dir / 'closure_phase_calibration_long_total_time.png', dpi=300, bbox_inches='tight')

def analyze_ami_simulation_long_exposure():

    hole_indexes=(20, 22, 25, 28, 29, 32, 33, 35, 36)

    ami_hole_diameter = 0.8
    sci_wl = 650e-9
    rad2arcsec = 180/np.pi * 60 * 60
    lambd = sci_wl/ami_hole_diameter * rad2arcsec

    for i in range(32):
        data_folder = Path(f'../data/ami_sim_long_exposure_{i:>02d}/')

        splodge_diameter = 1/lambd

        actual_segment_flat_diameter = np.sqrt(3) / 2 * 1.8  # m actual segment flat-to-flat diameter
        actual_segment_gap = 0.003  # m actual gap size between segments
        num_rings = 3  # number of full rings of hexagons around central segment

        segment_positions = make_hexagonal_grid(actual_segment_flat_diameter + actual_segment_gap, num_rings)
        hole_positions = [segment_positions[i] for i in hole_indexes]
        closure_triangles = list(combinations(hole_positions, 3))
        print(len(closure_triangles))

        vector_baselines = []
        for tri in closure_triangles:
            vb = np.array([
                tri[1] - tri[0],  # AB
                tri[2] - tri[1],  # BC
                tri[0] - tri[2],  # CA
            ])
            vector_baselines.append(vb)

        vector_spatial_freqs = []
        for vb in vector_baselines:
            vector_spatial_freqs.append(vb / sci_wl /  rad2arcsec)

        data_cube = fits.getdata(data_folder / 'cube_0000.fits')
        model_data = fits.getdata(data_folder / 'perfect_psf_sci_wl_0.fits')
        with open(data_folder / 'sim.json', 'r') as f:
            contrast = json.load(f)['companion_relative_power']

        plate_scale = 0.0067
        ys = np.fft.fftshift(np.fft.fftfreq(data_cube[0].shape[0], d=plate_scale))
        xs = np.fft.fftshift(np.fft.fftfreq(data_cube[0].shape[1], d=plate_scale))
        extent = (xs[0], xs[-1], ys[0], ys[-1])

        closure_phases = []
        for data_frame in tqdm(data_cube, total=data_cube.shape[0]):
            data_vis = calc_vis(data_frame)
            closure_phases.append(calc_closure_triangle_visibility(data_vis, vector_spatial_freqs, splodge_diameter/2, extent, xs, ys))

        model_vis = calc_vis(model_data)
        model_closure_phases = calc_closure_triangle_visibility(model_vis, vector_spatial_freqs, splodge_diameter/2, extent, xs, ys)

        B_sci = np.asarray(closure_phases)
        B_sci_mean = np.nanmean(B_sci, axis=0)
        calibrated = np.angle(B_sci_mean, deg=True)

        model = np.angle(np.asarray(model_closure_phases), deg=True)

        fig, ax = plt.subplots(figsize=(5, 5))

        ax.plot(model, calibrated, 'o')
        ax.plot([-10, 10], [-10, 10], 'k--')

        ax.set_xlabel("Model closure phase [deg]")
        ax.set_ylabel("Data closure phase [deg]")
        lim = 2.5
        ax.set_xlim(-lim,lim)
        ax.set_ylim(-lim,lim)
        ax.set_aspect("equal")
        ax.set_title(f'Contrast {float(contrast):.2e}')
        fig_dir = Path('figs')
        fig_dir.mkdir(exist_ok=True, parents=True)
        fig.savefig(fig_dir / f'closure_phase_long_exposure_{i:>02d}.png', dpi=300, bbox_inches='tight')

def main():
    #analyze_ami_simulation_limiting_contrast()
    #analyze_ami_simulation_long_total_time()
    analyze_ami_simulation_long_exposure()

if __name__=='__main__':
    main()
