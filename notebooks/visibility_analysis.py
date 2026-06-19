import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import os
    from pathlib import Path
    import struct
    import itertools

    import astropy.io.fits as fits
    import numpy as np
    import matplotlib.pyplot as plt
    import cmasher as cmr
    from tqdm import tqdm

    from scipy.ndimage import gaussian_filter
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    from matplotlib.ticker import LogFormatterExponent
    import matplotlib.patches as patches

    import hcipy as hp

    import flashplot as fp
    import boilerplate.matplotlib as bmpl

    from genao.optics import make_orkid_ami_aperture

    dir_path = os.path.dirname(os.path.realpath(__file__))
    os.chdir(dir_path)

    bmpl.set_font(font_family='Work Sans')
    bmpl.overwrite_defaults()

    copper_sub_cmap = cmr.get_sub_cmap('cmr.copper', 0.15, 0.85)
    return Circle, LogNorm, fits, hp, make_orkid_ami_aperture, np, plt, tqdm


@app.cell
def _():
    from itertools import combinations

    return (combinations,)


@app.cell
def _(combinations, hp, np):
    hole_indexes=(20, 22, 25, 28, 29, 32, 33, 35, 36)
    ami_hole_diameter = 0.8

    pupil_diameter = 10.95  # m actual circumscribed diameter
    actual_segment_flat_diameter = np.sqrt(3) / 2 * 1.8  # m actual segment flat-to-flat diameter
    central_obscuration_diameter = 2.6  # m
    actual_segment_gap = 0.003  # m actual gap size between segments
    num_rings = 3  # number of full rings of hexagons around central segment
    ami_hole_diameter = 0.8
    rad2arcsec = 180/np.pi * 60 * 60

    sci_wl = 650e-9
    lambd = sci_wl / ami_hole_diameter * rad2arcsec

    print(1/lambd)

    splodge_diameter = 1/lambd
    print(splodge_diameter)
    segment_positions = hp.make_hexagonal_grid(actual_segment_flat_diameter + actual_segment_gap, num_rings)

    segment_transmissions = np.zeros(len(segment_positions))

    hole_positions = [segment_positions[i] for i in hole_indexes]

    closure_triangles = list(combinations(hole_positions, 3))
    print(len(closure_triangles))
    return ami_hole_diameter, closure_triangles, pupil_diameter, rad2arcsec


@app.cell
def _(ami_hole_diameter, rad2arcsec):
    print(ami_hole_diameter/650e-9 / rad2arcsec)
    return


@app.cell
def _(closure_triangles, hp, make_orkid_ami_aperture, np, plt, pupil_diameter):
    fig, ax = plt.subplots()
    orkid_ami_aperture = make_orkid_ami_aperture()
    pupil_grid = hp.make_pupil_grid(1024, diameter=pupil_diameter)

    ax.imshow(orkid_ami_aperture(pupil_grid).shaped, extent=(-pupil_diameter/2, pupil_diameter/2, -pupil_diameter/2, pupil_diameter/2))

    vector_baselines = []
    for tri in closure_triangles:
        plot_tri = list(tri) + [tri[0]]  # Close the triangle by adding the first point at the end

        tri = np.asarray(tri)
        vb = np.array([
            tri[1] - tri[0],  # AB
            tri[2] - tri[1],  # BC
            tri[0] - tri[2],  # CA
    ])
        vector_baselines.append(vb)

        xs = np.array(plot_tri)[:, 0]
        ys = np.array(plot_tri)[:, 1]
        ax.plot(xs, ys, marker='o', linestyle='-')

    fig
    return (vector_baselines,)


@app.cell
def _():
    wl = 650e-9
    plate_scale = 0.0067
    return plate_scale, wl


@app.cell
def _(np, vector_baselines, wl):
    def _():
        rad2arsec = (180.0/np.pi) * 60 * 60
        vector_spatial_freqs = []
        for vb in vector_baselines:
            vector_spatial_freqs.append(vb/ wl /  rad2arsec)

        return vector_spatial_freqs

    vector_spatial_freqs  = _()
    return (vector_spatial_freqs,)


@app.cell
def _(crop_extent, np):
    def extract_splodge_phase(visibility, center, radius, extent, xs, ys):
        crop = crop_extent(visibility, center, radius, extent)
        # uv grid matching the crop
        xmin, xmax, ymin, ymax = extent
        nx, ny = visibility.shape[1], visibility.shape[0]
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
        V = np.sum(w[good] * crop[good]) / np.sum(w[good])
        return np.angle(V), V

    return (extract_splodge_phase,)


@app.cell
def _(Circle, LogNorm, data, np, plate_scale, plt, vector_spatial_freqs):
    def plot_visibility(visibility):

        ys = np.fft.fftshift(np.fft.fftfreq(data.shape[0], d=plate_scale))
        xs = np.fft.fftshift(np.fft.fftfreq(data.shape[1], d=plate_scale))

        extent = (xs[0], xs[-1], ys[0], ys[-1])
        fig, ax = plt.subplots()
        ax.imshow(np.abs(np.square(visibility)), extent=extent, norm=LogNorm(vmin=1e5, vmax=1e20))

        for vsf in vector_spatial_freqs:
            circ = Circle((vsf[:,0][0], vsf[:,1][0]), 7 * (xs[-1]-xs[0])/visibility.shape[0])
            ax.add_patch(circ)

            ax.plot(vsf[:,0], vsf[:,1], marker='o', linestyle='none', color='cyan')
            ax.plot(-vsf[:, 0], -vsf[:, 1], marker='^', linestyle='none', color='cyan') # negative uv part from hermitian symmetry


        ax.set_title("Visibilities")
        ax.set_xlabel("U, Spatial frequency [1/arcsec]")
        ax.set_ylabel("V, Spatial frequency [1/arcsec]")

        return fig

    return


@app.cell
def _(np):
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

    return (crop_extent,)


@app.cell
def _(np):
    def wrap_phase(phi):
        return np.angle(np.exp(1j * phi))

    def wrap_phase_deg(phi):
        return np.rad2deg(np.angle(np.exp(1j * np.deg2rad(phi))))

    return


@app.cell
def _(extract_splodge_phase, np, plate_scale, vector_spatial_freqs):
    def extract_bispectra(visibility, radius=4):
        bispectra = []
        ys = np.fft.fftshift(np.fft.fftfreq(visibility.shape[0], d=plate_scale))
        xs = np.fft.fftshift(np.fft.fftfreq(visibility.shape[1], d=plate_scale))
        extent = (xs[0], xs[-1], ys[0], ys[-1])
        for vsf in vector_spatial_freqs:

            vis = []
            for (u,v) in vsf:
                #punchout = circle_hole_crop(visibility, center, radius)
                #splodge_crop = crop_extent(visibility, (u,v), radius, extent)
                phase, V = extract_splodge_phase(visibility, (u,v), radius, extent, xs, ys)
                vis.append(V)
                #vis.append(np.nanmean(splodge_crop))

            bispectra.append(vis[0] * vis[1] * vis[2])

        return bispectra

    return


@app.cell
def _(extract_closure_phases, fits, np, tqdm):
    data_cube = fits.getdata('../data/ami_sim/cube_0000.fits')
    calibrator_data_cube = fits.getdata('../data/ami_sim_no_companion/cube_0000.fits')
    model_data = fits.getdata('../data/ami_sim/perfect_psf_sci_wl_0.fits')

    calc_vis = lambda img : np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))

    closure_phases = []
    calibrator_closure_phases = []
    for data_frame, calibrator_frame in tqdm(zip(data_cube, calibrator_data_cube), total=len(data_cube)):
        data_vis = calc_vis(data_frame)
        calibrator_vis = calc_vis(calibrator_frame)

        closure_phases.append(extract_closure_phases(data_vis))
        calibrator_closure_phases.append(extract_closure_phases(calibrator_vis))
    
    model_vis = calc_vis(model_data)
    model_closure_phases = extract_closure_phases(model_vis)

    return calibrator_closure_phases, closure_phases, model_closure_phases


@app.cell
def _(calibrator_closure_phases, closure_phases, model_closure_phases, np):
    B_sci = np.asarray(closure_phases)              # (n_frames, n_tri)
    B_cal = np.asarray(calibrator_closure_phases)   # (n_frames, n_tri)

    # average complex bispectra first
    B_sci_mean = np.nanmean(B_sci[:10], axis=0)
    B_cal_mean = np.nanmean(B_cal[:10], axis=0)

    # calibrated closure phase = arg(B_sci / B_cal)
    calibrated = np.angle(B_sci_mean, deg=True)

    # model closure phase
    model = np.angle(np.asarray(model_closure_phases), deg=True)

    # wrap residuals if needed
    residual = np.angle(np.exp(1j * np.deg2rad(calibrated - model)), deg=True)
    return calibrated, model


@app.cell
def _(calibrator_closure_phases, closure_phases, np):
    final_closure_phases = np.array(closure_phases) - np.array(calibrator_closure_phases)
    return


@app.cell
def _(np, vector_spatial_freqs):
    def binary_closure_phases(rho_arcsec, pa_deg, contrast):
        pa = np.deg2rad(pa_deg)
        dx = rho_arcsec * np.sin(pa)    # check against your own (u,v)/(alpha,delta) convention
        dy = rho_arcsec * np.cos(pa)
        cps = []
        for vsf in vector_spatial_freqs:
            Vs = [1.0 + contrast * np.exp(-2j * np.pi * (u * dx + v * dy)) for (u, v) in vsf]
            cps.append(np.angle(Vs[0] * Vs[1] * Vs[2]))
        return np.rad2deg(np.array(cps))

    binary = binary_closure_phases(0.1, 90.0, 0.1)
    return


@app.cell
def _(calibrated, model, plt):
    def _():
        fig, ax = plt.subplots(figsize=(5, 5))

        ax.plot(model, calibrated, 'o')
        ax.plot([-10, 10], [-10, 10], 'k--')

        ax.set_xlabel("Model closure phase [deg]")
        ax.set_ylabel("Calibrated data closure phase [deg]")
        #ax.set_xlim(-180, 180)
        #ax.set_ylim(-180, 180)
        ax.set_aspect("equal")
        return fig


    _()
    return


if __name__ == "__main__":
    app.run()
