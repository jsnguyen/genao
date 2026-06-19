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

    dir_path = os.path.dirname(os.path.realpath(__file__))
    os.chdir(dir_path)

    bmpl.set_font(font_family='Work Sans')
    bmpl.overwrite_defaults()

    copper_sub_cmap = cmr.get_sub_cmap('cmr.copper', 0.15, 0.85)
    return LogNorm, fits, hp, np, plt


@app.cell
def _(np):
    def hex_to_xy(q, r, size=1.0, orientation="pointy"):
        """
        Convert axial hex coordinates (q, r) to Cartesian x, y.

        Parameters
        ----------
        q, r : float or array-like
            Axial hex coordinates centered at (0, 0).
        size : float
            Hex size. For pointy orientation, this is center-to-corner distance.
        orientation : {"pointy", "flat"}
            Hex orientation.

        Returns
        -------
        x, y : float or ndarray
            Cartesian coordinates.
        """

        q = np.asarray(q)
        r = np.asarray(r)

        if orientation == "flat":
            x = size * np.sqrt(3) * (q + r / 2)
            y = size * 3 / 2 * r

        elif orientation == "pointy":
            x = size * 3 / 2 * q
            y = size * np.sqrt(3) * (r + q / 2)

        else:
            raise ValueError("orientation must be 'pointy' or 'flat'")

        return x, y

    return (hex_to_xy,)


@app.cell
def _(hex_to_xy, np):
    def hex_grid(radius, size=1.0, orientation="pointy"):
        """
        Generate axial coordinates and Cartesian x/y positions for a hexagonal grid.

        radius=0 gives only the center.
        radius=1 gives center + first ring.
        radius=2 gives center + two rings, etc.
        """

        qs = []
        rs = []

        for q in range(-radius, radius + 1):
            r_min = max(-radius, -q - radius)
            r_max = min(radius, -q + radius)

            for r in range(r_min, r_max + 1):
                qs.append(q)
                rs.append(r)

        qs = np.array(qs)
        rs = np.array(rs)

        x, y = hex_to_xy(qs, rs, size=size, orientation=orientation)

        return qs, rs, x, y

    return (hex_grid,)


@app.cell
def _(hex_grid, hp, np):
    def keck_vis_ami_mask():

        mask_hex_coords = ((3, -2), (3, 0), (0, 3), (1,-3), (2,-3), (-3,3), (-3,2), (-2, -1) , (-1,-2))
        q, r, x, y = hex_grid(radius=3, size=1.0)

        scale = 1
        hex_xs=[]
        hex_ys=[]
        centers = []
        mask_hex_coords = ((3, -2), (3, 0), (0, 3), (1,-3), (2,-3), (-3,3), (-3,2), (-2, -1) , (-1,-2))
        for qi, ri, xi, yi in zip(q, r, x, y):
            if (qi, ri) in mask_hex_coords:

                hex_xs.append(xi)
                hex_ys.append(yi)
                centers.append((xi*scale, yi*scale))

        # hex is 1.8m corner to corner, this seems to be about right based on the scale of the image that max gave
        hole_diameter = 0.8
        circs = []
        for cent in centers:
            circs.append(hp.aperture.circular_aperture(hole_diameter, center=cent))

        def func(grid):
            mask = np.zeros_like(circs[0](grid))

            for circ in circs:
                mask += circ(grid)

            return mask

        return func

    return (keck_vis_ami_mask,)


@app.cell
def _(hp, keck_vis_ami_mask, plt):
    grid = hp.make_pupil_grid(1024, diameter=10.95*1.1)
    ami = keck_vis_ami_mask()
    plt.imshow(ami(grid).shaped)
    return (grid,)


@app.cell
def _(hp, make_orkid_ami_aperture, plt):
    def _():
        grid = hp.make_pupil_grid(1024, diameter=10.95*1.1)
        ami_mask_aperture = make_orkid_ami_aperture()
        fig, ax = plt.subplots(figsize=(6,6))
        hp.imshow_field(ami_mask_aperture(grid))
        return fig


    _()
    return


@app.cell
def _(hp, np):
    def make_orkid_ami_aperture(normalized=False, with_segment_gaps=True, gap_padding=10, return_segments=False, hole_indexes=(20, 22, 25, 28, 29, 32, 33, 35, 36), ami_hole_diameter = 0.8):
        """Makes the AMI aperture currently on ORKID. Adapted from make Keck aperture. Spiders not included, so be careful when changing the hole index.

        Parameters
        ----------
        normalized : boolean
            If this is True, the outer diameter will be scaled to 1. Otherwise, the
            diameter of the pupil will be 10.95 meters.
        with_spiders : boolean
            Include the secondary mirror support structure in the aperture.
        with_segment_gaps : boolean
            Include the gaps between individual segments in the aperture.
        gap_padding : scalar
            Arbitrary padding of gap size to represent gaps on smaller arrays - this effectively
            makes the gaps larger and the segments smaller to preserve the same segment pitch.
        segment_transmissions : scalar or array_like
            The transmission for each of the segments. If this is a scalar, this transmission
            will be used for all segments.
        return_segments : boolean
            If this is True, the segments will also be returned as a list of Field generators.

        Returns
        -------
        aperture : Field generator
            The Keck aperture.
        segments : list of Field generators
            The segments. Only returned when `return_segments` is True.
        """
        pupil_diameter = 10.95  # m actual circumscribed diameter
        actual_segment_flat_diameter = np.sqrt(3) / 2 * 1.8  # m actual segment flat-to-flat diameter
        central_obscuration_diameter = 2.6  # m
        actual_segment_gap = 0.003  # m actual gap size between segments
        num_rings = 3  # number of full rings of hexagons around central segment

        if normalized:
            actual_segment_flat_diameter /= pupil_diameter
            actual_segment_gap /= pupil_diameter
            spider_width /= pupil_diameter
            central_obscuration_diameter /= pupil_diameter
            ami_hole_diameter /= pupil_diameter
            pupil_diameter = 1.0

        # padding out the segmentation gaps so they are visible and not sub-pixel
        segment_gap = actual_segment_gap * gap_padding
        if not with_segment_gaps:
            segment_gap = 0

        segment_flat_diameter = actual_segment_flat_diameter - (segment_gap - actual_segment_gap)
        segment_circum_diameter = 2 / np.sqrt(3) * segment_flat_diameter

        segment_positions = hp.make_hexagonal_grid(actual_segment_flat_diameter + actual_segment_gap, num_rings)

        segment = hp.make_circular_aperture(ami_hole_diameter)

        #segment = make_hexagonal_aperture(segment_circum_diameter, np.pi / 2)

        segment_transmissions = np.zeros(len(segment_positions))
        for i in hole_indexes:
            segment_transmissions[i] = 1
    
        segmented_aperture = hp.make_segmented_aperture(segment, segment_positions, segment_transmissions, return_segments=return_segments)
    
        if return_segments:
            segmented_aperture, segments = segmented_aperture

        def func(grid):
            res = segmented_aperture(grid) * (1 - hp.make_circular_aperture(central_obscuration_diameter)(grid))
            return hp.Field(res, grid)

        if return_segments:
            return func, segments
        else:
            return func

    return (make_orkid_ami_aperture,)


@app.cell
def _(ami_mask, grid, hp, np):
    wavefront = hp.Wavefront(ami_mask)

    focal_grid = hp.make_focal_grid(q=32, num_airy=32)
    prop = hp.FraunhoferPropagator(grid, focal_grid)

    focal_image = prop.forward(wavefront)

    hp.imshow_field(np.log10(focal_image.intensity / focal_image.intensity.max()), vmin=-5)
    return (focal_image,)


@app.cell
def _(focal_image, np, plt):
    plt.imshow(np.abs(np.fft.fftshift(np.fft.fft2(focal_image.intensity.shaped))))
    return


@app.cell
def _(hex_grid):
    q, r, x, y = hex_grid(radius=3, size=1.0)

    xs = []
    ys = []
    for qi, ri, xi, yi in zip(q, r, x, y):

        print(qi, ri, xi, yi)
        xs.append(xi)
        ys.append(yi)

    new_xs = []
    new_ys = []
    mask_hex_coords = ((3, -2), (3, 0), (0, 3), (1,-3), (2,-3), (-3,3), (-3,2), (-2, -1) , (-1,-2))
    for qi, ri, xi, yi in zip(q, r, x, y):
        print(qi, ri)
        if (qi, ri) in mask_hex_coords:
            print(f"Masking {qi}, {ri} at {xi}, {yi}")

            new_xs.append(xi)
            new_ys.append(yi)
    return new_xs, new_ys, xs, ys


@app.cell
def _(new_xs, new_ys, plt, xs, ys):
    def _():
        fig, ax = plt.subplots(figsize=(6,6))

        ax.plot(xs, ys, marker='.', linestyle='none')
        ax.plot(new_xs, new_ys, marker='x', linestyle='none')

        ax.set_xlim(-6,6)
        ax.set_ylim(-6,6)
        return fig


    _()
    return


@app.cell
def _(grid, hp, np):
    aperture, segments = hp.aperture.make_keck_aperture(return_segments=True)
    segments.pop(0)
    rng = np.random.default_rng()
    target_rms = 100
    piston_vals = rng.normal(0, target_rms, size=len(segments))

    phase = hp.Field(np.zeros(grid.size), grid)
    for segment, piston in zip(segments, piston_vals):
        phase += segment(grid)*piston

    rms = np.sqrt(np.mean(np.square(phase[aperture(grid) == 1])))

    segment_piston_error = hp.PhaseApodizer(phase)

    hp.imshow_field(segment_piston_error.phase)
    return


@app.cell
def _(LogNorm, fits, np, plt):
    def _():
        data = np.median(fits.getdata('../data/sim/cube_0000.fits'), axis=0)
        vis = np.square(np.abs(np.fft.fftshift(np.fft.fft2(data))))

        plate_scale = 0.0067
        ys = np.fft.fftshift(np.fft.fftfreq(data.shape[0], d=plate_scale))
        xs = np.fft.fftshift(np.fft.fftfreq(data.shape[1], d=plate_scale))

        extent = (xs[0], xs[-1], ys[0], ys[-1])
        fig, ax = plt.subplots()
        ax.imshow(vis, extent=extent, norm=LogNorm(vmin=1e5, vmax=1e10))

        ax.set_xlabel("Spatial frequency [1/arcsec]")
        ax.set_ylabel("Spatial frequency [1/arcsec]")
    
        return fig


    _()
    return


if __name__ == "__main__":
    app.run()
