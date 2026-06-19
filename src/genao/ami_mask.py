import numpy as np
from hcipy import *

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
        circs.append(make_circular_aperture(hole_diameter, center=cent))

    def func(grid):
        mask = np.zeros_like(circs[0](grid))

        for circ in circs:
            mask += circ(grid)

        return mask

    return func
