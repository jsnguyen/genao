from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from hcipy import *

import flashplot as fp

arcsec_to_rad = np.pi / 180 / 3600

def map_value_to_color(value, colormap='viridis'):
    ''' Maps a scalar value of 0 to 255 to an RGB color using a specified colormap.
    
    Args:
        value: Scalar value between 0 and 255.

    Returns:
        RGB color as a tuple.
    '''


    norm = plt.Normalize(vmin=0, vmax=255)
    cmap = plt.get_cmap(colormap)
    color = cmap(norm(value), bytes=True)

    return color

def clear_folder(dir, file_ext):
    ''' Clears files in a directory matching a specific pattern.

    Careful with this function!

    Args:
        dir: The directory to clear files from.
        file_ext: The pattern/extension of files to remove.

    Returns:
        None
    '''

    for fn in sorted(dir.glob(file_ext)):
        fn.unlink()

def estimate_pwfs_slopes(img, aperture_mask):
    ''' Estimates the slopes from a pyramid wavefront sensor image.

    For some reason, the original HCIpy implementation doesn't work, but this function does effectively the same thing.

    Parameters:
        img: The pyramid wavefront sensor image.
        aperture_mask: The aperture mask to apply to the slopes. Usually the 4 circular pupil quadrants.

    Returns:
        np.ndarray: The estimated slopes in x and y (I_x, I_y) from the wavefront sensor image.
    '''

    image = img.shaped
    sub_shape = image.grid.shape // 2

    I_a = image[:sub_shape[0], :sub_shape[1]]
    I_b = image[sub_shape[0]:2 * sub_shape[0], :sub_shape[1]]
    I_c = image[sub_shape[0]:2 * sub_shape[0], sub_shape[1]:2 * sub_shape[1]]
    I_d = image[:sub_shape[0], sub_shape[1]:2 * sub_shape[1]]

    norm = I_a + I_b + I_c + I_d
    inv_norm = np.zeros_like(norm)
    inv_norm[norm != 0] = 1 / norm[norm != 0]

    I_x = (I_a + I_b - I_c - I_d) * inv_norm
    I_y = (I_a - I_b - I_c + I_d) * inv_norm

    # I_a bottom left
    # I_b top left
    # I_c top right
    # I_d bottom right

    reshaped_aperture = aperture_mask.shaped[:sub_shape[0], :sub_shape[1]]

    I_x = I_x[reshaped_aperture > 0]
    I_y = I_y[reshaped_aperture > 0]

    return np.array([I_x, I_y])

def fast_plot_sim(args):
    '''Uses fast plot to quickly plot the simulation results and saves the result to a file. Much faster than matplotlib.

    Args:
        args: A tuple containing the following elements:
            i:           The current iteration index.
            dm_surf:     The deformable mirror surface.
            wfs_img:     The wavefront sensor image.
            psf:         The point spread function image. (No coronagraph.)
            tt_surf:     The tip-tilt surface.
            times:       Array of time values for the strehl ratio plot.
            strehls:     Array of strehl ratio values.
            max_time:    The maximum time value for the strehl ratio plot.
            save_folder: The folder to save the plot images.
            save_name:   The base name for the saved plot images.

    Returns:
        None
    '''

    i, dm_surf, wfs_img, psf, tt_surf, times, strehls, max_time, save_folder, save_name = args

    size=(300, 300)
    img_dm   = fp.imshow(dm_surf, vmin=-5e-6, vmax=5e-6, size=size)
    img_wfs  = fp.imshow(wfs_img/np.mean(wfs_img), vmin=0, vmax=4, size=size)
    img_psf  = fp.imshow(psf, log_scale=False, vmin=0, vmax=1e-4, size=size)
    img_tt   = fp.imshow(tt_surf, log_scale=False, vmin=-5e-6, vmax=5e-6, size=size)
    img_strehl = fp.plot(times, strehls, size=(600,600), x_min=0, x_max=max_time, y_min=0, y_max=1)

    draw = ImageDraw.Draw(img_strehl)
    font = font = ImageFont.load_default(size=30)
    draw.text((10, 0),f"{strehls[-1]:.3f}",(255), font=font)

    a = np.hstack([img_dm, img_wfs])
    b = np.hstack([img_psf, img_tt])
    c = np.vstack([a, b])
    imgs = np.hstack([c, img_strehl])

    imgs_comb = Image.fromarray(imgs)
    save_path = save_folder / f'{save_name}_{i:04}.png'
    imgs_comb.save(save_path)

def fast_plot_modal_basis(args):
    ''' Uses fast plot to quickly plot the modal basis results and saves the result to a file. Much faster than matplotlib.

    Args:
        args: A tuple containing the following elements:
            i:           The current iteration index.
            dm_surf:     The deformable mirror surface.
            wfs_img:     The wavefront sensor image.
            save_folder: The folder to save the plot images.
            save_name:   The base name for the saved plot images.

    Returns:
        None
    '''

    i, dm_surf, wfs_img, save_folder, save_name = args

    size = (300,300)

    img_dm = fp.imshow(dm_surf.shaped, size=size, vmin=-1e-5, vmax=1e-5)
    img_wfs = fp.imshow(wfs_img.shaped, size=size, vmin=-1, vmax=1)

    imgs = np.hstack([img_dm, img_wfs])

    #imgs = map_value_to_color(imgs)

    imgs_comb = Image.fromarray(imgs)
    save_path = save_folder / f'{save_name}_{i:04}.png'
    #print(f'Saving to {save_path}')
    imgs_comb.save(save_path)

def plot_sim(args):
    ''' Plots the simulation results using matplotlib and saves the result to a file.

    Args:
        args: A tuple containing the following elements:
            i:           The current iteration index.
            atmos_phase: The atmospheric phase screen.
            dm_surf:     The deformable mirror surface.     
            wfs_img:     The wavefront sensor image.
            psf:         The point spread function image. (No coronagraph.)
            save_folder: The folder to save the plot images.
            save_name:   The base name for the saved plot images.

    Returns:
        None
    
    '''
    i, atmos_phase, dm_surf, wfs_img, psf, save_folder, save_name = args

    fig, axs = plt.subplots(1, 4, figsize=(18,3))

    im = imshow_field(atmos_phase, ax=axs[0], vmin=-10e-6, vmax=10e-6)
    fig.colorbar(im, ax=axs[0])
    axs[0].set_title('Atmosphere')

    im = imshow_field(dm_surf, ax=axs[1], vmin=-10e-6, vmax=10e-6)
    fig.colorbar(im, ax=axs[1])
    axs[1].set_title('Deformable Mirror')

    #im = imshow_field(wfs_img, ax=axs[1], vmin=1e-5, vmax=1e-4)
    im = imshow_field(wfs_img, ax=axs[2])
    fig.colorbar(im, ax=axs[2])
    axs[2].set_title('Wavefront Sensor')

    im = imshow_field(np.log10(psf), ax=axs[3], vmin=-8, vmax=-2)
    fig.colorbar(im, ax=axs[3])
    axs[3].set_title('Science Image')

    save_path = save_folder / f'{save_name}_{i:04}.png'
    print(f'Saving to {save_path}')
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()

def calc_strehl_ratio(psf, ref_psf):
    ''' Calculates the Strehl ratio of a PSF compared to a reference PSF.
    
    I'm actually not sure if this is 100% correct, there might be a more accurate way to do this, but this seems to work well enough for now.

    Args:
        psf: The PSF image to calculate the Strehl ratio for.
        ref_psf: The reference PSF image to compare against.

    Returns:
        The Strehl ratio as a float.
    '''
    return psf.ravel()[np.argmax(ref_psf)] / np.max(ref_psf)

def rescale_array(arr, arr_diameter, grid, fill_value=0, method='linear'):
    ''' Rescales a 2D numpy array to fit a new grid size using interpolation.

    Wraps some existing HCIpy functionality to make it easier to use.

    Args:
        arr: The input 2D numpy array to be rescaled.
        arr_diameter: The diameter of the input array in real units (e.g., meters).
        grid: The target grid to which the array should be rescaled.
        fill_value: The value to use for points outside the original array's bounds (default is 0).
        method: The interpolation method to use ('linear' or 'nearest', default is 'linear').

    Returns:
        The rescaled 2D numpy array.

    '''

    original_grid = make_pupil_grid(arr.shape[0], diameter=arr_diameter)
    original_grid_field = Field(arr.ravel(), original_grid)

    if method == 'linear':
        interp = make_linear_interpolator(original_grid_field, original_grid, fill_value=fill_value)
    elif method == 'nearest':
        interp = make_nearest_interpolator(original_grid_field, original_grid)

    return interp(grid)

def square_binning(arr, bin_size):
    ''' Bins a 2D numpy array by averaging over square regions.

    Args:
        arr: The input 2D numpy array to be binned.
        bin_size: The size of the square bins (e.g., 2 for 2x2 bins).

    Returns:
        Binned 2D numpy array.
    
    '''
    # Check if dimensions are divisible by bin_size
    if arr.shape[0] % bin_size != 0 or arr.shape[1] % bin_size != 0:
        raise ValueError("Array dimensions must be divisible by bin size.")
    
    # Reshape and average within each bin
    shape = (arr.shape[0] // bin_size, bin_size, arr.shape[1] // bin_size, bin_size)
    binned_array = arr.reshape(shape).mean(axis=(1, 3))
    
    return binned_array

def bin_field(field, grid, bin_size):
    ''' Wrapper for binning a Field object.

    Args:
        field: The input Field object to be binned.
        grid: The target grid for the binned Field.
        bin_size: The size of the square bins (e.g., 2 for 2x2 bins).

    Returns:
        Binned Field object.
    '''
    binned_vals = square_binning(field.shaped, bin_size)
    binned_field = Field(binned_vals.ravel(), grid)
    return binned_field

def new_pad(array, pad_width, mode='constant', **kwargs):
    ''' Extends or trims the edges of a NumPy array based on positive or negative padding values.

    Parameters:
        array (numpy.ndarray): The input array.
        pad_width (int, tuple of int, or list of tuples): Specifies the number of values to add (positive) or remove (negative) for each dimension. Can be an int for even padding/trimming or a tuple of (before, after).
        mode (str): The padding mode (passed to np.pad when positive). Default is 'constant'.
        kwargs: Additional keyword arguments to pass to np.pad when padding.

    Returns:
        numpy.ndarray: The adjusted array.
    '''

    if isinstance(pad_width, (int, np.integer)):
        pad_width = [(pad_width, pad_width)] * array.ndim
    elif isinstance(pad_width, tuple):
        pad_width = [pad_width] * array.ndim
    elif isinstance(pad_width, list):
        pad_width = [(p, p) if isinstance(p, int) else p for p in pad_width]

    slices = []
    new_pad_width = []

    for dim, (before, after) in enumerate(pad_width):
        # Handle negative padding (trimming)
        start = -before if before < 0 else 0
        stop = array.shape[dim] + after if after < 0 else array.shape[dim]
        slices.append(slice(start, stop))

        # Handle positive padding (standard padding)
        new_pad_width.append((max(0, before), max(0, after)))

    # Trim the array based on slices
    trimmed_array = array[tuple(slices)]

    # Apply padding if necessary
    if any(pad > 0 for pads in new_pad_width for pad in pads):
        return np.pad(trimmed_array, new_pad_width, mode=mode, **kwargs)

    return trimmed_array

def save_arr(filename, arr):
    ''' Shortcut to save a numpy array to a .npy file.

    Args:
        filename: The path to save the file to (without extension).
        arr: The numpy array to save.

    Returns:
        None
    
    '''

    print(f'Saving -> {filename}')
    np.save(filename.with_suffix('.npy'), arr)

def save_fits(filename, arr):
    ''' Shortcut to save a numpy array to a .fits file.

    Args:
        filename: The path to save the file to (without extension).
        arr: The numpy array to save.

    Returns:
        None
    '''
    print(f'Saving -> {filename}')
    fits.writeto(filename.with_suffix('.fits'), arr, overwrite=True)

def radial_statistics(data, annulus_width=1, mode='mean'):
    ''' Compute the radial average or radial standard deviation of a 2D numpy array (image) about its center, with control over the annulus width. The computation is done using masks for the annuli.

    Args:
        data : numpy.ndarray
            2D array for which the radial statistics are computed.
        annulus_width : int, optional
            The width of the annuli in pixels. Default is 1.
        mode : str, optional
            The mode of computation. Options are:
            - 'mean': Compute the radial mean.
            - 'std': Compute the radial standard deviation. Default is 'mean'.

    Returns:
        res : numpy.ndarray
            The computed radial mean or standard deviation values for each annulus.
        radii : numpy.ndarray
            The corresponding radius values for each annulus.
    '''

    if mode not in ['mean', 'std']:
        raise ValueError("Invalid mode. Choose 'mean' or 'std'.")

    y, x = np.indices(data.shape)
    center_x = (x.max() - x.min()) / 2
    center_y = (y.max() - y.min()) / 2

    # Calculate distances from the center
    r = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    r = (r / annulus_width).astype(int)  # Bin distances into annuli with specified width

    # Find the maximum radius value (integer) for the masks
    max_radius = r.max()

    # Initialize results
    res = []
    radii = []

    for radius in range(max_radius + 1):
        mask = (r == radius)  # Create a mask for the current annulus
        values = data[mask]  # Extract values within the annulus
        if values.size > 0:
            if mode == 'mean':
                res.append(np.mean(values))
            elif mode == 'std':
                res.append(np.std(values))
            radii.append(radius * annulus_width)

    return np.array(radii), np.array(res)

def linear_interpret_wavefront(wavefront, grid):
    ''' Linearly interpolates a wavefront onto a new grid.

    Super simple wrapper, mostly just a shortcut.

    Args:
        wavefront: The input wavefront to be interpolated.
        grid: The target grid for the interpolated wavefront.

    Returns:
        Interpolated wavefront on the new grid.

    '''

    return Wavefront(make_linear_interpolator(wavefront.electric_field)(grid), wavelength=wavefront.wavelength)

def propagate_arbitrary_wavefront(wavefront, optic, optic_grid, output_grid=None):
    ''' Propagate a wavefront through an optic with a different sized grid than the original wavefront, then returns the wavefront on the original grid.

    This function is so that the optic itself doesn't have to be interpolated
    If the output grid is None, then the wavefront is returned on the optic grid
    If the output grid is specified, then reinterpolated and is returned on the output grid

    Args:
        wavefront: The input wavefront to be propagated.
        optic: The optic to propagate the wavefront through.
        optic_grid: The grid of the optic.
        output_grid: The target grid for the output wavefront (optional).

    Returns:
        The propagated wavefront on the specified output grid or optic grid.

    '''
    before_optic_wf = linear_interpret_wavefront(wavefront, optic_grid)
    after_optic_wf = optic.forward(before_optic_wf)

    if output_grid is not None:
        return linear_interpret_wavefront(after_optic_wf, output_grid)

    return after_optic_wf

def get_real_diameter(shape):
    ''' Returns the real diameter according to the shape of the coronagraph image. Based off of the readme in the coronagraphs folder.

    Args:
        shape: The shape of the coronagraph image (tuple).

    Returns:
        The real diameter in meters (float).
    '''

    if shape == (1000,1000) or shape == (500,500):
        diameter = 8
    elif shape == (1200,1200):
        diameter = 9.6
    elif shape == (5000,5000):
        diameter = 10
    return diameter

def crop_image(image, target_size):
    '''
    Crop the input image to the target size, centered in the image.

    Parameters:
        image (np.ndarray): Input image array. Can be 2D (grayscale) or 3D (color).
        target_size (tuple): Desired output size as (height, width).

    Returns:
        np.ndarray: Cropped image array.
    '''
    if len(image.shape) not in [2, 3]:
        raise ValueError("Input image must be a 2D (grayscale) or 3D (color) array.")

    input_height, input_width = image.shape[:2]
    target_height, target_width = target_size

    # Check if target size is larger than input size
    if target_height > input_height or target_width > input_width:
        raise ValueError("Target size must be less than or equal to the input image size.")

    # Calculate the starting indices
    start_y = (input_height - target_height) // 2
    start_x = (input_width - target_width) // 2

    # Handle even/odd dimensions by adjusting the start indices
    if (input_height - target_height) % 2 != 0:
        start_y += 1
    if (input_width - target_width) % 2 != 0:
        start_x += 1

    # Crop the image
    if len(image.shape) == 2:
        # Grayscale image
        cropped_image = image[start_y:start_y + target_height, start_x:start_x + target_width]
    else:
        # Color image
        cropped_image = image[start_y:start_y + target_height, start_x:start_x + target_width, :]

    return cropped_image

def decimal_hours_to_radians(decimal_hours):
    return np.deg2rad(decimal_hours * 360 / 24)

def get_ha_for_elevation(lat, dec, alt):
    '''
    Returns the hour angle in decimal hours.

    Args:
        lat (float): Latitude in degrees.
        dec (float): Declination in degrees.
        alt(float): Altitude in degrees.

    Returns:

        float: Hour angle in decimal hours.
    '''

    # Convert degrees to radians
    lat_r = np.deg2rad(lat)
    dec_r = np.deg2rad(dec)
    alt_r = np.deg2rad(alt)
    
    # Calculate cos(h)
    cos_h = (np.sin(alt_r) - np.sin(lat_r) * np.sin(dec_r)) / (np.cos(lat_r) * np.cos(dec_r))
    
    # Check if the elevation is even reachable for this star/latitude
    if not (-1 <= cos_h <= 1):
        raise ValueError("Target elevation is never reached by this object.")
    
    return np.rad2deg(np.acos(cos_h)) / 360 * 24

def get_parallactic_angle(ha, lat, dec):
    '''
    Returns the parallactic angle in degrees.

    Args:
        ha (float): Hour angle in decimal hours.
        lat (float): Latitude in degrees.
        dec (float): Declination in degrees.

    Returns:

        float: Parallactic angle in degrees.
    '''

    h = decimal_hours_to_radians(ha)
    phi = np.deg2rad(lat)
    d = np.deg2rad(dec)
    
    return np.rad2deg(np.arctan2(np.sin(h), np.tan(phi)*np.cos(d) - np.sin(d)*np.cos(h)))

def get_altitude(ha, lat, dec):
    '''
    Returns the altitude in degrees.

    Args:
        ha (float): Hour angle in decimal hours.
        lat (float): Latitude in degrees.
        dec (float): Declination in degrees.

    Returns:

        float: Altitude in degrees.
    '''

    h = decimal_hours_to_radians(ha)
    phi = np.deg2rad(lat)
    d = np.deg2rad(dec)
    
    return np.rad2deg(np.arcsin(np.sin(phi)*np.sin(d) + np.cos(phi)*np.cos(d)*np.cos(h)))

def get_azimuth(lat, dec, alt):
    '''
    Returns the azimuth in degrees.

    Args:
        lat (float): Latitude in degrees.
        dec (float): Declination in degrees.
        alt (float): Altitude in degrees.

    Returns:

        float: Azimuth in degrees.
    '''

    lat = np.deg2rad(lat)
    d = np.deg2rad(dec)
    a = np.deg2rad(alt)
    
    return np.rad2deg(np.arccos((np.sin(d) - np.sin(a)*np.sin(lat))/(np.cos(a)*np.cos(lat))))

def get_airmass(zenith_angle):
    return 1/np.cos(np.deg2rad(zenith_angle))