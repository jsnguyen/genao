from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits
from hcipy import *

import fast_plot as fp

def map_value_to_color(value, colormap='viridis'):

    norm = plt.Normalize(vmin=0, vmax=255)
    cmap = plt.get_cmap(colormap)
    color = cmap(norm(value), bytes=True)

    return color

def clear_folder(dir, clear=None):
    if clear:
        for fn in sorted(dir.glob(clear)):
            fn.unlink()

def estimate_pwfs_slopes(img, aperture_mask):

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
    i, dm_surf, wfs_img, psf, coro_psf, times, strehls, max_time, save_folder, save_name = args

    size=(300, 300)
    #img_atmo = fp.imshow(atmos_phase, size=size, vmin=-10e-6, vmax=10e-6)
    img_dm   = fp.imshow(dm_surf, vmin=-5e-6, vmax=5e-6, size=size)
    img_wfs  = fp.imshow(wfs_img/np.mean(wfs_img), vmin=0, vmax=4, size=size)
    img_psf  = fp.imshow(psf, log_scale=True, vmin=1e-9, vmax=1e-4, size=size)
    img_coro_psf  = fp.imshow(coro_psf, log_scale=True, vmin=1e-9, vmax=1e-4, size=size)
 
    img_strehl = fp.plot(times, strehls, size=(600,600), x_min=0, x_max=max_time, y_min=0, y_max=1)

    draw = ImageDraw.Draw(img_strehl)
    font = font = ImageFont.load_default(size=30)
    draw.text((10, 0),f"{strehls[-1]:.3f}",(255), font=font)

    a = np.hstack([img_dm, img_wfs])
    b = np.hstack([img_psf, img_coro_psf])
    c = np.vstack([a, b])
    imgs = np.hstack([c, img_strehl])

    #imgs = map_value_to_color(imgs)

    imgs_comb = Image.fromarray(imgs)
    save_path = save_folder / f'{save_name}_{i:04}.png'
    imgs_comb.save(save_path)

def fast_plot_modal_basis(args):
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
    return psf.ravel()[np.argmax(ref_psf)] / np.max(ref_psf)

def rescale_array(arr, arr_diameter, grid, fill_value=0, method='linear'):

    original_grid = make_pupil_grid(arr.shape[0], diameter=arr_diameter)
    original_grid_field = Field(arr.ravel(), original_grid)

    if method == 'linear':
        interp = make_linear_interpolator(original_grid_field, original_grid, fill_value=fill_value)
    elif method == 'nearest':
        interp = make_nearest_interpolator(original_grid_field, original_grid)

    return interp(grid)

def square_binning(arr, bin_size):
    # Check if dimensions are divisible by bin_size
    if arr.shape[0] % bin_size != 0 or arr.shape[1] % bin_size != 0:
        raise ValueError("Array dimensions must be divisible by bin size.")
    
    # Reshape and average within each bin
    shape = (arr.shape[0] // bin_size, bin_size, arr.shape[1] // bin_size, bin_size)
    binned_array = arr.reshape(shape).mean(axis=(1, 3))
    
    return binned_array

def bin_field(field, grid, bin_size):
    binned_vals = square_binning(field.shaped, bin_size)
    binned_field = Field(binned_vals.ravel(), grid)
    return binned_field

def new_pad(array, pad_width, mode='constant', **kwargs):
    """
    Extends or trims the edges of a NumPy array based on positive or negative padding values.
    
    Parameters:
    - array (numpy.ndarray): The input array.
    - pad_width (int, tuple of int, or list of tuples): Specifies the number of values to add (positive) or remove (negative)
      for each dimension. Can be an int for even padding/trimming or a tuple of (before, after).
    - mode (str): The padding mode (passed to np.pad when positive). Default is 'constant'.
    - kwargs: Additional keyword arguments to pass to np.pad when padding.
    
    Returns:
    - numpy.ndarray: The adjusted array.
    """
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
    print(f'Saving -> {filename}')
    np.save(filename.with_suffix('.npy'), arr)

def save_fits(filename, arr):
    print(f'Saving -> {filename}')
    fits.writeto(filename.with_suffix('.fits'), arr, overwrite=True)

def radial_statistics(data, annulus_width=1, mode='mean'):
    """
    Compute the radial average or radial standard deviation of a 2D numpy array (image)
    about its center, with control over the annulus width. The computation is done using masks
    for the annuli.

    Parameters:
    -----------
    data : numpy.ndarray
        2D array for which the radial statistics are computed.
    annulus_width : int, optional
        The width of the annuli in pixels. Default is 1.
    mode : str, optional
        The mode of computation. Options are:
        - 'mean': Compute the radial mean.
        - 'std': Compute the radial standard deviation. Default is 'mean'.

    Returns:
    --------
    res : numpy.ndarray
        The computed radial mean or standard deviation values for each annulus.
    radii : numpy.ndarray
        The corresponding radius values for each annulus.
    """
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
    return Wavefront(make_linear_interpolator(wavefront.electric_field)(grid), wavelength=wavefront.wavelength)

def propagate_arbitrary_wavefront(wavefront, optic, optic_grid, output_grid=None):
    '''
    Propagate a wavefront through an optic with a different sized grid than the original wavefront, then returns the wavefront on the original grid.
    Used so that the optic itself doesn't have to be interpolated
    If the output grid is None, then the wavefront is returned on the optic grid
    If the output grid is specified, then reinterpolated and is returned on the output grid
    '''
    before_optic_wf = linear_interpret_wavefront(wavefront, optic_grid)
    after_optic_wf = optic.forward(before_optic_wf)

    if output_grid is not None:
        return linear_interpret_wavefront(after_optic_wf, output_grid)

    return after_optic_wf

def get_real_diameter(shape):
    '''
    Returns the real diameter according to the shape of the image
    Based off of the readme in the coronagraphs folder
    '''

    if shape == (1000,1000) or shape == (500,500):
        diameter = 8
    elif shape == (1200,1200):
        diameter = 9.6
    elif shape == (5000,5000):
        diameter = 10
    return diameter

def crop_image(image, target_size):
    """
    Crop the input image to the target size, centered in the image.

    Parameters:
        image (np.ndarray): Input image array. Can be 2D (grayscale) or 3D (color).
        target_size (tuple): Desired output size as (height, width).

    Returns:
        np.ndarray: Cropped image array.
    """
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