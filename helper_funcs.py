from multiprocessing import Pool
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import fast_plot as fp
from hcipy import *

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
    img_dm   = fp.imshow(dm_surf, vmin=-1e-4, vmax=1e-4, size=size)
    img_wfs  = fp.imshow(wfs_img/np.mean(wfs_img), vmin=0, vmax=3, size=size)
    img_psf  = fp.imshow(psf, log_scale=True, vmin=1e-9, vmax=1e-4, size=size)
    img_coro_psf  = fp.imshow(coro_psf, log_scale=True, vmin=1e-9, vmax=1e-4, size=size)
 
    img_strehl = fp.plot(times, strehls, size=(600,600), x_min=0, x_max=max_time, y_min=0, y_max=1)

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

    im = imshow_field(dm_surf, ax=axs[1], vmin=-1e-6, vmax=1e-6)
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
    return psf.ravel()[np.argmax(ref_psf.ravel())] / np.max(ref_psf)

def rescale_array(arr, arr_diameter, grid, fill_value=0):
    original_grid = make_pupil_grid(arr.shape[0], diameter = arr_diameter)
    original_grid_field = Field(arr.ravel(), original_grid)
    interp = make_linear_interpolator(original_grid_field, original_grid, fill_value=fill_value)
    return interp(grid)