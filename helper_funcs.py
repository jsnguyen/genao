import subprocess

from PIL import Image, ImageDraw

import numpy as np
import matplotlib.pyplot as plt

from hcipy import *

def map_value_to_color(value, colormap='viridis'):

    norm = plt.Normalize(vmin=0, vmax=255)
    cmap = plt.get_cmap(colormap)
    color = cmap(norm(value), bytes=True)

    return color

def rescale(arr, lo, hi, vmin=None, vmax=None):

    if vmin is not None:
        arr[arr < vmin] = vmin
    
    if vmax is not None:
        arr[arr > vmax] = vmax

    # puts on scale of 0 to 1
    if vmin is None:
        arr = arr - arr.min()
    else:
        arr = arr - vmin

    if vmax is None:
        arr = arr / arr.max()
    else:
        arr = arr / vmax

    # rescales here
    arr = arr * (hi-lo)
    arr = arr + lo

    return arr

def array_to_pil_image(arr, size=None, integer_scaling=1, log=False, vmin=None, vmax=None):

    if log:
        arr = np.log10(arr)

    arr = rescale(arr, 0, 255)
    arr = arr.astype(np.uint8)
    
    # Create and save the image
    image = Image.fromarray(arr)
    sy, sx = arr.shape

    # used for integer factor sizing
    if integer_scaling > 1:
        image = image.resize((sx*integer_scaling, sy*integer_scaling), Image.Resampling.NEAREST)

    # used for sizing to any scale
    if size:
        image = image.resize(size, Image.Resampling.LANCZOS)

    return image

def pil_plot(plot_xs, plot_ys, x_vmin=None, x_vmax=None, y_vmin=None, y_vmax=None, size=(300,300)):
    sy, sx = size

    padding = 10
    hi_x = sx - padding
    hi_y = sy - padding

    rs_xs = rescale(plot_xs, padding, hi_x, vmin=x_vmin, vmax=x_vmax)
    rs_ys = rescale(plot_ys, padding, hi_y, vmin=y_vmin, vmax=y_vmax)

    img = Image.new('L', size)
    draw = ImageDraw.Draw(img)

    xs = [padding, sx-padding]
    lower_ys = [padding, padding]
    upper_ys = [sy-padding, sy-padding]
    draw.line(list(zip(xs,lower_ys)), fill=120, width=2) # bottom horizontal line
    draw.line(list(zip(xs,upper_ys)), fill=120, width=2) # top horizontal line

    draw.line(list(zip(rs_xs, rs_ys)), fill=255, width=2) # data

    img = img.transpose(Image.FLIP_TOP_BOTTOM)

    return img

def make_mp4(frame_folder, save_folder, name):
    subprocess.Popen(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-r', '16', '-i', f'{frame_folder}/{name}_%04d.png', '-vcodec', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', f'./{save_folder}/{name}.mp4'])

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

    size = (300,300)

    #img_atmo = array_to_pil_image(atmos_phase, size=size, vmin=-10e-6, vmax=10e-6)
    img_dm   = array_to_pil_image(dm_surf, size=size, vmin=-1e-4, vmax=1e-4)
    img_wfs  = array_to_pil_image(wfs_img/np.mean(wfs_img), size=size, vmin=0, vmax=3)
    img_psf  = array_to_pil_image(psf, log=True, size=size, vmin=1e-9, vmax=1e-4)
    img_coro_psf  = array_to_pil_image(coro_psf, log=True, size=size, vmin=1e-9, vmax=1e-4)
 
    img_strehl = pil_plot(times, strehls, size=(600,600), x_vmin=0, x_vmax=max_time, y_vmin=0, y_vmax=1)

    a = np.hstack([img_dm, img_wfs])
    b = np.hstack([img_psf, img_coro_psf])
    c = np.vstack([a, b])
    imgs = np.hstack([c, img_strehl])

    #imgs = map_value_to_color(imgs)

    imgs_comb = Image.fromarray(imgs)
    save_path = save_folder / f'{save_name}_{i:04}.png'
    #print(f'Saving to {save_path}')
    imgs_comb.save(save_path)

def fast_plot_modal_basis(args):
    i, dm_surf, wfs_img, save_folder, save_name = args

    size = (300,300)

    img_dm = array_to_pil_image(dm_surf.shaped, size=size, vmin=-1e-5, vmax=1e-5)
    img_wfs = array_to_pil_image(wfs_img.shaped, size=size, vmin=-1, vmax=1)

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