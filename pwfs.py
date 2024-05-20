import tomllib

import pickle

from pathlib import Path
import subprocess
from multiprocessing import Pool

from PIL import Image, ImageDraw

import numpy as np
import matplotlib.pyplot as plt

from hcipy import *

from tqdm import tqdm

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

def array_to_pil_image(arr, size=None, size_multiplier=1, log=False, vmin=None, vmax=None):

    if vmin:
        arr[arr < vmin] = vmin
    
    if vmax:
        arr[arr > vmax] = vmax

    if log:
        arr = np.log10(arr)

    arr = arr - arr.min() # shift up to zero
    arr = arr / arr.max()

    hi = 255

    arr = arr * hi

    arr = arr.astype(np.uint8)
    
    # Create and save the image
    image = Image.fromarray(arr)
    sy, sx = arr.shape

    # used for integer factor sizing
    if size_multiplier > 1:
        image = image.resize((sx*size_multiplier, sy*size_multiplier), Image.Resampling.NEAREST)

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

def make_mp4(save_folder, save_name):
    subprocess.Popen(['ffmpeg', '-y', '-r', '16', '-i', f'{save_folder}/{save_name}_%04d.png', '-vcodec', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', f'./{save_name}.mp4'])

def make_and_clear_folder(dir, clear=None):
    dir.mkdir(exist_ok=True, parents=True)
    if clear:
        for fn in sorted(dir.glob(clear)):
            fn.unlink()

def estimate_pwfs_slopes(pwfs_aperture, pupil_grid, img):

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

    reshaped_aperture = pwfs_aperture.shaped[:sub_shape[0], :sub_shape[1]]

    I_x = I_x[reshaped_aperture > 0]
    I_y = I_y[reshaped_aperture > 0]

    res = Field([I_x, I_y], pupil_grid)
    return res

def fast_plot_sim(args):
    i, atmos_phase, dm_surf, wfs_img, psf, probe_amp, max_time, times, strehls, save_folder, save_name = args

    size = (300,300)

    img_atmo = array_to_pil_image(atmos_phase.shaped, size=size, vmin=-10e-6, vmax=10e-6)
    img_dm = array_to_pil_image(dm_surf.shaped, size=size, vmin=-1e-7, vmax=1e-7)
    img_wfs = array_to_pil_image(wfs_img.shaped, size=size, vmin=-probe_amp, vmax=probe_amp)
    img_psf = array_to_pil_image(psf.shaped, log=True, size=size, vmin=1e-9, vmax=1e-3)
    img_strehl = pil_plot(times, strehls, size=size, x_vmin=0, x_vmax=max_time, y_vmin=0, y_vmax=1)

    imgs = np.hstack([img_atmo, img_dm, img_wfs, img_psf, img_strehl])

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

def make_gemini_aperture():
    primary_diameter = 7.701  # meter
    spider_width = 0.01 # meter
    spider_support_vane_width = 0.014 # meter
    central_obscuration_ratio = 1.2968/7.701

    spider_offset = [0, 0.2179]  # meter
    spider_offset = np.array(spider_offset)

    spider_angle = np.deg2rad(43.10)

    mirror_edge_1 = (primary_diameter*np.cos(spider_angle), primary_diameter*np.sin(spider_angle))
    mirror_edge_2 = (-primary_diameter*np.cos(spider_angle), primary_diameter*np.sin(spider_angle))
    mirror_edge_3 = (-primary_diameter*np.cos(spider_angle), -primary_diameter*np.sin(spider_angle))
    mirror_edge_4 = (primary_diameter*np.cos(spider_angle), -primary_diameter*np.sin(spider_angle))

    obstructed_aperture = make_obstructed_circular_aperture(primary_diameter, central_obscuration_ratio)

    spider1 = make_spider(spider_offset, mirror_edge_1, spider_width)
    spider2 = make_spider(spider_offset, mirror_edge_2, spider_support_vane_width)
    spider3 = make_spider(-spider_offset, mirror_edge_3, spider_width)
    spider4 = make_spider(-spider_offset, mirror_edge_4, spider_width)

    def func(grid):
        return obstructed_aperture(grid) * spider1(grid) * spider2(grid) * spider3(grid) * spider4(grid)
    return func


def main():

    with open('params.toml', 'rb') as f:
        params = tomllib.load(f)

    wfs_wavelength               = params['telescope']['wfs_wavelength']
    telescope_diameter           = params['telescope']['telescope_diameter']
    pupil_resolution             = params['telescope']['pupil_resolution']
    freq                         = params['loop']['freq']
    total_time                   = params['loop']['total_time']
    leakage                      = params['loop']['leakage']
    gain                         = params['loop']['gain']
    probe_amp_factor             = params['probe']['probe_amp_factor']
    rcond                        = params['reconstruction']['rcond']
    wfs_len                      = params['pwfs']['wfs_len']
    distance_between_pwfs_pupils = params['pwfs']['distance_between_pwfs_pupils']
    diameter_of_pwfs_pupils      = params['pwfs']['diameter_of_pwfs_pupils']
    num_steps_modulation         = params['pwfs']['num_steps_modulation']
    num_modes                    = params['dm']['num_modes']
    scintillation                = params['atmosphere']['scintillation']

    # derived quantities
    dt = 1/freq
    n_iter = int(total_time/dt)

    # probably revisit these numbers at some point?
    pupil_grid_diameter = distance_between_pwfs_pupils/diameter_of_pwfs_pupils * telescope_diameter
    pupil_grid = make_pupil_grid(pupil_resolution, diameter=telescope_diameter)
    pwfs_grid = make_pupil_grid(wfs_len, diameter=2*pupil_grid_diameter)

    # here we can replace w/ gemini eventually
    telescope_aperture = evaluate_supersampled(make_gemini_aperture(), pupil_grid, 8)

    dm_modes = make_zernike_basis(num_modes, telescope_diameter, pupil_grid)
    dm_modes = ModeBasis([mode / np.ptp(mode) for mode in dm_modes], pupil_grid)

    deformable_mirror = DeformableMirror(dm_modes)

    spatial_resolution = wfs_wavelength / telescope_diameter
    focal_grid = make_focal_grid(q=8, num_airy=20, spatial_resolution=spatial_resolution)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    pwfs_optics = PyramidWavefrontSensorOptics(pupil_grid, pwfs_grid, separation=pupil_grid_diameter, pupil_diameter=telescope_diameter, wavelength_0=wfs_wavelength, q=3)
    pwfs = ModulatedPyramidWavefrontSensorOptics(pwfs_optics, 3*wfs_wavelength/telescope_diameter, num_steps=num_steps_modulation)

    gen_1 = make_shifted_aperture(make_circular_aperture(diameter_of_pwfs_pupils/distance_between_pwfs_pupils * telescope_diameter), shift=(pupil_grid_diameter/2,pupil_grid_diameter/2))
    gen_2 = make_shifted_aperture(make_circular_aperture(diameter_of_pwfs_pupils/distance_between_pwfs_pupils * telescope_diameter), shift=(-pupil_grid_diameter/2,pupil_grid_diameter/2))
    gen_3 = make_shifted_aperture(make_circular_aperture(diameter_of_pwfs_pupils/distance_between_pwfs_pupils * telescope_diameter), shift=(pupil_grid_diameter/2,-pupil_grid_diameter/2))
    gen_4 = make_shifted_aperture(make_circular_aperture(diameter_of_pwfs_pupils/distance_between_pwfs_pupils * telescope_diameter), shift=(-pupil_grid_diameter/2,-pupil_grid_diameter/2))
    pwfs_aperture = gen_1(pwfs_grid) + gen_2(pwfs_grid) + gen_3(pwfs_grid) + gen_4(pwfs_grid)

    #add noise here
    camera = NoiselessDetector(pwfs_grid)

    wf = Wavefront(telescope_aperture, wfs_wavelength)
    wf.total_power = 1
    reference_psf = prop(deformable_mirror(wf)).power

    wfs_wf = pwfs.forward(wf)
    for el in wfs_wf:
        camera.integrate(el, dt/num_steps_modulation)

    reference_image = camera.read_out()
    reference_image /= reference_image.sum()
    reference_slopes = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, reference_image)

    probe_amp = probe_amp_factor * wfs_wavelength

    save_folder = Path('./modal_response/')
    save_name = 'modal_response'
    make_and_clear_folder(save_folder, f'{save_name}*.png')

    optics_list = [deformable_mirror, pwfs]
    optics = OpticalSystem(optics_list)

    modal_basis_filename = Path(f'zernike_{num_modes:d}modes_{num_steps_modulation:d}steps_{pupil_resolution:}pres.pickle')
    if modal_basis_filename.exists():
        print(f'Using {modal_basis_filename}!')
        with open(modal_basis_filename, 'rb') as f:
            response_matrix = pickle.load(f)
    else:
        print('Calculating response matrix...')
        response_matrix = []
        for i in tqdm(range(num_modes)):
            slope = 0

            # probe the negative and positive phase response
            for amp in [-probe_amp, probe_amp]:

                deformable_mirror.flatten()
                deformable_mirror.actuators[i] = amp

                final_wf = optics.forward(wf)

                for el in final_wf:
                    camera.integrate(el, dt/num_steps_modulation)

                wfs_image = camera.read_out()

                slopes = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, wfs_image)
                slope += slopes/amp

            response_matrix.append(slope.ravel())

        with open(modal_basis_filename, 'wb') as f:
            pickle.dump(response_matrix, f)

    print('Calculating reconstruction matrix...')
    response_matrix = ModeBasis(response_matrix)
    reconstruction_matrix = inverse_tikhonov(response_matrix.transformation_matrix, rcond=rcond, svd=None)

    print('Making atmosphere...')
    layers = make_keck_atmospheric_layers(pupil_grid)
    atmos = MultiLayerAtmosphere(layers, scintillation=scintillation)
    
    print('Running simulation!')

    save_folder = Path('./ao_sim_frames/')
    save_name = 'ao_sim'
    make_and_clear_folder(save_folder, f'{save_name}*.png')

    deformable_mirror.random(0.2 * wfs_wavelength)

    args = []
    iter_time = 0
    frame_num = 0

    save_data_folder = Path('./sim_data/')
    make_and_clear_folder(save_data_folder, '*.npy')

    times = []
    strehls_save = []

    optics_list.insert(0, atmos)
    optics = OpticalSystem(optics_list)
    for i in tqdm(range(n_iter)):

        final_wf = optics.forward(wf)
        
        for el in final_wf:
            camera.integrate(el, dt/num_steps_modulation)

        wfs_image = camera.read_out()
        
        slopes = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, wfs_image)
        slopes = slopes - reference_slopes
        slopes = slopes.ravel()

        deformable_mirror.actuators = (1-leakage) * deformable_mirror.actuators - gain * reconstruction_matrix.dot(slopes)

        psf = prop(deformable_mirror(wf)).power

        atmo_phase = atmos.phase_for(wfs_wavelength) * wfs_wavelength / (2*np.pi)

        times.append(iter_time)

        strehl = get_strehl_from_focal(psf, reference_psf * wf.total_power)
        strehls_save.append(strehl)

        np.save(save_data_folder / f'wfs_image_{i:04}.npy', wfs_image.shaped)
        np.save(save_data_folder / f'dm_surf_{i:04}.npy', deformable_mirror.surface.shaped)
        np.save(save_data_folder / f'psf_{i:04}.npy', psf.shaped)
        np.save(save_data_folder / f'atmo_phase_{i:04}.npy', atmo_phase.shaped)

        if i % 10 == 0:
            args.append((frame_num, atmo_phase, deformable_mirror.surface, wfs_image, psf, probe_amp, total_time, np.array(times), np.array(strehls_save), save_folder, save_name))
            frame_num += 1

        iter_time += dt
        atmos.evolve_until(iter_time)

    strehls_save = np.array(strehls_save)
    np.save(save_data_folder / 'strehls.npy', strehls_save)

    print('Plotting...')
    with Pool() as pool:
        res = tqdm(pool.imap(fast_plot_sim, args), total=len(args))
        tuple(res)

    print('Done!')

    make_mp4(save_folder, save_name)

if __name__=='__main__':
    main()