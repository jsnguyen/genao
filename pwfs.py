import pickle

from pathlib import Path
import subprocess
from multiprocessing import Pool

import numpy as np
import matplotlib.pyplot as plt

from hcipy import *

from PIL import Image

def save_array_as_image(arr, filename, size=None, size_multiplier=1, log=False, vmin=None, vmax=None):
    arr[arr < vmin] = vmin
    arr[arr > vmax] = vmax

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

    #image.save(filename)
    return image

def make_mp4(save_folder, save_name):
    subprocess.Popen(['ffmpeg', '-y', '-r', '16', '-i', f'{save_folder}/{save_name}_%04d.png', '-vcodec', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', f'./{save_name}.mp4'])

def clear_directory(dir, name):
    dir.mkdir(exist_ok=True, parents=True)
    for fn in sorted(dir.glob(f'{name}*.png')):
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
    i, atmos_phase, dm_surf, wfs_img, psf, probe_amp, save_folder, save_name = args

    size = (400,400)

    img_atmo = save_array_as_image(atmos_phase.shaped, save_folder/f'atmo_{i:04}.png', size=size, vmin=-10e-6, vmax=10e-6)
    img_dm = save_array_as_image(dm_surf.shaped, save_folder/f'dm_{i:04}.png', size=size, vmin=-1e-7, vmax=1e-7)
    img_wfs = save_array_as_image(wfs_img.shaped, save_folder/f'wfs_{i:04}.png', size=size, vmin=-probe_amp, vmax=probe_amp)
    img_psf = save_array_as_image(psf.shaped, save_folder/f'psf_{i:04}.png', log=True, size=size, vmin=1e-8, vmax=1e-4)

    imgs = np.hstack([img_atmo, img_dm, img_wfs, img_psf])
    imgs_comb = Image.fromarray(imgs)

    save_path = save_folder / f'{save_name}_{i:04}.png'
    imgs_comb.save( save_folder/f'comb_{i:04}.png' )    
    print(f'Saving to {save_path}')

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
    pupil_diameter = 7.701  # meter
    spider_width = 0.01 # meter
    spider_support_vane = 0.014 # meter
    central_obscuration_ratio = 1.2968/7.701
    spider_offset = [0, 0.34]  # meter

    spider_offset = np.array(spider_offset)

    mirror_edge1 = (pupil_diameter / (2 * np.sqrt(2)), pupil_diameter / (2 * np.sqrt(2)))
    mirror_edge2 = (-pupil_diameter / (2 * np.sqrt(2)), pupil_diameter / (2 * np.sqrt(2)))
    mirror_edge3 = (pupil_diameter / (2 * np.sqrt(2)), -pupil_diameter / (2 * np.sqrt(2)))
    mirror_edge4 = (-pupil_diameter / (2 * np.sqrt(2)), -pupil_diameter / (2 * np.sqrt(2)))

    obstructed_aperture = make_obstructed_circular_aperture(pupil_diameter, central_obscuration_ratio)

    spider1 = make_spider(spider_offset, mirror_edge1, spider_support_vane)
    spider2 = make_spider(spider_offset, mirror_edge2, spider_width)
    spider3 = make_spider(-spider_offset, mirror_edge3, spider_width)
    spider4 = make_spider(-spider_offset, mirror_edge4, spider_width)

    def func(grid):
        return obstructed_aperture(grid) * spider1(grid) * spider2(grid) * spider3(grid) * spider4(grid)
    return func

def main():

    wavelength_wfs = 750e-9
    telescope_diameter = 7.701

    dt = 1/2000 # sec
    n_sec = 1 # sec
    n_iter = int(n_sec/dt)

    leakage = 0.01
    gain = 0.01

    # probably revisit these numbers at some point?
    distance_between_pwfs_pupils = 72 # pixels
    diameter_of_pwfs_pupils = 60 # pixels
    pupil_grid_diameter = distance_between_pwfs_pupils/diameter_of_pwfs_pupils * telescope_diameter
    pupil_grid = make_pupil_grid(diameter_of_pwfs_pupils, diameter=pupil_grid_diameter)

    wfs_len = 240
    pwfs_grid = make_pupil_grid(wfs_len, diameter=2*pupil_grid_diameter)

    # here we can replace w/ gemini eventually
    #magellan_aperture = evaluate_supersampled(make_magellan_aperture(), pupil_grid, 4)
    telescope_aperture = evaluate_supersampled(make_gemini_aperture(), pupil_grid, 4)

    # add bad actuators here
    #num_actuators_across_pupil = 64
    num_actuators_across_pupil = 10
    actuator_spacing = telescope_diameter / num_actuators_across_pupil

    num_modes = 1024
    dm_modes = make_zernike_basis(num_modes, telescope_diameter, pupil_grid)
    dm_modes = ModeBasis([mode / np.ptp(mode) for mode in dm_modes], pupil_grid)

    #dm_modes = make_gaussian_influence_functions(pupil_grid, num_actuators_across_pupil, actuator_spacing)

    deformable_mirror = DeformableMirror(dm_modes)
    #num_modes = deformable_mirror.num_actuators

    spatial_resolution = wavelength_wfs / telescope_diameter
    focal_grid = make_focal_grid(q=8, num_airy=20, spatial_resolution=spatial_resolution)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    #add noise here

    pwfs = PyramidWavefrontSensorOptics(pupil_grid, pwfs_grid, separation=pupil_grid_diameter, pupil_diameter=telescope_diameter, wavelength_0=wavelength_wfs, q=3)

    gen_1 = make_shifted_aperture(make_circular_aperture(diameter_of_pwfs_pupils/distance_between_pwfs_pupils * telescope_diameter), shift=(pupil_grid_diameter/2,pupil_grid_diameter/2))
    gen_2 = make_shifted_aperture(make_circular_aperture(diameter_of_pwfs_pupils/distance_between_pwfs_pupils * telescope_diameter), shift=(-pupil_grid_diameter/2,pupil_grid_diameter/2))
    gen_3 = make_shifted_aperture(make_circular_aperture(diameter_of_pwfs_pupils/distance_between_pwfs_pupils * telescope_diameter), shift=(pupil_grid_diameter/2,-pupil_grid_diameter/2))
    gen_4 = make_shifted_aperture(make_circular_aperture(diameter_of_pwfs_pupils/distance_between_pwfs_pupils * telescope_diameter), shift=(-pupil_grid_diameter/2,-pupil_grid_diameter/2))
    pwfs_aperture = gen_1(pwfs_grid) + gen_2(pwfs_grid) + gen_3(pwfs_grid) + gen_4(pwfs_grid)

    camera = NoiselessDetector(pwfs_grid)

    wf = Wavefront(telescope_aperture, wavelength_wfs)
    wf.total_power = 1

    camera.integrate(pwfs.forward(wf), dt)

    image_ref = camera.read_out()
    image_ref /= image_ref.sum()
    slopes_ref = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, image_ref)

    probe_amp = 0.1 * wavelength_wfs

    save_folder = Path('./modal_response/')
    save_name = 'modal_response'
    clear_directory(save_folder, save_name)

    modal_basis_filename = Path(f'zernike_{num_modes:d}.pickle')

    if modal_basis_filename.exists():
        print(f'Using {modal_basis_filename}!')
        with open(modal_basis_filename, 'rb') as f:
            response_matrix = pickle.load(f)
    else:
        response_matrix = []
        for i in range(num_modes):
            print(f'Measure response to mode {i+1} / {num_modes}')
            slope = 0

            # Probe the phase response
            amps = [-probe_amp, probe_amp]
            for amp in amps:

                deformable_mirror.flatten()
                deformable_mirror.actuators[i] = amp

                dm_wf = deformable_mirror.forward(wf)
                wfs_wf = pwfs.forward(dm_wf)

                camera.integrate(wfs_wf, dt)
                wfs_image = camera.read_out()
                wfs_image /= np.sum(wfs_image)

                slopes = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, wfs_image)
                slope += slopes/amp


            psf = prop(deformable_mirror(wf)).power

            response_matrix.append(slope.ravel())


        with open(modal_basis_filename, 'wb') as f:
            pickle.dump(response_matrix, f)

    response_matrix = ModeBasis(response_matrix)

    '''
    pool = Pool()
    pool.map(plot_sim, args)
    make_mp4(save_folder, save_name)
    '''

    rcond = 1e-3
    reconstruction_matrix = inverse_tikhonov(response_matrix.transformation_matrix, rcond=rcond, svd=None)

    print('Making Mauna Kea atmosphere')
    layers = make_keck_atmospheric_layers(pupil_grid)
    #atmos = MultiLayerAtmosphere(layers, scintillation=True)
    atmos = MultiLayerAtmosphere(layers)
    
    print('Running simulation!')
    args = []

    save_folder = Path('./ao_sims/')
    save_name = 'ao_sims'
    clear_directory(save_folder, save_name)

    deformable_mirror.random(0.2 * wavelength_wfs)

    total_time = 0
    frame_no = 0
    for i in range(n_iter):

        print(f't = {total_time:.2f} sec of {n_sec} sec | {i+1} of {n_iter}')
        wf_atmos = atmos(wf)
        wf_dm = deformable_mirror.forward(wf_atmos)
        wf_pyr = pwfs.forward(wf_dm)
        
        camera.integrate(wf_pyr, dt)
        wfs_image = camera.read_out()
        #wfs_image /= np.sum(wfs_image)
        #wfs_image = large_poisson(wfs_image).astype('float')
        
        slopes = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, wfs_image)
        slopes = slopes - slopes_ref
        slopes = slopes.ravel()

        deformable_mirror.actuators = (1-leakage) * deformable_mirror.actuators - gain * reconstruction_matrix.dot(slopes)

        psf = prop(deformable_mirror(wf)).power

        atmo_phase = atmos.phase_for(wavelength_wfs) * wavelength_wfs / (2*np.pi)

        if i%10 == 0:
            args.append((frame_no, atmo_phase, deformable_mirror.surface, wfs_image, psf, probe_amp, save_folder, save_name))
            frame_no += 1


        total_time += dt
        atmos.evolve_until(total_time)

    print(f't = {total_time:.2f} sec of {n_sec} sec | {i+1} of {n_iter}')
    print('Done!')

    pool = Pool()
    pool.map(fast_plot_sim, args)

    make_mp4(save_folder, 'comb')

if __name__=='__main__':
    main()