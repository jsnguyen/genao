from pathlib import Path

import numpy as np

from hcipy import *
from tqdm import tqdm

from parallelize import parallelize

from gpi2_ao_sims.optics import *
from gpi2_ao_sims.helper_funcs import *

def closed_loop(p, data_save_folder):

    data_save_folder = p.data_path_prefix / data_save_folder

    data_save_folder.mkdir(exist_ok=True, parents=True)
    clear_folder(data_save_folder, '*.npy')

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid, save_modes_fits=True)
    pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    apodizer_optics, lyot_coronagraph = make_gpi2_coronagraphs(p, pupil_grid, focal_grid)
    m2_print_through = make_gpi2_print_through(pupil_grid)

    reference_psf = prop.forward(sci_wf).power / sci_wf.total_power
    np.save(data_save_folder / f'reference_psf.npy', reference_psf)
    fits.writeto(data_save_folder / f'reference_psf.fits', reference_psf.shaped, overwrite=True)

    dm_wf = tweeter.forward(wfs_wf)
    pyramid_wf = pyramid.forward(dm_wf)

    for el in pyramid_wf:
        camera.integrate(el, p.dt/p.num_steps_modulation)

    reference_wfs_image = camera.read_out()
    if p.camera_binning > 1:
        reference_wfs_image = bin_field(reference_wfs_image, pwfs_grid, p.camera_binning)
    if p.add_noise:
        reference_wfs_image = make_emccd_noise(reference_wfs_image, p.emccd_read_noise, p.emgain)

    if p.reconstruction_method == 'full_frame':
        reference = reference_wfs_image 
        np.save(data_save_folder / f'reference_wfs_image.npy', reference_wfs_image)
    elif p.reconstruction_method == 'slopes':
        reference = estimate_pwfs_slopes(reference_wfs_image, pyramid_pupil_mask)
        np.save(data_save_folder / f'reference_wfs_image.npy', reference_wfs_image)

    reconstruction_matrix = np.load(p.reconstruction_matrix_filename)

    print('Making atmosphere...')

    #layers = make_standard_atmospheric_layers(pupil_grid)
    #layers = make_keck_atmospheric_layers(pupil_grid)

    heights = [0,4000,10000]
    r0 = 0.15
    wind_speed = [5, 10, 20]
    wind_direction = [0, np.pi/4, np.pi]
    integrated_cn_squared = np.array([0.7,0.25,0.05]) * Cn_squared_from_fried_parameter(r0, wavelength=550e-9) 
    L0 = 30

    wind_vector = [force * np.array([np.cos(angle), np.sin(angle)]) for force, angle in zip(wind_speed, wind_direction)]

    layers = []
    for h, wv, cn in zip(heights, wind_vector, integrated_cn_squared):
        layers.append(InfiniteAtmosphericLayer(pupil_grid, cn, L0, wv, h))

    atmos = MultiLayerAtmosphere(layers, scintillation=p.scintillation)

    print('Running simulation!')

    iter_time = 0
    for i in tqdm(range(p.n_iter)):

        atmo_wfs_wf = atmos.forward(wfs_wf)
        #atmo_sci_wf = atmos.forward(sci_wf)

        if p.use_print_through:
            atmo_wfs_wf = m2_print_through.forward(atmo_wfs_wf)

        dm_wf = tweeter.forward(atmo_wfs_wf)
        pyramid_wf = pyramid.forward(dm_wf)

        for el in pyramid_wf:
            camera.integrate(el, p.dt/p.num_steps_modulation)

        wfs_image = camera.read_out()
        if p.camera_binning > 1:
            wfs_image = bin_field(wfs_image, pwfs_grid, p.camera_binning)
        if p.add_noise:
            wfs_image = make_emccd_noise(wfs_image, p.emccd_read_noise, p.emgain)

        if p.reconstruction_method == 'full_frame':
            diff = wfs_image - reference
            diff = diff[pyramid_pupil_mask > 0]
            state = diff

        elif p.reconstruction_method == 'slopes':
            slopes = estimate_pwfs_slopes(wfs_image, pyramid_pupil_mask) - reference
            slopes = slopes.ravel()
            state = slopes

        if not (iter_time < p.start_delay):
            tweeter.actuators = (1-p.leakage) * tweeter.actuators - p.gain * reconstruction_matrix.dot(state)

        iter_time += p.latency
        atmos.evolve_until(iter_time)
        atmo_phase = atmos.phase_for(p.sci_wavelength)# * p.wfs_wavelength / (2*np.pi)

        #wf_after_dm = tweeter.forward(atmo_sci_wf)
        #psf = prop.forward(wf_after_dm).power / sci_wf.total_power
        #wf_after_apodizer = apodizer_optics.forward(wf_after_dm)
        #coro_psf = prop.forward(lyot_coronagraph.forward(wf_after_apodizer)).power / sci_wf.total_power

        np.save(data_save_folder / f'atmo_phase_{i:04}.npy', atmo_phase)
        np.save(data_save_folder / f'dm_act_{i:04}.npy', tweeter.actuators)
        np.save(data_save_folder / f'wfs_image_{i:04}.npy', wfs_image.shaped)
        #np.save(data_save_folder / f'psf_{i:04}.npy', psf.shaped)
        #np.save(data_save_folder / f'coro_psf_{i:04}.npy', coro_psf.shaped)

        iter_time += p.dt
        atmos.evolve_until(iter_time)

    print('Done!')

def make_closed_loop_plots(p, data_save_folder, frame_save_folder, frame_save_name, framerate=24):

    data_save_folder = p.data_path_prefix / data_save_folder

    frame_save_folder = p.frame_path_prefix / frame_save_folder
    video_save_folder = p.video_path

    frame_save_folder.mkdir(exist_ok=True, parents=True)
    video_save_folder.mkdir(exist_ok=True, parents=True)
    clear_folder(frame_save_folder, f'{frame_save_name}*.png')
    clear_folder(video_save_folder, f'{frame_save_name}.mp4')

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    apodizer_optics, lyot_coronagraph = make_gpi2_coronagraphs(p, pupil_grid, focal_grid)
    m2_print_through = make_gpi2_print_through(pupil_grid)

    reference_psf = prop.forward(sci_wf).power / sci_wf.total_power

    args = []
    times = []
    strehls = []
    iter_time = 0
    for i in tqdm(range(p.n_iter)):

        raw_atmo_phase = np.load(data_save_folder / f'atmo_phase_{i:04}.npy')
        raw_dm_act = np.load(data_save_folder / f'dm_act_{i:04}.npy')
        #raw_dm_surf *= telescope_aperture.shaped
        raw_wfs_image = np.load(data_save_folder / f'wfs_image_{i:04}.npy')
        #raw_psf = np.load(data_save_folder / f'psf_{i:04}.npy')
        #raw_coro_psf = np.load(data_save_folder / f'coro_psf_{i:04}.npy')

        atmos = PhaseApodizer(Field(raw_atmo_phase, pupil_grid))
        tweeter.actuators = raw_dm_act

        atmo_sci_wf = atmos.forward(sci_wf)

        if p.use_print_through:
            atmo_sci_wf = m2_print_through.forward(atmo_sci_wf)

        wf_after_dm = tweeter.forward(atmo_sci_wf)
        psf = prop.forward(wf_after_dm).power / sci_wf.total_power
        wf_after_apodizer = apodizer_optics.forward(wf_after_dm)
        coro_psf = prop.forward(lyot_coronagraph.forward(wf_after_apodizer)).power / sci_wf.total_power

        times.append(iter_time)
        s = calc_strehl_ratio(psf, reference_psf)
        strehls.append(s)

        args.append((i,
                     tweeter.surface.shaped*telescope_aperture.shaped,
                     raw_wfs_image,
                     psf.shaped,
                     coro_psf.shaped,
                     np.array(times),
                     np.array(strehls),
                     p.total_time,
                     frame_save_folder,
                     frame_save_name))

        iter_time += p.dt

    print('Plotting...')
    with Pool() as pool:
        res = tqdm(pool.imap(fast_plot_sim, args), total=len(args))
        tuple(res)

    fp.make_mp4_from_files(frame_save_folder/f'{frame_save_name}_%04d.png', video_save_folder/f'{frame_save_name}.mp4', framerate)

# if any of these things change you have to redo the modal response
#self.pupil_resolution             = params['telescope']['pupil_resolution']
#probe_amp_factor = 0.01 # percentage of wfs_wavelength to use as probes for DM
#self.wfs_len                      = params['pwfs']['wfs_len']
#self.rcond = 1e-3 # condition for solving reconstruction matrix, percentage
#self.distance_between_pwfs_pupils = params['pwfs']['distance_between_pwfs_pupils']
#self.diameter_of_pwfs_pupils      = params['pwfs']['diameter_of_pwfs_pupils']
#self.num_steps_modulation         = params['pwfs']['num_steps_modulation']
#self.oversize_factor              = params['pwfs']['oversize_factor']
#self.mod_lambd                    = params['pwfs']['mod_lambd']
#self.num_modes                    = params['dm']['num_modes']

def probe_modal_response(p, save_images=False):

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    m2_print_through = make_gpi2_print_through(pupil_grid)

    # the shape here is to properly display in fits files
    response_images = np.zeros((p.num_modes, p.wfs_pixel_len, p.wfs_pixel_len))

    # this is not easily parallelizable because there are a lot of shared components
    # could try making a copy of the deformable mirror and pyramid for each process
    if p.reconstruction_method == 'full_frame':
        nonzero = int(np.count_nonzero(pyramid_pupil_mask)) # divide by 4 for pupils, multiply by 2 for x and y slopes
    elif p.reconstruction_method == 'slopes':
        nonzero = int(np.count_nonzero(pyramid_pupil_mask)/4*2) # divide by 4 for pupils, multiply by 2 for x and y slopes

    response_matrix = np.zeros((nonzero, p.num_modes))
    for i in tqdm(range(p.num_modes)):

        slope = np.zeros(nonzero)
        # probe the negative and positive phase response
        for amp in [-p.probe_amp, p.probe_amp]:

            tweeter.flatten()
            tweeter.actuators[i] = amp

            dm_wf = tweeter.forward(wfs_wf)
            pyramid_wf = pyramid.forward(dm_wf)

            for el in pyramid_wf:
                camera.integrate(el, p.dt/p.num_steps_modulation)

            wfs_image = camera.read_out()
            if p.camera_binning > 1:
                wfs_image = bin_field(wfs_image, pwfs_grid, p.camera_binning)
            if p.add_noise:
                wfs_image = make_emccd_noise(wfs_image, p.emccd_read_noise, p.emgain)

            response_images[i,:,:,] = wfs_image.shaped

            if p.reconstruction_method == 'full_frame':
                response_matrix[:,i] += wfs_image[pyramid_pupil_mask > 0]/(2*amp)
            elif p.reconstruction_method == 'slopes':
                est = estimate_pwfs_slopes(wfs_image, pyramid_pupil_mask)
                slope += est.ravel()/(2*amp)
                response_matrix[:,i] += slope

    if save_images:
        fits.writeto(p.data_path_prefix / Path(f'wfs_image_{p.modal_basis}_{p.reconstruction_method}_{p.num_modes:d}.fits'), response_images, overwrite=True)

    np.save(p.response_matrix_filename, response_matrix)
    calc_reconstruction_matrix(p, response_matrix)

def calc_reconstruction_matrix(p, response_matrix):
    print('Calculating reconstruction matrix...')

    response_matrix = ModeBasis(response_matrix)
    reconstruction_matrix = inverse_tikhonov(response_matrix.transformation_matrix, rcond=p.rcond, svd=None)
    np.save(p.reconstruction_matrix_filename, reconstruction_matrix)

    print('Done!')
