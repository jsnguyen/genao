from pathlib import Path

import numpy as np

from hcipy import *
from tqdm import tqdm

from parallelize import parallelize

from gpi2_ao_sims.optics import *
from gpi2_ao_sims.helper_funcs import *

def closed_loop(p):

    p.make_data_folders()

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    apodizer_optics, lyot_coronagraph = make_gpi2_coronagraphs(p, pupil_grid, focal_grid)
    apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic, lyot_stop_pupil_grid = make_gpi2_coronagraphs_new(p, pupil_grid, focal_grid)
    m2_print_through = make_gpi2_print_through(pupil_grid, p.wfs_wavelength) # use wfs wavelength for the closed loop since we don't do science light here

    reference_psf = prop.forward(sci_wf).power / sci_wf.total_power

    save_arr(p.data_save_folder / f'reference_psf.npy', reference_psf.shaped)
    save_fits(p.data_save_folder / f'reference_psf.fits', reference_psf.shaped)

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
    elif p.reconstruction_method == 'slopes':
        reference = estimate_pwfs_slopes(reference_wfs_image, pyramid_pupil_mask)

    save_arr(p.data_save_folder / f'reference_wfs_image.npy', reference_wfs_image)

    reconstruction_matrix = np.load(p.reconstruction_matrix_filename)

    print(f'Using {p.atmo_model} atmosphere model...')
    atmos = make_atmosphere(p)

    print('Running closed loop simulation!')

    save_size = p.chunksize
    if p.chunksize > p.n_iter:
        save_size = p.n_iter

    save_atmo_phase = np.zeros((save_size, p.pupil_grid_len*p.pupil_grid_len))
    save_tweeter = np.zeros((save_size, p.num_modes))
    save_wfs_image = np.zeros((save_size, p.wfs_pixel_len, p.wfs_pixel_len))

    # this loop only has wfs images, no science images
    iter_time = 0
    chunk_iter = 0
    for i in tqdm(range(p.n_iter)):

        atmo_wfs_wf = atmos.forward(wfs_wf)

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
        #atmo_phase = atmos.phase_for(p.sci_wavelength)# * p.wfs_wavelength / (2*np.pi)
        atmo_phase = atmos.phase_for(1) # phase for 1 gives an achromatic phase screen

        save_iter = i % p.chunksize
        save_atmo_phase[save_iter,:] = atmo_phase
        save_tweeter[save_iter,:] = tweeter.actuators
        save_wfs_image[save_iter,:,:] = wfs_image.shaped

        # if we have reached the chunksize or the last iteration, save the data
        if ((i % p.chunksize == 0) and (i !=0)) or (i == p.n_iter-1):
            np.save(p.data_save_folder / f'atmo_phase_{chunk_iter:04}.npy', save_atmo_phase)
            np.save(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy', save_tweeter)
            np.save(p.data_save_folder / f'wfs_image_{chunk_iter:04}.npy', save_wfs_image)

            # empty arrays to be filled again...
            save_atmo_phase.fill(0)
            save_tweeter.fill(0)
            save_wfs_image.fill(0)

            chunk_iter += 1

        '''
        np.save(p.data_save_folder / f'atmo_phase_{i:06}.npy', atmo_phase)
        np.save(p.data_save_folder / f'dm_act_{i:06}.npy', tweeter.actuators)
        np.save(p.data_save_folder / f'wfs_image_{i:06}.npy', wfs_image.shaped)
        '''

        iter_time += p.dt
        atmos.evolve_until(iter_time)

def generate_science_data(p):

    print('Generating science data...')

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    #pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    apodizer_optics, lyot_coronagraph = make_gpi2_coronagraphs(p, pupil_grid, focal_grid)
    apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic, lyot_stop_pupil_grid = make_gpi2_coronagraphs_new(p, pupil_grid, focal_grid)
    m2_print_through = make_gpi2_print_through(pupil_grid, p.sci_wavelength) # print through is now science wavelength here...

    reference_psf = np.load(p.data_save_folder / f'reference_psf.npy')

    save_psf = np.zeros((p.n_iter, p.focal_grid_len, p.focal_grid_len))
    save_coro_psf = np.zeros((p.n_iter, p.focal_grid_len, p.focal_grid_len))

    args = []
    times = []
    strehls = []
    iter_time = 0
    chunk_iter = 0
    for i in tqdm(range(p.n_iter)):

        if (i % p.chunksize == 0):
            save_achrom_atmo_phase = np.load(p.data_save_folder / f'atmo_phase_{chunk_iter:04}.npy')
            save_dm_act = np.load(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy')

        save_iter = i % p.chunksize
        raw_achrom_atmo_phase = save_achrom_atmo_phase[save_iter,:]
        raw_dm_act = save_dm_act[save_iter,:]

        atmos = PhaseApodizer(Field(raw_achrom_atmo_phase/p.sci_wavelength, pupil_grid))
        tweeter.actuators = raw_dm_act

        atmo_sci_wf = atmos.forward(sci_wf)

        if p.use_print_through:
            atmo_sci_wf = m2_print_through.forward(atmo_sci_wf)

        wf_after_dm = tweeter.forward(atmo_sci_wf)
        psf = prop.forward(wf_after_dm).power / sci_wf.total_power
        wf_after_apodizer = apodizer_optics.forward(wf_after_dm)
        #after_coronagraph_wf = propagate_coronagraph(sci_wf, apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic, lyot_stop_pupil_grid)
        coro_psf = prop.forward(lyot_coronagraph.forward(wf_after_apodizer)).power / sci_wf.total_power

        times.append(iter_time)
        s = calc_strehl_ratio(psf, reference_psf)
        strehls.append(s)

        save_iter = i % p.chunksize
        save_psf[save_iter,:,:] = psf.shaped
        save_coro_psf[save_iter,:,:] = coro_psf.shaped

        # if we have reached the chunksize or the last iteration, save the data
        if ((i % p.chunksize == 0) and (i !=0)) or (i == p.n_iter-1):
            np.save(p.data_save_folder / f'psf_{chunk_iter:04}.npy', save_psf)
            np.save(p.data_save_folder / f'coro_psf_{chunk_iter:04}.npy', save_coro_psf)

            save_psf.fill(0)
            save_coro_psf.fill(0)

            chunk_iter += 1

        np.save(p.data_save_folder / f'times.npy', np.array(times))
        np.save(p.data_save_folder / f'strehls.npy', np.array(strehls))

        iter_time += p.dt

def make_closed_loop_plots(p, framerate=24):

    print('Making closed loop plots...')

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    #pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    #apodizer_optics, lyot_coronagraph = make_gpi2_coronagraphs(p, pupil_grid, focal_grid)
    #apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic, lyot_stop_pupil_grid = make_gpi2_coronagraphs_new(p, pupil_grid, focal_grid)
    #m2_print_through = make_gpi2_print_through(pupil_grid, p.sci_wavelength) # print through is now science wavelength here...

    reference_psf = np.load(p.data_save_folder / f'reference_psf.npy')

    args = []
    times = []
    strehls = []
    iter_time = 0
    chunk_iter = 0
    for i in range(p.n_iter):

        if (i % p.chunksize == 0):
            save_dm_act = np.load(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy')
            save_wfs_image = np.load(p.data_save_folder / f'wfs_image_{chunk_iter:04}.npy')
            save_psf = np.load(p.data_save_folder / f'psf_{chunk_iter:04}.npy')
            save_coro_psf = np.load(p.data_save_folder / f'coro_psf_{chunk_iter:04}.npy')

            chunk_iter += 1

        save_iter = i % p.chunksize
        raw_dm_act = save_dm_act[save_iter,:]
        raw_wfs_image = save_wfs_image[save_iter,:,:]
        psf = save_psf[save_iter,:,:]
        coro_psf = save_coro_psf[save_iter,:,:]

        tweeter.actuators = raw_dm_act

        times.append(iter_time)
        s = calc_strehl_ratio(psf, reference_psf)
        strehls.append(s)

        args.append((i,
                     tweeter.surface.shaped*telescope_aperture.shaped,
                     raw_wfs_image,
                     psf,
                     coro_psf,
                     np.array(times),
                     np.array(strehls),
                     p.total_time,
                     p.frame_save_folder,
                     p.frame_save_name))

        iter_time += p.dt

    with Pool() as pool:
        res = tqdm(pool.imap(fast_plot_sim, args), total=len(args))
        tuple(res)

    print(f'Saving video to -> {p.video_save_folder}/{p.video_save_name}.mp4')
    fp.make_mp4_from_files(p.frame_save_folder/f'{p.frame_save_name}_%04d.png', p.video_save_folder/f'{p.video_save_name}.mp4', framerate)

# if any of these things change you have to redo the modal response
#self.aperture_len             = params['telescope']['aperture_len']
#probe_amp_factor = 0.01 # percentage of wfs_wavelength to use as probes for DM
#self.wfs_len                      = params['pwfs']['wfs_len']
#self.rcond = 1e-3 # condition for solving reconstruction matrix, percentage
#self.distance_between_pwfs_pupils = params['pwfs']['distance_between_pwfs_pupils']
#self.diameter_of_pwfs_pupils      = params['pwfs']['diameter_of_pwfs_pupils']
#self.num_steps_modulation         = params['pwfs']['num_steps_modulation']
#self.oversize_factor              = params['pwfs']['oversize_factor']
#self.mod_lambd                    = params['pwfs']['mod_lambd']
#self.num_modes                    = params['dm']['num_modes']

def probe_modal_response(p, force_reprobe=False, force_recalc=False):

    if not p.response_matrix_filename.exists() and not force_reprobe:
        print('Probing modal response...')

        pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
        telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
        woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
        pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
        #m2_print_through = make_gpi2_print_through(pupil_grid, p.sci_wavelength)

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

        save_fits(p.response_images_filename, response_images)
        save_arr(p.response_matrix_filename, response_matrix)

    else:
        print('Response matrix already exists, skipping probing modal response...')
        response_matrix = np.load(p.response_matrix_filename)

    if not p.reconstruction_matrix_filename.exists() and not force_recalc:
        calc_reconstruction_matrix(p, response_matrix)
    else:
        print('Reconstruction matrix already exists, skipping calculation reconstruction matrix...')
        return

def calc_reconstruction_matrix(p, response_matrix):
    print('Calculating reconstruction matrix...')
    print(f'rcond = {p.rcond}')

    response_matrix = ModeBasis(response_matrix)
    reconstruction_matrix = inverse_tikhonov(response_matrix.transformation_matrix, rcond=p.rcond, svd=None)

    save_arr(p.reconstruction_matrix_filename, reconstruction_matrix)