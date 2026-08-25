import sys
from multiprocessing import Pool

import numpy as np

from hcipy import *
from tqdm import tqdm

from astropy.io import fits

from genao.optics import *
from genao.helper_funcs import *

def generate_science_data(p):
    ''' Generate science images after the closed loop simulation.

    This function generates science images using the saved atmosphere phases and DM commands from the closed loop simulation. It can handle both monochromatic and chromatic simulations based on the parameters set in the Params object. If its monochromatic, it generates science images at a single wavelength. If chromatic, it generates images at multiple wavelengths specified in the Params object.

    Args:
        p: Params object containing all the simulation parameters.

    Returns:
        None

    '''

    if p.chromatic and p.sci_wls is not None:
        print('Generating chromatic science data...')
        print(f'{len(p.sci_wls)} wavelengths to simulate...')

        np.save(p.data_save_folder / 'sci_wls.npy', p.sci_wls)
        # loop over all the science wavelengths that we want to simulate
        for i,wl in enumerate(p.sci_wls):
            p.sci_wavelength = wl
            generate_science_data_monochromatic(p, wl_index=i)

    elif p.chromatic and p.sci_wls is None:
        raise ValueError('Wavelengths to simulate is None! Please set p.sci_wls to a list of wavelengths to simulate.')

    else:
        print('Generating monochromatic science data...')
        generate_science_data_monochromatic(p)

def generate_science_data_monochromatic(p, wl_index=None):
    ''' Generate science images at a single wavelength using saved atmosphere phases and DM commands.

    Only need the atmosphere phase and DM states from the closed loop simulation to generate science images.

    Shouldn't need to use this function directly, use generate_science_data instead.

    Args:
        p: Params object containing all the simulation parameters.
        wl_index: Optional index of the wavelength being simulated, used for saving files.

    Returns:
        None

    '''

    print(f'Generating science data at sci_wavelength = {p.sci_wavelength*1e6:.3f} um')

    pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, aperture_generator, aperture_generator_no_spiders = make_telescope_aperture(p, pupil_grid)
    wfs_wf, sci_wfs = make_wavefronts(p, pupil_grid, telescope_aperture)
    tt = make_tt_mirror(p, pupil_grid)
    dm = make_dm(p, pupil_grid, aperture_generator_no_spiders)
    wfs = make_wfs(p, pupil_grid, wfs_grid)
    camera = make_camera(p, pupil_grid, wfs_grid)

    if p.use_pupil_mask:
        if p.pupil_mask_name == 'orkid_ami':
            pupil_mask = make_orkid_ami_aperture()
        else:
            raise ValueError(f'Pupil mask {p.pupil_mask_name} not recognized!')

    if p.use_ncpa:
        ncpa = generate_ncpa_phase_apodizer(p, pupil_grid)

    if p.use_segment_piston_error:
        segment_piston_error = generate_segment_piston_error(p, pupil_grid)

    if p.companion:
        start_ha = -get_ha_for_elevation(p.latitude, p.dec, p.starting_altitude)
        print(f'Companion Starting HA: {start_ha}')

    # just use the unperturbed science wavefront to get the reference PSF
    reference_psf = prop.forward(sci_wfs[0]).power

    if wl_index is not None:
        save_arr(p.data_save_folder / f'reference_psf_{wl_index:02}.npy', reference_psf.shaped)
        save_fits(p.data_save_folder / f'reference_psf_{wl_index:02}.fits', reference_psf.shaped)
    else:
        save_arr(p.data_save_folder / f'reference_psf.npy', reference_psf.shaped)
        save_fits(p.data_save_folder / f'reference_psf.fits', reference_psf.shaped)

    save_size = p.chunksize
    if p.chunksize > p.n_iter:
        save_size = p.n_iter

    arr_psf = np.zeros((save_size, p.focal_grid_len, p.focal_grid_len))
    final_psf = np.zeros((p.focal_grid_len,p.focal_grid_len))
    strehls = np.empty((p.n_iter))
    times = np.empty((p.n_iter))

    iter_time = 0
    chunk_iter = 0
    try:
        # need to loop over all the iterations of the closed loop sim
        # atmosphere -> telescope aperture -> tt -> dm -> science camera
        for i in tqdm(range(p.n_iter)):

            # save chunks of data at a time to avoid using too much memory and to be more efficient with I/O
            save_iter = i % p.chunksize

            if save_iter == 0:
                save_achrom_atmo_phase = np.load(p.data_save_folder / f'atmo_phase_{chunk_iter:04}.npy')
                save_tt_act = np.load(p.data_save_folder / f'tt_act_{chunk_iter:04}.npy')
                save_dm_act = np.load(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy')

            raw_achrom_atmo_phase = save_achrom_atmo_phase[save_iter,:]
            raw_tt_act = save_tt_act[save_iter,:]
            raw_dm_act = save_dm_act[save_iter,:]

            atmos = PhaseApodizer(Field(raw_achrom_atmo_phase/p.sci_wavelength, pupil_grid))
            tt.actuators = raw_tt_act
            dm.actuators = raw_dm_act

            if p.companion:
                current_hours = iter_time/60/60
                parang = get_parallactic_angle(start_ha + current_hours, p.latitude, p.dec)
                companion_wf = make_companion_wavefront(p, pupil_grid, telescope_aperture, parang + p.companion_pa, sci_wfs[0].total_power)

            optics = []
            names = []
            optics.append(atmos) # dont need scintillation hack here because we use phase apodizer
            names.append('atmos')

            if p.use_segment_piston_error:
                optics.append(segment_piston_error)
                names.append('segment_piston_error')

            optics.append(tt)
            names.append('tt')
            optics.append(dm)
            names.append('dm')

            if p.use_ncpa:
                optics.append(ncpa)
                names.append('ncpa')

            if p.use_pupil_mask:
                optics.append(Apodizer(pupil_mask))
                names.append('pupil_mask')

            optics.append(prop)
            names.append('prop')

            aoo = AOOptics(p, optics, names=names)

            final_psf.fill(0)
            for sci_wf in sci_wfs:

                psf = aoo.forward(sci_wf).power
                final_psf += psf.shaped

                if p.companion:
                    companion_psf = aoo.forward(companion_wf).power
                    final_psf += companion_psf.shaped

            times[i] = iter_time
            strehls[i] = calc_strehl_ratio(psf, reference_psf)

            # save psf
            arr_psf[save_iter,:,:] = final_psf

            # if we have reached the chunksize, but not the first iteration OR the last iteration, save the data
            if ((i+1) % p.chunksize == 0) or (i == p.n_iter-1):

                # save the good bits of the last chunk
                # otherwise, save the whole chunk
                if i == p.n_iter-1:
                    n_valid = save_iter + 1
                    save_psf = arr_psf[:n_valid]
                else:
                    save_psf = arr_psf

                # save separate wavelength files if chromatic
                if wl_index is not None:
                    np.save(p.data_save_folder / f'psf_{wl_index:02}_{chunk_iter:04}.npy', save_psf)
                else:
                    np.save(p.data_save_folder / f'psf_{chunk_iter:04}.npy', save_psf)

                arr_psf.fill(0)

                chunk_iter += 1

            iter_time += p.dt

    except KeyboardInterrupt:
        print('Keyboard interrupt!')
        sys.exit(0)

    np.save(p.data_save_folder / 'times.npy', times)
    np.save(p.data_save_folder / 'strehls.npy', strehls)

def make_closed_loop_plots(p, **kwargs):
    ''' Make plots and videos of the closed loop simulation for chromatic or monochromatic simulations.

    Args:
        p: Params object containing all the simulation parameters.
        **kwargs: Additional keyword arguments to pass to the plotting function.

    Returns:
        None

    '''

    if p.chromatic and p.sci_wls is not None:
        print('Making closed loop plots for all wavelengths...')
        print(f'{len(p.sci_wls)} wavelengths to plot...')

        for i,wl in enumerate(p.sci_wls):
            p.sci_wavelength = wl
            make_closed_loop_plots_monochromatic(p, wl_index=i, **kwargs)

    elif p.chromatic and p.sci_wls is None:
        raise ValueError('Wavelengths to simulate is None! Please set p.sci_wls to a list of wavelengths to simulate.')

    else:
        print('Making closed loop plots...')
        make_closed_loop_plots_monochromatic(p, **kwargs)

def make_closed_loop_plots_monochromatic(p, wl_index=None, framerate=24):
    ''' Loads the saved data from the closed loop and science image generation to make plots and videos.

    Shouldn't need to use this function directly, use make_closed_loop_plots instead.

    Args:
        p: Params object containing all the simulation parameters.
        wl_index: Optional index of the wavelength being simulated, used for saving files.
        framerate: Framerate for the output video.

    Returns:
        None
    '''

    tt_act_name = 'tt_act'
    dm_act_name = 'dm_act'
    wfs_image_name = 'wfs_image'
    psf_name = 'psf'

    frame_save_name = p.frame_save_name
    video_save_name = p.video_save_name

    if wl_index is not None:
        psf_name += f'_{wl_index:02}'

        frame_save_name += f'_{wl_index:02}'
        video_save_name += f'_{wl_index:02}'

    pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, aperture_generator, aperture_generator_no_spiders = make_telescope_aperture(p, pupil_grid)
    wfs_wf, sci_wfs = make_wavefronts(p, pupil_grid, telescope_aperture)
    tt = make_tt_mirror(p, pupil_grid)
    dm = make_dm(p, pupil_grid, aperture_generator_no_spiders)
    wfs = make_wfs(p, pupil_grid, wfs_grid)
    camera = make_camera(p, pupil_grid, wfs_grid)

    times = np.load(p.data_save_folder / 'times.npy')
    strehls = np.load(p.data_save_folder / 'strehls.npy')

    args = []
    plot_times = []
    plot_strehls = []
    iter_time = 0
    chunk_iter = 0
    for i in range(p.n_iter):

        if (i % p.chunksize == 0):
            save_tt_act = np.load(p.data_save_folder / f'{tt_act_name}_{chunk_iter:04}.npy')
            save_dm_act = np.load(p.data_save_folder / f'{dm_act_name}_{chunk_iter:04}.npy')
            save_wfs_image = np.load(p.data_save_folder / f'{wfs_image_name}_{chunk_iter:04}.npy')
            save_psf = np.load(p.data_save_folder / f'{psf_name}_{chunk_iter:04}.npy')

            chunk_iter += 1

        save_iter = i % p.chunksize
        raw_tt_act = save_tt_act[save_iter,:]
        raw_dm_act = save_dm_act[save_iter,:]
        raw_wfs_image = save_wfs_image[save_iter,:,:]
        psf = save_psf[save_iter,:,:]

        tt.actuators = raw_tt_act
        dm.actuators = raw_dm_act

        plot_times = times[:i+1]
        plot_strehls = strehls[:i+1]

        args.append((i,
                     dm.surface.shaped,
                     raw_wfs_image,
                     psf,
                     tt.surface.shaped,
                     plot_times,
                     plot_strehls,
                     p.total_time+p.burn_in_time,
                     p.frame_save_folder,
                     frame_save_name))

        iter_time += p.dt


    # multiprocessing to make plots faster
    with Pool() as pool:
        res = tqdm(pool.imap(fast_plot_sim, args), total=len(args))
        tuple(res)

    print(f'Saving video to -> {p.video_save_folder}/{video_save_name}.mp4')
    fp.make_mp4_from_files(p.frame_save_folder/f'{frame_save_name}_%04d.png', p.video_save_folder/f'{video_save_name}.mp4', framerate)

def probe_modal_response(p, force_reprobe=False, force_recalc=False):
    ''' Probes the modal response of the pyramid wavefront sensor to build the response matrix and calculate the reconstruction matrix, saves to files with a long name that encodes the information of the simulation parameters.

    Generating the modal response can take a long time, so be wary of this.

    If in doubt, generate a new modal response for your simulation parameters. Sometimes the reconstruction matrix can be the source of the problems since parameters can change and affect the reconstruction.

    Args:
        p: Params object containing all the simulation parameters.
        force_reprobe: If True, will reprobe the modal response even if the response matrix file already exists.
        force_recalc: If True, will recalculate the reconstruction matrix

    Returns:
        None

    '''

    if (not p.response_matrix_filename.exists()) or force_reprobe:
        print('Probing modal response...')

        pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)
        telescope_aperture, aperture_generator, aperture_generator_no_spiders = make_telescope_aperture(p, pupil_grid)
        wfs_wf, sci_wfs = make_wavefronts(p, pupil_grid, telescope_aperture)

        wfs_wf.total_power = p.wfs_zero_mag_photon_rate # 0th mag star

        tt = make_tt_mirror(p, pupil_grid)
        dm = make_dm(p, pupil_grid, aperture_generator_no_spiders)
        wfs = make_wfs(p, pupil_grid, wfs_grid)
        camera = make_camera(p, pupil_grid, wfs_grid)

        num_modes = len(dm.influence_functions)

        # can probably update the mask here for SHWFS
        if p.wfs_type == 'pyramid':
            wfs_mask = make_pyramid_pupil_mask(p, wfs_grid)
        elif p.wfs_type == 'shack-hartmann':
            wfs_mask = make_shack_hartmann_pupil_mask(p, wfs_grid)
        else:
            wfs_mask = np.ones((p.wfs_grid_len*p.wfs_grid_len))

        # the shape here is to properly display in fits files
        response_images = np.zeros((num_modes+2, p.wfs_grid_len, p.wfs_grid_len))

        # this is not easily parallelizable because there are a lot of shared components
        # could try making a copy of the deformable mirror and pyramid for each process
        if p.reconstruction_method == 'full_frame':
            nonzero = int(np.count_nonzero(wfs_mask))
        elif p.reconstruction_method == 'slopes':
            nonzero = int(np.count_nonzero(wfs_mask)/4*2) # divide by 4 for pupils, multiply by 2 for x and y slopes

        response_matrix = np.zeros((nonzero, num_modes+2))
        for i in tqdm(range(num_modes+2)):

            slope = np.zeros(nonzero)
            # probe the negative and positive phase response
            for amp in [-p.probe_amp, p.probe_amp]:

                if i < 2:
                    tt.flatten()
                    dm.flatten()
                    tt.actuators[i] = amp
                else:
                    tt.flatten()
                    dm.flatten()
                    dm.actuators[i-2] = amp

                tt_wf = tt.forward(wfs_wf)
                dm_wf = dm.forward(tt_wf)
                post_wfs_wf = wfs(dm_wf)

                # make sure to integrate over the modulation steps
                if p.wfs_type == 'pyramid':
                    for el in post_wfs_wf:
                        camera.integrate(el, p.dt/p.num_steps_modulation)
                else:
                    camera.integrate(post_wfs_wf, p.dt)

                wfs_image = camera.read_out()
                if p.camera_binning > 1:
                    wfs_image = bin_field(wfs_image, wfs_grid, p.camera_binning)
                if p.add_noise:
                    wfs_image = make_emccd_noise(wfs_image, p.emccd_read_noise, p.emgain) # this applies the emgain too

                response_images[i,:,:,] = wfs_image.shaped

                if p.reconstruction_method == 'full_frame':
                    response_matrix[:,i] += wfs_image[wfs_mask > 0]/(2*amp) / np.sum(wfs_image[wfs_mask > 0])
                elif p.reconstruction_method == 'slopes':
                    est = estimate_pwfs_slopes(wfs_image, wfs_mask)
                    slope += est.ravel()/(2*amp)
                    response_matrix[:,i] += slope

        save_fits(p.response_images_filename, response_images)
        save_arr(p.response_matrix_filename, response_matrix)

    else:
        print('Response matrix already exists, skipping probing modal response...')
        response_matrix = np.load(p.response_matrix_filename)

    if (not p.reconstruction_matrix_filename.exists()) or force_recalc:
        calc_reconstruction_matrix(p, response_matrix)
    else:
        print('Reconstruction matrix already exists, skipping calculation reconstruction matrix...')
        return

def calc_reconstruction_matrix(p, response_matrix):
    ''' Calculate the reconstruction matrix from the response matrix using Tikhonov regularization.

    Saves the reconstruction matrix to a file with a long name that encodes the information of the simulation parameters.

    Args:
        p: Params object containing all the simulation parameters.
        response_matrix: The response matrix to use for calculating the reconstruction matrix.

    Returns:
        None

    '''
    print('Calculating reconstruction matrix...')
    print(f'rcond = {p.rcond}')

    response_matrix = ModeBasis(response_matrix)
    reconstruction_matrix = inverse_tikhonov(response_matrix.transformation_matrix, rcond=p.rcond, svd=None)

    save_arr(p.reconstruction_matrix_filename, reconstruction_matrix)

def full_simulation_closed_loop(p):
    ''' Run a closed loop AO simulation.

    This is the main function for running the simulation. It generates all the relevant optics and grids, configures the camera, pyramid wavefront sensor, and atmosphere, then runs the closed loop simulation.

    Args:
        p: Params object containing all the simulation parameters.

    Returns:
        None
    '''

    p.make_data_folders()

    print(f'Total time   -> {p.total_time:8.2f} sec')
    print(f'Burn-in time -> {p.burn_in_time:8.2f} sec')

    # make grid, wavefront, optics, masks, and print through

    pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, aperture_generator, aperture_generator_no_spiders = make_telescope_aperture(p, pupil_grid)
    wfs_wf, sci_wfs = make_wavefronts(p, pupil_grid, telescope_aperture)
    tt = make_tt_mirror(p, pupil_grid)
    dm = make_dm(p, pupil_grid, aperture_generator_no_spiders)
    wfs = make_wfs(p, pupil_grid, wfs_grid)
    camera = make_camera(p, pupil_grid, wfs_grid)

    if p.use_pupil_mask:
        if p.pupil_mask_name == 'orkid_ami':
            pupil_mask = make_orkid_ami_aperture()
        else:
            raise ValueError(f'Pupil mask {p.pupil_mask_name} not recognized!')

    fits.writeto(p.data_save_folder / 'telescope_aperture.fits', telescope_aperture.shaped)

    if p.use_ncpa:
        ncpa = generate_ncpa_phase_apodizer(p, pupil_grid)

    if p.use_segment_piston_error:
        segment_piston_error = generate_segment_piston_error(p, pupil_grid)

    # can probably update the mask here for SHWFS
    if p.wfs_type == 'pyramid':
        wfs_mask = make_pyramid_pupil_mask(p, wfs_grid)
    elif p.wfs_type == 'shack-hartmann':
        wfs_mask = make_shack_hartmann_pupil_mask(p, wfs_grid)
    else:
        wfs_mask = np.ones((p.wfs_grid_len*p.wfs_grid_len))

    tt_wf = tt.forward(wfs_wf)
    dm_wf = dm.forward(tt_wf)
    post_wfs_wf = wfs(dm_wf)

    if p.wfs_type == 'pyramid':
        for el in post_wfs_wf:
            camera.integrate(el, p.dt/p.num_steps_modulation)
    else:
        camera.integrate(post_wfs_wf, p.dt)

    # need reference image to calculate slopes
    reference_wfs_image = camera.read_out()
    if p.camera_binning > 1:
        reference_wfs_image = bin_field(reference_wfs_image, wfs_grid, p.camera_binning)
    if p.add_noise:
        reference_wfs_image = make_emccd_noise(reference_wfs_image, p.emccd_read_noise, p.emgain) # this applies the emgain too

    # need to normalize the reference image for full frame reconstruction
    if p.reconstruction_method == 'full_frame':
        reference_wfs_image /= np.sum(reference_wfs_image[wfs_mask > 0])

    # need reference for reference slopes or using the wfs image directly
    if p.reconstruction_method == 'full_frame':
        reference = reference_wfs_image
    elif p.reconstruction_method == 'slopes' and p.wfs_type == 'pyramid':
        reference = estimate_pwfs_slopes(reference_wfs_image, wfs_mask)
    elif p.reconstruction_method == 'slopes' and p.wfs_type == 'shack-hartmann':
        reference = None
        raise NotImplementedError

    if p.save_telemetry:
        save_arr(p.data_save_folder / f'reference_wfs_image.npy', reference_wfs_image)

    # assumes that the reconstruction matrix has already been calculated
    # generate it using probe_modal_response if needed
    reconstruction_matrix = np.load(p.reconstruction_matrix_filename)

    # makes atmosphere model based on parameters
    print(f'Using {p.atmo_model} atmosphere model...')
    atmos = make_atmosphere(p)

    print('Running closed loop simulation!')

    # save in chunks to avoid using too much memory
    save_size = p.chunksize
    if p.chunksize > p.n_iter:
        save_size = p.n_iter

    save_atmo_phase = np.zeros((save_size, p.pupil_grid_len*p.pupil_grid_len))
    save_tt = np.zeros((save_size, 2))
    save_dm = np.zeros((save_size, dm.num_actuators))
    save_wfs_image = np.zeros((save_size, p.wfs_grid_len, p.wfs_grid_len))

    try:

        #
        # MAIN CLOSED LOOP
        # this loop only has wfs images, no science images
        #

        # atmosphere -> telescope aperture -> tt -> dm -> wfs -> camera

        iter_time = 0
        chunk_iter = 0

        # assume zenith otherwise
        if p.use_telescope_pointing_model:
            current_altitude = p.starting_altitude
            current_azimuth = get_azimuth(p.latitude, p.dec, p.starting_altitude)
            starting_hour_angle = -get_ha_for_elevation(p.latitude, p.dec, p.starting_altitude) # negative to get the rising portion of transit
            current_hour_angle = starting_hour_angle
            current_airmass = get_airmass(90-current_altitude)
        else:
            current_altitude = 90
            current_azimuth = 0
            starting_hour_angle = 0
            current_hour_angle = 0 # transit is at 0 hour angle
            current_airmass = 1

        if p.do_science_arm:
            frame_accumulator = np.zeros((p.focal_grid_len,p.focal_grid_len)) # individual frame in science image
            coadd_accumulator = np.zeros((p.focal_grid_len,p.focal_grid_len)) # final science image

            science_n_iter = p.n_iter - p.n_iter_burn_in

            steps_per_integration = p.itime/p.dt
            steps_per_science_frame = steps_per_integration * p.coadds
            num_science_frames = int(science_n_iter // steps_per_science_frame)

            frame_number = 0
            final_psf = np.zeros((p.focal_grid_len,p.focal_grid_len))
            current_coadds = 0


            print(f'Integration time                   -> {p.itime:8.4f} sec')
            print(f'Coadds                             -> {p.coadds:8d}')
            print(f'Steps per science frame            -> {steps_per_science_frame:8.2f}')
            print(f'Number of science frames           -> {num_science_frames:8d}')

            total_sci_bytes = coadd_accumulator.nbytes * num_science_frames
            if total_sci_bytes > 1e9:
                size_prefix = 'GB'
                scale_factor = 1e9
            elif total_sci_bytes > 1e6:
                size_prefix = 'MB'
                scale_factor = 1e6
            elif total_sci_bytes > 1e3:
                size_prefix = 'KB'
                scale_factor = 1e3
            else:
                size_prefix = 'B'
                scale_factor = 1
            print(f'Estimated science filesize         -> {coadd_accumulator.nbytes * num_science_frames / scale_factor:8.2f} {size_prefix}')

            if p.science_chunking:
                science_cube = np.zeros((p.science_chunksize, p.focal_grid_len, p.focal_grid_len)) # cube to save science images in chunks
                cube_number = 0
                num_science_cubes = int(np.ceil(num_science_frames / p.science_chunksize))
                print(f'Number of science cubes            -> {num_science_cubes:8d}')

        if p.companion:
            print('Making companion...')
            print(f'Companion starting elevation       -> {current_altitude:.2f} deg')
            end_hour_angle = current_hour_angle+((p.total_time+p.burn_in_time)/60/60)
            ending_altitude = get_altitude(end_hour_angle, p.latitude, p.dec)
            print(f'Companion ending elevation         -> {ending_altitude:.2f} deg')
            print(f'Companion starting hour angle      -> {starting_hour_angle:.2f} hours')
            print(f'Companion ending hour angle        -> {end_hour_angle:.2f} hours')
            total_rotation = (get_parallactic_angle(end_hour_angle, p.latitude, p.dec) % 360) - (get_parallactic_angle(starting_hour_angle, p.latitude, p.dec) % 360)
            print(f'Companion total rotation           -> {total_rotation:.2f} deg')

        if p.use_tt_error:
            tt_error = np.zeros(2)
            tt_error_alpha = np.exp(-p.dt / p.tt_error_tau) # dampening factor
            tt_error_sigma = p.tt_error_level * np.sqrt(1 - np.square(tt_error_alpha))
        else:
            tt_error = np.zeros(2)
            tt_error_alpha = 0.0
            tt_error_sigma = 0.0

        for i in tqdm(range(p.n_iter)):

            if p.scintillation:
                atmo_wfs_wf = atmos.forward(wfs_wf)
            else:
                combined_phase = atmos.phase_for(wfs_wf.wavelength)
                atmo_wfs_wf = Wavefront(wfs_wf.electric_field * np.exp(1j * combined_phase), wfs_wf.wavelength)

            if p.use_segment_piston_error:
                atmo_wfs_wf = segment_piston_error.forward(atmo_wfs_wf)

            tt_wf = tt.forward(atmo_wfs_wf)
            dm_wf = dm.forward(tt_wf)
            post_wfs_wf = wfs(dm_wf)

            # make sure to integrate over the modulation steps
            if p.wfs_type == 'pyramid':
                for el in post_wfs_wf:
                    camera.integrate(el, p.dt/p.num_steps_modulation)
            else:
                camera.integrate(post_wfs_wf, p.dt)

            # add camera effects after readout here
            # not best implementation could be improved
            wfs_image = camera.read_out()
            if p.camera_binning > 1:
                wfs_image = bin_field(wfs_image, wfs_grid, p.camera_binning)
            if p.add_noise:
                wfs_image = make_emccd_noise(wfs_image, p.emccd_read_noise, p.emgain) # this applies the emgain too

            # close the loop and perform a reconstruction and apply to the DM
            if p.close_loop:
                if p.reconstruction_method == 'full_frame':
                    # just use differences between frames to get the state that we want to reconstruct
                    state = (wfs_image[wfs_mask > 0] / np.sum(wfs_image[wfs_mask > 0])) - reference[wfs_mask > 0]

                elif p.reconstruction_method == 'slopes':
                    # calculate slopes and subtract reference slopes to get the state
                    # TBD need different func for shack hartmann
                    slopes = estimate_pwfs_slopes(wfs_image, wfs_mask) - reference
                    slopes = slopes.ravel()
                    state = slopes

                if not (iter_time < p.start_delay):
                    # this would give a larger speedup for larger interaction matrices
                    res = reconstruction_matrix.dot(state)

                    tt_res = res[:2]
                    dm_res = res[2:]

                    tt.actuators = (1-p.leakage) * tt.actuators - p.gain * tt_res # use the current state to update the DM

                    if p.use_tt_error:
                        tt_error = (tt_error_alpha * tt_error + tt_error_sigma * p.rng.normal(size=2))
                        tt.actuators = tt.actuators + tt_error

                    dm.actuators = (1-p.leakage) * dm.actuators - p.gain * dm_res # use the current state to update the DM


            # evolve atmosphere to the next time step
            # not sure if i like how we handle latency, but it works
            # pretty slow to update the atmosphere for every integration step
            if p.use_latency:
                iter_time += p.latency
                atmos.evolve_until(iter_time)

            if p.do_science_arm and (p.n_iter_burn_in-1 < i):
                if p.companion:
                    parang = get_parallactic_angle(current_hour_angle, p.latitude, p.dec)
                    companion_wf = make_companion_wavefront(p, pupil_grid, telescope_aperture, parang + p.companion_pa, sci_wfs[0].total_power)

                optics = []
                names = []
                if p.scintillation:
                    optics.append(atmos)
                else:
                    optics.append(PhaseApodizer(atmos.phase_for(p.sci_wavelength)))
                names.append('atmos')

                if p.use_segment_piston_error:
                    optics.append(segment_piston_error)
                    names.append('segment_piston_error')

                optics.append(tt)
                names.append('tt')
                optics.append(dm)
                names.append('dm')

                if p.use_ncpa:
                    optics.append(ncpa)
                    names.append('ncpa')

                if p.use_pupil_mask:
                    optics.append(Apodizer(pupil_mask))
                    names.append('pupil_mask')

                optics.append(prop)
                names.append('prop')

                aoo = AOOptics(p, optics, names=names)

                final_psf.fill(0)
                for j,sci_wf in enumerate(sci_wfs):

                    # save the perfect unperturbed PSF at the burn in time for comparison
                    if i == p.n_iter_burn_in:
                        if p.use_pupil_mask:
                            perfect_wf = Apodizer(pupil_mask).forward(sci_wf)
                        else:
                            perfect_wf = sci_wf
                        perfect_psf = prop.forward(perfect_wf).power
                        hdu = fits.PrimaryHDU(perfect_psf.shaped)
                        hdu.writeto(p.data_save_folder / f'perfect_psf_sci_wl_{j}.fits', overwrite=True)

                    psf = aoo.forward(sci_wf).power
                    final_psf += psf.shaped

                    if p.companion:
                        companion_psf = aoo.forward(companion_wf).power
                        final_psf += companion_psf.shaped

                photons_per_integration = final_psf * p.dt # raw photoelectrons in a single frame
                frame_accumulator += photons_per_integration

                integration_step = ((i+1) - p.n_iter_burn_in) % steps_per_integration # start integrating after burn in
                if integration_step == 0:

                    # add noise sources
                    accumulated_dark_current = p.sci_dark_current * p.itime # dark current
                    accumulated_sky_background = p.sky_background_rate * p.itime # sky background
                    frame_accumulator = p.rng.poisson(frame_accumulator + accumulated_dark_current + accumulated_sky_background).astype(np.float64) # photon noise

                    # each coadd gets the read noise penalty
                    read_noise = p.rng.normal(0, p.sci_read_noise, (p.focal_grid_len,p.focal_grid_len)) # static read noise
                    frame_accumulator += read_noise
                    coadd_accumulator += frame_accumulator

                    current_coadds += 1
                    frame_accumulator.fill(0)

                if current_coadds == p.coadds:
                    frame_number += 1

                    if p.science_chunking:

                        science_cube_chunk_iter = (frame_number-1) % p.science_chunksize
                        science_cube[science_cube_chunk_iter,:,:] = coadd_accumulator/p.coadds
                        current_coadds = 0
                        coadd_accumulator.fill(0)

                        if science_cube_chunk_iter == p.science_chunksize-1:
                            fits.writeto(p.data_save_folder / f'cube_{cube_number:04}.fits', science_cube, overwrite=True)
                            science_cube.fill(0)
                            cube_number += 1

                    else:
                        hdr = fits.Header()

                        if p.use_telescope_pointing_model:
                            hdr['ALTITUDE'] = current_altitude
                            hdr['AZIMUTH'] = current_azimuth
                            hdr['AIRMASS'] = current_airmass
                        if p.companion:
                            hdr['PARANG'] = parang
                            hdr['LATITUDE'] = p.latitude
                            hdr['DEC'] = p.dec
                            hdr['HA'] = current_hour_angle
                        hdr['ITIME'] = p.itime
                        hdr['COADDS'] = p.coadds
                        hdr['DT'] = p.dt
                        hdr['ITER'] = i
                        hdr['N_ITER'] = p.n_iter
                        hdr['ITERTIME'] = iter_time

                        hdu = fits.PrimaryHDU(coadd_accumulator/p.coadds, header=hdr)
                        hdu.writeto(p.data_save_folder / f'frame_{frame_number:04d}.fits', overwrite=True)

                        current_coadds = 0
                        coadd_accumulator.fill(0)


            if i == p.n_iter - 1 and p.science_chunking:
                filled_frames = frame_number % p.science_chunksize
                # if we have leftovers
                if filled_frames != 0:
                    fits.writeto(p.data_save_folder / f'cube_{cube_number:04}.fits', science_cube[:filled_frames], overwrite=True)

            if p.save_telemetry:
                save_iter = i % p.chunksize
                save_atmo_phase[save_iter,:] = atmos.phase_for(1) # get the current phase for saving, phase_for(1) gives an achromatic phase screen, make phase chromatic later in analysis if needed
                save_tt[save_iter,:] = tt.actuators
                save_dm[save_iter,:] = dm.actuators
                save_wfs_image[save_iter,:,:] = wfs_image.shaped

            # if we have reached the chunksize or the last iteration, save the data
            if ((i+1) % p.chunksize == 0) or (i == p.n_iter-1):
                if p.save_telemetry:
                    np.save(p.data_save_folder / f'atmo_phase_{chunk_iter:04}.npy', save_atmo_phase)
                    np.save(p.data_save_folder / f'tt_act_{chunk_iter:04}.npy', save_tt)
                    np.save(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy', save_dm)
                    np.save(p.data_save_folder / f'wfs_image_{chunk_iter:04}.npy', save_wfs_image)
                    fits.writeto(p.data_save_folder / f'wfs_image_{chunk_iter:04}.fits', save_wfs_image, overwrite=True)

                chunk_iter += 1

            iter_time += p.dt
            atmos.evolve_until(iter_time)

            # this should be good enough
            # update the pointing of the telescope every realtime second
            # this affects the wind velocity and the phase screen of the atmosphere
            if p.use_telescope_pointing_model:
                if i % p.freq == 0:

                    current_hour_angle = starting_hour_angle + iter_time / 60 / 60
                    current_altitude = get_altitude(current_hour_angle, p.latitude, p.dec)
                    current_azimuth = get_azimuth(p.latitude, p.dec, current_altitude)
                    current_airmass = get_airmass(90-current_altitude)

                    for layer in atmos.layers:
                        layer.update_pointing(current_airmass, current_altitude, current_azimuth)

    except KeyboardInterrupt:
        # handle keyboard interrupts just in case
        print('Keyboard interrupt!')
        sys.exit(0)
