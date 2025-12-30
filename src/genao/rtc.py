import sys
from multiprocessing import shared_memory

import numpy as np

from hcipy import *
from tqdm import tqdm

from genao.optics import *
from genao.helper_funcs import *

def closed_loop(p):
    ''' Run a closed loop AO simulation.

    This is the main function for running the simulation. It generates all the relevant optics and grids, configures the camera, pyramid wavefront sensor, and atmosphere, then runs the closed loop simulation.

    Args:
        p: Params object containing all the simulation parameters.

    Returns:
        None
    '''

    p.make_data_folders()

    # make grid, wavefront, optics, masks, and print through

    pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, aperture_generator, aperture_generator_no_spiders = make_telescope_aperture(p, pupil_grid)
    wfs_wf, sci_wfs = make_wavefronts(p, pupil_grid, telescope_aperture)
    tt = make_tt_mirror(p, pupil_grid)
    dm, active_ind, dm_tie_inactive_to_active = make_dm(p, pupil_grid, aperture_generator_no_spiders)
    wfs = make_wfs(p, pupil_grid, wfs_grid)
    camera = make_camera(p, pupil_grid, wfs_grid)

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
        reference_wfs_image = make_emccd_noise(reference_wfs_image, p.emccd_read_noise, p.emgain)

    # need reference for reference slopes or using the wfs image directly
    if p.reconstruction_method == 'full_frame':
        reference = reference_wfs_image 
    elif p.reconstruction_method == 'slopes' and p.wfs_type == 'pyramid':
        reference = estimate_pwfs_slopes(reference_wfs_image, wfs_mask)
    elif p.reconstruction_method == 'slopes' and p.wfs_type == 'shack-hartmann':
        reference = None
        raise NotImplementedError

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

    # make shared memory blocks if needed
    if p.use_shared_memory:

        shapes = [(save_size, p.pupil_grid_len*p.pupil_grid_len),
                  (save_size, 2),
                  (save_size, p.num_modes),
                  (save_size, p.wfs_grid_len, p.wfs_grid_len)]

        names = ['ao_sim_atmo_phase', 'ao_sim_tt_act', 'ao_sim_dm_act', 'ao_sim_wfs_image']

        shm_blocks = []
        for s,n in zip(shapes,names):
            nbytes = save_size * np.prod(s) * np.dtype(np.float64).itemsize
            shm = shared_memory.SharedMemory(create=True, size=nbytes, name=n)
            shm_blocks.append(shm)

        save_atmo_phase = np.ndarray((save_size, p.pupil_grid_len*p.pupil_grid_len), dtype=np.float64, buffer=shm_blocks[0].buf)
        save_tt = np.ndarray((save_size, 2), dtype=np.float64, buffer=shm_blocks[1].buf)
        save_dm = np.ndarray((save_size, dm.num_actuators), dtype=np.float64, buffer=shm_blocks[2].buf)
        save_wfs_image = np.ndarray((save_size, p.wfs_grid_len, p.wfs_grid_len), dtype=np.float64, buffer=shm_blocks[3].buf)

        save_atmo_phase.fill(0)
        save_tt.fill(0)
        save_dm.fill(0)
        save_wfs_image.fill(0)

        shm = shared_memory.SharedMemory(create=True, size=np.dtype(np.int64).itemsize, name='ao_sim_save_iter')
        shm_blocks.append(shm)
        save_iter = np.ndarray((1), dtype=np.int64, buffer=shm.buf)
        save_iter.fill(0)

        shm = shared_memory.SharedMemory(create=True, size=np.dtype(np.int64).itemsize, name='ao_sim_write_flag')
        shm_blocks.append(shm)
        write_flag = np.ndarray((1), dtype=np.int64, buffer=shm.buf)
        write_flag.fill(0)

        for shm in shm_blocks:
            print(f'Starting shared memory with name -> {shm.name}')

    # otherwise just use normal numpy arrays

    else:
        save_iter = np.ndarray((1), dtype=np.int64)
        save_atmo_phase = np.zeros((save_size, p.pupil_grid_len*p.pupil_grid_len))
        save_tt = np.zeros((save_size, 2))
        save_dm = np.zeros((save_size, p.num_modes))
        save_wfs_image = np.zeros((save_size, p.wfs_grid_len, p.wfs_grid_len))
        write_flag = np.ndarray((1), dtype=np.int64)

    try:

        #
        # MAIN CLOSED LOOP
        # this loop only has wfs images, no science images
        #

        # atmosphere -> telescope aperture -> tt -> dm -> wfs -> camera
        # woofer not implemented yet!

        iter_time = 0
        chunk_iter = 0
        for i in tqdm(range(p.n_iter)):

            atmo_wfs_wf = atmos.forward(wfs_wf)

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
                wfs_image = make_emccd_noise(wfs_image, p.emccd_read_noise, p.emgain)

            # close the loop and perform a reconstruction and apply to the DM
            if p.close_loop:
                if p.reconstruction_method == 'full_frame':
                    # just use differences between frames to get the state that we want to reconstruct
                    diff = wfs_image - reference
                    diff = diff[wfs_mask > 0]
                    state = diff

                elif p.reconstruction_method == 'slopes':
                    # calculate slopes and subtract reference slopes to get the state
                    slopes = estimate_pwfs_slopes(wfs_image, wfs_mask) - reference
                    slopes = slopes.ravel()
                    state = slopes

                if not (iter_time < p.start_delay):
                    tt.actuators = (1-p.leakage) * tt.actuators - p.gain * reconstruction_matrix.dot(state)[:2] # use the current state to update the DM
                    if p.modal_basis == 'zonal':
                        dm.actuators[active_ind] = (1-p.leakage) * dm.actuators[active_ind] - p.gain * reconstruction_matrix.dot(state)[2:] # use the current state to update the DM
                        dm_tie_inactive_to_active()
                    else:
                        dm.actuators = (1-p.leakage) * dm.actuators - p.gain * reconstruction_matrix.dot(state)[2:] # use the current state to update the DM

            # evolve atmosphere to the next time step
            iter_time += p.latency
            atmos.evolve_until(iter_time)
            atmo_phase = atmos.phase_for(1) # get the current phase for saving, phase_for(1) gives an achromatic phase screen, make phase chromatic later in analysis if needed

            # save data to shared memory or numpy arrays
            # write_flag looks weird to work with shared memory
            # write_flag is used to indicate when data is ready to be read
            write_flag[0] = 0
            save_iter[0] = i % p.chunksize # an array so that we can save the iteration number in shared memory
            save_atmo_phase[save_iter[0],:] = atmo_phase
            save_tt[save_iter[0],:] = tt.actuators
            save_dm[save_iter[0],:] = dm.actuators
            save_wfs_image[save_iter[0],:,:] = wfs_image.shaped
            write_flag[0] = 1

            # if we have reached the chunksize or the last iteration, save the data
            if ((i+1) % p.chunksize == 0) or (i == p.n_iter-1):
                np.save(p.data_save_folder / f'atmo_phase_{chunk_iter:04}.npy', save_atmo_phase)
                np.save(p.data_save_folder / f'tt_act_{chunk_iter:04}.npy', save_tt)
                np.save(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy', save_dm)
                np.save(p.data_save_folder / f'wfs_image_{chunk_iter:04}.npy', save_wfs_image)
                
                # empty arrays to be filled again...
                save_atmo_phase.fill(0)
                save_tt.fill(0)
                save_dm.fill(0)
                save_wfs_image.fill(0)
                chunk_iter += 1

            iter_time += p.dt
            atmos.evolve_until(iter_time)

    except KeyboardInterrupt:
        # handle keyboard interrupts just in case
        print('Keyboard interrupt!')
        sys.exit(0)

    finally:
        if p.use_shared_memory:
            print('Clearing shared memory...')
            for shm in shm_blocks:
                shm.close()
                shm.unlink()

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
    dm, active_ind, dm_tie_inactive_to_active = make_dm(p, pupil_grid, aperture_generator_no_spiders)
    wfs = make_wfs(p, pupil_grid, wfs_grid)
    camera = make_camera(p, pupil_grid, wfs_grid)

    # can probably update the mask here for SHWFS
    if p.wfs_type == 'pyramid':
        wfs_mask = make_pyramid_pupil_mask(p, wfs_grid)
    elif p.wfs_type == 'shack-hartmann':
        wfs_mask = make_shack_hartmann_pupil_mask(p, wfs_grid)
    else:
        wfs_mask = np.ones((p.wfs_grid_len*p.wfs_grid_len))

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

    # make shared memory blocks if needed
    if p.use_shared_memory:

        shapes = [(save_size, p.focal_grid_len, p.focal_grid_len),
                  (p.n_iter),
                  (p.n_iter)]

        names = ['ao_sim_psf', 'ao_sim_times', 'ao_sim_strehls']

        shm_blocks = []
        for s,n in zip(shapes,names):
            nbytes = save_size * np.prod(s) * np.dtype(np.float64).itemsize
            shm = shared_memory.SharedMemory(create=True, size=nbytes, name=n)
            shm_blocks.append(shm)

        arr_psf = np.ndarray((save_size, p.focal_grid_len, p.focal_grid_len), dtype=np.float64, buffer=shm_blocks[0].buf)

        arr_psf.fill(0)

        times = np.ndarray((p.n_iter), dtype=np.float64, buffer=shm_blocks[1].buf)
        strehls = np.ndarray((p.n_iter), dtype=np.float64, buffer=shm_blocks[2].buf)

        times.fill(0)
        strehls.fill(0)

        shm = shared_memory.SharedMemory(create=True, size=np.dtype(np.int64).itemsize, name='ao_sim_save_iter')
        shm_blocks.append(shm)
        save_iter = np.ndarray((1), dtype=np.int64, buffer=shm.buf)
        save_iter.fill(0)

        shm = shared_memory.SharedMemory(create=True, size=np.dtype(np.int64).itemsize, name='ao_sim_write_flag')
        shm_blocks.append(shm)
        write_flag = np.ndarray((1), dtype=np.int64, buffer=shm.buf)
        write_flag.fill(0)

        for shm in shm_blocks:
            print(f'Starting shared memory with name -> {shm.name}')

    # otherwise just use normal numpy arrays
    else:
        arr_psf = np.zeros((save_size, p.focal_grid_len, p.focal_grid_len))

        times = np.zeros(p.n_iter)
        strehls = np.zeros(p.n_iter)

        save_iter = np.ndarray((1), dtype=np.int64)
        write_flag = np.ndarray((1), dtype=np.int64)

    iter_time = 0
    chunk_iter = 0
    try:
        # need to loop over all the iterations of the closed loop sim
        # atmosphere -> telescope aperture -> print through -> dm -> science camera
        for i in tqdm(range(p.n_iter)):

            # save chunks of data at a time to avoid using too much memory and to be more efficient with I/O
            if (i % p.chunksize == 0):
                save_achrom_atmo_phase = np.load(p.data_save_folder / f'atmo_phase_{chunk_iter:04}.npy')
                save_tt_act = np.load(p.data_save_folder / f'tt_act_{chunk_iter:04}.npy')
                save_dm_act = np.load(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy')

            save_iter[0] = i % p.chunksize
            raw_achrom_atmo_phase = save_achrom_atmo_phase[save_iter,:][0]
            raw_tt_act = save_tt_act[save_iter,:][0]
            raw_dm_act = save_dm_act[save_iter,:][0]

            atmos = PhaseApodizer(Field(raw_achrom_atmo_phase/p.sci_wavelength, pupil_grid))
            tt.actuators = raw_tt_act
            dm.actuators = raw_dm_act

            final_psf = np.zeros((p.focal_grid_len,p.focal_grid_len))
            for sci_wf in sci_wfs:
                atmo_sci_wf = atmos.forward(sci_wf)

                tt_wf = tt.forward(atmo_sci_wf)
                dm_wf = dm.forward(tt_wf)
                psf = prop.forward(dm_wf).power

                final_psf += psf.shaped

            # save other stats like strehl ratio and time
            write_flag = 0
            times[i] = iter_time
            strehls[i] = calc_strehl_ratio(final_psf, reference_psf)

            # save psf
            arr_psf[save_iter[0],:,:] = final_psf
            write_flag = 1

            # if we have reached the chunksize, but not the first iteration OR the last iteration, save the data
            if ((i+1) % p.chunksize == 0) or (i == p.n_iter-1):

                save_psf = arr_psf

                if p.average_chunks:
                    # if the last chunk, and the number of iterations is not divisible by the chunksize
                    if (i == p.n_iter-1 and p.n_iter % p.chunksize != 0):
                        # +1 because indexing starts at zero (i promise this is correct)
                        save_psf = np.mean(arr_psf[:save_iter[0]+1,:,:], axis=0)
                    else:
                        save_psf = np.mean(arr_psf, axis=0)

                # save separate wavelength files if chromatic
                if wl_index is not None:
                    np.save(p.data_save_folder / f'psf_{wl_index:02}_{chunk_iter:04}.npy', save_psf)
                else:
                    np.save(p.data_save_folder / f'psf_{chunk_iter:04}.npy', save_psf)

                save_psf.fill(0)
                chunk_iter += 1

            iter_time += p.dt

        if wl_index is not None:
            np.save(p.data_save_folder / f'times_{wl_index:02}.npy', times)
            np.save(p.data_save_folder / f'strehls_{wl_index:02}.npy', strehls)
        else:
            np.save(p.data_save_folder / f'times.npy', times)
            np.save(p.data_save_folder / f'strehls.npy', strehls)

    except KeyboardInterrupt:
        print('Keyboard interrupt! Clearing shared memory...')
        sys.exit(0)

    finally:
        if p.use_shared_memory:
            print('Clearing shared memory...')
            for shm in shm_blocks:
                shm.close()
                shm.unlink()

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

    reference_psf_name = 'reference_psf'
    tt_act_name = 'tt_act'
    dm_act_name = 'dm_act'
    wfs_image_name = 'wfs_image'
    psf_name = 'psf'

    frame_save_name = p.frame_save_name
    video_save_name = p.video_save_name

    if wl_index is not None:
        reference_psf_name += f'_{wl_index:02}'
        psf_name += f'_{wl_index:02}'

        frame_save_name += f'_{wl_index:02}'
        video_save_name += f'_{wl_index:02}'

    pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, aperture_generator, aperture_generator_no_spiders = make_telescope_aperture(p, pupil_grid)
    wfs_wf, sci_wfs = make_wavefronts(p, pupil_grid, telescope_aperture)
    tt = make_tt_mirror(p, pupil_grid)
    dm, active_ind, dm_tie_inactive_to_active = make_dm(p, pupil_grid, aperture_generator_no_spiders)
    wfs = make_wfs(p, pupil_grid, wfs_grid)
    camera = make_camera(p, pupil_grid, wfs_grid)

    reference_psf = np.load(p.data_save_folder / f'{reference_psf_name}.npy')

    args = []
    times = []
    strehls = []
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

        times.append(iter_time)
        s = calc_strehl_ratio(psf, reference_psf)
        strehls.append(s)

        args.append((i,
                     dm.surface.shaped,
                     raw_wfs_image,
                     psf,
                     tt.surface.shaped,
                     np.array(times),
                     np.array(strehls),
                     p.total_time,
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

    if not p.response_matrix_filename.exists() and not force_reprobe:
        print('Probing modal response...')

        pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)
        telescope_aperture, aperture_generator, aperture_generator_no_spiders = make_telescope_aperture(p, pupil_grid)
        wfs_wf, sci_wfs = make_wavefronts(p, pupil_grid, telescope_aperture)
        tt = make_tt_mirror(p, pupil_grid)
        dm, active_ind, dm_tie_inactive_to_active = make_dm(p, pupil_grid, aperture_generator_no_spiders)
        wfs = make_wfs(p, pupil_grid, wfs_grid)
        camera = make_camera(p, pupil_grid, wfs_grid)

        # can probably update the mask here for SHWFS
        if p.wfs_type == 'pyramid':
            wfs_mask = make_pyramid_pupil_mask(p, wfs_grid)
        elif p.wfs_type == 'shack-hartmann':
            wfs_mask = make_shack_hartmann_pupil_mask(p, wfs_grid)
        else:
            wfs_mask = np.ones((p.wfs_grid_len*p.wfs_grid_len))

        # the shape here is to properly display in fits files
        response_images = np.zeros((p.num_modes+2, p.wfs_grid_len, p.wfs_grid_len))

        # this is not easily parallelizable because there are a lot of shared components
        # could try making a copy of the deformable mirror and pyramid for each process
        if p.reconstruction_method == 'full_frame':
            nonzero = int(np.count_nonzero(wfs_mask)) # divide by 4 for pupils, multiply by 2 for x and y slopes
        elif p.reconstruction_method == 'slopes':
            nonzero = int(np.count_nonzero(wfs_mask)/4*2) # divide by 4 for pupils, multiply by 2 for x and y slopes

        response_matrix = np.zeros((nonzero, p.num_modes+2))
        for i in tqdm(range(p.num_modes+2)):

            slope = np.zeros(nonzero)
            # probe the negative and positive phase response
            for amp in [-p.probe_amp, p.probe_amp]:

                if i < 2:
                    tt.flatten()
                    tt.actuators[i] = amp
                else:
                    dm.flatten()
                    if p.modal_basis == 'zonal':
                        dm.actuators[active_ind[i-2]] = amp
                        dm_tie_inactive_to_active()
                    else:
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
                    wfs_image = make_emccd_noise(wfs_image, p.emccd_read_noise, p.emgain)

                response_images[i,:,:,] = wfs_image.shaped

                if p.reconstruction_method == 'full_frame':
                    response_matrix[:,i] += wfs_image[wfs_mask > 0]/(2*amp)
                elif p.reconstruction_method == 'slopes':
                    est = estimate_pwfs_slopes(wfs_image, wfs_mask)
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