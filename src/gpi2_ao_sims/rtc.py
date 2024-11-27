import sys
from multiprocessing import shared_memory

import numpy as np

from hcipy import *
from tqdm import tqdm

from gpi2_ao_sims.optics import *
from gpi2_ao_sims.helper_funcs import *

def closed_loop(p):

    p.make_data_folders()

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    #apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic = make_gpi2_coronagraphs_new(p, pupil_grid, focal_grid)
    m2_print_through = make_gpi2_print_through(pupil_grid, p.wfs_wavelength) # use wfs wavelength for the closed loop since we don't do science light here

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

    if p.use_shared_memory:

        shapes = [(save_size, p.pupil_grid_len*p.pupil_grid_len),
                  (save_size, p.num_modes),
                  (save_size, p.wfs_pixel_len, p.wfs_pixel_len)]

        names = ['ao_sim_atmo_phase', 'ao_sim_dm_act', 'ao_sim_wfs_image']

        shm_blocks = []
        for s,n in zip(shapes,names):
            nbytes = save_size * np.prod(s) * np.dtype(np.float64).itemsize
            shm = shared_memory.SharedMemory(create=True, size=nbytes, name=n)
            shm_blocks.append(shm)

        save_atmo_phase = np.ndarray((save_size, p.pupil_grid_len*p.pupil_grid_len), dtype=np.float64, buffer=shm_blocks[0].buf)
        save_tweeter = np.ndarray((save_size, p.num_modes), dtype=np.float64, buffer=shm_blocks[1].buf)
        save_wfs_image = np.ndarray((save_size, p.wfs_pixel_len, p.wfs_pixel_len), dtype=np.float64, buffer=shm_blocks[2].buf)

        save_atmo_phase.fill(0)
        save_tweeter.fill(0)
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

    else:
        save_iter = np.ndarray((1), dtype=np.int64)
        save_atmo_phase = np.zeros((save_size, p.pupil_grid_len*p.pupil_grid_len))
        save_tweeter = np.zeros((save_size, p.num_modes))
        save_wfs_image = np.zeros((save_size, p.wfs_pixel_len, p.wfs_pixel_len))
        write_flag = np.ndarray((1), dtype=np.int64)

    try:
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
            atmo_phase = atmos.phase_for(1) # phase for 1 gives an achromatic phase screen

            write_flag[0] = 0
            save_iter[0] = i % p.chunksize # an array so that we can save the iteration number in shared memory
            save_atmo_phase[save_iter[0],:] = atmo_phase
            save_tweeter[save_iter[0],:] = tweeter.actuators
            save_wfs_image[save_iter[0],:,:] = wfs_image.shaped
            write_flag[0] = 1

            # if we have reached the chunksize or the last iteration, save the data
            if ((i+1) % p.chunksize == 0) or (i == p.n_iter-1):
                np.save(p.data_save_folder / f'atmo_phase_{chunk_iter:04}.npy', save_atmo_phase)
                np.save(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy', save_tweeter)
                np.save(p.data_save_folder / f'wfs_image_{chunk_iter:04}.npy', save_wfs_image)
                
                # empty arrays to be filled again...
                save_atmo_phase.fill(0)
                save_tweeter.fill(0)
                save_wfs_image.fill(0)
                chunk_iter += 1

            iter_time += p.dt
            atmos.evolve_until(iter_time)

    except KeyboardInterrupt:
        print('Keyboard interrupt!')
        sys.exit(0)

    finally:
        if p.use_shared_memory:
            print('Clearing shared memory...')
            for shm in shm_blocks:
                shm.close()
                shm.unlink()

def generate_science_data(p):

    if p.chromatic and p.sci_wls is not None:
        print('Generating chromatic science data...')
        print(f'{len(p.sci_wls)} wavelengths to simulate...')

        np.save(p.data_save_folder / 'sci_wls.npy', p.sci_wls)
        for i,wl in enumerate(p.sci_wls):
            p.sci_wavelength = wl
            generate_science_data_monochromatic(p, wl_index=i)

    elif p.sci_wls is None:
        raise ValueError('Wavelengths to simulate is None! Please set p.sci_wls to a list of wavelengths to simulate.')

    else:
        print('Generating monochromatic science data...')
        generate_science_data_monochromatic(p)

def generate_science_data_monochromatic(p, wl_index=None):

    print(f'Generating science data at sci_wavelength = {p.sci_wavelength*1e6:.3f} um')

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    #pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic = make_gpi2_coronagraphs_new(p, pupil_grid, focal_grid)
    m2_print_through = make_gpi2_print_through(pupil_grid, p.sci_wavelength) # print through is now science wavelength here...

    reference_psf = prop.forward(sci_wf).power

    if wl_index is not None:
        save_arr(p.data_save_folder / f'reference_psf_{wl_index:02}.npy', reference_psf.shaped)
        save_fits(p.data_save_folder / f'reference_psf_{wl_index:02}.fits', reference_psf.shaped)
    else:
        save_arr(p.data_save_folder / f'reference_psf.npy', reference_psf.shaped)
        save_fits(p.data_save_folder / f'reference_psf.fits', reference_psf.shaped)

    save_size = p.chunksize
    if p.chunksize > p.n_iter:
        save_size = p.n_iter

    if p.use_shared_memory:

        shapes = [(save_size, p.focal_grid_len, p.focal_grid_len),
                  (save_size, p.focal_grid_len, p.focal_grid_len),
                  (p.n_iter),
                  (p.n_iter),
                  (p.n_iter)]

        names = ['ao_sim_psf', 'ao_sim_coro_psf', 'ao_sim_times', 'ao_sim_strehls', 'ao_sim_coro_total_power']

        shm_blocks = []
        for s,n in zip(shapes,names):
            nbytes = save_size * np.prod(s) * np.dtype(np.float64).itemsize
            shm = shared_memory.SharedMemory(create=True, size=nbytes, name=n)
            shm_blocks.append(shm)

        arr_psf = np.ndarray((save_size, p.focal_grid_len, p.focal_grid_len), dtype=np.float64, buffer=shm_blocks[0].buf)
        arr_coro_psf = np.ndarray((save_size, p.focal_grid_len, p.focal_grid_len), dtype=np.float64, buffer=shm_blocks[1].buf)

        arr_psf.fill(0)
        arr_coro_psf.fill(0)

        times = np.ndarray((p.n_iter), dtype=np.float64, buffer=shm_blocks[2].buf)
        strehls = np.ndarray((p.n_iter), dtype=np.float64, buffer=shm_blocks[3].buf)
        coro_total_power = np.ndarray((p.n_iter), dtype=np.float64, buffer=shm_blocks[4].buf)

        times.fill(0)
        strehls.fill(0)
        coro_total_power.fill(0)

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

    else:
        arr_psf = np.zeros((save_size, p.focal_grid_len, p.focal_grid_len))
        arr_coro_psf = np.zeros((save_size, p.focal_grid_len, p.focal_grid_len))

        times = np.zeros(p.n_iter)
        strehls = np.zeros(p.n_iter)
        coro_total_power = np.zeros(p.n_iter)

        save_iter = np.ndarray((1), dtype=np.int64)
        write_flag = np.ndarray((1), dtype=np.int64)

    iter_time = 0
    chunk_iter = 0
    try:
        for i in tqdm(range(p.n_iter)):

            if (i % p.chunksize == 0):
                save_achrom_atmo_phase = np.load(p.data_save_folder / f'atmo_phase_{chunk_iter:04}.npy')
                save_dm_act = np.load(p.data_save_folder / f'dm_act_{chunk_iter:04}.npy')

            save_iter[0] = i % p.chunksize
            raw_achrom_atmo_phase = save_achrom_atmo_phase[save_iter,:][0]
            raw_dm_act = save_dm_act[save_iter,:][0]

            atmos = PhaseApodizer(Field(raw_achrom_atmo_phase/p.sci_wavelength, pupil_grid))
            tweeter.actuators = raw_dm_act

            atmo_sci_wf = atmos.forward(sci_wf)

            if p.use_print_through:
                atmo_sci_wf = m2_print_through.forward(atmo_sci_wf)

            wf_after_dm = tweeter.forward(atmo_sci_wf)
            psf = prop.forward(wf_after_dm).power

            # propagate wavefront by interpolating the wavefront, not the apodizer
            after_apodizer_wf = propagate_arbitrary_wavefront(wf_after_dm, apodizer_optic, apodizer_pupil_grid, output_grid = pupil_grid)
            after_lyot_coronagraph_wf = lyot_coronagraph_optic.forward(after_apodizer_wf)
            coro_psf = prop.forward(after_lyot_coronagraph_wf).power
            coro_total_power[i] = after_lyot_coronagraph_wf.total_power

            write_flag = 0
            times[i] = iter_time
            strehls[i] = calc_strehl_ratio(psf, reference_psf)

            arr_psf[save_iter[0],:,:] = psf.shaped
            arr_coro_psf[save_iter[0],:,:] = coro_psf.shaped
            write_flag = 1

            # if we have reached the chunksize, but not the first iteration OR the last iteration, save the data
            if ((i+1) % p.chunksize == 0) or (i == p.n_iter-1):

                save_psf = arr_psf
                save_coro_psf = arr_coro_psf

                if p.average_chunks:
                    # if the last chunk, and the number of iterations is not divisible by the chunksize
                    if (i == p.n_iter-1 and p.n_iter % p.chunksize != 0):
                        # +1 because indexing starts at zero (i promise this is correct)
                        save_psf = np.mean(arr_psf[:save_iter[0]+1,:,:], axis=0)
                        save_coro_psf = np.mean(arr_coro_psf[:save_iter[0]+1,:,:], axis=0)
                    else:
                        save_psf = np.mean(arr_psf, axis=0)
                        save_coro_psf = np.mean(arr_coro_psf, axis=0)

                if wl_index is not None:
                    np.save(p.data_save_folder / f'psf_{wl_index:02}_{chunk_iter:04}.npy', save_psf)
                    np.save(p.data_save_folder / f'coro_psf_{wl_index:02}_{chunk_iter:04}.npy', save_coro_psf)
                else:
                    np.save(p.data_save_folder / f'psf_{chunk_iter:04}.npy', save_psf)
                    np.save(p.data_save_folder / f'coro_psf_{chunk_iter:04}.npy', save_coro_psf)

                save_psf.fill(0)
                save_coro_psf.fill(0)
                chunk_iter += 1

            iter_time += p.dt

        if wl_index is not None:
            np.save(p.data_save_folder / f'times_{wl_index:02}.npy', times)
            np.save(p.data_save_folder / f'strehls_{wl_index:02}.npy', strehls)
            np.save(p.data_save_folder / f'coro_total_power_{wl_index:02}.npy', coro_total_power)
        else:
            np.save(p.data_save_folder / f'times.npy', times)
            np.save(p.data_save_folder / f'strehls.npy', strehls)
            np.save(p.data_save_folder / f'coro_total_power.npy', coro_total_power)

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
    if p.chromatic and p.sci_wls is not None:
        print('Making closed loop plots for all wavelengths...')
        print(f'{len(p.sci_wls)} wavelengths to plot...')

        for i,wl in enumerate(p.sci_wls):
            p.sci_wavelength = wl
            make_closed_loop_plots_monochromatic(p, wl_index=i, **kwargs)

    elif p.sci_wls is None:
        raise ValueError('Wavelengths to simulate is None! Please set p.sci_wls to a list of wavelengths to simulate.')

    else:
        print('Making closed loop plots...')
        make_closed_loop_plots_monochromatic(p, **kwargs)

def make_closed_loop_plots_monochromatic(p, wl_index=None, framerate=24):

    reference_psf_name = 'reference_psf'
    dm_act_name = 'dm_act'
    wfs_image_name = 'wfs_image'
    psf_name = 'psf'
    coro_psf_name = 'coro_psf'

    frame_save_name = p.frame_save_name
    video_save_name = p.video_save_name

    if wl_index is not None:
        reference_psf_name += f'_{wl_index:02}'
        psf_name += f'_{wl_index:02}'
        coro_psf_name += f'_{wl_index:02}'

        frame_save_name += f'_{wl_index:02}'
        video_save_name += f'_{wl_index:02}'

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    #pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    #apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic = make_gpi2_coronagraphs_new(p, pupil_grid, focal_grid)
    #m2_print_through = make_gpi2_print_through(pupil_grid, p.sci_wavelength) # print through is now science wavelength here...

    reference_psf = np.load(p.data_save_folder / f'{reference_psf_name}.npy')

    args = []
    times = []
    strehls = []
    iter_time = 0
    chunk_iter = 0
    for i in range(p.n_iter):

        if (i % p.chunksize == 0):
            save_dm_act = np.load(p.data_save_folder / f'{dm_act_name}_{chunk_iter:04}.npy')
            save_wfs_image = np.load(p.data_save_folder / f'{wfs_image_name}_{chunk_iter:04}.npy')
            save_psf = np.load(p.data_save_folder / f'{psf_name}_{chunk_iter:04}.npy')
            save_coro_psf = np.load(p.data_save_folder / f'{coro_psf_name}_{chunk_iter:04}.npy')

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
                     frame_save_name))

        iter_time += p.dt

    with Pool() as pool:
        res = tqdm(pool.imap(fast_plot_sim, args), total=len(args))
        tuple(res)

    print(f'Saving video to -> {p.video_save_folder}/{video_save_name}.mp4')
    fp.make_mp4_from_files(p.frame_save_folder/f'{frame_save_name}_%04d.png', p.video_save_folder/f'{video_save_name}.mp4', framerate)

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