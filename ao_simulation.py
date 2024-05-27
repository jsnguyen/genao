from pathlib import Path
from multiprocessing import Pool

import numpy as np

from hcipy import *
from tqdm import tqdm

from gpi_ao_optics import make_gpi_optics
from helper_funcs import *
from probe_modal_response import probe_modal_response

from params import Params

def make_plots(p, data_save_folder='ao_sim_data', frame_save_folder='ao_sim_frames', frame_save_name='ao_sim_frame'):

    telescope_aperture, pupil_grid, wfs_wf, sci_wf, deformable_mirror, pyramid, pwfs_aperture, camera = make_gpi_optics(p)

    frame_save_folder = Path(frame_save_folder)
    make_and_clear_folder(frame_save_folder, f'{frame_save_name}*.png')

    data_save_folder = Path(data_save_folder)
    raw_reference_psf = np.load(data_save_folder / f'reference_psf.npy')

    args = []
    times = []
    strehls = []
    iter_time = 0
    frame_num = 0
    for i in range(p.n_iter):

        raw_atmo_phase = np.load(data_save_folder / f'atmo_phase_{i:04}.npy')
        raw_dm_surf  = np.load(data_save_folder / f'dm_surf_{i:04}.npy')
        raw_dm_surf *= telescope_aperture.shaped
        raw_wfs_image = np.load(data_save_folder / f'wfs_image_{i:04}.npy')
        raw_psf = np.load(data_save_folder / f'psf_{i:04}.npy')

        times.append(iter_time)
        s = calc_strehl_ratio(raw_psf, raw_reference_psf)
        strehls.append(s)

        if i % 10 == 0:
            args.append((frame_num,
                         raw_atmo_phase,
                         raw_dm_surf,
                         raw_wfs_image,
                         raw_psf,
                         np.array(times),
                         np.array(strehls),
                         p.total_time,
                         frame_save_folder,
                         frame_save_name))

            frame_num += 1

        iter_time += p.dt

    print('Plotting...')
    with Pool() as pool:
        res = tqdm(pool.imap(fast_plot_sim, args), total=len(args))
        tuple(res)

    make_mp4(frame_save_folder, frame_save_name)

def ao_simulation(p, data_save_folder='ao_sim_data'):

    data_save_folder = Path(data_save_folder)
    make_and_clear_folder(data_save_folder, '*.npy')

    telescope_aperture, pupil_grid, wfs_wf, sci_wf, deformable_mirror, pyramid, pwfs_aperture, camera = make_gpi_optics(p)

    spatial_resolution = p.wfs_wavelength / p.telescope_diameter
    focal_grid = make_focal_grid(q=8, num_airy=20, spatial_resolution=spatial_resolution)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    reference_psf = prop(sci_wf).power / sci_wf.total_power
    np.save(data_save_folder / f'reference_psf.npy', reference_psf.shaped)

    dm_wf = deformable_mirror.forward(wfs_wf)
    pyramid_wf = pyramid.forward(dm_wf)
    for el in pyramid_wf:
        camera.integrate(el, p.dt/p.num_steps_modulation)

    reference_wfs_image = camera.read_out()
    reference_slopes = estimate_pwfs_slopes(reference_wfs_image, pwfs_aperture)
    np.save(data_save_folder / f'reference_wfs_image.npy', reference_wfs_image.shaped)

    reconstruction_matrix_filename = Path(f'reconstruction_zernike_{p.num_modes:d}modes_{p.num_steps_modulation:d}steps_{p.pupil_resolution:}pres.npy')
    reconstruction_matrix = np.load(reconstruction_matrix_filename)

    print('Making atmosphere...')
    layers = make_keck_atmospheric_layers(pupil_grid)
    atmos = MultiLayerAtmosphere(layers, scintillation=p.scintillation)

    print('Running simulation!')

    iter_time = 0
    for i in tqdm(range(p.n_iter)):

        atmo_wfs_wf = atmos.forward(wfs_wf)
        atmo_sci_wf = atmos.forward(sci_wf)

        dm_wf = deformable_mirror.forward(atmo_wfs_wf)
        pyramid_wf = pyramid.forward(dm_wf)

        for el in pyramid_wf:
            camera.integrate(el, p.dt/p.num_steps_modulation)

        wfs_image = camera.read_out()

        slopes = estimate_pwfs_slopes(wfs_image, pwfs_aperture)
        slopes = slopes - reference_slopes
        slopes = slopes.ravel()

        deformable_mirror.actuators = (1-p.leakage) * deformable_mirror.actuators - p.gain * reconstruction_matrix.dot(slopes)

        psf = prop(deformable_mirror.forward(atmo_sci_wf)).power / sci_wf.total_power

        atmo_phase = atmos.phase_for(p.wfs_wavelength) * p.wfs_wavelength / (2*np.pi)

        np.save(data_save_folder / f'atmo_phase_{i:04}.npy', atmo_phase.shaped)
        np.save(data_save_folder / f'dm_surf_{i:04}.npy', deformable_mirror.surface.shaped)
        np.save(data_save_folder / f'wfs_image_{i:04}.npy', wfs_image.shaped)
        np.save(data_save_folder / f'psf_{i:04}.npy', psf.shaped)

        iter_time += p.dt
        atmos.evolve_until(iter_time)

    print('Done!')

def main():
    p = Params('params.toml')

    #probe_modal_response(p)

    mags = np.arange(0,15,1)
    for i in mags:
        p.i_mag = i

        ao_simulation(p, data_save_folder='ao_sim_data_imag{i:d}')
        make_plots(p, data_save_folder='ao_sim_data_imag{i:d}',
                      frame_save_folder='ao_sim_frames_imag{i:d}',
                      frame_save_name='ao_sim_frame_imag{i:d}')

if __name__=='__main__':
    main()