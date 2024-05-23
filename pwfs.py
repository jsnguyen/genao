from pathlib import Path
from multiprocessing import Pool

import numpy as np

from hcipy import *
from tqdm import tqdm

from gpi_ao_optics import make_gpi_optics
from helper_funcs import *
import params as p

def main():

    pupil_grid, wfs_wf, sci_wf, instrument_optics, pwfs_aperture, camera = make_gpi_optics()

    spatial_resolution = p.wfs_wavelength / p.telescope_diameter
    focal_grid = make_focal_grid(q=8, num_airy=20, spatial_resolution=spatial_resolution)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    reference_psf = prop(sci_wf).power
    for el in instrument_optics.forward(wfs_wf):
        camera.integrate(el, p.dt/p.num_steps_modulation)

    reference_image = camera.read_out()
    reference_image /= reference_image.sum()
    reference_slopes = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, reference_image)

    probe_amp = p.probe_amp_factor * p.wfs_wavelength

    reconstruction_matrix_filename = Path(f'reconstruction_zernike_{p.num_modes:d}modes_{p.num_steps_modulation:d}steps_{p.pupil_resolution:}pres.npy')
    reconstruction_matrix = np.load(reconstruction_matrix_filename)

    print('Making atmosphere...')
    layers = make_keck_atmospheric_layers(pupil_grid)
    atmos = MultiLayerAtmosphere(layers, scintillation=p.scintillation)
    
    print('Running simulation!')

    args = []
    times = []
    strehls_save = []
    iter_time = 0
    frame_num = 0

    save_folder = Path('./ao_sim_frames/')
    save_name = 'ao_sim'
    make_and_clear_folder(save_folder, f'{save_name}*.png')

    save_data_folder = Path('./sim_data/')
    make_and_clear_folder(save_data_folder, '*.npy')

    deformable_mirror = instrument_optics.optical_elements[0]
    deformable_mirror.random(0.2 * p.wfs_wavelength)
    for i in tqdm(range(p.n_iter)):

        atmos_wf = atmos.forward(wfs_wf)
        final_wf = instrument_optics.forward(atmos_wf)
        for el in final_wf:
            camera.integrate(el, p.dt/p.num_steps_modulation)

        wfs_image = camera.read_out()
        
        slopes = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, wfs_image)
        slopes = slopes - reference_slopes
        slopes = slopes.ravel()

        deformable_mirror.actuators = (1-p.leakage) * deformable_mirror.actuators - p.gain * reconstruction_matrix.dot(slopes)

        psf = prop(deformable_mirror(sci_wf)).power

        atmo_phase = atmos.phase_for(p.wfs_wavelength) * p.wfs_wavelength / (2*np.pi)

        times.append(iter_time)

        strehl = get_strehl_from_focal(psf, reference_psf * sci_wf.total_power)
        strehls_save.append(strehl)

        np.save(save_data_folder / f'wfs_image_{i:04}.npy', wfs_image.shaped)
        np.save(save_data_folder / f'dm_surf_{i:04}.npy', deformable_mirror.surface.shaped)
        np.save(save_data_folder / f'psf_{i:04}.npy', psf.shaped)
        np.save(save_data_folder / f'atmo_phase_{i:04}.npy', atmo_phase.shaped)

        if i % 10 == 0:
            args.append((frame_num, atmo_phase, deformable_mirror.surface, wfs_image, psf, probe_amp, p.total_time, np.array(times), np.array(strehls_save), save_folder, save_name))
            frame_num += 1

        iter_time += p.dt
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