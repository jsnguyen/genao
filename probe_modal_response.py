from pathlib import Path
from multiprocessing import Pool

import numpy as np

from hcipy import *
from tqdm import tqdm

from ao_optics import *
from helper_funcs import *

from params import Params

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

def probe_modal_response(p):

    p.i_mag = 0 # assume a really bright star

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    deformable_mirror, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)

    nonzero = int(np.count_nonzero(pyramid_pupil_mask)/4*2) # divide by 4 for 1 pupil, multiply by 2 for x and y slopes
    response_matrix = np.zeros((nonzero, p.num_modes))

    for i in tqdm(range(p.num_modes)):
        slope = np.zeros(nonzero)
        # probe the negative and positive phase response
        for amp in [-p.probe_amp, p.probe_amp]:

            deformable_mirror.flatten()
            deformable_mirror.actuators[i] = amp

            dm_wf = deformable_mirror.forward(wfs_wf)
            pyramid_wf = pyramid.forward(dm_wf)

            for el in pyramid_wf:
                camera.integrate(el, p.dt/p.num_steps_modulation)

            wfs_image = camera.read_out()

            est = estimate_pwfs_slopes(wfs_image, pyramid_pupil_mask)
            slope = slope + est.ravel()/(2*amp)

        response_matrix[:,i] += slope

    print('Calculating reconstruction matrix...')
    response_matrix = ModeBasis(response_matrix)
    reconstruction_matrix = inverse_tikhonov(response_matrix.transformation_matrix, rcond=p.rcond, svd=None)

    reconstruction_matrix_filename = p.data_path_prefix / Path(f'reconstruction_zernike_{p.num_modes:d}modes_{p.num_steps_modulation:d}steps_{p.pupil_resolution:d}pres_binning{p.binning:d}.npy')
    np.save(reconstruction_matrix_filename, reconstruction_matrix)

    print('Done!')