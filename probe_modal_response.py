import tomllib

from pathlib import Path
import subprocess
from multiprocessing import Pool

from PIL import Image, ImageDraw

import numpy as np
import matplotlib.pyplot as plt

from hcipy import *
from tqdm import tqdm

from gpi_ao_optics import make_gpi_optics
import params as p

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

def parallel_modal_response(args):
    i = args

    slope = 0
    # probe the negative and positive phase response
    for amp in [-probe_amp, probe_amp]:

        deformable_mirror.flatten()
        deformable_mirror.actuators[i] = amp

        final_wf = instrument_optics.forward(wfs_wf)

        for el in final_wf:
            camera.integrate(el, p.dt/p.num_steps_modulation)

        wfs_image = camera.read_out()

        slopes = estimate_pwfs_slopes(pwfs_aperture, pupil_grid, wfs_image)
        slope += slopes/amp

    return (i, slope.ravel())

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

deformable_mirror = instrument_optics.optical_elements[0] 

def main():

    response_matrix_filename = Path(f'response_zernike_{p.num_modes:d}modes_{p.num_steps_modulation:d}steps_{p.pupil_resolution:}pres.npy')
    reconstruction_matrix_filename = Path(f'reconstruction_zernike_{p.num_modes:d}modes_{p.num_steps_modulation:d}steps_{p.pupil_resolution:}pres.npy')

    args = []
    for i in range(p.num_modes):
        args.append(i)

    print('Calculating response matrix in parallel!')
    with Pool() as pool:
        res = tqdm(pool.imap(parallel_modal_response, args), total=len(args))
        res = list(res)

        nonzero = int(pwfs_aperture.sum()//2)

        response_matrix = np.zeros((nonzero, p.num_modes))
        for i, (_, slopes) in enumerate(res):
            response_matrix[:,i] += slopes

        np.save(response_matrix_filename, response_matrix)

        print('Calculating reconstruction matrix...')
        response_matrix = ModeBasis(response_matrix)
        reconstruction_matrix = inverse_tikhonov(response_matrix.transformation_matrix, rcond=p.rcond, svd=None)

        np.save(reconstruction_matrix_filename, reconstruction_matrix)

if __name__=='__main__':
    main()