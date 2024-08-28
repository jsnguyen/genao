import importlib.resources

from multiprocessing import Pool

import numpy as np
from scipy import constants 
from astropy.io import fits

from hcipy import *
from gpi2_ao_sims.helper_funcs import *

def make_gemini_aperture():
    primary_diameter = 7.701  # meter
    secondary_diameter = 1.2968
    spider_width = 0.01 # meter
    spider_support_vane_width = 0.014 # meter
    spider_offset = np.array([0, 0.2179]) # meter
    spider_angle = np.deg2rad(43.10)

    mirror_edge_1 = (primary_diameter*np.cos(spider_angle), primary_diameter*np.sin(spider_angle))
    mirror_edge_2 = (-primary_diameter*np.cos(spider_angle), primary_diameter*np.sin(spider_angle))
    mirror_edge_3 = (-primary_diameter*np.cos(spider_angle), -primary_diameter*np.sin(spider_angle))
    mirror_edge_4 = (primary_diameter*np.cos(spider_angle), -primary_diameter*np.sin(spider_angle))

    obstructed_aperture = make_obstructed_circular_aperture(primary_diameter, secondary_diameter/primary_diameter )

    spider1 = make_spider(spider_offset, mirror_edge_1, spider_width)
    spider2 = make_spider(spider_offset, mirror_edge_2, spider_support_vane_width)
    spider3 = make_spider(-spider_offset, mirror_edge_3, spider_width)
    spider4 = make_spider(-spider_offset, mirror_edge_4, spider_width)

    def func(grid):
        return obstructed_aperture(grid) * spider1(grid) * spider2(grid) * spider3(grid) * spider4(grid)
    return func

def make_grids(p):
    # probably revisit these numbers at some point?
    pupil_grid = make_pupil_grid(p.pupil_resolution, diameter=p.pupil_grid_diameter)
    pwfs_grid = make_pupil_grid(p.wfs_pixel_len/p.binning, diameter=2*p.pupil_grid_diameter)

    focal_grid = make_focal_grid(q=p.focal_resolution, num_airy=p.focal_n_lambd, spatial_resolution=p.lambd)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    return pupil_grid, pwfs_grid, focal_grid, prop

def make_wavefronts(p, pupil_grid):
    telescope_aperture = evaluate_supersampled(make_gemini_aperture(), pupil_grid, p.supersample)

    wfs_wf = Wavefront(telescope_aperture, p.wfs_wavelength)
    sci_wf = Wavefront(telescope_aperture, p.sci_wavelength)

    # convert wavelength to micrometers
    light_collecting_area = np.pi*(np.square(p.telescope_diameter/2) - np.square(p.secondary_diameter/2)) # For Gemini North, ignore the spider vanes b/c they're pretty thin

    # emgain part here is kinda hacky
    wfs_zero_mag_power = p.emgain * p.emgain_slope * p.zero_mag_flux_density_gemini_i * (p.wfs_wavelength*1e6) * light_collecting_area
    wfs_zero_mag_photon_rate = wfs_zero_mag_power / (constants.h*constants.c/p.wfs_wavelength) # units of photons/s
    
    wfs_wf.total_power = wfs_zero_mag_photon_rate * np.power(10, -p.i_mag / 2.5)

    #wfs_wf.total_power = 1
    sci_wf.total_power = 1

    return telescope_aperture, wfs_wf, sci_wf

def make_gpi2_optics(p, pupil_grid, pwfs_grid):

    if p.modal_basis == 'zernike':
        dm_modes = make_zernike_basis(p.num_modes, p.telescope_diameter, pupil_grid)
        dm_modes = ModeBasis([mode / np.ptp(mode) for mode in dm_modes], pupil_grid)

    elif p.modal_basis == 'disk':
        dm_modes = make_disk_harmonic_basis(pupil_grid, p.num_modes, p.telescope_diameter, 'neumann')
        dm_modes = ModeBasis([mode / np.ptp(mode) for mode in dm_modes], pupil_grid)

    else:
        ValueError('Only \"zernike\" and \"disk\" allowed')

    deformable_mirror = DeformableMirror(dm_modes)

    pyramid_optics = PyramidWavefrontSensorOptics(pupil_grid, pwfs_grid, separation=p.pupil_grid_diameter, pupil_diameter=p.telescope_diameter, wavelength_0=p.wfs_wavelength, q=3)
    pyramid = ModulatedPyramidWavefrontSensorOptics(pyramid_optics, p.mod_lambd*p.wfs_wavelength/p.telescope_diameter, num_steps=p.num_steps_modulation)

    # camera = NoiselessDetector(pwfs_grid)
    camera = NoisyDetector(pwfs_grid, dark_current_rate=p.emccd_dark_current, read_noise=p.emccd_read_noise) # from Clarissa's paper

    return deformable_mirror, pyramid, camera

def make_pyramid_pupil_mask(p, pwfs_grid):

    gen_1 = make_shifted_aperture(make_circular_aperture(p.oversize_factor*p.diameter_of_pwfs_pupils/8), shift=(p.pupil_grid_diameter/2,p.pupil_grid_diameter/2))
    gen_2 = make_shifted_aperture(make_circular_aperture(p.oversize_factor*p.diameter_of_pwfs_pupils/8), shift=(-p.pupil_grid_diameter/2,p.pupil_grid_diameter/2))
    gen_3 = make_shifted_aperture(make_circular_aperture(p.oversize_factor*p.diameter_of_pwfs_pupils/8), shift=(p.pupil_grid_diameter/2,-p.pupil_grid_diameter/2))
    gen_4 = make_shifted_aperture(make_circular_aperture(p.oversize_factor*p.diameter_of_pwfs_pupils/8), shift=(-p.pupil_grid_diameter/2,-p.pupil_grid_diameter/2))

    pwfs_aperture = gen_1(pwfs_grid)
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_2(pwfs_grid))
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_3(pwfs_grid))
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_4(pwfs_grid))
    pwfs_aperture = pwfs_aperture.astype(np.float64)

    return pwfs_aperture

def make_gpi2_coronagraphs(p, pupil_grid, focal_grid):
    assumed_diameter = 8 # assume diameter of the image in the files
    apodizer_filename = importlib.resources.files('gpi2_ao_sims.coronagraphs.apodizers').joinpath(f'GPI2_H_K1_owa12_symmetrized_dual_without_grid_and_fiducials.fits')
    apodizer_large = fits.getdata(apodizer_filename).astype(np.float64)
    apodizer = rescale_array(apodizer_large, assumed_diameter, pupil_grid)
    
    apodizer_optics = Apodizer(apodizer)
    
    lyot_stop_filename = importlib.resources.files('gpi2_ao_sims.coronagraphs.lyot_stops').joinpath(f'GPI2_symmetrized_dual.fits')
    lyot_stop_large = fits.getdata(lyot_stop_filename).astype(np.float64)
    lyot_stop = rescale_array(lyot_stop_large, assumed_diameter, pupil_grid)

    fpm = 1-make_circular_aperture(2*p.fpm_nlambd_radius*p.lambd)(focal_grid)
    
    lyot_coronagraph = LyotCoronagraph(pupil_grid, fpm, lyot_stop, focal_plane_mask_grid=focal_grid)

    return apodizer_optics, lyot_coronagraph

def make_original_gpi_coronagraphs(p, pupil_grid, focal_grid):
    old_coronagraph_filename = importlib.resources.files('gpi2_ao_sims.coronagraphs.old').joinpath(f'GPI-FFT-GRAY-5.2.fits')
    old_coronagraph_data = fits.getdata(old_coronagraph_filename).astype(np.float64)
    
    old_pupil = old_coronagraph_data[0]
    old_apodizer = old_coronagraph_data[1]
    old_focal_plane_mask = old_coronagraph_data[2]
    old_lyot_stop = old_coronagraph_data[3]
    
    rescaled_old_pupil = rescale_array(old_pupil, 8, pupil_grid)
    rescaled_old_apodizer = rescale_array(old_apodizer, 8, pupil_grid)
    rescaled_old_focal_plane_mask = rescale_array(old_focal_plane_mask, 8, focal_grid, fill_value=1)
    rescaled_old_lyot_stop = rescale_array(old_lyot_stop, 8, pupil_grid)
    
    old_apodizer_optics = Apodizer(rescaled_old_apodizer)
    
    fpm = 1-make_circular_aperture(2*p.fpm_nlambd_radius*p.lambd)(focal_grid)
    
    old_lyot_coronagraph = LyotCoronagraph(pupil_grid, fpm, lyot_stop=rescaled_old_lyot_stop, focal_plane_mask_grid=focal_grid)

    return old_apodizer_optics, old_lyot_coronagraph