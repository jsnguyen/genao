from multiprocessing import Pool

import numpy as np

from hcipy import *

def make_gemini_aperture():
    primary_diameter = 7.701  # meter
    spider_width = 0.01 # meter
    spider_support_vane_width = 0.014 # meter
    central_obscuration_ratio = 1.2968/7.701

    spider_offset = [0, 0.2179]  # meter
    spider_offset = np.array(spider_offset)

    spider_angle = np.deg2rad(43.10)

    mirror_edge_1 = (primary_diameter*np.cos(spider_angle), primary_diameter*np.sin(spider_angle))
    mirror_edge_2 = (-primary_diameter*np.cos(spider_angle), primary_diameter*np.sin(spider_angle))
    mirror_edge_3 = (-primary_diameter*np.cos(spider_angle), -primary_diameter*np.sin(spider_angle))
    mirror_edge_4 = (primary_diameter*np.cos(spider_angle), -primary_diameter*np.sin(spider_angle))

    obstructed_aperture = make_obstructed_circular_aperture(primary_diameter, central_obscuration_ratio)

    spider1 = make_spider(spider_offset, mirror_edge_1, spider_width)
    spider2 = make_spider(spider_offset, mirror_edge_2, spider_support_vane_width)
    spider3 = make_spider(-spider_offset, mirror_edge_3, spider_width)
    spider4 = make_spider(-spider_offset, mirror_edge_4, spider_width)

    def func(grid):
        return obstructed_aperture(grid) * spider1(grid) * spider2(grid) * spider3(grid) * spider4(grid)
    return func

def make_gpi_optics(p):

    # probably revisit these numbers at some point?
    pupil_grid_diameter = p.distance_between_pwfs_pupils/p.diameter_of_pwfs_pupils * p.telescope_diameter
    pupil_grid = make_pupil_grid(p.pupil_resolution, diameter=pupil_grid_diameter)
    pwfs_grid = make_pupil_grid(p.wfs_len, diameter=2*pupil_grid_diameter)

    # here we can replace w/ gemini eventually
    telescope_aperture = evaluate_supersampled(make_gemini_aperture(), pupil_grid, 8)

    dm_modes = make_zernike_basis(p.num_modes, p.telescope_diameter, pupil_grid)
    dm_modes = ModeBasis([mode / np.ptp(mode) for mode in dm_modes], pupil_grid)

    #dm_modes = make_disk_harmonic_basis(pupil_grid, p.num_modes, p.telescope_diameter, 'neumann')
    #dm_modes = ModeBasis([mode / np.ptp(mode) for mode in dm_modes], pupil_grid)

    deformable_mirror = DeformableMirror(dm_modes)

    pyramid_optics = PyramidWavefrontSensorOptics(pupil_grid, pwfs_grid, separation=pupil_grid_diameter, pupil_diameter=p.telescope_diameter, wavelength_0=p.wfs_wavelength, q=3)
    pyramid = ModulatedPyramidWavefrontSensorOptics(pyramid_optics, p.mod_lambd*p.wfs_wavelength/p.telescope_diameter, num_steps=p.num_steps_modulation)

    wfs_wf = Wavefront(telescope_aperture, p.wfs_wavelength)
    sci_wf = Wavefront(telescope_aperture, p.sci_wavelength)

    wfs_zero_mag_flux_density = 1.39e-8 # W/m^2/micrometer for i-band Gemini
    sci_zero_mag_flux_density = 1.16e-9 # W/m^2/micrometer for H-band Gemini

    # convert wavelength to micrometers
    wfs_zero_mag_flux_density = 1.39e-8 # W/m^2/micrometer for i-band Gemini
    light_collecting_area = np.pi*(np.square(p.telescope_diameter/2) - np.square(p.secondary_diameter/2)) # For Gemini North, ignore the spider vanes b/c they're pretty thin
    wfs_zero_mag_power = wfs_zero_mag_flux_density * (p.wfs_wavelength*1e6) * light_collecting_area
    h = 6.62607015e-34 # planck's constant
    c = 2.99792458e8 # speed of light
    wfs_zero_mag_photon_rate = wfs_zero_mag_power / (h*c/p.wfs_wavelength) # units of photons/s
    
    wfs_wf.total_power = wfs_zero_mag_photon_rate * np.power(10, -p.i_mag / 2.5)

    #wfs_wf.total_power = 1
    sci_wf.total_power = 1

    #central_obscuration_ratio = 1.2968/7.701
    gen_1 = make_shifted_aperture(make_circular_aperture(p.oversize_factor*p.diameter_of_pwfs_pupils/8), shift=(pupil_grid_diameter/2,pupil_grid_diameter/2))
    gen_2 = make_shifted_aperture(make_circular_aperture(p.oversize_factor*p.diameter_of_pwfs_pupils/8), shift=(-pupil_grid_diameter/2,pupil_grid_diameter/2))
    gen_3 = make_shifted_aperture(make_circular_aperture(p.oversize_factor*p.diameter_of_pwfs_pupils/8), shift=(pupil_grid_diameter/2,-pupil_grid_diameter/2))
    gen_4 = make_shifted_aperture(make_circular_aperture(p.oversize_factor*p.diameter_of_pwfs_pupils/8), shift=(-pupil_grid_diameter/2,-pupil_grid_diameter/2))

    pwfs_aperture = gen_1(pwfs_grid)
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_2(pwfs_grid))
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_3(pwfs_grid))
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_4(pwfs_grid))
    pwfs_aperture = pwfs_aperture.astype(np.float64)

    # camera = NoiselessDetector(pwfs_grid)

    # note that the emgain factor here is just what we set on the NUVU camera
    # it does not correspond to the factor we are multiplying by!
    # emgain * emgain_slope is the factor
    emgain_slope = 0.07 # units of [photoelectron multiplication factor / emgain setting]
    camera = NoisyDetector(pwfs_grid, subsampling=p.binning, dark_current_rate=0.008, read_noise=0) # from Clarissa's paper
    add_noise = lambda img: make_emccd_noise(img, 0.137, p.emgain*emgain_slope)

    return telescope_aperture, pupil_grid, wfs_wf, sci_wf, deformable_mirror, pyramid, pwfs_aperture, camera, add_noise