import importlib.resources
from multiprocessing import Pool

import numpy as np
from scipy import constants 
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from astropy.io import fits

from hcipy import *
from genao.helper_funcs import *
from genao.kl_modes import *

def make_gemini_aperture():
    '''Creates the Gemini North aperture with spiders.

    Lots of these numbers are from gpipsfs, however these were cross checked against an actual pupil image from Gemini North.

    Returns:
        A field generator function that takes in a grid and returns the aperture function on that grid.
    
    '''
    primary_diameter = 7.701  # meter
    secondary_diameter = 1.2968
    spider_width = 0.01 # meter
    spider_support_vane_width = 0.014 # meter
    spider_offset = np.array([0, 0.2179]) # meter
    spider_angle = np.deg2rad(44.4)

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
    '''Makes all the grids and propagator needed for the simulation.

    Most of these numbers should be configurable through the parameters file.

    Args:
        p: Parameters
            The parameters object containing all the simulation parameters.

    Returns:
        pupil_grid: Grid
            The grid for the telescope pupil plane.
        wfs_grid: Grid
            The grid for the pyramid wavefront sensor pupil plane.
        focal_grid: Grid
            The grid for the focal plane.
        prop: FraunhoferPropagator
            The propagator for the simulation.
    '''

    # probably revisit these numbers at some point?
    pupil_grid = make_pupil_grid(p.pupil_grid_len, diameter=p.primary_diameter*p.oversize_factor)
    wfs_grid = make_pupil_grid(p.wfs_pixel_len, diameter=p.wfs_grid_diameter)

    focal_grid = make_focal_grid(q=p.focal_resolution, num_airy=p.focal_n_lambd, spatial_resolution=p.sci_lambd*p.focal_length)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    return pupil_grid, wfs_grid, focal_grid, prop

def make_wavefronts(p, pupil_grid):
    '''Creates all the wavefronts for the simulation
    
    The science wavefront is normalized to 1 total power so that you can simply rescale it later.
    
    To change the magnitude of the guide star, change the i_mag parameter in the parameters file which will affect the wfs_wf total power. Relevant parameters include the wfs_bandpass, throughput, and zero_mag_flux_density_gemini_i.

    Zero mag flux density is taken from here: https://www.gemini.edu/observing/resources/magnitudes-and-fluxes

    There's an implementation here for the emgain, but it's commented out since we probably want to change the emgain in the detector model instead.

    Args:
        p: Parameters
            The parameters object containing all the simulation parameters.
        pupil_grid: Grid
            The grid for the telescope pupil plane.

    Returns:
        wfs_wf: Wavefront
            The wavefront object for the wavefront sensor.
        sci_wf: Wavefront
            The wavefront object for the science camera.

    '''

    if p.aperture == 'gemini':
        aperture = make_gemini_aperture()
    elif p.aperture == 'circular':
        aperture = make_circular_aperture(p.primary_diameter)
    elif p.aperture == 'keck':
        aperture = make_keck_aperture()
    else:
        raise ValueError('Only \"gemini\" and \"circular\" apertures are supported currently')

    telescope_aperture = evaluate_supersampled(aperture, pupil_grid, p.supersample)

    sci_wfs = []

    wfs_wf = Wavefront(telescope_aperture, p.wfs_wavelength)
    sci_wf = Wavefront(telescope_aperture, p.sci_wavelength)

    sci_wf.total_power = 1

    sci_wfs.append(sci_wf)

    if p.companion:
        e_companion = telescope_aperture * np.exp(2j * np.pi * pupil_grid.x * 2*p.companion_angular_separation/p.primary_diameter)
        companion_wf = Wavefront(e_companion, p.sci_wavelength)
        companion_wf.total_power = 1 * p.companion_relative_power
        sci_wfs.append(companion_wf)

    # convert wavelength to micrometers
    light_collecting_area = np.pi*(np.square(p.primary_diameter/2) - np.square(p.secondary_diameter/2)) # For Gemini North, ignore the spider vanes b/c they're pretty thin

    # emgain part here is kinda hacky
    #wfs_zero_mag_power = p.emgain * p.emgain_slope * p.zero_mag_flux_density_gemini_i * (p.wfs_wavelength*1e6) * light_collecting_area
    wfs_zero_mag_power = p.zero_mag_flux_density_gemini_i * (p.wfs_bandpass*1e6) * light_collecting_area
    wfs_zero_mag_photon_rate = wfs_zero_mag_power / (constants.h*constants.c/p.wfs_wavelength) # units of photons/s
    
    wfs_wf.total_power = wfs_zero_mag_photon_rate * np.power(10, p.i_mag / (-2.5)) * p.throughput

    #wfs_wf.total_power = 1

    return wfs_wf, sci_wfs

def make_dms(p, pupil_grid):

    if p.modal_basis_filename.exists():
        dm_modes = np.load(p.modal_basis_filename)
        dm_modes = [Field(mode, pupil_grid) for mode in dm_modes]

    else:

        print(f'Making {p.modal_basis} basis...')

        if p.modal_basis == 'zernike':
            dm_modes = make_zernike_basis(p.num_modes, p.primary_diameter, pupil_grid)

        elif p.modal_basis == 'disk':
            dm_modes = make_disk_harmonic_basis(pupil_grid, p.num_modes, p.primary_diameter, 'neumann')
        
        elif p.modal_basis == 'kl':
            dm_modes = make_kl_basis(pupil_grid, p.pupil_grid_len, p.num_modes, p.primary_diameter, p.secondary_diameter)

        elif p.modal_basis == 'mixed':
            dm_modes = []
            dm_modes += make_zernike_basis(3, p.primary_diameter, pupil_grid)
            dm_modes += make_kl_basis(pupil_grid, p.pupil_grid_len, p.num_modes-3, p.primary_diameter, p.secondary_diameter, first_noll=4)

        elif p.modal_basis == 'zonal':
            if p.num_modes != p.tweeter_n*p.tweeter_n:
                raise ValueError('Number of modes is incorrect! Should be tweeter_n*tweeter_n')
            dm_modes = make_gaussian_influence_functions(pupil_grid, p.tweeter_n, p.tweeter_actuator_spacing, p.tweeter_crosstalk)

        else:
            ValueError('Only zernike, disk, kl, mixed, and zonal modal bases are supported')

        dm_modes = [mode / np.ptp(mode) for mode in dm_modes] # renormalize the amplitude of the modes to be between 0 and 1
        save_arr(p.modal_basis_filename, dm_modes)
        
        shaped_modes = np.array([mode.shaped for mode in dm_modes])
        save_fits(p.modal_basis_filename.with_suffix('.fits'), shaped_modes)

    dm_modes = ModeBasis(dm_modes, pupil_grid)

    woofer_modes = make_gaussian_influence_functions(pupil_grid, p.woofer_n_across_primary, p.woofer_actuator_spacing, p.woofer_crosstalk)
    tweeter_modes = make_gaussian_influence_functions(pupil_grid, p.tweeter_n_across_primary, p.tweeter_actuator_spacing, p.tweeter_crosstalk)

    woofer = DeformableMirror(woofer_modes)
    #tweeter = DeformableMirror(tweeter_modes)
    tweeter = DeformableMirror(dm_modes)

    return woofer, tweeter

def make_wfs(p, pupil_grid, wfs_grid):

    if p.wfs_type == 'shack-hartmann':
        wfs = None
        raise NotImplementedError('Shack-Hartmann WFS not implemented yet')
    elif p.wfs_type == 'pyramid':
        # the q value here needs to be at least 4 in testing
        # any lower, you get weird artifacts in the pwfs image
        pyramid_optics = PyramidWavefrontSensorOptics(pupil_grid, wfs_grid, separation=p.wfs_grid_diameter/2, pupil_diameter=p.primary_diameter, wavelength_0=p.wfs_wavelength, q=4)

        # fast modulation method here introduces some artifacts in the final image that dont average out when binning... don't use for now!
        pyramid = ModulatedPyramidWavefrontSensorOptics(pyramid_optics, p.mod_lambd*p.wfs_wavelength/p.primary_diameter, num_steps=p.num_steps_modulation)
        wfs = pyramid

    return wfs

def make_camera(p, pupil_grid, wfs_grid):
    #camera = NoisyDetector(wfs_grid, dark_current_rate=p.emccd_dark_current, read_noise=p.emccd_read_noise)
    if p.add_noise:
        camera = NoisyDetector(wfs_grid, dark_current_rate=p.emccd_dark_current, include_photon_noise=False) # emccd noise is added later in the loop, dark current is added here though
    else:
        camera = NoiselessDetector(wfs_grid)

    return camera

def make_pyramid_pupil_mask(p, wfs_grid):
    '''Creates the pyramid wavefront sensor pupil mask, the one with the 4 pupils

    Note that GPI 2.0 has a strange PWFS pupil setup such that the 4 pupils are very small on the sensor. There's a lot of unused space on the PWFS images. If I understand correctly, this is because we are using a very expensive pyramid from NFIRAIOS but the angles and geometry of the system did not allow us to use more of the wavefront sensor detector area.

    Can play with the sizing here to include more of the edges of the pupils. There is light outside of the four pupils that gets reflected, just not much of it.

    Args:
        p: Parameters
            The parameters object containing all the simulation parameters.
        wfs_grid: Grid
            The grid for the pyramid wavefront sensor pupil plane.

    Returns:
        pwfs_aperture: ndarray
            The pyramid wavefront sensor pupil mask array as a boolean mask.

    '''

    gen_1 = make_circular_aperture(p.pupil_mask_oversize_factor*(p.diameter_of_wfs_pupils/2)/4, center=(p.wfs_grid_diameter/4,p.wfs_grid_diameter/4))
    gen_2 = make_circular_aperture(p.pupil_mask_oversize_factor*(p.diameter_of_wfs_pupils/2)/4, center=(-p.wfs_grid_diameter/4,p.wfs_grid_diameter/4))
    gen_3 = make_circular_aperture(p.pupil_mask_oversize_factor*(p.diameter_of_wfs_pupils/2)/4, center=(p.wfs_grid_diameter/4,-p.wfs_grid_diameter/4))
    gen_4 = make_circular_aperture(p.pupil_mask_oversize_factor*(p.diameter_of_wfs_pupils/2)/4, center=(-p.wfs_grid_diameter/4,-p.wfs_grid_diameter/4))

    pwfs_aperture = gen_1(wfs_grid)
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_2(wfs_grid))
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_3(wfs_grid))
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_4(wfs_grid))
    pwfs_aperture = pwfs_aperture.astype(np.float64)

    return pwfs_aperture

def make_atmosphere(p):
    '''Creates the atmosphere model for the simulation.

    Can use scintillation if you want to, but I found that it doesn't make a huge difference for the AO performance. (Should definitely sanity check this though).

    Args:
        p: Parameters
            The parameters object containing all the simulation parameters.

    Returns:
        atmos: MultiLayerAtmosphere
            Standard multi-layer atmosphere object.
    '''

    pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)

    if p.atmo_model=='keck':
        layers = make_keck_atmospheric_layers_updated(p, pupil_grid, p.r0)
    elif p.atmo_model=='simple':
        heights = [0, 4000, 10000]
        r0 = 0.15
        wind_speed = [5, 10, 20]
        wind_direction = [0, np.pi/4, np.pi]
        integrated_cn_squared = np.array([0.7,0.25,0.05]) * Cn_squared_from_fried_parameter(r0, wavelength=550e-9) 
        L0 = 30

        wind_vector = [force * np.array([np.cos(angle), np.sin(angle)]) for force, angle in zip(wind_speed, wind_direction)]

        layers = []
        for h, wv, cn in zip(heights, wind_vector, integrated_cn_squared):
            layers.append(InfiniteAtmosphericLayer(pupil_grid, cn, L0, wv, h))

    atmos = MultiLayerAtmosphere(layers, scintillation=p.scintillation)

    return atmos

def make_keck_atmospheric_layers_updated(p, input_grid, r0):
    '''Creates a multi-layer atmosphere for Keck Observatory.
    
    *** There was a bug in the original HCIpy implementation of this, this is the updated version! ***

    Modified from original HCIpy version to do random wind directions and use a numpy generator object.
    This generator object should be different from the HCIpy generator (i think).

    The atmospheric parameters are based off of [Keck AO note 303]_.

    .. [Keck AO note 303] https://www2.keck.hawaii.edu/optics/kpao/files/KAON/KAON303.pdf

    Parameters
    ----------
    input_grid : Grid
        The input grid of the atmospheric layers.

    Returns
    -------
    list
        A list of turbulence layers.
    '''
    heights = np.array([0, 2100, 4100, 6500, 9000, 12000, 14800])
    speeds = np.array([6.7, 13.9, 20.8, 29.0, 29.0, 29.0, 29.0])
    outer_scales = np.array([20, 20, 20, 20, 20, 20, 20])

    angle_generator = np.random.default_rng(seed=p.seed)

    velocities = []
    for el in speeds:
        angle = angle_generator.uniform(0, 2 * np.pi)
        velocities.append(el * np.array([np.cos(angle), np.sin(angle)]))

    integrated_cn_squared = Cn_squared_from_fried_parameter(r0, wavelength=500e-9)
    Cn_squared = np.array([0.369, 0.219, 0.127, 0.101, 0.046, 0.111, 0.027]) * integrated_cn_squared

    layers = []
    for h, v, cn, L0 in zip(heights, velocities, Cn_squared, outer_scales):
        layers.append(InfiniteAtmosphericLayer(input_grid, cn, L0, v, h, stencil_length=2))

    return layers