import importlib.resources
from multiprocessing import Pool

import numpy as np
from scipy import constants 
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from astropy.io import fits

from hcipy import *
from gpi2_ao_sims.helper_funcs import *
from gpi2_ao_sims.kl_modes import *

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
        pwfs_grid: Grid
            The grid for the pyramid wavefront sensor pupil plane.
        focal_grid: Grid
            The grid for the focal plane.
        prop: FraunhoferPropagator
            The propagator for the simulation.
    '''

    # probably revisit these numbers at some point?
    #pupil_grid = make_pupil_grid(p.aperture_len, diameter=p.pupil_grid_diameter)
    pupil_grid = make_pupil_grid(p.pupil_grid_len, diameter=p.telescope_diameter*p.oversize_factor)
    pwfs_grid = make_pupil_grid(p.wfs_pixel_len, diameter=p.pwfs_grid_diameter)

    focal_grid = make_focal_grid(q=p.focal_resolution, num_airy=p.focal_n_lambd, spatial_resolution=p.sci_lambd*p.focal_length)
    #focal_grid = make_focal_grid(q=p.focal_resolution, num_airy=p.focal_n_lambd, f_number=p.f_number, reference_wavelength=p.sci_wavelength)
    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    return pupil_grid, pwfs_grid, focal_grid, prop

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
        telescope_aperture: Field
            The supersampled telescope aperture function on the pupil grid.
        wfs_wf: Wavefront
            The wavefront object for the wavefront sensor.
        sci_wf: Wavefront
            The wavefront object for the science camera.
    

    '''
    telescope_aperture = evaluate_supersampled(make_gemini_aperture(), pupil_grid, p.supersample)

    wfs_wf = Wavefront(telescope_aperture, p.wfs_wavelength)
    sci_wf = Wavefront(telescope_aperture, p.sci_wavelength)

    # convert wavelength to micrometers
    light_collecting_area = np.pi*(np.square(p.telescope_diameter/2) - np.square(p.secondary_diameter/2)) # For Gemini North, ignore the spider vanes b/c they're pretty thin

    # emgain part here is kinda hacky
    #wfs_zero_mag_power = p.emgain * p.emgain_slope * p.zero_mag_flux_density_gemini_i * (p.wfs_wavelength*1e6) * light_collecting_area
    wfs_zero_mag_power = p.zero_mag_flux_density_gemini_i * (p.wfs_bandpass*1e6) * light_collecting_area
    wfs_zero_mag_photon_rate = wfs_zero_mag_power / (constants.h*constants.c/p.wfs_wavelength) # units of photons/s
    
    wfs_wf.total_power = wfs_zero_mag_photon_rate * np.power(10, p.i_mag / (-2.5)) * p.throughput

    #wfs_wf.total_power = 1
    sci_wf.total_power = 1

    return telescope_aperture, wfs_wf, sci_wf

def make_gpi2_optics(p, pupil_grid, pwfs_grid):
    '''Makes the woofer and tweeter DMs, pyramid wavefront sensor, and camera for the simulation. This is also where the modal basis is created if it doesn't already exist.

    The tweeter is not currently implemented here and is commented out. Also, the dead actuators are not implemented yet, but should be implemented here eventually.

    Can add more modal bases to this function if needed.

    Currently uses Gaussian influence functions, but there should be data on the actual influence functions for GPI somewhere.

    The detector model is here in the NoisyDetector or NoiselessDetector class. The dark current is added here, but the photon noise and EMCCD noise can be added later. EMCCD noise is not implemented yet! The EMCCD noise model in HCIpy didn't seem to work properly from my testing, but I might have been using it wrong, definitely needs more experimentation.

    Args:
        p: Parameters
            The parameters object containing all the simulation parameters.
        pupil_grid: Grid
            The grid for the telescope pupil plane.
        pwfs_grid: Grid
            The grid for the pyramid wavefront sensor pupil plane.

    Returns:
        woofer: DeformableMirror
            The woofer deformable mirror object.
        tweeter: DeformableMirror
            The tweeter deformable mirror object.
        pyramid: PyramidWavefrontSensorOptics
            The pyramid wavefront sensor optics object.
        camera: NoisyDetector or NoiselessDetector
            The camera object for the pyramid wavefront sensor.
    
    '''

    if p.modal_basis_filename.exists():
        dm_modes = np.load(p.modal_basis_filename)
        dm_modes = [Field(mode, pupil_grid) for mode in dm_modes]

    else:

        # only need this if not zonal
        '''
        if p.use_gpi_dead_actuators and p.modal_basis != 'zonal':
            zonal_basis_filename = p.data_path_prefix / Path(f'{p.pupil_grid_len}_zonal_{p.num_modes:d}_{p.use_gpi_dead_actuators}_dead_dm_modes.npy')
            if zonal_basis_filename.exists():
                zonal_modes = np.load(zonal_basis_filename)
                zonal_modes = [Field(mode, pupil_grid) for mode in zonal_modes]
            else:
                zonal_modes = make_gaussian_influence_functions(pupil_grid, p.tweeter_n, p.tweeter_actuator_spacing, p.tweeter_crosstalk)

            dead_actuators = [zonal_modes[i] for i in p.dead_actuators_indices]
            # NOT COMPLETE HERE, NOT SURE HOW TO IMPLEMENT YET
        '''

        print(f'Making {p.modal_basis} basis...')

        if p.modal_basis == 'zernike':
            dm_modes = make_zernike_basis(p.num_modes, p.telescope_diameter, pupil_grid)

        elif p.modal_basis == 'disk':
            dm_modes = make_disk_harmonic_basis(pupil_grid, p.num_modes, p.telescope_diameter, 'neumann')
        
        elif p.modal_basis == 'kl':
            dm_modes = make_kl_basis(pupil_grid, p.pupil_grid_len, p.num_modes, p.telescope_diameter, p.secondary_diameter)

        elif p.modal_basis == 'mixed':
            dm_modes = []
            dm_modes += make_zernike_basis(3, p.telescope_diameter, pupil_grid)
            dm_modes += make_kl_basis(pupil_grid, p.pupil_grid_len, p.num_modes-3, p.telescope_diameter, p.secondary_diameter, first_noll=4)

        elif p.modal_basis == 'zonal':
            if p.num_modes != p.tweeter_n*p.tweeter_n:
                raise ValueError('Number of modes is incorrect! Should be tweeter_n*tweeter_n')
            dm_modes = make_gaussian_influence_functions(pupil_grid, p.tweeter_n, p.tweeter_actuator_spacing, p.tweeter_crosstalk)

            # THIS DOESNT WORK YET
            if p.use_gpi_dead_actuators:
                for i in p.dead_actuators_indices:
                    dm_modes.transformation_matrix[...,i] = Field(np.zeros(pupil_grid.size), pupil_grid)
            #actuator_grid = make_uniform_grid((p.tweeter_n, p.tweeter_n), (p.telescope_diameter, p.telescope_diameter))
            #dm_modes = make_gaussian_pokes(pupil_grid, actuator_grid, p.tweeter_actuator_spacing)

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

    # the q value here needs to be at least 4 in testing
    # any lower, you get weird artifacts in the pwfs image
    pyramid_optics = PyramidWavefrontSensorOptics(pupil_grid, pwfs_grid, separation=p.pwfs_grid_diameter/2, pupil_diameter=p.telescope_diameter, wavelength_0=p.wfs_wavelength, q=4)

    # fast modulation method here introduces some artifacts in the final image that dont average out when binning... don't use for now!
    pyramid = ModulatedPyramidWavefrontSensorOptics(pyramid_optics, p.mod_lambd*p.wfs_wavelength/p.telescope_diameter, num_steps=p.num_steps_modulation)

    #camera = NoisyDetector(pwfs_grid, dark_current_rate=p.emccd_dark_current, read_noise=p.emccd_read_noise)
    if p.add_noise:
        camera = NoisyDetector(pwfs_grid, dark_current_rate=p.emccd_dark_current, include_photon_noise=False) # emccd noise is added later in the loop, dark current is added here though
    else:
        camera = NoiselessDetector(pwfs_grid)

    return woofer, tweeter, pyramid, camera

def make_gpi2_print_through(pupil_grid, wavelength):
    '''Creates the M2 print-through from an fits file of an actual measurement of the print-through on the secondary mirror.

    The .fits file gives the phase of the print-through at 2.2 microns, so it is scaled to the wavelength of interest here. The phase will be different for the science wavefront and the wavefront sensor wavefront since they are different wavelengths!

    Some shifting and zooming was required to get the print-through to line up correctly with the pupil.

    The print through only applies a phase to the incoming light, so it is implemented as a PhaseApodizer.

    Args:
        pupil_grid: Grid
            The grid for the telescope pupil plane.
        wavelength: float
            The wavelength at which to scale the print-through phase.

    Returns:
        m2_print_through: PhaseApodizer
            The M2 print-through phase apodizer object.
    
    '''
    m2_print_through_filename = importlib.resources.files('gpi2_ao_sims.gemini_north_data').joinpath('M2_print-through_phase.fits') # from gemini
    measured_wavelength = 2.2e-6 # measured wavelength for print through is at 2.2 microns

    m2 = fits.getdata(m2_print_through_filename)

    #m2_pupil = m2[0]
    m2_print_through_phase = m2[1]*measured_wavelength/wavelength

    # i got the shift and zoom values by trial and error
    # i overlayed the m2 pupil and m1 pupil until they lined up
    # then performing the same transformation on the print-through data
    def rescale_shift_m2(arr):
        x_shift = -12
        y_shift = -12
        shift = ndimage.shift(arr, (x_shift, y_shift))
        initial_shape = shift.shape
        
        zoom_factor = 1.035
        zoomed = ndimage.zoom(shift, zoom_factor)
        zoom_shape = zoomed.shape
        
        final = new_pad(zoomed, (np.max(initial_shape)-np.max(zoom_shape))//2)
        return final

    #m2_pupil = rescale_shift_m2(m2_pupil)
    m2_print_through_phase = rescale_shift_m2(m2_print_through_phase)

    x = np.linspace(pupil_grid.x[0], pupil_grid.x[-1], m2_print_through_phase.shape[1])
    y = np.linspace(pupil_grid.y[0], pupil_grid.y[-1], m2_print_through_phase.shape[0])

    m2_print_through_interp_func = RegularGridInterpolator((x,y), m2_print_through_phase)
    interpolated = m2_print_through_interp_func((pupil_grid.x,pupil_grid.y))
    m2_field = Field(interpolated, pupil_grid)
    m2_print_through = PhaseApodizer(m2_field)

    return m2_print_through

def make_pyramid_pupil_mask(p, pwfs_grid):
    '''Creates the pyramid wavefront sensor pupil mask, the one with the 4 pupils

    Note that GPI 2.0 has a strange PWFS pupil setup such that the 4 pupils are very small on the sensor. There's a lot of unused space on the PWFS images. If I understand correctly, this is because we are using a very expensive pyramid from NFIRAIOS but the angles and geometry of the system did not allow us to use more of the wavefront sensor detector area.

    Can play with the sizing here to include more of the edges of the pupils. There is light outside of the four pupils that gets reflected, just not much of it.

    Args:
        p: Parameters
            The parameters object containing all the simulation parameters.
        pwfs_grid: Grid
            The grid for the pyramid wavefront sensor pupil plane.

    Returns:
        pwfs_aperture: ndarray
            The pyramid wavefront sensor pupil mask array as a boolean mask.

    '''

    gen_1 = make_circular_aperture(p.pupil_mask_oversize_factor*(p.diameter_of_pwfs_pupils/2)/4, center=(p.pwfs_grid_diameter/4,p.pwfs_grid_diameter/4))
    gen_2 = make_circular_aperture(p.pupil_mask_oversize_factor*(p.diameter_of_pwfs_pupils/2)/4, center=(-p.pwfs_grid_diameter/4,p.pwfs_grid_diameter/4))
    gen_3 = make_circular_aperture(p.pupil_mask_oversize_factor*(p.diameter_of_pwfs_pupils/2)/4, center=(p.pwfs_grid_diameter/4,-p.pwfs_grid_diameter/4))
    gen_4 = make_circular_aperture(p.pupil_mask_oversize_factor*(p.diameter_of_pwfs_pupils/2)/4, center=(-p.pwfs_grid_diameter/4,-p.pwfs_grid_diameter/4))

    pwfs_aperture = gen_1(pwfs_grid)
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_2(pwfs_grid))
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_3(pwfs_grid))
    pwfs_aperture = np.logical_or(pwfs_aperture, gen_4(pwfs_grid))
    pwfs_aperture = pwfs_aperture.astype(np.float64)

    return pwfs_aperture

'''
# this doesnt work?
def make_fpm_masks(p, focal_grid):
    # sizes in mas
    fpm_mask_sizes = {'Y': 156.2,
                    'J': 184.7,
                    'H': 246.7,
                    'K1': 306.3}

    # rederive the central wavelengths based on fpm mask sizes on sky
    central_wavelengths = {}
    for key in fpm_mask_sizes.keys():
        central_wavelengths[key] = fpm_mask_sizes[key]/1e3 * (1/3600)*(np.pi/180) / (5.6 / p.telescope_diameter) # 5.6 lambda/D was used to calculate these sizes

    fpms = {}
    for key in fpm_mask_sizes.keys():
        lamb = central_wavelengths[key]
        fpms[key] = 1-make_circular_aperture(p.fpm_lambd*lamb/p.telescope_diameter)(focal_grid)

    return fpms
'''

def make_gpi2_coronagraphs(p, pupil_grid, focal_grid):
    ''' Makes the apodizer and lyot coronagraph for the simulation.

    This version rescales the coronagraphs to fit the simulation pupil grid.

    This version is probably not totally correct.

    Args:
        p: Parameters
            The parameters object containing all the simulation parameters.
        pupil_grid: Grid
            The grid for the telescope pupil plane.
        focal_grid: Grid
            The grid for the focal plane.

    Returns:
        apodizer_optics: Apodizer
            The apodizer optics object.
        lyot_coronagraph: LyotCoronagraph
            The lyot coronagraph optics object.
    '''

    assumed_diameter = 8 # assume diameter of the image in the files
    apodizer_filename = importlib.resources.files('gpi2_ao_sims.coronagraphs.apodizers').joinpath(f'GPI2_JHK_H_A_broadband_without_grid_and_fiducials.fits')
    apodizer_large = fits.getdata(apodizer_filename).astype(np.float64)
    apodizer = rescale_array(apodizer_large, assumed_diameter, pupil_grid)
    
    apodizer_optics = Apodizer(apodizer)
    
    lyot_stop_filename = importlib.resources.files('gpi2_ao_sims.coronagraphs.lyot_stops').joinpath(f'GPI2_LS_broadband.fits')
    lyot_stop_large = fits.getdata(lyot_stop_filename).astype(np.float64)
    lyot_stop = rescale_array(lyot_stop_large, assumed_diameter, pupil_grid)

    # while the mask is a fixed size in real life the PSF size changes with wavelength, therefore, the diameter that the PSF sees changes with wavelength
    fpm = 1-make_circular_aperture(p.fpm_lambd*p.sci_lambd)(focal_grid)
    
    lyot_coronagraph = LyotCoronagraph(pupil_grid, fpm, lyot_stop, focal_plane_mask_grid=focal_grid)

    return apodizer_optics, lyot_coronagraph

def make_gpi2_coronagraphs_new(p, pupil_grid, focal_grid):
    ''' Makes the apodizer and lyot coronagraph for the simulation.

    This version does not rescale the coronagraphs at all and interpolates the wavefront instead of rescaling the coronagraphs
    This one is probably "more correct", but slower

    Args:
        p: Parameters
            The parameters object containing all the simulation parameters.
        pupil_grid: Grid
            The grid for the telescope pupil plane.
        focal_grid: Grid
            The grid for the focal plane.

    Returns:
        apodizer_optics: Apodizer
            The apodizer optics object.
        lyot_coronagraph: LyotCoronagraph
            The lyot coronagraph optics object.
    '''

    apodizer_filename = importlib.resources.files('gpi2_ao_sims.coronagraphs.apodizers').joinpath(p.apodizer_filename)
    apodizer_large = fits.getdata(apodizer_filename).astype(np.int64)

    apodizer_diameter = get_real_diameter(apodizer_large.shape)
    apodizer_pupil_grid = make_pupil_grid(apodizer_large.shape, diameter=apodizer_diameter)

    apodizer_optic = Apodizer(apodizer_large.ravel())

    lyot_stop_filename = importlib.resources.files('gpi2_ao_sims.coronagraphs.lyot_stops').joinpath(p.lyot_stop_filename)
    lyot_stop_large = fits.getdata(lyot_stop_filename).astype(np.float64)

    # linearly interpolate the lyot stop here. this is probably okay since the lyot stop is not as complex as the binarized apodizer
    # some issues around the edges since we're linearly interpolating not everything is 1s and 0s
    lyot_stop_diameter = get_real_diameter(lyot_stop_large.shape)
    lyot_stop = rescale_array(lyot_stop_large, lyot_stop_diameter, pupil_grid) 

    #lyot_stop_pupil_grid = make_pupil_grid(lyot_stop_large.shape, diameter=lyot_stop_diameter)

    # while the mask is a fixed size in real life the PSF size changes with wavelength, therefore, the diameter that the PSF sees changes with wavelength
    fpm = 1-make_circular_aperture(p.fpm_lambd*p.sci_lambd)(focal_grid)

    lyot_coronagraph_optic = LyotCoronagraph(pupil_grid, fpm, lyot_stop, focal_plane_mask_grid=focal_grid)
    
    #return apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic, lyot_stop_pupil_grid
    return apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic

def make_original_gpi_coronagraphs(p, pupil_grid, focal_grid):
    ''' Makes the original GPI coronagraphs for comparison.

    This might be broken? Needs testing. Hard to compare...

    Returns:
        old_apodizer_optics: Apodizer
            The apodizer optics object.
        old_lyot_coronagraph: LyotCoronagraph
            The lyot coronagraph optics object.
    '''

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
    
    fpm = 1-make_circular_aperture(2*p.fpm_nlambd_radius*p.sci_lambd)(focal_grid)
    
    old_lyot_coronagraph = LyotCoronagraph(pupil_grid, fpm, lyot_stop=rescaled_old_lyot_stop, focal_plane_mask_grid=focal_grid)

    return old_apodizer_optics, old_lyot_coronagraph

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

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)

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