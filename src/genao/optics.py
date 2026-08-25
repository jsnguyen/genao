import importlib.resources
from multiprocessing import Pool

import numpy as np
from scipy.spatial import KDTree
from astropy.io import fits

from astropy import units as u
from astropy.coordinates import EarthLocation, AltAz, SkyCoord

from hcipy import *
from genao.helper_funcs import *
from genao.kl_modes import *
from genao.adjustable_infinite_atmospheric_layer import AdjustableInfiniteAtmosphericLayer

class AOOptics:
    def __init__(self, p, optics, names=None):
        self.p = p
        self.optics = optics
        self.names = names

    def forward(self, wf):
        for optic in self.optics:
            wf = optic.forward(wf)
        return wf

    def forward_until(self, wf, name):
        if self.names is None:
            raise ValueError('Names must be provided to use forward_until in AOOptics')
        for optic, optic_name in zip(self.optics, self.names):
            wf = optic.forward(wf)
            if optic_name == name:
                break
        return wf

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
    wfs_grid = make_pupil_grid(p.wfs_grid_len, diameter=p.wfs_grid_diameter)

    if p.fixed_angular_size:
        q = 1/(p.plate_scale/p.sci_lambd)
        num_airy = p.angular_size / p.sci_lambd
        p.focal_grid_len = int(q * num_airy * 2) # times 2 b/c focal_n_lambd is radius
        focal_grid = make_focal_grid(q=q, num_airy=num_airy, spatial_resolution=p.sci_lambd)
    else:
        focal_grid = make_focal_grid(q=p.focal_resolution, num_airy=p.focal_n_lambd, spatial_resolution=p.sci_lambd)

    prop = FraunhoferPropagator(pupil_grid, focal_grid)

    return pupil_grid, wfs_grid, focal_grid, prop

def make_telescope_aperture(p, pupil_grid):
    if p.aperture == 'gemini':
        aperture_generator = make_gemini_aperture()
        aperture_generator_no_spiders = make_gemini_aperture()
    elif p.aperture == 'circular':
        aperture_generator = make_circular_aperture(p.primary_diameter)
        aperture_generator_no_spiders = aperture_generator
    elif p.aperture == 'keck':
        aperture_generator = make_keck_aperture(gap_padding=6) # gap padding affects the strength of diffraction features far out. larger grid can reduce needed gap padding, but they still need to be large enough to avoid aliasing
        aperture_generator_no_spiders = make_keck_aperture(with_spiders=False, with_segment_gaps=False)
    else:
        raise ValueError('Only \"gemini\" and \"circular\" apertures are supported currently')

    telescope_aperture = evaluate_supersampled(aperture_generator, pupil_grid, p.supersample)

    return telescope_aperture, aperture_generator, aperture_generator_no_spiders

def make_companion_wavefront(p, pupil_grid, telescope_aperture, companion_angle, total_power):

    companion_angle = np.deg2rad(companion_angle)

    if p.fixed_angular_size:
        sep_x = p.companion_angular_separation / p.sci_lambd * np.cos(companion_angle)
        sep_y = p.companion_angular_separation / p.sci_lambd * np.sin(companion_angle)
    else:
        sep_x = p.companion_angular_separation * np.cos(companion_angle)
        sep_y = p.companion_angular_separation * np.sin(companion_angle)

    e_companion = telescope_aperture * np.exp(2j * np.pi * (pupil_grid.x * 2*sep_x + pupil_grid.y * 2*sep_y) / p.primary_diameter)
    companion_wf = Wavefront(e_companion, p.sci_wavelength)
    companion_wf.total_power = p.companion_relative_power * total_power

    return companion_wf

def make_wavefronts(p, pupil_grid, telescope_aperture):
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

    sci_wfs = []

    wfs_wf = Wavefront(telescope_aperture, p.wfs_wavelength)
    sci_wf = Wavefront(telescope_aperture, p.sci_wavelength)

    sci_wf.total_power = 1

    sci_wfs.append(sci_wf)

    wfs_wf.total_power = p.wfs_zero_mag_photon_rate * np.power(10, p.i_mag / (-2.5)) * p.throughput
    sci_wf.total_power = p.sci_zero_mag_photon_rate * np.power(10, p.band_mag / (-2.5)) * p.throughput

    return wfs_wf, sci_wfs

def make_dm(p, pupil_grid, aperture_generator):

    if p.modal_basis_filename.exists():
        dm_modes = np.load(p.modal_basis_filename)
        dm_modes = [Field(mode, pupil_grid) for mode in dm_modes]

    else:

        print(f'Making {p.modal_basis} basis...')

        # these other basis modes are "perfect" in the sense that they are not affected by the DM crosstalk
        # only zonal basis modes are affected by crosstalk and dm influence functions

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
            if p.influence_function == 'gaussian':
                dm_modes = make_gaussian_influence_functions(pupil_grid, p.dm_n, p.dm_actuator_spacing, p.dm_crosstalk)
            elif p.influence_function == 'xinetics':
                dm_modes = make_xinetics_influence_functions(pupil_grid, p.dm_n, p.dm_actuator_spacing)

            # remove actuators not in the area of effect of the DM
            aoe_fracs = []
            filtered_dm_modes = []
            for index in range(len(dm_modes)):
                aoe_actuator = dm_modes[index]/np.max(dm_modes[index]) > p.aoe_cutoff # area of effect actuator
                frac = np.sum(aoe_actuator * aperture_generator(pupil_grid)) /  np.sum(aoe_actuator)
                aoe_fracs.append(frac)
                if frac > p.aoe_frac_cutoff:
                    filtered_dm_modes.append(dm_modes[index])

            dm_modes = filtered_dm_modes

        else:
            raise ValueError('Only zernike, disk, kl, mixed, and zonal modal bases are supported')


        dm_modes = [mode / np.ptp(mode) for mode in dm_modes] # renormalize the amplitude of the modes to be between 0 and 1
        save_arr(p.modal_basis_filename, dm_modes)

        shaped_modes = np.array([mode.shaped for mode in dm_modes])
        save_fits(p.modal_basis_filename.with_suffix('.fits'), shaped_modes)

    dm_modes = ModeBasis(dm_modes, pupil_grid)
    dm = DeformableMirror(dm_modes)

    return dm

def make_tt_mirror(p, pupil_grid):
    tt_modes = make_zernike_basis(2, p.primary_diameter, pupil_grid, starting_mode=2) # starting_mode=2 b/c noll indexing starts at 1 and we don't want to include piston
    tt_modes = [mode / np.ptp(mode) for mode in tt_modes] # renormalize the amplitude of the modes to be between 0 and 1
    tt_modes = ModeBasis(tt_modes, pupil_grid)
    tt_mirror = DeformableMirror(tt_modes)
    return tt_mirror

def make_wfs(p, pupil_grid, wfs_grid):
    '''
    Make the WFS optics.
    IMPORTANT: The WFS optics are returned as lambdas that overload the "forward" function since the Shack-Hartmann optics aren't "forwardable" in the same way the pyramid optics are for some reason.

    Returns:
        wfs: function
            The WFS optics lambda function that propagates a wavefront.
    '''

    if p.wfs_type == 'shack-hartmann':

        magnifier = Magnifier(p.magnification)
        sh_wfs = SquareShackHartmannWavefrontSensorOptics(pupil_grid.scaled(p.magnification), p.sh_f_number, p.num_lenslets, p.sh_diameter)
        wfs = lambda wf: sh_wfs(magnifier(wf))

    elif p.wfs_type == 'pyramid':
        # the q value here needs to be at least 4 in testing
        # any lower, you get weird artifacts in the pwfs image
        pyramid_optics = PyramidWavefrontSensorOptics(pupil_grid, wfs_grid, separation=p.wfs_grid_diameter/2, pupil_diameter=p.primary_diameter, wavelength_0=p.wfs_wavelength, q=4)

        # fast modulation method here introduces some artifacts in the final image that dont average out when binning... don't use for now!
        pyramid = ModulatedPyramidWavefrontSensorOptics(pyramid_optics, p.mod_lambd*p.wfs_wavelength/p.primary_diameter, num_steps=p.num_steps_modulation)
        wfs = lambda wf: pyramid.forward(wf)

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

def make_shack_hartmann_pupil_mask(p, wfs_grid, oversize_factor=0.9):

    aperture = make_keck_aperture(with_segment_gaps=False, with_spiders=False)
    mask = aperture(wfs_grid.scaled(oversize_factor)) # oversize the grid so that the aperture is relatively smaller on the grid (oversized grid = fewer pixels across aperture)
    oversized_secondary = make_circular_aperture(2.6*oversize_factor)
    mask = np.logical_and(mask, np.logical_not(oversized_secondary(wfs_grid)))
    mask = mask.astype(np.float64)

    return mask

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
            layers.append(AdjustableInfiniteAtmosphericLayer(pupil_grid, cn, L0, wv, h, use_interpolation=p.use_interpolation, seed=p.seed))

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

    velocities = []
    for el in speeds:
        angle = p.rng.uniform(0, 2 * np.pi)
        velocities.append(el * np.array([np.cos(angle), np.sin(angle)]))

    integrated_cn_squared = Cn_squared_from_fried_parameter(r0, wavelength=500e-9)
    Cn_squared = np.array([0.369, 0.219, 0.127, 0.101, 0.046, 0.111, 0.027]) * integrated_cn_squared

    layers = []
    for i, (h, v, cn, L0) in enumerate(zip(heights, velocities, Cn_squared, outer_scales)):
        layers.append(AdjustableInfiniteAtmosphericLayer(input_grid, cn, L0, v, h, stencil_length=2, use_interpolation=p.use_interpolation, seed=p.seed+i))

    return layers

def generate_ncpa_phase_apodizer(p, input_grid):
    '''Generates the NCPA phase apodizer for the telescope.'''

    ncpa_modes = make_zernike_basis(p.n_ncpa_modes, p.primary_diameter, input_grid, starting_mode=4) # no piston or tip/tilt

    ncpa_coeffs = p.rng.uniform(size=p.n_ncpa_modes)
    ncpa_phase = np.dot(ncpa_coeffs, ncpa_modes)
    ncpa_phase = ncpa_phase / rms(ncpa_phase)
    ncpa_phase = ncpa_phase * p.ncpa_level
    ncpa_phase = ncpa_phase * (2*np.pi / p.sci_wavelength) # ncpa level is in meters, so we need to convert to radians

    return PhaseApodizer(Field(ncpa_phase, input_grid))

def rms(arr):
    return np.sqrt(np.mean(np.square(arr)))

def generate_segment_piston_error(p, input_grid):
    '''Generates a random segment piston error for the Keck aperture.'''

    if p.aperture != 'keck':
        raise ValueError('Segment piston error is only applicable for the Keck aperture')

    _, segments = make_keck_aperture(return_segments=True)
    segments = segments[1:] # first one is the center one behind the secondary

    piston_vals = p.rng.normal(0, p.segment_piston_error_level, size=len(segments))
    piston_vals -= np.mean(piston_vals)

    opd = Field(np.zeros(input_grid.size), input_grid)
    for segment, piston in zip(segments, piston_vals):
        opd += segment(input_grid) * piston

    return SurfaceApodizer(opd, 2) # refractive index to make it effectively an OPD

def make_orkid_ami_aperture(hole_indexes=(20, 22, 25, 28, 29, 32, 33, 35, 36), ami_hole_diameter=0.8, normalized=False, return_segments=False):
    return make_ami_aperture(hole_indexes, ami_hole_diameter, normalized=normalized, return_segments=return_segments)

def make_ami_aperture(hole_indexes, ami_hole_diameter, normalized=False, return_segments=False):
    """Makes an arbitrary AMI aperture for the Keck aperture. Adapted from make_keck_aperture. Spiders and secondary not included, so be careful when changing the hole index.

    Parameters
    ----------
    hole_indexes : list of int
        The indexes of the segments that have holes.
    ami_hole_diameter : float
    normalized : boolean
        If this is True, the outer diameter will be scaled to 1. Otherwise, the
        diameter of the pupil will be 10.95 meters.
    return_segments : boolean
        If this is True, the segments will also be returned as a list of Field generators.

    Returns
    -------
    aperture : Field generator
        The Keck aperture.
    segments : list of Field generators
        The segments. Only returned when `return_segments` is True.
    """
    pupil_diameter = 10.95  # m actual circumscribed diameter
    actual_segment_flat_diameter = np.sqrt(3) / 2 * 1.8  # m actual segment flat-to-flat diameter
    central_obscuration_diameter = 2.6  # m
    actual_segment_gap = 0.003  # m actual gap size between segments
    num_rings = 3  # number of full rings of hexagons around central segment

    if normalized:
        actual_segment_flat_diameter /= pupil_diameter
        actual_segment_gap /= pupil_diameter
        central_obscuration_diameter /= pupil_diameter
        ami_hole_diameter /= pupil_diameter
        pupil_diameter = 1.0

    segment_positions = make_hexagonal_grid(actual_segment_flat_diameter + actual_segment_gap, num_rings)

    segment = make_circular_aperture(ami_hole_diameter)

    #segment = make_hexagonal_aperture(segment_circum_diameter, np.pi / 2)

    segment_transmissions = np.zeros(len(segment_positions))
    for i in hole_indexes:
        segment_transmissions[i] = 1

    segmented_aperture = make_segmented_aperture(segment, segment_positions, segment_transmissions, return_segments=return_segments)

    if return_segments:
        segmented_aperture, segments = segmented_aperture

    def func(grid):
        return segmented_aperture(grid)

    if return_segments:
        return func, segments
    else:
        return func
