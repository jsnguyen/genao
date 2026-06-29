import numpy as np
import xxhash
import tomllib
import pickle
import json
from pathlib import Path
from decimal import Decimal
from scipy import constants

from genao.helper_funcs import *

class Params():
    ''' Class to hold all the parameters for the simulation. Loads from a toml file. Also derives some quantities from the input parameters.
    '''
    def __init__(self, params_filename):

        print(f'Loading params from {params_filename}')
        params_filename = Path(params_filename)
        self.params_filename = params_filename

        with open(params_filename, 'rb') as f:
            params = tomllib.load(f)

        self.init(params)

    def init(self, params):

        self.data_path_prefix  = Path('data')
        self.frame_path_prefix = Path('frames')
        self.video_save_folder = Path('videos')

        self.data_path_prefix.mkdir(exist_ok=True, parents=True)
        self.frame_path_prefix.mkdir(exist_ok=True, parents=True)
        self.video_save_folder.mkdir(exist_ok=True, parents=True)

        self.aperture                     = params['telescope']['aperture'] # aperture type, either 'circular' or 'gemini'
        self.primary_diameter             = params['telescope']['primary_diameter'] # meters
        self.secondary_diameter           = params['telescope']['secondary_diameter'] # meters
        self.f_number                     = params['telescope']['f_number'] # f-number of the telescope
        self.wfs_wavelength               = params['telescope']['wfs_wavelength'] # wavelength of light used by the wavefront sensor [meters]
        self.sci_wavelength               = params['telescope']['sci_wavelength'] # wavelength of light used by the science camera [meters]
        self.wfs_bandpass                 = params['telescope']['wfs_bandpass'] # bandpass of the wavefront sensor [meters]
        self.sci_bandpass                 = params['telescope']['sci_bandpass'] # bandpass of the science camera [meters]
        self.pupil_grid_len               = params['telescope']['pupil_grid_len'] # length of the pupil grid [meters]
        self.aperture_len                 = params['telescope']['aperture_len'] # length of the aperture [meters]
        self.focal_resolution             = params['telescope']['focal_resolution'] # focal resolution [px/(lambda/D)]
        self.focal_n_lambd                = params['telescope']['focal_n_lambd'] # this is a radius!
        self.supersample                  = params['telescope']['supersample'] # supersampling factor for the pupil/aperture
        self.throughput                   = params['telescope']['throughput'] # throughput of the end-to-end system
        self.chromatic                    = params['telescope']['chromatic'] # using multiple wavelengths in the science camera

        self.close_loop                   = params['loop']['close_loop'] # toggle for closed loop
        self.freq                         = params['loop']['freq'] # loop frequency [Hz]
        self.start_delay                  = params['loop']['start_delay'] # time to wait before starting the loop [seconds]
        self.total_time                   = params['loop']['total_time'] # total time to run the simulation [seconds]
        self.burn_in_time                 = params['loop']['burn_in_time'] # time to wait before starting the loop [seconds]
        self.leakage                      = params['loop']['leakage'] # leakage factor for the integrator
        self.gain                         = params['loop']['gain'] # gain for the integrator
        self.use_latency                  = params['loop']['use_latency'] # toggle for using latency
        self.latency                      = params['loop']['latency'] # latency of the integrator

        self.probe_amp_factor             = params['probe']['probe_amp_factor'] # probe amplitude factor (times wfs wavelength)

        self.rcond                        = params['reconstruction']['rcond'] # rcond for the pseudo-inverse when doing the reconstruction
        self.reconstruction_method        = params['reconstruction']['reconstruction_method'] # reconstruction method

        self.wfs_type                     = params['wfs']['wfs_type'] # can be 'shack-hartmann' or 'pyramid'
        self.wfs_grid_len                = params['wfs']['wfs_grid_len'] # size of detector in pixels

        if self.wfs_type == 'pyramid':
            print('Using pyramid WFS...')
            self.distance_between_wfs_pupils  = params['wfs']['distance_between_wfs_pupils'] # distance between the pupils of the phase screens
            self.diameter_of_wfs_pupils       = params['wfs']['diameter_of_wfs_pupils'] # diameter of the pupils of the phase screens
            self.num_steps_modulation         = params['wfs']['num_steps_modulation'] # number of steps in the modulation
            self.pupil_mask_oversize_factor   = params['wfs']['pupil_mask_oversize_factor'] # oversize factor for the pupil mask
            self.mod_lambd                    = params['wfs']['mod_lambd'] # number of lambda/D for the modulation radius
        elif self.wfs_type == 'shack-hartmann':
            print('Using Shack-Hartmann WFS...')
            self.sh_f_number                  = params['wfs']['sh_f_number']
            self.num_lenslets                 = params['wfs']['num_lenslets']
            self.sh_diameter                  = params['wfs']['sh_diameter'] # diameter of the pupils of the phase screens

            # maybe add interpolation here later?
            assert self.pupil_grid_len == self.wfs_grid_len, "pupil_grid_len and wfs_grid_len must be equal for Shack-Hartmann WFS"

        self.i_mag                        = params['wfs']['i_mag'] # intensity magnitude of the guide star

        self.camera_binning               = params['camera']['camera_binning'] # binning factgor for the camera
        self.emgain                       = params['camera']['emgain'] # emgain factor for the camera
        self.add_noise                    = params['camera']['add_noise'] # toggle for adding noise to the camera
        self.emccd_dark_current           = params['camera']['emccd_dark_current'] # dark current for the camera
        self.emccd_read_noise             = params['camera']['emccd_read_noise'] # read noise for the camera

        self.modal_basis                  = params['dm']['modal_basis'] # modal basis for the DM
        self.influence_function           = params['dm']['influence_function'] # influence function for the DM
        self.dm_n                         = params['dm']['dm_n'] # number of actuators for the DM

        if self.modal_basis == 'zonal':
            self.aoe_frac_cutoff              = params['dm']['aoe_frac_cutoff'] # cutoff for the fraction of the area of effect that is within the aperture mask
            self.aoe_cutoff                   = params['dm']['aoe_cutoff'] # cutoff for the area of effect, defined as the fraction of the maximum of the poke

        if self.modal_basis != 'zonal':
            self.num_modes = params['dm']['num_modes'] # number of modes for the DM

        if self.influence_function == 'gaussian':
            print('Using Gaussian influence function...')
            self.dm_crosstalk  = params['dm']['dm_crosstalk'] # crosstalk for the DM

        self.companion                    = params['sci']['companion'] # toggle for companion
        self.companion_relative_power     = params['sci']['companion_relative_power'] # relative power of the companion
        self.companion_angular_separation = params['sci']['companion_angular_separation'] # angular separation of the companion, specified in units of arcseconds [arcseconds], converted to rad later
        self.companion_pa                 = params['sci']['companion_pa'] # companion position angle
        self.starting_altitude            = params['sci']['starting_altitude'] # starting altitude [degrees]
        self.dec                          = params['sci']['dec'] # declination
        self.latitude                     = params['sci']['latitude'] # latitude

        self.itime                        = params['sci']['itime'] # integration time [seconds]
        self.coadds                       = params['sci']['coadds'] # number of coadds
        self.fixed_angular_size           = params['sci']['fixed_angular_size'] # toggle for fixed angular size
        self.band_mag                     = params['sci']['band_mag'] # band magnitude

        if self.fixed_angular_size:
            self.angular_size                 = params['sci']['angular_size'] # angular size of the science image [arcseconds]
            self.plate_scale                  = params['sci']['plate_scale'] # plate scale [arcseconds/pixel]
            print(f'Using fixed angular size {params["sci"]["angular_size"]:.2f} arcsec...')

        self.sci_read_noise                   = params['sci']['read_noise'] # read noise [photoelectrons/pixel]
        self.sci_dark_current                 = params['sci']['dark_current'] # dark current [photoelectrons/pixel/sec]
        self.sky_background_level             = params['sci']['sky_background_level'] # sky background level [mag/sq_arcsec]

        self.seed                         = params['atmosphere']['seed'] # seed for the atmosphere, rng set here after property
        self.atmo_model                   = params['atmosphere']['atmo_model'] # atmosphere model
        self.scintillation                = params['atmosphere']['scintillation'] # toggle for scintillation
        self.r0                           = params['atmosphere']['r0'] # Fried parameter [meters]
        self.use_interpolation            = params['atmosphere']['use_interpolation'] # toggle for using interpolation

        self.use_telescope_pointing_model = params['pointing']['use_telescope_pointing_model']
        if self.use_telescope_pointing_model:
            print('Using telescope pointing model...')

        self.use_ncpa = params['optics']['use_ncpa'] # toggle for using ncpa
        if self.use_ncpa:
            print('Using ncpa...')
            self.ncpa_level   = params['optics']['ncpa_level'] # ncpa level [meters]
            self.n_ncpa_modes = params['optics']['n_ncpa_modes'] # number of modes for the ncpa

        self.use_tt_error = params['optics']['use_tt_error']
        if self.use_tt_error:
            print('Using tip-tilt error...')
            self.tt_error_level = params['optics']['tt_error_level'] # tt err level [meters]
            self.tt_error_tau   = params['optics']['tt_error_tau'] # tt error coherence time [seconds]

        self.use_segment_piston_error = params['optics']['use_segment_piston_error']
        if self.use_segment_piston_error:
            self.segment_piston_error_level = params['optics']['segment_piston_error_level'] # segment piston error level [meters]

        self.use_pupil_mask = params['optics']['use_pupil_mask']
        if self.use_pupil_mask:
            print('Using pupil mask...')
            self.pupil_mask_name = params['optics']['pupil_mask_name'] # oversize factor for the pupil mask

        self.data_save_folder             = params['output']['data_save_folder']
        self.frame_save_folder            = params['output']['frame_save_folder']
        self.frame_save_name              = params['output']['frame_save_name'] # prefix for the frame files
        self.video_save_name              = params['output']['video_save_name'] # name of the output video file
        self.chunksize                    = params['output']['chunksize'] # number of frames to save in each chunk
        self.overwrite                    = params['output']['overwrite'] # toggle for overwriting existing data

        self.science_chunking             = params['output']['science_chunking'] # toggle for separate chunking of science frames
        self.science_chunksize            = params['output']['science_chunksize'] # number of frames to save in each science chunk

        self.save_telemetry               = params['save']['save_telemetry'] # toggle for saving telemetry
        self.do_science_arm               = params['save']['do_science_arm'] # toggle for separate science processing

        self.sci_wls = None # Science wavelengths to run simulation on (if chromatic is True)

        self.derive_quantities()

    @property
    def plate_scale(self):
        return self._plate_scale

    @plate_scale.setter
    def plate_scale(self, val):
        self._plate_scale = val * arcsec_to_rad  # convert plate scale from arcsec/px to rad/px

    @property
    def angular_size(self):
        return self._angular_size

    @angular_size.setter
    def angular_size(self, val):
        self._angular_size = val * arcsec_to_rad # convert angular size from arcsec to rad

    @property
    def companion_angular_separation(self):
        return self._companion_angular_separation

    @companion_angular_separation.setter
    def companion_angular_separation(self, val):
        self._companion_angular_separation = val * arcsec_to_rad # convert companion angular separation from arcsec to rad

    @property
    def seed(self):
        return self._seed

    @seed.setter
    def seed(self, val):
        self._seed = val
        self.rng = np.random.default_rng(self._seed)

    @property
    def data_save_folder(self):
        return self._data_save_folder

    @data_save_folder.setter
    def data_save_folder(self, val):
        self._data_save_folder = self.data_path_prefix / val

    @property
    def frame_save_folder(self):
        return self._frame_save_folder

    @frame_save_folder.setter
    def frame_save_folder(self, val):
        self._frame_save_folder = self.frame_path_prefix / val

    def _get_xxhash_hash_params(self, hash_params):

        cat_str = ''
        for el in hash_params:
            if isinstance(el, float):
                cat_str += f'{el:.9e}_'
            else:
                cat_str += str(el) + '_'

        hash_str = '_'.join([str(p) for p in hash_params])
        return xxhash.xxh64(hash_str.encode()).hexdigest()

    def compatibility_check(self):
        if self.use_latency and self.use_interpolation:
            raise ValueError('Cannot use latency and atmosphere interpolation at the same time')

    # can change this to setter/getters at some point...
    def derive_quantities(self):

        self.focal_grid_len = int(self.focal_resolution * self.focal_n_lambd * 2) # times 2 b/c focal_n_lambd is radius

        self.zero_mag_flux_density_i = 1.39e-8 # W/m^2/micrometer for i-band Gemini
        self.zero_mag_flux_density_h = 1.16e-9 # W/m^2/micrometer for H-band Gemini

        self.light_collecting_area = np.pi*(np.square(self.primary_diameter/2) - np.square(self.secondary_diameter/2)) # For Gemini North, ignore the spider vanes b/c they're pretty thin

        self.wfs_zero_mag_power = self.zero_mag_flux_density_i * (self.wfs_bandpass*1e6) * self.light_collecting_area
        self.sci_zero_mag_power = self.zero_mag_flux_density_h * (self.sci_bandpass*1e6) * self.light_collecting_area

        self.wfs_zero_mag_photon_rate = self.wfs_zero_mag_power / (constants.h*constants.c/self.wfs_wavelength) # units of photons/s
        self.sci_zero_mag_photon_rate = self.sci_zero_mag_power / (constants.h*constants.c/self.sci_wavelength) # units of photons/s

        self.dm_actuator_spacing = self.primary_diameter/self.dm_n

        self.oversize_factor = self.pupil_grid_len/self.aperture_len

        self.dt = 1/self.freq
        self.n_iter = int((self.total_time+self.burn_in_time)/self.dt)
        self.n_iter_burn_in = int(self.burn_in_time/self.dt)
        self.probe_amp = self.probe_amp_factor * self.wfs_wavelength

        if self.wfs_type == 'pyramid':
            self.wfs_grid_diameter = self.distance_between_wfs_pupils/self.diameter_of_wfs_pupils * self.primary_diameter * 2 # extra factor of 2 b/c there's two pupils side by side (four total)
        if self.wfs_type == 'shack-hartmann':
            self.wfs_grid_diameter = self.primary_diameter * self.oversize_factor
            self.magnification = self.sh_diameter / self.primary_diameter

        self.dm_spacing = self.primary_diameter/self.dm_n

        self.sci_lambd = self.sci_wavelength/self.primary_diameter
        self.wfs_lambd = self.wfs_wavelength/self.primary_diameter

        self.sky_background_mag = self.sky_background_level * self.angular_size * self.angular_size
        self.sky_background_rate = self.sci_zero_mag_power * 10**(-self.sky_background_mag/2.5)

        # use these variables to encode the relevant information about the simulation in the filenames
        # if any of the parameters change, the filenames will change as well

        modal_basis_params_hash = [self.aperture,
                                   self.primary_diameter,
                                   self.secondary_diameter,
                                   self.pupil_grid_len,
                                   self.modal_basis,
                                   self.dm_n,
                                   self.aoe_frac_cutoff,
                                   self.wfs_grid_diameter,
                                   self.wfs_type]

        if self.modal_basis == 'zonal':
            modal_basis_params_hash.append(self.dm_n)

        response_matrix_params_hash = [self.aperture,
                                       self.primary_diameter,
                                       self.secondary_diameter,
                                       self.reconstruction_method,
                                       self.modal_basis,
                                       self.dm_n,
                                       self.aoe_frac_cutoff,
                                       self.wfs_grid_diameter,
                                       self.pupil_grid_len,
                                       self.camera_binning,
                                       self.probe_amp_factor,
                                       self.wfs_type,
                                       self.wfs_grid_len,
                                       self.throughput]

        if self.wfs_type == 'pyramid':
            response_matrix_params_hash.append(self.num_steps_modulation)

        if self.wfs_type == 'shack-hartmann':
            response_matrix_params_hash.append(self.sh_f_number)
            response_matrix_params_hash.append(self.num_lenslets)
            response_matrix_params_hash.append(self.sh_diameter)


        reconstruction_matrix_params_hash = response_matrix_params_hash + [self.rcond]

        response_image_filename_params_hash = [self.wfs_type,
                                               self.wfs_grid_len,
                                               self.reconstruction_method,
                                               self.aoe_frac_cutoff,
                                               self.modal_basis]

        modal_basis_hash = self._get_xxhash_hash_params(modal_basis_params_hash)
        response_matrix_hash = self._get_xxhash_hash_params(response_matrix_params_hash)
        reconstruction_matrix_hash = self._get_xxhash_hash_params(reconstruction_matrix_params_hash)
        response_image_hash = self._get_xxhash_hash_params(response_image_filename_params_hash)

        self.modal_basis_filename = self.data_path_prefix / Path(f'modal_basis_{modal_basis_hash}.npy')
        self.response_matrix_filename = self.data_path_prefix / Path(f'response_matrix_{response_matrix_hash}.npy')
        self.reconstruction_matrix_filename = self.data_path_prefix / Path(f'reconstruction_matrix_{reconstruction_matrix_hash}.npy')
        self.response_images_filename = self.data_path_prefix / Path(f'response_image_{response_image_hash}.fits')

    def make_data_folders(self):
        ''' Create the data folders if they don't exist. If they do exist, raise an error unless overwrite is True.

        Also dumps the params to a json and pickle file in the data folder.

        Returns:
            None
        '''

        if not self.overwrite and self.data_save_folder.exists():
            raise ValueError(f'{self.data_save_folder} exists, overwrite = {self.overwrite}, exiting...')

        print(f'Saving data to   -> {self.data_save_folder}/')
        self.data_save_folder.mkdir(exist_ok=True, parents=True)

        print(f'Saving frames to -> {self.frame_save_folder}/')
        self.frame_save_folder.mkdir(exist_ok=True, parents=True)

        print(f'Saving params to -> {(self.data_save_folder / self.frame_save_name).with_suffix('.json')}')
        print(f'Saving params to -> {(self.data_save_folder / self.frame_save_name).with_suffix('.pickle')}')

        clear_folder(self.data_save_folder, '*.npy')
        clear_folder(self.data_save_folder, '*.fits')
        clear_folder(self.data_save_folder, '*.json')
        clear_folder(self.frame_save_folder, f'{self.frame_save_name}*.png')
        clear_folder(self.video_save_folder, f'{self.video_save_name}.mp4')

        save_object_to_json(self, (self.data_save_folder / self.frame_save_name).with_suffix('.json'))

        with open((self.data_save_folder / self.frame_save_name).with_suffix('.pickle'), 'wb') as output_file:
            pickle.dump(self, output_file)

def object_to_dict(obj):
    ''' Extract all attributes of an object as a dictionary.

    Converts floats to strings with high precision to preserve their format. Does not totally save a Float64 object, but this is close enough.

    Returns:
        attributes: A dictionary of attributes

    '''
    attributes = {}
    for attr in dir(obj):
        if not attr.startswith('__') and not callable(getattr(obj, attr)):
            value = getattr(obj, attr)
            # Handle float formatting
            if isinstance(value, float):
                value = Decimal(str(value))  # Convert to Decimal for precision
            attributes[attr] = value
    return attributes

def save_object_to_json(obj, filename):
    ''' Save an object's attributes to a JSON file with precision-preserving float conversion.

    Parameters:
        obj: The object whose attributes will be saved.
        filename: The name of the output JSON file.
    '''
    data = object_to_dict(obj)
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4, default=str)  # Use `default=str` to handle Decimal serialization
