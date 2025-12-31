import xxhash
import tomllib
import pickle
import json
from pathlib import Path
from decimal import Decimal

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
            self.distance_between_wfs_pupils  = params['wfs']['distance_between_wfs_pupils'] # distance between the pupils of the phase screens
            self.diameter_of_wfs_pupils       = params['wfs']['diameter_of_wfs_pupils'] # diameter of the pupils of the phase screens
            self.num_steps_modulation         = params['wfs']['num_steps_modulation'] # number of steps in the modulation
            self.pupil_mask_oversize_factor   = params['wfs']['pupil_mask_oversize_factor'] # oversize factor for the pupil mask
            self.mod_lambd                    = params['wfs']['mod_lambd'] # number of lambda/D for the modulation radius
        elif self.wfs_type == 'shack-hartmann':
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
            self.num_modes = self.dm_n * self.dm_n
            self.inactive_actuator_oversize = params['dm']['inactive_actuator_oversize']
        else:
            self.num_modes = params['dm']['num_modes'] # number of modes for the DM

        if self.influence_function == 'gaussian':
            self.dm_crosstalk                = params['dm']['dm_crosstalk'] # crosstalk for the DM

        self.companion                    = params['sci']['companion'] # toggle for companion

        if self.companion:
            self.companion_relative_power     = params['sci']['companion_relative_power'] # relative power of the companion
            self.companion_angular_separation = params['sci']['companion_angular_separation'] # angular separation of the companion
            self.companion_pa                 = params['sci']['companion_pa'] # companion position angle
            self.dec                          = params['sci']['dec'] # declination
            self.latitude                     = params['sci']['latitude'] # latitude

        self.itime                        = params['sci']['itime'] # integration time [seconds]
        self.coadds                       = params['sci']['coadds'] # number of coadds
        self.fixed_angular_size           = params['sci']['fixed_angular_size'] # toggle for fixed angular size

        if self.fixed_angular_size:
            self.angular_size                 = params['sci']['angular_size'] # angular size of the science image [arcseconds]
            self.plate_scale                  = params['sci']['plate_scale'] # plate scale [arcseconds/pixel]

            self.plate_scale = self.plate_scale * arcsec_to_rad  # convert plate scale from arcsec/px to rad/px
            self.angular_size = self.angular_size * arcsec_to_rad # convert angular size from arcsec to rad
            self.companion_angular_separation = self.companion_angular_separation * arcsec_to_rad # convert companion angular separation from arcsec to rad
        
        self.sci_read_noise                   = params['sci']['read_noise'] # read noise [photoelectrons/pixel]
        self.sci_dark_current                 = params['sci']['dark_current'] # dark current [photoelectrons/pixel/sec]

        self.seed                         = params['atmosphere']['seed'] # seed for the atmosphere
        self.atmo_model                   = params['atmosphere']['atmo_model'] # atmosphere model
        self.scintillation                = params['atmosphere']['scintillation'] # toggle for scintillation
        self.r0                           = params['atmosphere']['r0'] # Fried parameter [meters]
        self.use_interpolation            = params['atmosphere']['use_interpolation'] # toggle for using interpolation

        self.rng = np.random.default_rng(self.seed)

        self.use_telescope_pointing_model = params['pointing']['use_telescope_pointing_model']
        if self.use_telescope_pointing_model:
            self.starting_altitude = params['pointing']['starting_altitude'] # starting altitude [degrees]

        self._data_save_folder            = self.data_path_prefix / params['output']['data_save_folder']
        self._frame_save_folder           = self.frame_path_prefix / params['output']['frame_save_folder']
        self.frame_save_name              = params['output']['frame_save_name'] # prefix for the frame files
        self.video_save_name              = params['output']['video_save_name'] # name of the output video file
        self.chunksize                    = params['output']['chunksize'] # number of frames to save in each chunk
        self.overwrite                    = params['output']['overwrite'] # toggle for overwriting existing data
        self.use_gpu                      = params['output']['use_gpu'] # toggle for using GPU (not completely working yet)

        self.save_atmo_phase              = params['save']['save_atmo_phase'] # toggle for saving atmosphere phase
        self.save_tt                      = params['save']['save_tt'] # toggle for saving TT
        self.save_dm                      = params['save']['save_dm'] # toggle for saving DM
        self.save_wfs_image               = params['save']['save_wfs_image'] # toggle for saving WFS image
        self.do_science_arm               = params['save']['do_science_arm'] # toggle for separate science processing

        self.sci_wls = None # Science wavelengths to run simulatino on (if chromatic is True)

        self.focal_grid_len = int(self.focal_resolution * self.focal_n_lambd * 2) # times 2 b/c focal_n_lambd is radius

        self.primary_diameter = params['telescope']['primary_diameter'] # meters
        self.secondary_diameter = params['telescope']['secondary_diameter'] # meters

        self.zero_mag_flux_density_gemini_i = 1.39e-8 # W/m^2/micrometer for i-band Gemini
        self.zero_mag_flux_density_gemini_h = 1.16e-9 # W/m^2/micrometer for H-band Gemini

        self.dm_actuator_spacing = self.primary_diameter/self.dm_n

        # found this from a document somewhere on the google drive...
        self.filters = {'Y'  : {'cut_on' : 0.95e-6, 'cut_off' : 1.12e-6},
                        'J'  : {'cut_on' : 1.10e-6, 'cut_off' : 1.36e-6},
                        'H'  : {'cut_on' : 1.50e-6, 'cut_off' : 1.80e-6},
                        'K'  : {'cut_on' : 2.00e-6, 'cut_off' : 2.40e-6},
                        'BB' : {'cut_on' : 0.95e-6, 'cut_off' : 2.40e-6}}
        
        for band in self.filters.keys():
            self.filters[band]['bandwidth'] = self.filters[band]['cut_off'] - self.filters[band]['cut_on']
            self.filters[band]['central_wl'] = (self.filters[band]['cut_off'] - self.filters[band]['cut_on']) / 2.0

        self.filter_used = self._find_filter_used(self.sci_wavelength)

        self.derive_quantities()

    def _find_filter_used(self, wl):
        ''' Find the filter that contains the given wavelength.

        Parameters:
            wl: wavelength in meters
        
        Returns:
            Returns None if no filter is found.
        '''

        for key in self.filters.keys():
            if self.filters[key]['cut_on'] <= wl <= self.filters[key]['cut_off']:
                return key
        return None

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

        self.oversize_factor = self.pupil_grid_len/self.aperture_len

        self.dt = 1/self.freq
        self.n_iter = int(self.total_time/self.dt)
        self.probe_amp = self.probe_amp_factor * self.wfs_wavelength

        if self.wfs_type == 'pyramid':
            self.wfs_grid_diameter = self.distance_between_wfs_pupils/self.diameter_of_wfs_pupils * self.primary_diameter * 2 # extra factor of 2 b/c there's two pupils side by side (four total)
        if self.wfs_type == 'shack-hartmann':
            self.wfs_grid_diameter = self.primary_diameter * self.oversize_factor
            self.magnification = self.sh_diameter / self.primary_diameter

        self.dm_spacing = self.primary_diameter/self.dm_n

        self.sci_lambd = self.sci_wavelength/self.primary_diameter
        self.wfs_lambd = self.wfs_wavelength/self.primary_diameter

        # use these variables to encode the relevant information about the simulation in the filenames
        # if any of the parameters change, the filenames will change as well

        modal_basis_params_hash = [self.aperture, 
                                   self.primary_diameter, 
                                   self.secondary_diameter,
                                   self.pupil_grid_len, 
                                   self.modal_basis, 
                                   self.num_modes, 
                                   self.wfs_grid_diameter,
                                   self.wfs_type]

        response_matrix_params_hash = [self.aperture,
                                       self.primary_diameter,
                                       self.secondary_diameter,
                                       self.reconstruction_method, 
                                       self.modal_basis, 
                                       self.num_modes, 
                                       self.wfs_grid_diameter,
                                       self.pupil_grid_len,
                                       self.camera_binning,
                                       self.probe_amp_factor,
                                       self.i_mag,
                                       self.wfs_type,
                                       self.wfs_grid_len]

        if self.wfs_type == 'pyramid':
            response_matrix_params_hash.append(self.num_steps_modulation)

        if self.modal_basis == 'zonal':
            response_matrix_params_hash.append(self.inactive_actuator_oversize)

        reconstruction_matrix_params_hash = response_matrix_params_hash + [self.rcond]

        response_image_filename_params_hash = [self.wfs_type,
                                               self.wfs_grid_len,
                                               self.reconstruction_method,
                                               self.modal_basis,
                                               self.num_modes]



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
