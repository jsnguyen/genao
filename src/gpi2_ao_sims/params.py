import sys
import tomllib
import json
from pathlib import Path
from decimal import Decimal

from gpi2_ao_sims.helper_funcs import *

# if any of these things change you have to redo the modal response
#self.aperture_len             = params['telescope']['aperture_len']
#probe_amp_factor = 0.01 # percentage of wfs_wavelength to use as probes for DM
#self.wfs_len                      = params['pwfs']['wfs_len']
#self.rcond = 1e-3 # condition for solving reconstruction matrix, percentage
#self.distance_between_pwfs_pupils = params['pwfs']['distance_between_pwfs_pupils']
#self.diameter_of_pwfs_pupils      = params['pwfs']['diameter_of_pwfs_pupils']
#self.num_steps_modulation         = params['pwfs']['num_steps_modulation']
#self.oversize_factor              = params['pwfs']['oversize_factor']
#self.mod_lambd                    = params['pwfs']['mod_lambd']
#self.num_modes                    = params['dm']['num_modes']

class Params():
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

        self.wfs_wavelength               = params['telescope']['wfs_wavelength']
        self.sci_wavelength               = params['telescope']['sci_wavelength']
        self.wfs_bandpass                 = params['telescope']['wfs_bandpass']
        self.sci_bandpass                 = params['telescope']['sci_bandpass']
        self.pupil_grid_len               = params['telescope']['pupil_grid_len']
        self.aperture_len                 = params['telescope']['aperture_len']
        self.focal_resolution             = params['telescope']['focal_resolution']
        self.focal_n_lambd                = params['telescope']['focal_n_lambd'] # this is a radius!
        self.supersample                  = params['telescope']['supersample']
        self.use_print_through            = params['telescope']['use_print_through']
        self.throughput                   = params['telescope']['throughput']
        self.freq                         = params['loop']['freq']
        self.start_delay                  = params['loop']['start_delay']
        self.total_time                   = params['loop']['total_time']
        self.leakage                      = params['loop']['leakage']
        self.gain                         = params['loop']['gain']
        self.latency                      = params['loop']['latency']
        self.probe_amp_factor             = params['probe']['probe_amp_factor']
        self.rcond                        = params['reconstruction']['rcond']
        self.reconstruction_method        = params['reconstruction']['reconstruction_method']
        self.wfs_pixel_len                = params['pwfs']['wfs_pixel_len']
        self.distance_between_pwfs_pupils = params['pwfs']['distance_between_pwfs_pupils']
        self.diameter_of_pwfs_pupils      = params['pwfs']['diameter_of_pwfs_pupils']
        self.num_steps_modulation         = params['pwfs']['num_steps_modulation']
        self.pupil_mask_oversize_factor   = params['pwfs']['pupil_mask_oversize_factor']
        self.mod_lambd                    = params['pwfs']['mod_lambd']
        self.i_mag                        = params['pwfs']['i_mag']
        self.camera_binning               = params['camera']['camera_binning']
        self.emgain                       = params['camera']['emgain']
        self.add_noise                    = params['camera']['add_noise']
        self.modal_basis                  = params['dm']['modal_basis']
        self.num_modes                    = params['dm']['num_modes']
        self.use_gpi_dead_actuators       = params['dm']['use_gpi_dead_actuators']
        self.apodizer_filename            = params['coronagraph']['apodizer_filename']
        self.lyot_stop_filename           = params['coronagraph']['lyot_stop_filename']
        self.seed                         = params['atmosphere']['seed']
        self.atmo_model                   = params['atmosphere']['atmo_model']
        self.scintillation                = params['atmosphere']['scintillation']
        self.r0                           = params['atmosphere']['r0']
        self._data_save_folder            = self.data_path_prefix / params['output']['data_save_folder']
        self._frame_save_folder           = self.frame_path_prefix / params['output']['frame_save_folder']
        self.frame_save_name              = params['output']['frame_save_name']
        self.video_save_name              = params['output']['video_save_name']
        self.chunksize                    = params['output']['chunksize']
        self.average_chunks               = params['output']['average_chunks']
        self.use_shared_memory            = params['output']['use_shared_memory']
        self.overwrite                    = params['output']['overwrite']

        self.focal_grid_len = int(self.focal_resolution * self.focal_n_lambd * 2) # times 2 b/c focal_n_lambd is radius

        # constants
        self.telescope_diameter = 7.701
        self.secondary_diameter = 1.2968

        # note that the emgain factor here is just what we set on the NUVU camera
        # it does not correspond to the factor we are multiplying by!
        # emgain * emgain_slope is the factor
        self.emgain_slope = 0.07 # rough estimate from clarissa's data, units of [photoelectron multiplication factor / emgain setting]
        self.emccd_dark_current = 0.008 # photoelectrons/pixel/sec
        self.emccd_read_noise = 0.137 # photoelectrons/pixel

        self.zero_mag_flux_density_gemini_i = 1.39e-8 # W/m^2/micrometer for i-band Gemini
        self.zero_mag_flux_density_gemini_h = 1.16e-9 # W/m^2/micrometer for H-band Gemini

        # obtained from gpipsfs! i changed the variable names
        #self.tweeter_n = 48
        self.tweeter_n = 44
        self.tweeter_n_across_primary = 43.2
        self.tweeter_actuator_spacing = self.telescope_diameter/self.tweeter_n_across_primary
        self.tweeter_crosstalk = 0.35 # this was the goal for original gpi

        self.woofer_n = 9
        self.woofer_n_across_primary = 43.2/5.5
        self.woofer_actuator_spacing = self.telescope_diameter/self.woofer_n_across_primary
        self.woofer_crosstalk = 0.20 # measured in woofer DM acceptance tests

        # below ones are not in gpi_globals
        self.pupil_center_subapertures = 23
        self.pupil_center_tweeter = 23.5
        self.pupil_center_woofer = 4

        self.n_subset_actuators = 64

        self.f_number = 64
        self.focal_length = 1

        self.dead_actuators_indices = [188, 611, 1157, 1749]

        self.fpm_lambd = 5.6 # 5.6 lambda/D DIAMETER for all the FPMs

        self.filters = {'Y'  : {'cut_on' : 0.95e-6, 'cut_off' : 1.12e-6},
                        'J'  : {'cut_on' : 1.10e-6, 'cut_off' : 1.36e-6},
                        'H'  : {'cut_on' : 1.50e-6, 'cut_off' : 1.80e-6},
                        'K'  : {'cut_on' : 2.00e-6, 'cut_off' : 2.40e-6},
                        'BB' : {'cut_on' : 0.95e-6, 'cut_off' : 2.40e-6}}

        self.filter_used = self._find_filter_used(self.sci_wavelength)

        self.derive_quantities()

    def _find_filter_used(self, wl):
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

    # can change this to setter/getters at some point...
    def derive_quantities(self):

        self.oversize_factor = self.pupil_grid_len/self.aperture_len

        self.dt = 1/self.freq
        self.n_iter = int(self.total_time/self.dt)
        self.probe_amp = self.probe_amp_factor * self.wfs_wavelength

        self.pwfs_grid_diameter = self.distance_between_pwfs_pupils/self.diameter_of_pwfs_pupils * self.telescope_diameter * 2 # extra factor of 2 b/c there's two pupils side by side (four total)

        self.tweeter_spacing = self.telescope_diameter/self.tweeter_n_across_primary
        self.woofer_spacing = self.telescope_diameter/self.woofer_n_across_primary

        #self.dm_pupil_grid_diameter = self.n_subset_actuators/self.tweeter_n_across_primary * self.telescope_diameter

        self.sci_lambd = self.sci_wavelength/self.telescope_diameter
        self.wfs_lambd = self.wfs_wavelength/self.telescope_diameter

        self.modal_basis_filename = self.data_path_prefix / Path(f'{self.pupil_grid_len}gridlen_{self.modal_basis}basis_{self.num_modes:d}modes_{self.use_gpi_dead_actuators}dead_dm_modes.npy')
        self.response_matrix_filename = self.data_path_prefix / Path(f'response_{self.reconstruction_method}method_{self.modal_basis}basis_{self.num_modes:d}modes_{self.num_steps_modulation:d}steps_{self.pupil_grid_len:d}pres_{self.camera_binning:d}binning_{self.probe_amp_factor:.2f}pamp_{self.i_mag:.1f}imag.npy')
        self.reconstruction_matrix_filename = self.data_path_prefix / Path(f'reconstruction_{self.reconstruction_method}method_{self.modal_basis}basis_{self.num_modes:d}modes_{self.num_steps_modulation:d}steps_{self.pupil_grid_len:d}pres_{self.camera_binning:d}binning_{self.probe_amp_factor:.2f}pamp_{self.i_mag:.1f}imag_{self.rcond:.1e}rcond.npy')
        self.response_images_filename = self.data_path_prefix / Path(f'wfs_image_{self.modal_basis}basis_{self.reconstruction_method}method_{self.num_modes:d}modes.fits')

    def make_data_folders(self):

        if not self.overwrite and self.data_save_folder.exists():
            raise ValueError(f'{self.data_save_folder} exists, overwrite = {self.overwrite}, exiting...')

        print(f'Saving data to   -> {self.data_save_folder}/')
        self.data_save_folder.mkdir(exist_ok=True, parents=True)

        print(f'Saving frames to -> {self.frame_save_folder}/')
        self.frame_save_folder.mkdir(exist_ok=True, parents=True)

        print(f'Saving params to -> {(self.data_save_folder / self.frame_save_name).with_suffix('.json')}')

        clear_folder(self.data_save_folder, '*.npy')
        clear_folder(self.data_save_folder, '*.fits')
        clear_folder(self.data_save_folder, '*.json')
        clear_folder(self.frame_save_folder, f'{self.frame_save_name}*.png')
        clear_folder(self.video_save_folder, f'{self.video_save_name}.mp4')

        save_object_to_json(self, (self.data_save_folder / self.frame_save_name).with_suffix('.json'))

def object_to_dict(obj):
    """
    Extract all attributes of an object as a dictionary.
    Converts floats to strings with high precision to preserve their format.
    """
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
    """
    Save an object's attributes to a JSON file with precision-preserving float conversion.

    Parameters:
    -----------
    obj : object
        The object whose attributes will be saved.
    filename : str
        The name of the output JSON file.
    """
    data = object_to_dict(obj)
    with open(filename, 'w') as f:
        json.dump(data, f, indent=4, default=str)  # Use `default=str` to handle Decimal serialization
