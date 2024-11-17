import tomllib
from pathlib import Path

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

class Params():
    def __init__(self, params_filename):

        with open(params_filename, 'rb') as f:
            params = tomllib.load(f)

        self.wfs_wavelength               = params['telescope']['wfs_wavelength']
        self.sci_wavelength               = params['telescope']['sci_wavelength']
        self.wfs_bandpass                 = params['telescope']['wfs_bandpass']
        self.sci_bandpass                 = params['telescope']['sci_bandpass']
        self.pupil_resolution             = params['telescope']['pupil_resolution']
        self.focal_resolution             = params['telescope']['focal_resolution']
        self.focal_n_lambd                = params['telescope']['focal_n_lambd']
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
        self.fpm_nlambd_radius            = params['coronagraph']['fpm_nlambd_radius']
        self.scintillation                = params['atmosphere']['scintillation']
        self.data_save_folder             = Path(params['output']['data_save_folder'])
        self.frame_save_folder            = Path(params['output']['frame_save_folder'])
        self.frame_save_name              = params['output']['frame_save_name']

        self.dt = None
        self.n_iter = None
        self.probe_amp = None

        # constants
        self.telescope_diameter = 7.701
        self.secondary_diameter = 1.2968

        self.data_path_prefix  = Path('data')
        self.frame_path_prefix = Path('frames')
        self.video_path = Path('videos')

        self.data_path_prefix.mkdir(exist_ok=True, parents=True)
        self.frame_path_prefix.mkdir(exist_ok=True, parents=True)
        self.video_path.mkdir(exist_ok=True, parents=True)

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

        self.pupil_grid_len = 256

        self.derive_quantities()

    # can change this to setter/getters at some point...
    def derive_quantities(self):

        self.oversize_factor = self.pupil_grid_len/self.pupil_resolution

        self.dt = 1/self.freq
        self.n_iter = int(self.total_time/self.dt)
        self.probe_amp = self.probe_amp_factor * self.wfs_wavelength

        self.pwfs_grid_diameter = self.distance_between_pwfs_pupils/self.diameter_of_pwfs_pupils * self.telescope_diameter * 2 # extra factor of 2 b/c there's two pupils side by side (four total)

        self.tweeter_spacing = self.telescope_diameter/self.tweeter_n_across_primary
        self.woofer_spacing = self.telescope_diameter/self.woofer_n_across_primary

        #self.dm_pupil_grid_diameter = self.n_subset_actuators/self.tweeter_n_across_primary * self.telescope_diameter

        self.sci_lambd = self.sci_wavelength/self.telescope_diameter
        self.wfs_lambd = self.wfs_wavelength/self.telescope_diameter

        self.response_matrix_filename = self.data_path_prefix / Path(f'response_{self.reconstruction_method}_{self.modal_basis}_{self.num_modes:d}modes_{self.num_steps_modulation:d}steps_{self.pupil_grid_len:d}pres_binning{self.camera_binning:d}_{self.probe_amp_factor:.2f}pamp.npy')
        self.reconstruction_matrix_filename = self.data_path_prefix / Path(f'reconstruction_{self.reconstruction_method}_{self.modal_basis}_{self.num_modes:d}modes_{self.num_steps_modulation:d}steps_{self.pupil_grid_len:d}pres_binning{self.camera_binning:d}_{self.probe_amp_factor:.2f}pamp.npy')