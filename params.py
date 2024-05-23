import tomllib

params_filename = 'params.toml'
with open(params_filename, 'rb') as f:
    params = tomllib.load(f)

wfs_wavelength               = params['telescope']['wfs_wavelength']
sci_wavelength               = params['telescope']['wfs_wavelength']
telescope_diameter           = params['telescope']['telescope_diameter']
pupil_resolution             = params['telescope']['pupil_resolution']
freq                         = params['loop']['freq']
total_time                   = params['loop']['total_time']
leakage                      = params['loop']['leakage']
gain                         = params['loop']['gain']
probe_amp_factor             = params['probe']['probe_amp_factor']
rcond                        = params['reconstruction']['rcond']
wfs_len                      = params['pwfs']['wfs_len']
distance_between_pwfs_pupils = params['pwfs']['distance_between_pwfs_pupils']
diameter_of_pwfs_pupils      = params['pwfs']['diameter_of_pwfs_pupils']
num_steps_modulation         = params['pwfs']['num_steps_modulation']
num_modes                    = params['dm']['num_modes']
scintillation                = params['atmosphere']['scintillation']

# derived quantities
dt = 1/freq
n_iter = int(total_time/dt)