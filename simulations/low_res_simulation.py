from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('standard_params.toml')

    p.total_time = 0.05

    p.i_mag = 0

    p.probe_amp_factor = 0.1 # range 0.1, 1, linear
    p.emgain = 1 # range 0 1000, linear
    p.gain = 0.3 # range 0 0.9, linear
    # gain = 1/(1+n_delay_frame)
    p.leakage = 0.0 # range 0, 0.1, linear
    p.rcond = 1e-6 # range 1e-3, 0.1, geometric
    p.num_steps_modulation = 8 # number of steps in modulation circle, this should be higher, but 8 kinda works for now
    p.use_print_through = False
    p.latency = 0.0
    p.modal_basis = 'zonal'
    p.num_modes = p.tweeter_n * p.tweeter_n
    #p.modal_basis = 'mixed'
    p.add_noise = False

    p.derive_quantities()

    probe_modal_response(p, save_images=True)

    #response_matrix = np.load(p.response_matrix_filename)
    #calc_reconstruction_matrix(p, response_matrix)

    closed_loop(p, p.data_save_folder)
    make_closed_loop_plots(p, p.data_save_folder, p.frame_save_folder, p.frame_save_name)

if __name__=='__main__':
    main()