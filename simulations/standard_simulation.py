from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('standard_params.toml')

    p.add_noise = False # no noise, zonal basis and low as possible rcond gives you square dark hole
    p.use_gpi_dead_actuators = False # THIS DOESNT WORK YET, SET TO FALSE
    p.use_print_through = True
    p.derive_quantities()

    #rcond = 1e-2, 5e-3 seems to be good
    #p.rcond = 5e-2
    #response_matrix = np.load(p.response_matrix_filename)
    #calc_reconstruction_matrix(p, response_matrix)

    probe_modal_response(p)
    closed_loop(p)
    generate_science_data(p)
    make_closed_loop_plots(p)

if __name__=='__main__':
    main()