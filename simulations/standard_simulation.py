from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('standard_params.toml')

    p.add_noise = False # no noise, zonal basis and low as possible rcond gives you square dark hole
    p.use_gpi_dead_actuators = False # THIS DOESNT WORK YET, SET TO FALSE
    p.use_print_through = False

    p.freq = 2000
    p.total_time = 0.1 # sec
    p.leakage = 1e-3
    p.rcond = 0.1
    #p.seed = 1359183

    p.chromatic = True
    p.sci_wls = np.linspace(p.filters['BB']['cut_on'], p.filters['BB']['cut_off'], 5)

    p.derive_quantities()

    #rcond = 1e-2, 5e-3 seems to be good
    #p.rcond = 5e-2
    #response_matrix = np.load(p.response_matrix_filename)
    #calc_reconstruction_matrix(p, response_matrix)

    #probe_modal_response(p)
    #closed_loop(p)
    #generate_science_data(p)
    make_closed_loop_plots(p)

if __name__=='__main__':
    main()