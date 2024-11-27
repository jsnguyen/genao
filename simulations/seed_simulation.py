from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('seed_simulation_params.toml')

    p.add_noise = False # no noise, zonal basis and low as possible rcond gives you square dark hole
    p.use_gpi_dead_actuators = False # THIS DOESNT WORK YET, SET TO FALSE
    p.use_print_through = False

    # keck_bad uses the seed
    p.atmo_model = 'keck_bad'
    p.seed = 1359183

    # keck does not use the seed
    #p.atmo_model = 'keck'
    #p.seed = 1359183

    p.derive_quantities()

    probe_modal_response(p)
    closed_loop(p)
    generate_science_data(p)
    make_closed_loop_plots(p)

if __name__=='__main__':
    main()