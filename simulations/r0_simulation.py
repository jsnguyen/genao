'''
Script for running a series of closed-loop AO simulations with varying Fried parameter (r0) values

Used this just for fun to see how r0 affects the AO performance.

'''

from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('r0_params.toml')

    p.add_noise = False # no noise, zonal basis and low as possible rcond gives you square dark hole
    p.use_gpi_dead_actuators = False # THIS DOESNT WORK YET, SET TO FALSE
    p.use_print_through = False

    for r0 in np.arange(0.01, 0.3, 0.05):
        p.r0 = r0
        p.data_save_folder  = f'r0_{p.r0:.2f}'
        p.frame_save_folder = f'r0_{p.r0:.2f}'
        p.frame_save_name   = f'r0_{p.r0:.2f}'
        p.video_save_name   = f'r0_{p.r0:.2f}'
        p.derive_quantities()

        probe_modal_response(p)
        closed_loop(p)
        generate_science_data(p)
        make_closed_loop_plots(p)

if __name__=='__main__':
    main()