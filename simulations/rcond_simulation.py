'''
Script for running a series of closed-loop AO simulations with varying regularization condition (rcond) values to see how they affect AO reconstruction

Also just for fun to see how rcond affects the AO performance.

'''
from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('rcond_params.toml')

    p.add_noise = False # no noise, zonal basis and low as possible rcond gives you square dark hole
    p.use_gpi_dead_actuators = False # THIS DOESNT WORK YET, SET TO FALSE
    p.use_print_through = False

    for rcond in [1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1]:
        p.rcond = rcond
        p.data_save_folder  = f'rcond_{p.rcond:.0e}'
        p.frame_save_folder = f'rcond_{p.rcond:.0e}'
        p.frame_save_name   = f'rcond_{p.rcond:.0e}'
        p.video_save_name   = f'rcond_{p.rcond:.0e}'
        p.derive_quantities()

        probe_modal_response(p)
        closed_loop(p)
        generate_science_data(p)
        make_closed_loop_plots(p)

if __name__=='__main__':
    main()