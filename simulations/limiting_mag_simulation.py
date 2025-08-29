'''
Script for running a series of closed-loop AO simulations with varying guide star magnitudes to determine the limiting magnitude for effective AO correction.

This never worked properly unfortunately...
'''

import numpy as np

from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('limiting_mag_params.toml')

    p.use_gpi_dead_actuators = False # THIS DOESNT WORK YET, SET TO FALSE
    p.use_print_through = True

    #rcond = 1e-2, 5e-3 seems to be good
    #p.rcond = 5e-2
    #response_matrix = np.load(p.response_matrix_filename)
    #calc_reconstruction_matrix(p, response_matrix)

    for i_mag in np.arange(5, 15, 1):
        p.i_mag = i_mag
        p.data_save_folder  = f'i_mag_{i_mag:02d}'
        p.frame_save_folder = f'i_mag_{i_mag:02d}'
        p.frame_save_name   = f'i_mag_{i_mag:02d}'
        p.video_save_name   = f'i_mag_{i_mag:02d}'

        p.derive_quantities()

        probe_modal_response(p)
        closed_loop(p)
        generate_science_data(p)
        make_closed_loop_plots(p)

if __name__=='__main__':
    main()
