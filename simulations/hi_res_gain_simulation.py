'''
Script for running a series of high-resolution closed-loop AO simulations with varying gain values.
'''

import numpy as np

from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('standard_params.toml')

    p.pupil_resolution = 256
    p.focal_resolution = 8
    p.focal_n_lambd = 32
    p.leakage = 0

    probe_modal_response(p)
    gains = np.arange(0.1,1,0.1)
    for i,g in enumerate(gains):
        p.gain = g

        data_save_folder  = f'ao_sim_data_gain_run_{i:03}'
        frame_save_folder = f'ao_sim_frames_gain_run_{i:03}'
        frame_save_name   = f'gain_run_{i:03}'
        closed_loop(p, data_save_folder)
        make_closed_loop_plots(p, data_save_folder, frame_save_folder, frame_save_name)

if __name__=='__main__':
    main()
