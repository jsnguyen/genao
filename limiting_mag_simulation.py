import numpy as np

from probe_modal_response import probe_modal_response
from ao_simulation import make_closed_loop_plots, closed_loop

from params import Params

def main():
    p = Params('standard_params.toml')

    mags = np.arange(7,20,1)

    counter = 0

    p.pupil_resolution = 1024
    p.focal_resolution = 32
    p.focal_n_lambd = 32
    p.emgain = 5000
    p.leakage = 0

    probe_modal_response(p)
    for mag in mags:

        p.i_mag = mag
        data_save_folder  = f'em5k_nobin_ao_sim_data_imag_run_{counter:03}'
        frame_save_folder = f'em5k_nobin_ao_sim_frames_imag_run_{counter:03}'
        frame_save_name   = f'em5k_nobin_imag_run_{counter:03}'
        closed_loop(p, data_save_folder)
        make_closed_loop_plots(p, data_save_folder, frame_save_folder, frame_save_name)
        counter += 1

if __name__=='__main__':
    main()
