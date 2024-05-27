import numpy as np

from probe_modal_response import probe_modal_response
from ao_simulation import make_closed_loop_plots, closed_loop

from params import Params

def main():
    p = Params('standard_params.toml')

    probe_modal_response(p)

    mags = np.arange(0,16,1)
    for i,mag in enumerate(mags):
        p.i_mag = mag
        data_save_folder  = f'ao_sim_data_imag_run_{i:02}'
        frame_save_folder = f'ao_sim_frames_imag_run_{i:02}'
        frame_save_name   = f'imag_run_{i:02}'
        closed_loop(p, data_save_folder)
        make_closed_loop_plots(p, data_save_folder, frame_save_folder, frame_save_name)

if __name__=='__main__':
    main()