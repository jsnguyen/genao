import numpy as np

from probe_modal_response import probe_modal_response
from ao_simulation import make_closed_loop_plots, closed_loop

from params import Params

def main():
    p = Params('standard_params.toml')

    binning = np.arange(1,5,1)
    mags = np.arange(7,15,1)

    counter = 0
    for b in binning:

        p.binning = b
        probe_modal_response(p)

        for mag in mags:

            p.i_mag = mag
            data_save_folder  = f'ao_sim_data_imag_run_{counter:03}'
            frame_save_folder = f'ao_sim_frames_imag_run_{counter:03}'
            frame_save_name   = f'imag_run_{counter:03}'
            closed_loop(p, data_save_folder)
            make_closed_loop_plots(p, data_save_folder, frame_save_folder, frame_save_name)
            counter += 1

if __name__=='__main__':
    main()