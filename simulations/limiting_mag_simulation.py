import numpy as np

from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('standard_params.toml')

    for i,mag in enumerate(np.arange(7,20,1)):

        p.i_mag = mag
        data_save_folder  = f'data_imag_run_{i:03}'
        frame_save_folder = f'frames_imag_run_{i:03}'
        frame_save_name   = f'imag_run_{i:03}'
        closed_loop(p, data_save_folder)
        make_closed_loop_plots(p, data_save_folder, frame_save_folder, frame_save_name)

if __name__=='__main__':
    main()
