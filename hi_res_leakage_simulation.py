import numpy as np

from probe_modal_response import probe_modal_response
from ao_simulation import make_closed_loop_plots, closed_loop

from params import Params

def main():
    p = Params('standard_params.toml')

    p.pupil_resolution = 256
    p.focal_resolution = 8
    p.focal_n_lambd = 32
    p.gain = 0.8

    #probe_modal_response(p)
    leakages = np.arange(0.01,0.11,0.01)
    for i,leak in enumerate(leakages):
        p.leakage = leak

        data_save_folder  = f'ao_sim_data_leakage_run_{i:03}'
        frame_save_folder = f'ao_sim_frames_leakage_run_{i:03}'
        frame_save_name   = f'leakage_run_{i:03}'
        closed_loop(p, data_save_folder)
        make_closed_loop_plots(p, data_save_folder, frame_save_folder, frame_save_name)

if __name__=='__main__':
    main()
