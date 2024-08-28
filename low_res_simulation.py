from probe_modal_response import probe_modal_response
from ao_simulation import *
from helper_funcs import *

from params import Params

def main():
    p = Params('standard_params.toml')

    p.delay = 0.05
    p.total_time = 0.1
    p.pupil_resolution = 128
    p.supersample = 2
    p.focal_resolution = 16
    p.focal_n_lambd = 16

    p.derive_quantities()

    #probe_modal_response(p)
    #closed_loop(p, p.data_save_folder)
    make_closed_loop_plots(p, p.data_save_folder, p.frame_save_folder, p.frame_save_name)
    #make_mp4('./frames' / p.frame_save_folder, '.', p.frame_save_name)

if __name__=='__main__':
    main()