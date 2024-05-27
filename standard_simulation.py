from probe_modal_response import probe_modal_response
from ao_simulation import make_closed_loop_plots, closed_loop

from params import Params

def main():
    p = Params('standard_params.toml')

    #probe_modal_response(p, p.data_save_folder)
    closed_loop(p, p.data_save_folder)
    make_closed_loop_plots(p, p.data_save_folder, p.frame_save_folder, p.frame_save_name)

if __name__=='__main__':
    main()