from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('long_integration_params.toml')

    p.total_time = 60 

    p.use_print_through = True

    p.data_save_folder  = "long_integration_print_through"
    p.frame_save_folder = "long_integration_print_through"
    p.frame_save_name   = "long_integration_print_through"
    p.video_save_name   = "long_integration_print_through"

    p.derive_quantities()

    probe_modal_response(p)
    closed_loop(p)
    generate_science_data(p)
    #make_closed_loop_plots(p)

    ####################################################################################################

    p.use_print_through = False

    p.data_save_folder  = "long_integration_no_print_through"
    p.frame_save_folder = "long_integration_no_print_through"
    p.frame_save_name   = "long_integration_no_print_through"
    p.video_save_name   = "long_integration_no_print_through"

    p.derive_quantities()

    probe_modal_response(p)
    closed_loop(p)
    generate_science_data(p)
    #make_closed_loop_plots(p)

    #generate_science_data(p)
    #make_closed_loop_plots(p)

if __name__=='__main__':
    main()