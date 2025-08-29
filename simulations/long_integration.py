'''
I used this script to run long integration simulations to see how print-through affects the final science image. It runs two sets of simulations, one with print-through and one without, and saves the results in separate folders.

This was used to generate the results in the GPI2 December STAC meeting slides.

'''

from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('long_integration_params.toml')

    p.total_time = 10
    p.chunksize = 4096
    p.leakage = 1e-3
    p.rcond = 0.25
    p.average_chunks = True

    p.chromatic = True
    p.sci_wls = np.linspace(p.filters['H']['cut_on'], p.filters['H']['cut_off'], 5)

    p.use_print_through = True

    p.data_save_folder  = "long_integration_print_through_noseed"
    p.frame_save_folder = "long_integration_print_through_noseed"
    p.frame_save_name   = "long_integration_print_through_noseed"
    p.video_save_name   = "long_integration_print_through_noseed"

    p.derive_quantities()

    probe_modal_response(p)
    closed_loop(p)
    #generate_science_data(p)
    #make_closed_loop_plots(p)

    generate_science_data(p)

    ####################################################################################################

    p.use_print_through = False

    p.data_save_folder  = "long_integration_no_print_through_noseed"
    p.frame_save_folder = "long_integration_no_print_through_noseed"
    p.frame_save_name   = "long_integration_no_print_through_noseed"
    p.video_save_name   = "long_integration_no_print_through_noseed"

    p.derive_quantities()

    probe_modal_response(p)
    closed_loop(p)
    #generate_science_data(p)
    #make_closed_loop_plots(p)
    generate_science_data(p)

if __name__=='__main__':
    main()