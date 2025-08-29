'''
Script for running closed-loop AO simulations with and without M2 print-through to compare their impact on the final science image.

This was used to generate the results in the GPI2 December STAC meeting slides.
'''

from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('print_through_params.toml')

    probe_modal_response(p)

    p.use_print_through = True
    p.data_save_folder  = 'print_through'
    p.frame_save_folder = 'print_through'
    p.frame_save_name   = 'print_through'
    p.video_save_name   = 'print_through'
    p.derive_quantities()

    #closed_loop(p)
    generate_science_data(p)
    make_closed_loop_plots(p)

    p.use_print_through = False
    p.data_save_folder  = 'no_print_through'
    p.frame_save_folder = 'no_print_through'
    p.frame_save_name   = 'no_print_through'
    p.video_save_name   = 'no_print_through'
    p.derive_quantities()

    #closed_loop(p)
    generate_science_data(p)
    make_closed_loop_plots(p)

    print('Done!')

if __name__=='__main__':
    main()