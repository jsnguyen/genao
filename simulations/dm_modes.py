'''
Script for generating and saving DM modes to be used in simulations. This is used as a check to make sure we're generating the modes correctly.
'''

from gpi2_ao_sims.rtc import *
from gpi2_ao_sims.params import Params

def main():
    p = Params('standard_params.toml')

    p.pupil_resolution = 1024
    p.supersample = 2
    p.focal_resolution = 32
    p.focal_n_lambd = 32

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    dm_modes = make_zernike_basis(p.num_modes, p.telescope_diameter, pupil_grid)
    dm_modes = ModeBasis([mode / np.ptp(mode) for mode in dm_modes], pupil_grid)
    np.save(f'dm_modes_pupilres{p.pupil_resolution}.npy', dm_modes)

    #probe_modal_response(p)
    #closed_loop(p, p.data_save_folder)
    #make_closed_loop_plots(p, p.data_save_folder, p.frame_save_folder, p.frame_save_name)

if __name__=='__main__':
    main()
