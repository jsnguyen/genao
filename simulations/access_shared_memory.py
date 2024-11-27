import time
from multiprocessing import shared_memory
import traceback

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from hcipy import *
from tqdm import tqdm

from gpi2_ao_sims.optics import *
from gpi2_ao_sims.helper_funcs import *
from gpi2_ao_sims.params import Params

def access_closed_loop_shared_memory():

    p = Params('long_integration_params.toml')
    save_size = p.chunksize
    if p.chunksize > p.n_iter:
        save_size = p.n_iter

    names = ['ao_sim_atmo_phase', 'ao_sim_dm_act', 'ao_sim_wfs_image']

    shapes = [(save_size, p.pupil_grid_len*p.pupil_grid_len),
              (save_size, p.num_modes),
              (save_size, p.wfs_pixel_len, p.wfs_pixel_len)]

    shm_blocks = []
    for s,n in zip(shapes,names):
        shm = shared_memory.SharedMemory(name=n, track=False)
        shm_blocks.append(shm)

    save_atmo_phase = np.ndarray((save_size, p.pupil_grid_len*p.pupil_grid_len), dtype=np.float64, buffer=shm_blocks[0].buf)
    save_tweeter = np.ndarray((save_size, p.num_modes), dtype=np.float64, buffer=shm_blocks[1].buf)
    save_wfs_image = np.ndarray((save_size, p.wfs_pixel_len, p.wfs_pixel_len), dtype=np.float64, buffer=shm_blocks[2].buf)

    shm = shared_memory.SharedMemory(name='ao_sim_save_iter', track=False)
    save_iter = np.ndarray((1), dtype=np.int64, buffer=shm.buf)
    shm_blocks.append(shm)

    shm = shared_memory.SharedMemory(name='ao_sim_write_flag', track=False)
    write_flag = np.ndarray((1), dtype=np.int64, buffer=shm.buf)
    shm_blocks.append(shm)

    pupil_grid, pwfs_grid, focal_grid, prop = make_grids(p)
    telescope_aperture, wfs_wf, sci_wf = make_wavefronts(p, pupil_grid)
    woofer, tweeter, pyramid, camera = make_gpi2_optics(p, pupil_grid, pwfs_grid)
    #pyramid_pupil_mask = make_pyramid_pupil_mask(p, pwfs_grid)
    apodizer_optics, lyot_coronagraph = make_gpi2_coronagraphs(p, pupil_grid, focal_grid)
    apodizer_optic, apodizer_pupil_grid, lyot_coronagraph_optic = make_gpi2_coronagraphs_new(p, pupil_grid, focal_grid)
    m2_print_through = make_gpi2_print_through(pupil_grid, p.sci_wavelength) # print through is now science wavelength here...

    reference_psf = prop.forward(sci_wf).power / sci_wf.total_power

    plt.ion()
    fig, ax = plt.subplots()
    im = ax.imshow(np.zeros((p.pupil_grid_len, p.pupil_grid_len)), cmap='inferno', norm=LogNorm(vmin=1e-9, vmax=1e-3))
    plt.show()
    try:
        while True:
            if write_flag:
                raw_achrom_atmo_phase = save_atmo_phase[save_iter,:][0]
                raw_dm_act = save_tweeter[save_iter,:][0]

                atmos = PhaseApodizer(Field(raw_achrom_atmo_phase/p.sci_wavelength, pupil_grid))
                tweeter.actuators = raw_dm_act

                atmo_sci_wf = atmos.forward(sci_wf)

                if p.use_print_through:
                    atmo_sci_wf = m2_print_through.forward(atmo_sci_wf)

                wf_after_dm = tweeter.forward(atmo_sci_wf)
                psf = prop.forward(wf_after_dm).power / sci_wf.total_power


                '''
                # old way of doing it
                wf_after_apodizer = apodizer_optics.forward(wf_after_dm)
                coro_psf = prop.forward(lyot_coronagraph.forward(wf_after_apodizer)).power / sci_wf.total_power
                '''

                # propagate wavefront by interpolating the wavefront, not the apodizer
                after_apodizer_wf = propagate_arbitrary_wavefront(wf_after_dm, apodizer_optic, apodizer_pupil_grid, output_grid = pupil_grid)
                after_lyot_coronagraph_wf = lyot_coronagraph_optic.forward(after_apodizer_wf)
                coro_psf = prop.forward(after_lyot_coronagraph_wf).power / after_lyot_coronagraph_wf.total_power

                im.set_data(psf.shaped)
                plt.draw()
                plt.pause(1)

                #times[i] = iter_time
                s = calc_strehl_ratio(psf, reference_psf)
                #strehls[i] = s
                print(s)

                time.sleep(2)
            else:
                continue

            print(save_iter[0])

    except Exception:
        traceback.print_exc()
        print('Closing connection to shared memory...')

    finally:
        for shm in shm_blocks:
            shm.close()
        
def main():
    #access_closed_loop_shared_memory()
    pass

if __name__=='__main__':
    main()