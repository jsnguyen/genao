from pathlib import Path
from genao.rtc import *
from genao.params import Params
import numpy as np

def main():

    simulation_dir = Path(__file__).parent.resolve()
    params_path = simulation_dir / 'keck_params.toml'
    p = Params(params_path)
    pupil_grid, wfs_grid, focal_grid, prop = make_grids(p)
    atmos = make_atmosphere(p)

    total_time = p.n_iter * p.dt
    pixel_scale = p.pupil_grid_len/(p.primary_diameter*p.oversize_factor)
    wind_speed = 40
    distance_px = int(np.ceil((wind_speed * total_time) * pixel_scale))
    print(distance_px)

    #print((np.zeros((distance_px, p.pupil_grid_len)).nbytes/1e9))
    master_grid = make_pupil_grid((distance_px, p.pupil_grid_len))

    print('Starting')
    master_atmo = make_keck_atmospheric_layers_updated(p, master_grid, p.r0)
    print('Done')

    iter_time = 0
    for i in tqdm(range(p.n_iter)):

        #if p.scintillation:
        #    atmo_wfs_wf = atmos.forward(wfs_wf)
        #else:
        #    combined_phase = atmos.phase_for(1)

        if p.use_latency:
            iter_time += p.latency
            atmos.evolve_until(iter_time)

        if p.scintillation:
            atmo_sci_wf = atmos.forward(sci_wf)
        else:
            combined_phase = atmos.phase_for(1)

        iter_time += p.dt
        atmos.evolve_until(iter_time)

if __name__=='__main__':
    main()
