from pathlib import Path
import numpy as np
from genao.rtc import probe_modal_response, full_simulation_closed_loop, generate_science_data, make_closed_loop_plots
from genao.params import Params

def main():

    simulation_dir = Path(__file__).parent.resolve()
    params_path = simulation_dir / 'ami_params.toml'
    p = Params(params_path)
    p.chromatic = False

    # calibration step
    probe_modal_response(p)

    for i,contrast in enumerate(np.geomspace(1e-1, 1e-6, 32)):

        p.data_save_folder = f'ami_sim_contrast_run_{i:0>2d}'
        p.companion = True
        p.companion_relative_power = contrast
        p.derive_quantities()

        full_simulation_closed_loop(p)

    p.data_save_folder = 'ami_sim_no_companion'
    p.companion = False
    p.derive_quantities()

    #full_simulation_closed_loop(p)

if __name__=='__main__':
    main()
