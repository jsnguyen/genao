from pathlib import Path
from genao.rtc import *
from genao.params import Params

def main():

    simulation_dir = Path(__file__).parent.resolve()
    params_path = simulation_dir / 'standard_params.toml'
    p = Params(params_path)

    p.chromatic = True
    n_wls = 32
    p.sci_wls = np.linspace(p.filters['BB']['cut_on'], p.filters['BB']['cut_off'], n_wls)

    # calibration step
    probe_modal_response(p)

    # wavefront correction arm
    closed_loop(p)

    # science arm
    generate_science_data(p)

    # plotting diagnostics
    make_closed_loop_plots(p)

if __name__=='__main__':
    main()