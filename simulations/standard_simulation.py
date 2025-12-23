from pathlib import Path
from genao.rtc import *
from genao.params import Params

def main():

    simulation_dir = Path(__file__).parent.resolve()
    params_path = simulation_dir / 'keck_params.toml'
    p = Params(params_path)

    p.chromatic = False
    #n_wls = 8
    #p.sci_wls = np.linspace(p.filters['BB']['cut_on'], p.filters['BB']['cut_off'], n_wls)

    # calibration step
    probe_modal_response(p)

    # wavefront correction arm
    # TODO
    # add better noise model, emccd noise?
    closed_loop(p)

    # science arm
    # TODO
    # add noise
    # add planet rotating
    generate_science_data(p)

    # plotting diagnostics
    make_closed_loop_plots(p)

if __name__=='__main__':
    main()