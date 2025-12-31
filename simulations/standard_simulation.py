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

    # TODO
    # fix photoelectron scaling
    # add noise into final science frames
    # at some point clean up parameters??? need a guide on how to configure
    # gpu acceleration?
    # think about latency more
    # can probably speed up the atmosphere evolution
    # ncpa?
    full_simulation_closed_loop(p)

    # science arm
    #generate_science_data(p)

    # plotting diagnostics
    #make_closed_loop_plots(p)

if __name__=='__main__':
    main()