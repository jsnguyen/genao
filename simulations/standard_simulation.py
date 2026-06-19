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
    # at some point clean up parameters??? need a guide on how to configure
    # rewrite atmosphere into gpu
    # think about latency more
    # add multiwavelength stuff
    # add WFS sky background, WFS photon noise
    # super high emgains are bad since we get penalized, realistically get 2-3 mags extra limiting
    # oversizing doesnt work properly... need to think about this more
    # add "overwrite support" for only parameters you want to override rather than having a bunch of monolithic parameter files
    # ie: there's a base parameters file, then an override one where you can swap out the WFS or something
    full_simulation_closed_loop(p)

    # science arm
    #generate_science_data(p)

    # plotting diagnostics
    #make_closed_loop_plots(p)

if __name__=='__main__':
    main()
