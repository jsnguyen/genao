from pathlib import Path
from genao.rtc import probe_modal_response, full_simulation_closed_loop, generate_science_data, make_closed_loop_plots
from genao.params import Params

def main():

    simulation_dir = Path(__file__).parent.resolve()
    params_path = simulation_dir / 'ami_params.toml'
    p = Params(params_path)
    p.chromatic = False

    probe_modal_response(p)

    full_simulation_closed_loop(p)

    generate_science_data(p)
    make_closed_loop_plots(p)

if __name__=='__main__':
    main()
