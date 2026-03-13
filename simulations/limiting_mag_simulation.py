from pathlib import Path
from genao.rtc import *
from genao.params import Params
from concurrent.futures import ProcessPoolExecutor

def run_single_sim(args):
    """Worker function to run one magnitude/emgain combination."""
    mag, emgain, params_path = args
    
    # 1. Initialize local params for this process
    p = Params(params_path)
    p.emgain = emgain
    p.i_mag = mag
    p.chromatic = False
    # Unique folder per sim to avoid I/O collisions
    p.data_save_folder = Path(f'../data/sim_mag_{mag}_gain_{emgain}')
    p.derive_quantities()

    # 2. Execute pipeline
    probe_modal_response(p)
    full_simulation_closed_loop(p)
    generate_science_data(p)

    # 3. Return results
    last_n = 1000
    strehls = np.load(p.data_save_folder / 'strehls.npy')[-last_n:]

    clear_folder(p.data_save_folder, '*.npy')
    clear_folder(p.data_save_folder, '*.fits')
    clear_folder(p.data_save_folder, '*.json')

    return mag, emgain, np.mean(strehls)

def main():
    simulation_dir = Path(__file__).parent.resolve()
    params_path = simulation_dir / 'limiting_mag_params.toml'
    
    emgains = np.arange(1, 10, 2, dtype=np.float64)
    mags = np.arange(0, 10, 1, dtype=np.float64)

    # Create a list of all work packets
    work_packets = []
    for g in emgains:
        for m in mags:
            work_packets.append((m, g, params_path))

    # Run in parallel
    results = []
    # Use max_workers=None to use all available CPU cores
    with ProcessPoolExecutor(max_workers=None) as executor:
        results = list(tqdm(executor.map(run_single_sim, work_packets), total=len(work_packets)))

    # Post-process: Organize results for plotting
    fig, ax = plt.subplots()
    for g in emgains:
        # Filter results for this specific emgain
        g_results = sorted([r for r in results if r[1] == g], key=lambda x: x[0])
        plot_mags = [r[0] for r in g_results]
        plot_strehls = [r[2] for r in g_results]
        ax.plot(plot_mags, plot_strehls, label=f'emgain={g}')

    ax.legend()
    fig.savefig(simulation_dir / 'final_limiting_mag_comparison.png', bbox_inches='tight')
    
if __name__=='__main__':
    main()