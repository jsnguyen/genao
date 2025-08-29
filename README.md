# GPI2 AO Sims

This repository contains all of the GPI 2.0 adaptive optics simulations used to test performance of the system. The main optics package used is [`hcipy`](https://hcipy.org/). Some information was taken from [`gpipsfs`](https://github.com/geminiplanetimager/gpipsfs) and other GPI repositories. Most of the hardcoded values were obtained from the GPI wiki, the Gemini website, or private communications with team members.

In its current state, it's an "idealized" system with no optical errors or higher order effects. The control loops still need to be tuned, and the integrator is a very simple one.

## Installation

Needs `python 3.13` at least!

``` bash
git clone https://github.com/jsnguyen/gpi2_ao_sims.git
pip install -e gpi2_ao_sims/
```

Make sure you do `-e` for editable packages!

You will also need this package that I made for plotting quickly:

``` bash
git clone https://github.com/jsnguyen/fast_plot.git
pip install fast_plot/
```

Make sure that `blas` and `lapack` are installed, otherwise it will be very slow... Linux might have a different setup, have not tested that yet.

For MacOS:

``` bash
brew install openblas lapack
pip reinstall scipy
pip reinstall hcipy
```

## Structure

All of the main parts of the code are found in the `src/gpi2_ao_sims` folder. The coronagraphs `.fits` files being used are also found in that folder.

`optics.py` defines all of the optics definitions for Gemini North, and parts of the GPI 2.0 optical train.

`rtc.py` contains all the parts of the closed loop control, and the main control loops for a simulation.

`params.py` is a helper class to read in the `.toml` files used for parameter specification.

`helper_funcs` contains miscellaneous functions used in the simulation.

`simulations` folder at the top level has a few example simulations that show how to change things like the limiting magnitude, or control loop parameters.

`notebooks` has a few `jupyter` notebooks I was using for development, look in here for examples on how to process some of the data, `contrast_curves.ipynb` is probably the best place to see how PSFs and contrast curves are made!

`docs` have miscellaneous documentation that might be useful reference.

`src/gpi2_ao_sims/coronagraphs` contains all the coronagraph data for GPI and some documentation for them in the `analysis` folder. This is the coronagraph data from Emiel.

`src/gpi2_ao_sims/gemini_north_data` has some accelerometer data, a real pupil image, and the print-through data.

`src/gpi2_ao_sims/GPI-Filter-Transmissions` contains the transmission curves for all the filters on GPI.

## Notes

* All of the simulations live in the `simulations` folder, probably start there when trying to run the simulation.

* `standard_simulation.py` is a good place to start!

* Unfortunately, the data for each simulation is too large to include with the package, you'll need to start to generate the data yourself to start playing with some of the data products and making PSFs, contrast curves, etc.

* Add `p.derive_quantities()` after changing a quantity in a script! There are some derived quantities in `params.py` that need to be recomputed if you change them. Adding this after changing a quantity makes sure that they are recomputed.

* To run a chromatic simulation you need to set the following in the simulation file:

``` python
# This will run 5 runs of the simulation with 5 different wavelengths.
p.chromatic = True
p.sci_wls = np.linspace(p.filters['BB']['cut_on'], p.filters['BB']['cut_off'], 5)
```

* If you're changing a parameter, make sure you change the savenames and save folders.

```python
# changing the rcond parameter here and updating the folder and save names

for rcond in [1e-3, 5e-3, 1e-2, 5e-2, 1e-1, 5e-1]:
    p.rcond = rcond
    p.data_save_folder  = f'rcond_{p.rcond:.0e}'
    p.frame_save_folder = f'rcond_{p.rcond:.0e}'
    p.frame_save_name   = f'rcond_{p.rcond:.0e}'
    p.video_save_name   = f'rcond_{p.rcond:.0e}'
    p.derive_quantities()
```

* Running `probe_modal_response(p)` usually takes a long time. Make sure that you rerun this if you change anything relevant. Otherwise, I generate it once, and comment it out for all subsequent simulations since the simulation automatically finds the file for your given parameters if it exists.

* Long integration time runs (several seconds to minute long integration time runs) fail pretty easily due to "waffle mode" buildup, they can be stable for a long time then fail in the middle of the run so be wary of that.

* Best way to do diagnostics is to look at the videos and frames that are plotted right after the simulation is run! They are stored in `simulations/videos` and `simulations/frames`, respectively.

## TODO

* look at fast modulation for pyramid, might be okay now
* look back at FPM? how should it work... sizing still might be wrong
* ifu simulation?
* split woofer/tweeter
* camera noise, how to make limiting mag simulations work?
* summary of saved data, what is saved what isn't?
* GPU support?
