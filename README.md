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

`notebooks` has a few `jupyter` notebooks I was using for development, they are mostly just scratch paper but kept for posterity.

## TODO

* tools for quick analysis after simulation is done
* need functions that can load simulation data after the fact
* more info, more customization on post-run fast plots
* generating contrast curves, psf plots
* look at fast modulation for pyramid, might be okay now
* make picking coronagraphs more intuitive...
* look back at FPM? how should it work... sizing still might be wrong
* weird atmo seed needs to be fixed, removed seeds for now
* ifu simulation?
* split woofer/tweeter
* camera noise, how to make limiting mag simulations work?
* summary of saved data, what is saved what isn't?
* need to also figure out multithreading to make parallel runs possible
* GPU support?
* profiling?
