Apodizers
---
There are two apodizer files for each apodizer. Each file has 1000px per 8 meters projected onto the primary.

* one without added astrogrid and manufacturing fiducials. This is more or less straight from the coronagraph optimization procedure, plus manual binarization for manufacturing. These files are 1000x1000px or 500x500px, corresponding to 8x8m.
* one with those additional features. These files are slightly larger, 1200x1200px (9.6x9.6m projected on the primary) or 5000x5000px (10x10m projected on the astrogrid).

I (EHP) simplified (shortened) the filenames to identifiers. For example, "GPI2_H_K1_owa12_symmetrized_080m12_03_without_grid_and_fiducials":

* "GPI2" (the instrument)
* "H" (the observing wavelength)
* "K1" (the used FPM)
* "owa12" (an outer working angle of 12 lam_0/D)
* "symmetrized_080m12_03" (the used Lyot stop)
* "without_grid_and_fiducials" (no astrogrid of fiducials are added)

Apodizers "A_broadband", "C_generic", "D_small_iwa", and "E_ultra_small_iwa" all use "GPI2_LS_broadband" as their apodizer.

Lyot stops
---
One file per Lyot stop. These also are 1000x1000px or 8x8m on the primary.

Pupils
---
These indicate the incoming light after the pupil. One of the two pupils has additional blocking for the dead actuators. This is incorporated into the design procedure by including the blocking in the pupil.
